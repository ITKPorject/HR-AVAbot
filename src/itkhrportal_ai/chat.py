import asyncio
import hmac
import logging
import os

from fastapi import APIRouter, Header, HTTPException
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from itkhrportal_ai import rag

logger = logging.getLogger("itkhrportal.ai")
router = APIRouter(prefix="/api/v1", tags=["chat"])


class ContextChunk(BaseModel):
    id: str
    title: str = Field(max_length=200)
    content: str = Field(max_length=4000)


class HistoryItem(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    user_name: str = Field(max_length=200)
    question: str = Field(min_length=1, max_length=1000)
    history: list[HistoryItem] = Field(default_factory=list, max_length=12)
    context: list[ContextChunk] = Field(default_factory=list, max_length=200)


class ChatResponse(BaseModel):
    answer: str
    model: str
    sources: list[str] = Field(default_factory=list)


def require_internal_secret(provided: str | None) -> None:
    expected = os.environ.get("INTERNAL_SERVICE_SECRET", "")
    if not expected:
        raise HTTPException(status_code=503, detail="Internal service secret is not configured.")
    if not provided or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid internal credentials.")


def extractive_answer(documents: list[Document]) -> str:
    snippets = [doc for doc in documents if doc.metadata["title"] != rag.PROFILE_TITLE][:3]
    if not snippets:
        return "I could not find that in your HR records. Please contact hr@itkhrportal.example."
    body = "\n\n".join(f"**{doc.metadata['title']}**\n{doc.page_content}" for doc in snippets)
    return f"Here is what I found in your records:\n\n{body}\n\n_(AI model is not configured, so this is a direct lookup.)_"


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, x_internal_secret: str | None = Header(default=None)) -> ChatResponse:
    require_internal_secret(x_internal_secret)

    documents = [
        Document(page_content=chunk.content, metadata={"id": chunk.id, "title": chunk.title}) for chunk in request.context
    ]
    last_user = next((item.content for item in reversed(request.history) if item.role == "user"), "")
    query = f"{last_user} {request.question}" if len(request.question.split()) < 5 and last_user else request.question
    retrieved = await asyncio.to_thread(rag.retrieve, documents, query)
    sources = [doc.metadata["id"] for doc in retrieved if doc.metadata["title"] != rag.PROFILE_TITLE]

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return ChatResponse(answer=extractive_answer(retrieved), model="extractive", sources=sources)

    from langchain_groq import ChatGroq

    model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
    llm = ChatGroq(model=model, api_key=api_key, temperature=0.2, max_tokens=600, timeout=40, max_retries=1)
    history = [HumanMessage(item.content) if item.role == "user" else AIMessage(item.content) for item in request.history]
    try:
        answer = await rag.build_chain(llm).ainvoke(
            {"user_name": request.user_name, "context": rag.format_context(retrieved), "history": history, "question": request.question}
        )
    except Exception as error:
        logger.error("groq_request_failed", extra={"context": {"error": type(error).__name__}})
        raise HTTPException(status_code=502, detail="The language model is unavailable.") from error
    return ChatResponse(answer=answer.strip(), model=model, sources=sources)
