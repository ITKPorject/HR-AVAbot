import pytest
from fastapi.testclient import TestClient

from itkhrportal_ai.main import app

PAYLOAD = {
    "user_name": "Asha",
    "question": "What is my October net salary?",
    "history": [],
    "context": [
        {"id": "1", "title": "Employee profile", "content": "name Asha"},
        {"id": "2", "title": "Payslip October 2026", "content": "Net salary Rs 90,000.00"},
    ],
}


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERNAL_SERVICE_SECRET", "test-secret")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_chat_requires_internal_secret() -> None:
    client = TestClient(app)
    assert client.post("/api/v1/chat", json=PAYLOAD).status_code == 401
    assert client.post("/api/v1/chat", json=PAYLOAD, headers={"x-internal-secret": "wrong"}).status_code == 401


def test_chat_falls_back_to_context_lookup_without_groq_key() -> None:
    response = TestClient(app).post("/api/v1/chat", json=PAYLOAD, headers={"x-internal-secret": "test-secret"})

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "extractive"
    assert "Rs 90,000.00" in body["answer"]
    assert "name Asha" not in body["answer"]


def test_chat_without_context_declines() -> None:
    response = TestClient(app).post(
        "/api/v1/chat", json={**PAYLOAD, "context": []}, headers={"x-internal-secret": "test-secret"}
    )

    assert "could not find" in response.json()["answer"]


@pytest.mark.parametrize("configured_model,expected_model", [(None, "openai/gpt-oss-120b"), ("custom-model", "custom-model")])
def test_chat_uses_groq_model_configuration(
    monkeypatch: pytest.MonkeyPatch, configured_model: str | None, expected_model: str
) -> None:
    import langchain_groq
    from itkhrportal_ai import rag

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    if configured_model is None:
        monkeypatch.delenv("GROQ_MODEL", raising=False)
    else:
        monkeypatch.setenv("GROQ_MODEL", configured_model)

    models = []

    def fake_llm(**kwargs):
        models.append(kwargs["model"])
        return object()

    class FakeChain:
        async def ainvoke(self, _input):
            return "A response"

    monkeypatch.setattr(langchain_groq, "ChatGroq", fake_llm)
    monkeypatch.setattr(rag, "retrieve", lambda documents, query: documents)
    monkeypatch.setattr(rag, "build_chain", lambda llm: FakeChain())

    response = TestClient(app).post("/api/v1/chat", json=PAYLOAD, headers={"x-internal-secret": "test-secret"})

    assert response.status_code == 200
    assert response.json()["model"] == expected_model
    assert models == [expected_model]


def test_retrieval_only_uses_supplied_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from itkhrportal_ai import rag

    monkeypatch.setattr(rag, "embeddings", lambda: DeterministicFakeEmbedding(size=32))
    docs = [
        rag.Document(page_content="name Asha", metadata={"id": "p", "title": rag.PROFILE_TITLE}),
        rag.Document(page_content="Net salary Rs 90,000.00 for October", metadata={"id": "a", "title": "Payslip October"}),
        rag.Document(page_content="Diwali holiday on 8 November", metadata={"id": "b", "title": "Holidays"}),
    ]
    found = rag.retrieve(docs, "October net salary")

    assert found[0].metadata["title"] == rag.PROFILE_TITLE
    assert {doc.metadata["id"] for doc in found} <= {"p", "a", "b"}
    assert "a" in {doc.metadata["id"] for doc in found}
