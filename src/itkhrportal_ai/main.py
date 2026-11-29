import json
import logging
import re
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from itkhrportal_ai import rag
from itkhrportal_ai.chat import router as chat_router

request_id_pattern = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
logger = logging.getLogger("itkhrportal.ai")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
                "level": record.levelname.lower(),
                "logger": record.name,
                "message": record.getMessage(),
                **getattr(record, "context", {}),
            },
            separators=(",", ":"),
        )


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


configure_logging()
@asynccontextmanager
async def lifespan(_: FastAPI):
    rag.embeddings().ensure_loading()
    yield


app = FastAPI(title="ITKHRportal EVA API", version="1.0.0", docs_url="/docs", lifespan=lifespan)
app.include_router(chat_router)


@app.middleware("http")
async def log_request(request: Request, call_next):
    incoming_id = request.headers.get("x-request-id", "")
    request_id = incoming_id if request_id_pattern.fullmatch(incoming_id) else str(uuid4())
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "request_failed",
            extra={"context": {"request_id": request_id, "path": request.url.path}},
        )
        response = JSONResponse(status_code=500, content={"detail": "Internal server error", "request_id": request_id})
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_complete",
        extra={
            "context": {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        },
    )
    return response


@app.get("/api/v1/health/live", tags=["health"])
def live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/health/ready", tags=["health"])
def ready() -> dict[str, str]:
    return {"status": "ready"}