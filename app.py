"""FastAPI application entry point."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from adapters.mock_adapter import MockSupportAdapter
from config import AppConfig
from guardrails import Guardrails
from intent_engine import IntentEngine
from llm_client import create_llm_client
from memory_store import MemoryStore, RateLimitExceededError
from models import ChatRequest, ChatResponse
from orchestrator import SupportOrchestrator
from service_router import ServiceRouter


def _build_adapter(adapter_type: str) -> MockSupportAdapter:
    """Create the configured backend adapter."""
    normalized = adapter_type.strip().lower()
    if normalized == "mock":
        return MockSupportAdapter()
    raise ValueError(f"Unsupported adapter type: {adapter_type}")


config = AppConfig.load()
memory_store = MemoryStore(config.database_path)
guardrails = Guardrails()
intent_engine = IntentEngine(create_llm_client(config))
service_router = ServiceRouter(_build_adapter(config.adapter_type))
orchestrator = SupportOrchestrator(
    config=config,
    memory_store=memory_store,
    guardrails=guardrails,
    intent_engine=intent_engine,
    service_router=service_router,
)

app = FastAPI(
    title="Support Core",
    version="1.0.0",
    description="Universal customer support automation framework.",
)


@app.get("/health")
def healthcheck() -> dict[str, str]:
    """Return a simple readiness response."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse | JSONResponse:
    """Process a support message and return a structured response."""
    try:
        return orchestrator.handle_message(
            session_id=request.session_id,
            message=request.message,
        )
    except RateLimitExceededError as exc:
        payload = ChatResponse(
            reply=str(exc),
            escalated=False,
            session_id=request.session_id,
        )
        return JSONResponse(status_code=429, content=payload.dict())
    except Exception:
        payload = ChatResponse(
            reply=(
                "The support service could not process this request safely. "
                "Please try again shortly."
            ),
            escalated=False,
            session_id=request.session_id,
        )
        return JSONResponse(status_code=500, content=payload.dict())
