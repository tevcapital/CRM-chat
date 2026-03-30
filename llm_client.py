"""Provider-agnostic LLM client abstractions."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any
from urllib import error, request

from config import AppConfig


class LLMClientError(RuntimeError):
    """Raised when the configured LLM backend fails."""


class BaseLLMClient(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a raw text response."""


class OllamaLLMClient(BaseLLMClient):
    """Ollama-backed LLM client over HTTP."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send a request to Ollama and return the raw text response."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "prompt": f"{system_prompt}\n\n{user_prompt}",
            "stream": False,
            "options": {"temperature": 0.2},
        }
        body = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            self.config.ollama_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(
                http_request,
                timeout=self.config.request_timeout,
            ) as response:
                raw_body = response.read().decode("utf-8")
        except (error.URLError, TimeoutError, OSError) as exc:
            raise LLMClientError(f"Ollama request failed: {exc}") from exc

        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise LLMClientError("Ollama returned invalid JSON.") from exc

        text = str(payload.get("response", "")).strip()
        if not text:
            raise LLMClientError("Ollama returned an empty response.")
        return text


def create_llm_client(config: AppConfig) -> BaseLLMClient:
    """Create the configured LLM client."""
    return OllamaLLMClient(config)
