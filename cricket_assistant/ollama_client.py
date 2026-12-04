"""Small dependency-free client for Ollama's local HTTP API."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    """An Ollama API or local connection error suitable for the analyst UI."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


class OllamaClient:
    """Expose the Ollama embed and chat endpoints used by the RAG pipeline."""

    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_MODEL", "qwen3:8b").strip()
        self.embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text").strip()
        self.timeout = max(5, min(int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "600")), 1800))
        # RagRetriever already consumes a provider-neutral shape with this interface.
        self.models = self

    def _post(self, endpoint: str, payload: dict) -> dict:
        request = Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:1200]
            try:
                message = json.loads(detail).get("error", detail)
            except (json.JSONDecodeError, AttributeError):
                message = detail or str(error)
            raise OllamaError(str(message), status=error.code) from error
        except (URLError, TimeoutError, OSError) as error:
            raise OllamaError(
                f"Cannot connect to Ollama at {self.base_url}. Start Ollama and try again. ({error})"
            ) from error

    def embed_content(self, *, model: str, contents: str | list[str]):
        response = self._post("/api/embed", {"model": model, "input": contents})
        embeddings = [SimpleNamespace(values=vector) for vector in response.get("embeddings", [])]
        return SimpleNamespace(embeddings=embeddings)

    def chat(self, *, messages: list[dict], tools: list[dict]) -> dict:
        return self._post(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.1, "num_ctx": 8192},
            },
        )
