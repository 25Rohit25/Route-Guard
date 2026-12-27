"""Contract tests verifying OpenAI-compatible request/response schema and SSE streaming."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.embedder import DeterministicHashEmbedder
from app.core.providers import MockProviderAdapter
from app.main import create_app


def _make_app(tmp_path: Path):
    settings = Settings(
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'contract.db').as_posix()}",
        embedding_backend="hash",
        provider_mode="mock",
        bootstrap_api_keys="contract-tenant:rg_contract_key",
        admin_api_key="rg_admin_contract",
    )
    return create_app(
        settings=settings,
        embedder_override=DeterministicHashEmbedder(),
        providers_override={"primary": MockProviderAdapter(), "failover": MockProviderAdapter()},
        failover_provider_override="failover",
        skip_redis_connect=True,
    )


def test_openai_chat_completion_contract(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    headers = {"Authorization": "Bearer rg_contract_key"}
    with TestClient(app) as client:
        models_resp = client.get("/v1/models", headers=headers)
        assert models_resp.status_code == 200
        body = models_resp.json()
        assert body["object"] == "list"
        assert any(m["id"] == "auto" for m in body["data"])

        resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Extract the meeting date as JSON: Jan 5"}],
                "temperature": 0,
                "stream": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        for required_key in ("id", "object", "created", "model", "choices", "usage"):
            assert required_key in data
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert isinstance(data["choices"][0]["message"]["content"], str)
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["usage"]["total_tokens"] == (
            data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]
        )

        # Invalid payload -> useful 4xx validation error.
        bad = client.post("/v1/chat/completions", headers=headers, json={"model": "auto", "messages": []})
        assert bad.status_code == 422

        # Streaming SSE mode returns valid chunk + [DONE].
        stream_resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "stream": True,
            },
        )
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")
        assert stream_resp.headers["X-Cache-Status"] == "BYPASS"
        assert "chat.completion.chunk" in stream_resp.text
        assert "data: [DONE]" in stream_resp.text
