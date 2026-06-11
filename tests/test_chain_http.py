"""Behavior tests for chain.py core HTTP execution paths.

Covers the paths that had ~30% line coverage:
- _chat_once: openai-compat provider happy path (URL / headers / body)
- ask(): provider fallback chain — first provider fails → second succeeds
- ask(): all providers fail → returns None
- ask(): 5xx on first attempt → retry → success

No real network calls — httpx.post is patched via unittest.mock.
"""
from __future__ import annotations

from typing import Optional
from unittest.mock import MagicMock, call, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ok_response(content: str = "hello") -> MagicMock:
    """Simulate a successful OpenAI-compat chat response."""
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    return resp


def _status_error(status_code: int) -> MagicMock:
    """Simulate an HTTP error response (raise_for_status raises)."""
    import httpx

    resp = MagicMock()
    resp.status_code = status_code
    err = httpx.HTTPStatusError(
        f"Error {status_code}",
        request=MagicMock(),
        response=MagicMock(status_code=status_code),
    )
    resp.raise_for_status.side_effect = err
    return resp


# ---------------------------------------------------------------------------
# _chat_once — openai-compat provider happy path
# ---------------------------------------------------------------------------

class TestChatOnceOpenAICompatHappyPath:
    """_chat_once sends correct URL / headers / body for openai-compat providers."""

    @pytest.mark.parametrize("provider,env_val,expected_url_fragment", [
        ("groq",       "fake-groq-key",              "api.groq.com"),
        ("deepseek",   "fake-deepseek-key",           "api.deepseek.com"),
        ("openrouter", "fake-or-key",                 "openrouter.ai"),
        # For ollama, env_val is the base URL itself; empty string → default localhost
        ("ollama",     "http://localhost:11434",       "localhost:11434"),
    ])
    def test_url_contains_provider_domain(self, provider, env_val, expected_url_fragment):
        """URL must point at the correct provider domain."""
        import provider_chain.chain as chain

        calls: list[dict] = []

        def fake_post(url, *, headers, json, timeout):
            calls.append({"url": url, "headers": headers, "json": json})
            return _ok_response()

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            result = chain._chat_once(
                provider=provider,
                env_val=env_val,
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=64,
                temperature=0.3,
                timeout=5.0,
            )

        assert result == "hello"
        assert len(calls) == 1
        assert expected_url_fragment in calls[0]["url"], (
            f"URL {calls[0]['url']!r} does not contain {expected_url_fragment!r}"
        )

    def test_openrouter_bearer_header_set(self):
        """openrouter must include Authorization: Bearer <key>."""
        import provider_chain.chain as chain

        calls: list[dict] = []

        def fake_post(url, *, headers, json, timeout):
            calls.append({"url": url, "headers": headers, "json": json})
            return _ok_response()

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            chain._chat_once(
                provider="openrouter",
                env_val="or-key-123",
                model="some/model",
                messages=[{"role": "user", "content": "test"}],
                max_tokens=64,
                temperature=0.3,
                timeout=5.0,
            )

        headers = calls[0]["headers"]
        assert headers.get("Authorization") == "Bearer or-key-123"

    def test_body_contains_model_and_messages(self):
        """Request body must contain model name and messages list."""
        import provider_chain.chain as chain

        calls: list[dict] = []

        def fake_post(url, *, headers, json, timeout):
            calls.append({"url": url, "headers": headers, "json": json})
            return _ok_response("world")

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            result = chain._chat_once(
                provider="groq",
                env_val="gsk-key",
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "say hello"}],
                max_tokens=32,
                temperature=0.5,
                timeout=10.0,
            )

        assert result == "world"
        body = calls[0]["json"]
        assert body["model"] == "llama-3.3-70b-versatile"
        assert body["messages"] == [{"role": "user", "content": "say hello"}]
        assert body["max_tokens"] == 32

    def test_empty_content_returns_none(self):
        """_chat_once returns None when LLM responds with empty string."""
        import provider_chain.chain as chain

        empty_resp = _ok_response("")  # empty content

        with patch("provider_chain.chain.httpx.post", return_value=empty_resp):
            result = chain._chat_once(
                provider="groq",
                env_val="gsk-key",
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "test"}],
                max_tokens=64,
                temperature=0.3,
                timeout=5.0,
            )

        assert result is None


# ---------------------------------------------------------------------------
# ask() — provider fallback chain behavior
# ---------------------------------------------------------------------------

class TestAskFallbackChain:
    """ask() correctly iterates providers and falls back on failure."""

    def test_first_provider_fails_second_succeeds(self, monkeypatch):
        """When the first provider returns HTTP error, ask() falls back to the next."""
        import provider_chain.chain as chain

        # Provide API keys for gemini (will fail) and groq (will succeed).
        # Set _ENV_LOADED=True to prevent _load_env_once() from overwriting the cache
        # with real os.environ keys.
        monkeypatch.setattr(chain, "_ENV_CACHE", {
            "GEMINI_API_KEY": "fake-gemini-key",
            "GROQ_API_KEY": "fake-groq-key",
        })
        monkeypatch.setattr(chain, "_ENV_LOADED", True)

        post_calls: list[str] = []

        def fake_post(url, *, headers, json, timeout):
            post_calls.append(url)
            if "generativelanguage.googleapis.com" in url:
                # Gemini fails with 500
                return _status_error(500)
            # Groq succeeds
            return _ok_response("groq answer")

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            with patch("provider_chain.chain.time.sleep"):  # skip actual sleep
                result = chain.ask("ner", "test prompt")

        assert result == "groq answer"
        # Both providers were attempted
        assert any("generativelanguage.googleapis.com" in u for u in post_calls), (
            "Gemini should have been attempted"
        )
        assert any("groq.com" in u for u in post_calls), (
            "Groq should have been attempted after Gemini failed"
        )

    def test_all_providers_fail_returns_none(self, monkeypatch):
        """ask() returns None when every provider fails."""
        import provider_chain.chain as chain

        monkeypatch.setattr(chain, "_ENV_CACHE", {
            "GROQ_API_KEY": "fake-groq-key",
        })
        monkeypatch.setattr(chain, "_ENV_LOADED", True)

        def fake_post(url, *, headers, json, timeout):
            return _status_error(503)

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            with patch("provider_chain.chain.time.sleep"):
                result = chain.ask("ner", "test prompt")

        assert result is None

    def test_no_env_vars_returns_none(self, monkeypatch):
        """ask() returns None immediately when no API keys are set.

        The conftest autouse fixture resets _ENV_LOADED/_ENV_CACHE.
        We also clear os.environ keys and disable file auto-load so that
        _load_env_once() rebuilds an empty cache.
        """
        import provider_chain.chain as chain
        from provider_chain import PROVIDER_ENDPOINTS

        for env_key, _ in PROVIDER_ENDPOINTS.values():
            monkeypatch.delenv(env_key, raising=False)
        monkeypatch.setenv("LCZ_LLM_CHAIN_DISABLE_AUTO_ENV", "1")

        with patch("provider_chain.chain.httpx.post") as mock_post:
            result = chain.ask("ner", "test prompt")

        assert result is None
        mock_post.assert_not_called()  # no HTTP calls should be made


# ---------------------------------------------------------------------------
# ask() — 5xx retry behavior
# ---------------------------------------------------------------------------

class TestAsk5xxRetry:
    """ask() retries exactly once on 5xx, then falls back."""

    def test_5xx_retry_succeeds_on_second_attempt(self, monkeypatch):
        """5xx on first attempt → sleep(1) → retry → success."""
        import provider_chain.chain as chain

        monkeypatch.setattr(chain, "_ENV_CACHE", {"GROQ_API_KEY": "fake-groq-key"})
        monkeypatch.setattr(chain, "_ENV_LOADED", True)

        attempt = {"n": 0}

        def fake_post(url, *, headers, json, timeout):
            attempt["n"] += 1
            if attempt["n"] == 1:
                return _status_error(503)
            return _ok_response("retry succeeded")

        sleep_calls: list[float] = []

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            with patch("provider_chain.chain.time.sleep", side_effect=sleep_calls.append):
                result = chain.ask("ner", "test prompt")

        assert result == "retry succeeded"
        assert attempt["n"] == 2, "Expected exactly 2 attempts"
        # sleep must have been called once with 1s (2**0)
        assert sleep_calls == [1], f"Expected sleep(1), got {sleep_calls}"

    def test_5xx_on_both_attempts_falls_back(self, monkeypatch):
        """5xx on both attempt 0 and 1 → fallback (no more retries for that provider)."""
        import provider_chain.chain as chain

        # Only groq — so after groq gives up, no more providers → None
        monkeypatch.setattr(chain, "_ENV_CACHE", {"GROQ_API_KEY": "fake-groq-key"})
        monkeypatch.setattr(chain, "_ENV_LOADED", True)

        def fake_post(url, *, headers, json, timeout):
            return _status_error(500)

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            with patch("provider_chain.chain.time.sleep"):
                result = chain.ask("ner", "test prompt")

        assert result is None
