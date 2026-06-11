"""Regression tests for Critical/High findings in chain.py.

Tests verify:
1. _embed_once with gemini uses the native embedContent URL, correct body schema,
   and does NOT send an Authorization: Bearer header.
2. _chat_gemini_once with list-typed content (vision) converts image_url items to
   Gemini inlineData format and text items to {"text": ...} parts.

No real network calls are made — httpx.post is patched via monkeypatch.
"""
from __future__ import annotations

import base64
from typing import Optional
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helper: fake httpx response
# ---------------------------------------------------------------------------

def _fake_response(json_data: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


# ---------------------------------------------------------------------------
# 1. gemini embed native path
# ---------------------------------------------------------------------------

class TestEmbedGeminiNativePath:
    """_embed_once(gemini, ...) must use the native embedContent endpoint."""

    def _call_embed_once(self, captured_calls: list, return_json: dict) -> Optional[list]:
        """Patch httpx.post and invoke _embed_once for gemini."""
        import provider_chain.chain as chain

        fake_resp = _fake_response(return_json)

        def fake_post(url, *, headers, json, timeout):
            captured_calls.append({"url": url, "headers": headers, "json": json})
            return fake_resp

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            return chain._embed_once(
                provider="gemini",
                env_val="TEST_GEMINI_KEY",
                model="text-embedding-004",
                text="hello world",
                timeout=5.0,
            )

    def test_embed_gemini_url_uses_embed_content_endpoint(self):
        """URL must match /v1beta/models/{model}:embedContent?key=..."""
        calls: list = []
        response_json = {"embedding": {"values": [0.1, 0.2, 0.3]}}
        self._call_embed_once(calls, response_json)

        assert len(calls) == 1
        url = calls[0]["url"]
        assert "embedContent" in url, f"Expected 'embedContent' in URL, got: {url}"
        assert "text-embedding-004" in url, f"Model name missing from URL: {url}"
        assert "key=TEST_GEMINI_KEY" in url, f"API key query param missing from URL: {url}"
        # must NOT use the broken /v1beta/embeddings path
        assert url.endswith("embeddings") is False, f"URL must not end with /embeddings: {url}"

    def test_embed_gemini_no_bearer_header(self):
        """Gemini native embed must NOT send Authorization: Bearer header."""
        calls: list = []
        response_json = {"embedding": {"values": [0.1, 0.2, 0.3]}}
        self._call_embed_once(calls, response_json)

        headers = calls[0]["headers"]
        assert "Authorization" not in headers, (
            f"Gemini embed must not send Authorization header, got: {headers}"
        )

    def test_embed_gemini_body_uses_content_parts_schema(self):
        """Request body must use Gemini native schema: {content: {parts: [{text: ...}]}}."""
        calls: list = []
        response_json = {"embedding": {"values": [0.1, 0.2, 0.3]}}
        self._call_embed_once(calls, response_json)

        body = calls[0]["json"]
        # must NOT use OpenAI schema {"model": ..., "input": ...}
        assert "input" not in body, f"Body must not contain 'input' key (OpenAI schema): {body}"
        # must use Gemini native schema
        assert "content" in body, f"Body must contain 'content' key: {body}"
        parts = body["content"]["parts"]
        assert isinstance(parts, list) and len(parts) == 1, f"Expected one part: {parts}"
        assert parts[0].get("text") == "hello world", f"Text part mismatch: {parts}"

    def test_embed_gemini_returns_vector_from_embedding_values(self):
        """Return value must be the list from response['embedding']['values']."""
        calls: list = []
        expected_vector = [0.1, 0.2, 0.3]
        response_json = {"embedding": {"values": expected_vector}}
        result = self._call_embed_once(calls, response_json)

        assert result == expected_vector, f"Expected vector {expected_vector}, got {result}"


# ---------------------------------------------------------------------------
# 2. gemini vision list-content -> inlineData
# ---------------------------------------------------------------------------

class TestChatGeminiVisionListContent:
    """_chat_gemini_once must convert list-typed content to Gemini native parts."""

    def _make_vision_messages(self, mime: str = "image/png") -> list[dict]:
        """Build messages as _build_messages produces for a vision task."""
        img_bytes = b"\x89PNG\r\n"  # minimal fake PNG bytes
        b64 = base64.b64encode(img_bytes).decode()
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {"type": "text", "text": "What is in this image?"},
                ],
            }
        ]

    def _call_chat_gemini_once(self, messages: list[dict], captured_calls: list) -> Optional[str]:
        import provider_chain.chain as chain

        fake_resp = _fake_response({
            "candidates": [{"content": {"parts": [{"text": "a cat"}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        })

        def fake_post(url, *, headers, json, timeout):
            captured_calls.append({"url": url, "headers": headers, "json": json})
            return fake_resp

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            return chain._chat_gemini_once(
                api_key="TEST_KEY",
                model="gemini-2.0-flash",
                messages=messages,
                max_tokens=256,
                temperature=0.3,
                timeout=10.0,
                task="vision",
            )

    def test_vision_list_content_produces_inline_data_part(self):
        """image_url item in content list must become an inlineData part in Gemini request."""
        messages = self._make_vision_messages(mime="image/png")
        calls: list = []
        self._call_chat_gemini_once(messages, calls)

        assert len(calls) == 1
        body = calls[0]["json"]
        contents = body["contents"]
        assert len(contents) == 1
        parts = contents[0]["parts"]

        inline_parts = [p for p in parts if "inlineData" in p]
        assert len(inline_parts) == 1, f"Expected one inlineData part, got parts: {parts}"

        inline = inline_parts[0]["inlineData"]
        assert inline["mimeType"] == "image/png", f"mimeType mismatch: {inline}"
        # base64 data must NOT contain the 'data:image/png;base64,' prefix
        assert not inline["data"].startswith("data:"), (
            f"inlineData.data must be raw base64 without data URL prefix, got: {inline['data'][:40]}"
        )

    def test_vision_list_content_preserves_text_part(self):
        """text item in content list must become a {text: ...} part."""
        messages = self._make_vision_messages()
        calls: list = []
        self._call_chat_gemini_once(messages, calls)

        body = calls[0]["json"]
        parts = body["contents"][0]["parts"]

        text_parts = [p for p in parts if "text" in p]
        assert len(text_parts) >= 1, f"Expected at least one text part, got: {parts}"
        texts = [p["text"] for p in text_parts]
        assert "What is in this image?" in texts, f"Prompt text missing from parts: {texts}"

    def test_vision_list_content_no_raw_list_as_text(self):
        """content list must NOT be passed verbatim as the 'text' value in any part."""
        messages = self._make_vision_messages()
        calls: list = []
        self._call_chat_gemini_once(messages, calls)

        body = calls[0]["json"]
        parts = body["contents"][0]["parts"]
        for part in parts:
            if "text" in part:
                assert not isinstance(part["text"], list), (
                    f"part['text'] must be a string, not a list: {part}"
                )

    def test_vision_returns_text_response(self):
        """After correct content conversion, the function must return the text response."""
        messages = self._make_vision_messages()
        calls: list = []
        result = self._call_chat_gemini_once(messages, calls)

        assert result == "a cat", f"Expected 'a cat', got {result!r}"

    def test_plain_string_content_still_works(self):
        """Non-vision messages with string content must continue to work unchanged."""
        messages = [{"role": "user", "content": "Hello, world!"}]
        calls: list = []
        result = self._call_chat_gemini_once(messages, calls)

        body = calls[0]["json"]
        parts = body["contents"][0]["parts"]
        assert parts == [{"text": "Hello, world!"}], f"String content parts mismatch: {parts}"
        assert result == "a cat"


# ---------------------------------------------------------------------------
# 3. embed() public function: gemini path is actually used (not silently skipped)
# ---------------------------------------------------------------------------

class TestEmbedPublicGeminiIntegration:
    """embed() must route to gemini native path when GEMINI_API_KEY is set."""

    def test_embed_uses_gemini_when_only_gemini_key_set(self, monkeypatch):
        """If only GEMINI_API_KEY is set, embed() must return a valid vector (not None)."""
        import provider_chain.chain as chain

        # Reset module-level env cache so monkeypatch takes effect
        monkeypatch.setattr(chain, "_ENV_LOADED", False)
        monkeypatch.setattr(chain, "_ENV_CACHE", {})
        monkeypatch.setenv("GEMINI_API_KEY", "FAKE_GEMINI_KEY")
        monkeypatch.setenv("LCZ_LLM_CHAIN_DISABLE_AUTO_ENV", "1")
        for key in ("OLLAMA_API_URL", "GROQ_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY"):
            monkeypatch.delenv(key, raising=False)

        fake_resp = _fake_response({"embedding": {"values": [0.5, 0.6]}})

        posted_urls: list = []

        def fake_post(url, **kwargs):
            posted_urls.append(url)
            return fake_resp

        with patch("provider_chain.chain.httpx.post", side_effect=fake_post):
            result = chain.embed("test text")

        assert result == [0.5, 0.6], f"Expected vector, got {result}"
        assert len(posted_urls) == 1
        assert "embedContent" in posted_urls[0], (
            f"Expected Gemini native embedContent URL, got: {posted_urls[0]}"
        )
