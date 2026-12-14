"""Tests for the ChatModel Protocol, adapters, and factory."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from lawn_agents.config import Settings
from lawn_agents.llm import (
    AnthropicChat,
    ChatModel,
    GeminiChat,
    build_chat_model,
    classify_llm_error,
    parse_router_intent,
)


class TestClassifyLlmError:
    """`classify_llm_error` returns (event_suffix, user_reason) per failure mode.

    Anthropic docs explicitly recommend catching typed SDK classes
    rather than string-matching error messages. This classifier keeps
    the orchestrator + planner decoupled from SDK types (per ADR 0006)
    while still giving discriminated structlog events and actionable
    user-facing refusal messages.
    """

    def test_anthropic_authentication_error(self) -> None:
        import anthropic
        import httpx

        # Construct via __new__ to skip the SDK's required-args constructor
        # — we only care about isinstance dispatch in the classifier.
        exc = anthropic.AuthenticationError.__new__(anthropic.AuthenticationError)
        Exception.__init__(exc, "bad key")
        # Required attribute access by some str(exc) paths in newer SDKs.
        exc.message = "bad key"
        exc.response = httpx.Response(401)
        suffix, reason = classify_llm_error(exc)
        assert suffix == "auth_failed"
        assert "ANTHROPIC_API_KEY" in reason

    def test_anthropic_rate_limit_error(self) -> None:
        import anthropic
        import httpx

        exc = anthropic.RateLimitError.__new__(anthropic.RateLimitError)
        Exception.__init__(exc, "rate limited")
        exc.message = "rate limited"
        exc.response = httpx.Response(429)
        suffix, reason = classify_llm_error(exc)
        assert suffix == "rate_limited"
        assert "try again" in reason.lower()

    def test_anthropic_internal_server_error(self) -> None:
        import anthropic
        import httpx

        exc = anthropic.InternalServerError.__new__(anthropic.InternalServerError)
        Exception.__init__(exc, "5xx")
        exc.message = "5xx"
        exc.response = httpx.Response(500)
        suffix, reason = classify_llm_error(exc)
        assert suffix == "server_error"
        assert "Anthropic" in reason

    def test_anthropic_connection_error(self) -> None:
        import anthropic

        exc = anthropic.APIConnectionError(
            message="connect failed",
            request=None,  # type: ignore[arg-type]
        )
        suffix, reason = classify_llm_error(exc)
        assert suffix == "connection_failed"
        assert "network" in reason.lower()

    def test_gemini_server_error(self) -> None:
        from google.genai import errors as genai_errors

        exc = genai_errors.ServerError.__new__(genai_errors.ServerError)
        Exception.__init__(exc, "503 UNAVAILABLE")
        suffix, reason = classify_llm_error(exc)
        assert suffix == "server_error"
        assert "Gemini" in reason

    def test_gemini_client_error(self) -> None:
        from google.genai import errors as genai_errors

        exc = genai_errors.ClientError.__new__(genai_errors.ClientError)
        Exception.__init__(exc, "400 invalid")
        suffix, reason = classify_llm_error(exc)
        assert suffix == "client_error"
        assert "Gemini" in reason

    def test_unknown_exception_falls_through(self) -> None:
        exc = RuntimeError("something else")
        suffix, reason = classify_llm_error(exc)
        assert suffix == "call_failed"
        assert "RuntimeError" in reason


class TestParseRouterIntent:
    """The router model's output sometimes arrives wrapped; normalize it."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("ad-hoc", "ad-hoc"),
            ("AD-HOC", "ad-hoc"),
            ("  scheduled-check  ", "scheduled-check"),
            ("'plan-month'", "plan-month"),
            ('"plan-year"', "plan-year"),
            ("`out-of-scope`", "out-of-scope"),
            ("ad-hoc.", "ad-hoc"),
            ('{"intent": "ad-hoc"}', "ad-hoc"),
            ('{"intent": "PLAN-MONTH"}', "plan-month"),
        ],
    )
    def test_normalizes(self, raw: str, expected: str) -> None:
        assert parse_router_intent(raw) == expected

    def test_malformed_json_falls_back_to_text(self) -> None:
        assert parse_router_intent('{not-json: "ad-hoc"}') == '{not-json: "ad-hoc"}'


class TestBuildChatModelFactory:
    """`build_chat_model` picks the right adapter based on settings."""

    def test_gemini_provider_returns_gemini_adapter(self, config_yaml_path: Path) -> None:
        settings = Settings.load(config_yaml_path)
        router = build_chat_model("router", settings)
        synth = build_chat_model("synthesizer", settings)
        assert isinstance(router, GeminiChat)
        assert isinstance(synth, GeminiChat)

    def test_thinking_level_wired_per_role(self, config_yaml_path: Path) -> None:
        settings = Settings.load(config_yaml_path)
        router = build_chat_model("router", settings)
        synth = build_chat_model("synthesizer", settings)
        assert isinstance(router, GeminiChat)
        assert isinstance(synth, GeminiChat)
        assert router._thinking_level == settings.app.models.router_thinking_level
        assert synth._thinking_level == settings.app.models.synthesizer_thinking_level

    def test_invalid_thinking_level_rejected(self, config_yaml_path: Path, tmp_path: Path) -> None:
        text = config_yaml_path.read_text(encoding="utf-8").replace(
            'synthesizer_thinking_level: "medium"', 'synthesizer_thinking_level: "extreme"'
        )
        assert "extreme" in text
        override = tmp_path / "config.yaml"
        override.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="synthesizer_thinking_level"):
            Settings.load(override)

    def test_anthropic_provider_returns_anthropic_adapter(
        self, config_yaml_path: Path, tmp_path: Path
    ) -> None:
        # Write a one-off YAML overriding only the provider/model IDs.
        text = config_yaml_path.read_text(encoding="utf-8").replace(
            'provider: "gemini"', 'provider: "anthropic"'
        )
        text = text.replace('router: "gemini-3.5-flash-lite"', 'router: "claude-sonnet-4-6"')
        text = text.replace('synthesizer: "gemini-3.8-flash"', 'synthesizer: "claude-opus-4-7"')
        assert "claude-sonnet-4-6" in text
        assert "claude-opus-4-7" in text
        override = tmp_path / "config.yaml"
        override.write_text(text, encoding="utf-8")
        settings = Settings.load(override)
        router = build_chat_model("router", settings)
        assert isinstance(router, AnthropicChat)

    def test_missing_gemini_key_raises(
        self, config_yaml_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            Settings.load(config_yaml_path)


class TestChatModelProtocolSatisfaction:
    """Both adapters structurally satisfy the `ChatModel` Protocol."""

    def test_gemini_is_chat_model(self) -> None:
        adapter = GeminiChat(api_key="test-dummy", model="gemini-2.5-flash")
        # `isinstance` against a non-runtime Protocol won't work; use
        # the duck-typed contract instead.
        chat: ChatModel = adapter
        assert callable(chat.complete_text)
        assert callable(chat.complete_structured)

    def test_anthropic_is_chat_model(self) -> None:
        adapter = AnthropicChat(api_key="sk-ant-test-dummy", model="claude-sonnet-4-6")
        chat: ChatModel = adapter
        assert callable(chat.complete_text)
        assert callable(chat.complete_structured)


class _ToyResponse(BaseModel):
    headline: str
    score: int


class _FakeGenAIResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeGenAIModels:
    def __init__(self, text: str) -> None:
        self._text = text
        self.last_kwargs: dict[str, Any] | None = None

    def generate_content(self, **kwargs: Any) -> _FakeGenAIResponse:
        self.last_kwargs = kwargs
        return _FakeGenAIResponse(self._text)


class _FakeGenAIClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeGenAIModels(text)


class TestGeminiCompleteStructured:
    """`GeminiChat.complete_structured` must not pass `response_schema` to the API.

    Pydantic v2 schemas include `additionalProperties: false` and `$ref`,
    both of which the Gemini API rejects. We embed the schema in the
    system prompt and validate post-hoc with Pydantic instead.
    """

    def _build_adapter(self, *, response_text: str) -> tuple[GeminiChat, _FakeGenAIModels]:
        adapter = GeminiChat(api_key="test-dummy", model="gemini-2.5-pro")
        fake_client = _FakeGenAIClient(response_text)
        adapter._client = fake_client  # type: ignore[assignment]
        return adapter, fake_client.models

    def test_does_not_pass_response_schema(self) -> None:
        adapter, fake = self._build_adapter(response_text='{"headline": "ok", "score": 1}')
        adapter.complete_structured(system="sys", user="usr", response_model=_ToyResponse)
        assert fake.last_kwargs is not None
        config = fake.last_kwargs["config"]
        assert getattr(config, "response_schema", None) is None
        assert config.response_mime_type == "application/json"

    def test_embeds_schema_in_system_instruction(self) -> None:
        adapter, fake = self._build_adapter(response_text='{"headline": "ok", "score": 1}')
        adapter.complete_structured(system="orig system", user="usr", response_model=_ToyResponse)
        assert fake.last_kwargs is not None
        instruction = fake.last_kwargs["config"].system_instruction
        assert "orig system" in instruction
        assert "headline" in instruction
        assert "score" in instruction

    def test_parses_response_via_pydantic(self) -> None:
        adapter, _ = self._build_adapter(response_text='{"headline": "hi", "score": 7}')
        result = adapter.complete_structured(system="sys", user="usr", response_model=_ToyResponse)
        assert result.headline == "hi"
        assert result.score == 7

    def test_empty_response_raises(self) -> None:
        adapter, _ = self._build_adapter(response_text="")
        with pytest.raises(RuntimeError, match="empty structured response"):
            adapter.complete_structured(system="sys", user="usr", response_model=_ToyResponse)


class TestGeminiThinkingConfig:
    """`thinking_level` reaches the request config only when set."""

    def _build(self, level: Any) -> _FakeGenAIModels:
        adapter = GeminiChat(api_key="test-dummy", model="gemini-3.8-flash", thinking_level=level)
        fake_client = _FakeGenAIClient('{"headline": "ok", "score": 1}')
        adapter._client = fake_client  # type: ignore[assignment]
        adapter.complete_text(system="sys", user="usr")
        return fake_client.models

    def test_level_set_on_request(self) -> None:
        fake = self._build("medium")
        assert fake.last_kwargs is not None
        thinking = fake.last_kwargs["config"].thinking_config
        assert thinking is not None
        assert str(getattr(thinking.thinking_level, "value", thinking.thinking_level)).lower() == (
            "medium"
        )

    def test_unset_leaves_model_default(self) -> None:
        fake = self._build(None)
        assert fake.last_kwargs is not None
        assert fake.last_kwargs["config"].thinking_config is None

    def test_structured_also_carries_level(self) -> None:
        adapter = GeminiChat(api_key="test-dummy", model="gemini-3.8-flash", thinking_level="high")
        fake_client = _FakeGenAIClient('{"headline": "ok", "score": 1}')
        adapter._client = fake_client  # type: ignore[assignment]
        adapter.complete_structured(system="s", user="u", response_model=_ToyResponse)
        assert fake_client.models.last_kwargs is not None
        config = fake_client.models.last_kwargs["config"]
        assert config.thinking_config is not None
        assert config.response_mime_type == "application/json"


class TestGeminiClientRetryConfig:
    """Regression: the Gemini client must be constructed with retry enabled.

    The SDK's `HttpOptions(retry_options=HttpRetryOptions())` flips on the
    default retry behavior (5 attempts, 408/429/5xx, exp backoff with
    jitter, 1-60s). Without it the SDK does NOT retry transient errors
    and we surface 503s to the user as hard refusals.
    """

    def test_client_constructed_with_retry_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from google import genai
        from google.genai import types

        captured: dict[str, Any] = {}

        original_init = genai.Client.__init__

        def spy_init(self: Any, **kwargs: Any) -> None:
            # Don't call the real init — it tries to validate the API key.
            captured.update(kwargs)

        monkeypatch.setattr(genai.Client, "__init__", spy_init)
        try:
            GeminiChat(api_key="test-dummy", model="gemini-3.8-flash")
        finally:
            monkeypatch.setattr(genai.Client, "__init__", original_init)

        http_options = captured.get("http_options")
        assert http_options is not None
        assert isinstance(http_options, types.HttpOptions)
        assert http_options.retry_options is not None
        assert isinstance(http_options.retry_options, types.HttpRetryOptions)
        # google-genai 3.x defaults to v1, which doesn't serve context
        # caching; without the pin every cache create would fail.
        assert http_options.api_version == "v1beta"


class TestAnthropicClientConfig:
    """Anthropic client should use a 60s timeout, not the 10-min SDK default."""

    def test_client_constructed_with_60s_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import anthropic

        captured: dict[str, Any] = {}

        original_init = anthropic.Anthropic.__init__

        def spy_init(self: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        monkeypatch.setattr(anthropic.Anthropic, "__init__", spy_init)
        try:
            AnthropicChat(api_key="sk-ant-test-dummy", model="claude-sonnet-4-6")
        finally:
            monkeypatch.setattr(anthropic.Anthropic, "__init__", original_init)

        assert captured.get("timeout") == 60.0


class _FakeGeminiUsageMetadata:
    def __init__(self) -> None:
        self.prompt_token_count = 100
        self.candidates_token_count = 200
        self.cached_content_token_count = 0
        self.thoughts_token_count = 50
        self.total_token_count = 300


class _FakeGeminiResponseWithUsage:
    def __init__(self, text: str) -> None:
        self.text = text
        self.usage_metadata = _FakeGeminiUsageMetadata()


class _FakeAnthropicUsage:
    def __init__(self) -> None:
        self.input_tokens = 100
        self.output_tokens = 200
        self.cache_read_input_tokens = 0
        self.cache_creation_input_tokens = 0


class _FakeAnthropicResponse:
    def __init__(self) -> None:
        self.usage = _FakeAnthropicUsage()
        self.content: list[Any] = []
        self._request_id = "req_test_123"


class _FakeCacheRecord:
    def __init__(self, name: str, display_name: str, model: str) -> None:
        self.name = name
        self.display_name = display_name
        self.model = model


class _FakeGenAICaches:
    def __init__(self) -> None:
        self.records: list[_FakeCacheRecord] = []
        self.create_calls: list[dict[str, Any]] = []
        self.list_should_fail = False
        self.create_should_fail = False

    def list(self) -> list[_FakeCacheRecord]:
        if self.list_should_fail:
            raise RuntimeError("simulated list failure")
        return list(self.records)

    def create(self, **kwargs: Any) -> _FakeCacheRecord:
        self.create_calls.append(kwargs)
        if self.create_should_fail:
            raise RuntimeError("simulated create failure (e.g. below token threshold)")
        config = kwargs["config"]
        display_name = getattr(config, "display_name", "anon")
        name = f"caches/{display_name}-name"
        record = _FakeCacheRecord(name=name, display_name=display_name, model=kwargs["model"])
        self.records.append(record)
        return record


class _FakeGenAIClientWithCaches:
    def __init__(self, text: str) -> None:
        self.models = _FakeGenAIModels(text)
        self.caches = _FakeGenAICaches()


class TestGeminiCaching:
    """Explicit context caching for the Gemini system instruction.

    The `_get_or_create_system_cache` helper provides three reuse tiers:
    in-process dict hit, server-side `caches.list()` discovery, and
    finally `caches.create()`. All failures fall through to passing
    `system_instruction` directly — caching is opportunistic, never
    blocking.
    """

    def _build_adapter(
        self, *, response_text: str = '{"headline": "ok", "score": 1}'
    ) -> tuple[GeminiChat, _FakeGenAIClientWithCaches]:
        adapter = GeminiChat(api_key="test-dummy", model="gemini-2.5-flash")
        fake_client = _FakeGenAIClientWithCaches(response_text)
        adapter._client = fake_client  # type: ignore[assignment]
        return adapter, fake_client

    def test_first_call_creates_cache(self) -> None:
        adapter, fake = self._build_adapter()
        adapter.complete_structured(system="LONG_SYS", user="q", response_model=_ToyResponse)
        assert len(fake.caches.create_calls) == 1
        # The request uses the cache instead of system_instruction.
        assert fake.models.last_kwargs is not None
        config = fake.models.last_kwargs["config"]
        assert getattr(config, "cached_content", None) is not None
        assert getattr(config, "system_instruction", None) is None

    def test_second_call_same_system_reuses_in_process_cache(self) -> None:
        adapter, fake = self._build_adapter()
        adapter.complete_structured(system="LONG_SYS", user="q1", response_model=_ToyResponse)
        adapter.complete_structured(system="LONG_SYS", user="q2", response_model=_ToyResponse)
        # Only one create call; the second go-round hits the in-process dict.
        assert len(fake.caches.create_calls) == 1

    def test_different_system_creates_different_cache(self) -> None:
        adapter, fake = self._build_adapter()
        adapter.complete_structured(system="SYS_A", user="q", response_model=_ToyResponse)
        adapter.complete_structured(system="SYS_B", user="q", response_model=_ToyResponse)
        assert len(fake.caches.create_calls) == 2
        # Display names should differ (hash differs).
        names = [call["config"].display_name for call in fake.caches.create_calls]
        assert names[0] != names[1]

    def test_cross_process_reuse_via_list(self) -> None:
        """A fresh adapter finds an existing server-side cache via list().

        Uses `complete_text` because `complete_structured` hashes the
        schema-augmented system text, which would need test-side
        replication of the SDK's schema-injection logic to seed.
        """
        adapter, fake = self._build_adapter(response_text="ad-hoc")
        digest = hashlib.sha256(f"{adapter._model}\nPRESEEDED_SYS".encode()).hexdigest()[:16]
        existing = _FakeCacheRecord(
            name=f"caches/preseeded-{digest}",
            display_name=f"lawn-agents-{digest}",
            model=f"models/{adapter._model}",
        )
        fake.caches.records.append(existing)

        adapter.complete_text(system="PRESEEDED_SYS", user="q")

        # Found by list — no create call.
        assert fake.caches.create_calls == []
        config = fake.models.last_kwargs["config"]  # type: ignore[index]
        assert config.cached_content == existing.name

    def test_other_models_cache_is_never_reused(self) -> None:
        """Regression: a cache bound to another model must not be reused.

        Gemini rejects GenerateContent when the CachedContent's model
        differs (400 INVALID_ARGUMENT). Before the fix, the display name
        hashed only the system text, so swapping the synthesizer model
        broke every answer until the old cache expired.
        """
        adapter, fake = self._build_adapter(response_text="ad-hoc")
        for other_digest in (
            hashlib.sha256(b"SYS").hexdigest()[:16],  # legacy text-only key
            hashlib.sha256(f"{adapter._model}\nSYS".encode()).hexdigest()[:16],  # same key
        ):
            fake.caches.records.append(
                _FakeCacheRecord(
                    name=f"caches/other-{other_digest}",
                    display_name=f"lawn-agents-{other_digest}",
                    model="models/some-other-model",
                )
            )

        adapter.complete_text(system="SYS", user="q")

        assert len(fake.caches.create_calls) == 1
        assert fake.caches.create_calls[0]["model"] == f"models/{adapter._model}"
        config = fake.models.last_kwargs["config"]  # type: ignore[index]
        assert not config.cached_content.startswith("caches/other-")

    def test_create_failure_falls_back_to_system_instruction(self) -> None:
        adapter, fake = self._build_adapter()
        fake.caches.create_should_fail = True
        adapter.complete_structured(system="SHORT_SYS", user="q", response_model=_ToyResponse)
        config = fake.models.last_kwargs["config"]  # type: ignore[index]
        assert getattr(config, "cached_content", None) is None
        assert config.system_instruction is not None
        assert "SHORT_SYS" in config.system_instruction

    def test_list_failure_does_not_block_create(self) -> None:
        adapter, fake = self._build_adapter()
        fake.caches.list_should_fail = True
        adapter.complete_structured(system="LONG_SYS", user="q", response_model=_ToyResponse)
        # List blew up but we still created (and used) a cache.
        assert len(fake.caches.create_calls) == 1
        config = fake.models.last_kwargs["config"]  # type: ignore[index]
        assert config.cached_content is not None

    def test_complete_text_uses_cache_when_available(self) -> None:
        adapter, fake = self._build_adapter(response_text="ad-hoc")
        out = adapter.complete_text(system="ROUTER_SYS_LONG_ENOUGH", user="q")
        assert out == "ad-hoc"
        assert len(fake.caches.create_calls) == 1
        config = fake.models.last_kwargs["config"]  # type: ignore[index]
        assert config.cached_content is not None


class _FakeAnthropicTextBlock:
    type = "text"
    text = "ad-hoc"


class _FakeAnthropicToolUseBlock:
    type = "tool_use"

    def __init__(self, payload: dict[str, Any]) -> None:
        self.input = payload


class _FakeAnthropicResponseShape:
    """Minimal stub matching the bits of `Message` our adapter consumes."""

    def __init__(self, content: list[Any]) -> None:
        self.content = content
        self.usage = _FakeAnthropicUsage()
        self._request_id = "req_test_abc"


class _FakeAnthropicMessages:
    def __init__(self, response: _FakeAnthropicResponseShape) -> None:
        self._response = response
        self.last_kwargs: dict[str, Any] | None = None

    def create(self, **kwargs: Any) -> _FakeAnthropicResponseShape:
        self.last_kwargs = kwargs
        return self._response


class _FakeAnthropicClient:
    def __init__(self, response: _FakeAnthropicResponseShape) -> None:
        self.messages = _FakeAnthropicMessages(response)


class TestAnthropicPromptCaching:
    """`AnthropicChat` must send system + tools with `cache_control: ephemeral`.

    Cache reads bill at 0.1x base input cost (per Anthropic docs). The
    SDK silently ignores `cache_control` when the prompt is below the
    minimum cacheable-token threshold, so we always tag it — no code
    complexity for threshold management. See ADR 0006 + PR description.
    """

    def _build_adapter_with_text(self) -> tuple[AnthropicChat, _FakeAnthropicMessages]:
        adapter = AnthropicChat(api_key="sk-ant-test-dummy", model="claude-sonnet-4-6")
        fake = _FakeAnthropicClient(
            _FakeAnthropicResponseShape(content=[_FakeAnthropicTextBlock()])
        )
        adapter._client = fake  # type: ignore[assignment]
        return adapter, fake.messages

    def _build_adapter_with_tool_use(
        self, payload: dict[str, Any]
    ) -> tuple[AnthropicChat, _FakeAnthropicMessages]:
        adapter = AnthropicChat(api_key="sk-ant-test-dummy", model="claude-sonnet-4-6")
        fake = _FakeAnthropicClient(
            _FakeAnthropicResponseShape(content=[_FakeAnthropicToolUseBlock(payload)])
        )
        adapter._client = fake  # type: ignore[assignment]
        return adapter, fake.messages

    def test_complete_text_sends_system_as_cached_block(self) -> None:
        adapter, fake = self._build_adapter_with_text()
        adapter.complete_text(system="sys instructions", user="q")
        assert fake.last_kwargs is not None
        sent_system = fake.last_kwargs["system"]
        assert isinstance(sent_system, list)
        assert len(sent_system) == 1
        block = sent_system[0]
        assert block["type"] == "text"
        assert block["text"] == "sys instructions"
        assert block["cache_control"] == {"type": "ephemeral"}

    def test_complete_structured_caches_system_and_tool(self) -> None:
        adapter, fake = self._build_adapter_with_tool_use({"headline": "ok", "score": 7})
        adapter.complete_structured(system="sys", user="q", response_model=_ToyResponse)
        assert fake.last_kwargs is not None
        sent_system = fake.last_kwargs["system"]
        sent_tools = fake.last_kwargs["tools"]

        # System block carries cache_control.
        assert sent_system[0]["cache_control"] == {"type": "ephemeral"}

        # Single tool with cache_control on the (last and only) tool definition,
        # which per Anthropic's docs caches the whole tools block.
        assert len(sent_tools) == 1
        assert sent_tools[0]["name"] == "respond"
        assert sent_tools[0]["cache_control"] == {"type": "ephemeral"}

    def test_complete_text_still_returns_text(self) -> None:
        adapter, _ = self._build_adapter_with_text()
        out = adapter.complete_text(system="sys", user="q")
        assert out == "ad-hoc"

    def test_complete_structured_still_parses_tool_use(self) -> None:
        adapter, _ = self._build_adapter_with_tool_use({"headline": "ok", "score": 7})
        result = adapter.complete_structured(system="sys", user="q", response_model=_ToyResponse)
        assert result.headline == "ok"
        assert result.score == 7


class TestUsageLogging:
    """Each adapter logs token usage (and Anthropic request_id) per call."""

    def test_gemini_logs_usage(self) -> None:
        import structlog

        from lawn_agents.llm import _log_gemini_usage

        with structlog.testing.capture_logs() as captured:
            _log_gemini_usage(
                "gemini-2.5-flash", "complete_structured", _FakeGeminiResponseWithUsage("ok")
            )
        events = [e for e in captured if e.get("event") == "llm.gemini_usage"]
        assert len(events) == 1
        event = events[0]
        assert event["input_tokens"] == 100
        assert event["output_tokens"] == 200
        assert event["total_tokens"] == 300
        assert event["thoughts_tokens"] == 50
        assert event["model"] == "gemini-2.5-flash"
        assert event["op"] == "complete_structured"

    def test_anthropic_logs_usage_and_request_id(self) -> None:
        import structlog

        from lawn_agents.llm import _log_anthropic_usage

        with structlog.testing.capture_logs() as captured:
            _log_anthropic_usage(
                "claude-sonnet-4-6", "complete_structured", _FakeAnthropicResponse()
            )
        events = [e for e in captured if e.get("event") == "llm.anthropic_usage"]
        assert len(events) == 1
        event = events[0]
        assert event["input_tokens"] == 100
        assert event["output_tokens"] == 200
        assert event["request_id"] == "req_test_123"
        assert event["model"] == "claude-sonnet-4-6"

    def test_no_usage_attribute_no_log(self) -> None:
        import structlog

        from lawn_agents.llm import _log_anthropic_usage, _log_gemini_usage

        class _Bare:
            pass

        with structlog.testing.capture_logs() as captured:
            _log_gemini_usage("m", "op", _Bare())
            _log_anthropic_usage("m", "op", _Bare())
        assert not [e for e in captured if "_usage" in e.get("event", "")]
