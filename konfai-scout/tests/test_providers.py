# SPDX-License-Identifier: Apache-2.0
"""The two API providers against fake clients: request shapes, parsing, error classes; and the privacy gate."""

import base64
import copy
import json

import pytest

anthropic = pytest.importorskip("anthropic")
openai = pytest.importorskip("openai")

from konfai_scout.config import ScoutConfig  # noqa: E402
from konfai_scout.providers import check_privacy, is_remote, make_provider  # noqa: E402
from konfai_scout.providers.anthropic import AnthropicProvider  # noqa: E402
from konfai_scout.providers.base import ImageContent, ProviderError, ToolResult, ToolSpec, is_loopback  # noqa: E402
from konfai_scout.providers.openai import OpenAIProvider  # noqa: E402

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
TOOLS = [
    ToolSpec(
        "note",
        "n",
        {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False},
    )
]


class Response:
    def __init__(self, data):
        self.data = data

    def to_dict(self):
        return self.data


class FakeAnthropic:
    def __init__(self, responses, error=None):
        self.responses, self.error, self.requests = list(responses), error, []
        self.messages = self

    def create(self, **request):
        self.requests.append(copy.deepcopy(request))
        if self.error:
            raise self.error
        return Response(self.responses.pop(0))


def http_response(sdk, status: int):
    """A response of the HTTP library the installed SDK reads its errors from: httpx, or httpx2 from openai 3 and
    anthropic 2 on."""
    http = getattr(sdk._exceptions, "httpx2", None) or sdk._exceptions.httpx
    return http.Response(status, request=http.Request("POST", "http://api"))


def anthropic_error(status: int, type_: str = "api_error"):
    import anthropic

    cls = {429: anthropic.RateLimitError, 500: anthropic.InternalServerError, 400: anthropic.BadRequestError}[status]
    return cls("boom", response=http_response(anthropic, status), body={"error": {"type": type_}})


def test_anthropic_request_shape_and_parsing():
    first = {
        "id": "msg1",
        "model": "claude-x",
        "stop_reason": "tool_use",
        "content": [
            {"type": "text", "text": "looking"},
            {"type": "tool_use", "id": "t1", "name": "note", "input": {"a": "b"}},
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 40,
            "cache_creation_input_tokens": 5,
        },
    }
    second = {
        "id": "msg2",
        "model": "claude-x",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "done"}],
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }
    client = FakeAnthropic([first, second])
    provider = AnthropicProvider("claude-opus-5-5", effort="high", client=client)
    provider.start("system text", TOOLS)
    turn = provider.user("card", [ImageContent(PNG, "[v001]")])
    assert turn.stop == "tool_use" and turn.tool_calls[0].name == "note" and turn.tool_calls[0].arguments == {"a": "b"}
    assert turn.usage.input_tokens == 100 and turn.usage.cache_read_tokens == 40 and turn.usage.cache_write_tokens == 5
    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5" and request["output_config"] == {"effort": "high"}
    assert request["system"][0]["cache_control"] == {"type": "ephemeral"} and request["tools"][0]["strict"] is True
    content = request["messages"][0]["content"]
    assert content[0]["text"] == "card" and content[-1]["type"] == "image"
    assert base64.b64decode(content[-1]["source"]["data"]) == PNG
    turn = provider.tool_results(
        [ToolResult("t1", "ok", [ImageContent(PNG, "[v002]")]), ToolResult("t2", "nope", is_error=True)]
    )
    assert turn.stop == "end_turn" and turn.text == "done"
    blocks = client.requests[1]["messages"][-1]["content"]
    assert blocks[0]["type"] == "tool_result" and blocks[0]["content"][-1]["type"] == "image"
    assert blocks[1]["is_error"] is True
    assert client.requests[1]["messages"][1]["role"] == "assistant"
    transcript = provider.transcript()
    assert transcript[0]["content"][-1] == {"type": "image", "bytes": len(PNG)}
    assert json.dumps(transcript)


def test_anthropic_refusal_and_errors():
    refusal = {
        "stop_reason": "refusal",
        "content": [],
        "usage": {},
        "stop_details": {"category": "cyber", "explanation": "x"},
    }
    provider = AnthropicProvider("m", client=FakeAnthropic([refusal]))
    provider.start("s", TOOLS)
    turn = provider.user("hi")
    assert turn.stop == "refusal" and "cyber" in turn.text
    for status, retryable in ((429, True), (500, True), (400, False)):
        provider = AnthropicProvider("m", client=FakeAnthropic([], error=anthropic_error(status)))
        provider.start("s", TOOLS)
        with pytest.raises(ProviderError) as error:
            provider.user("hi")
        assert error.value.retryable is retryable


class FakeOpenAI:
    def __init__(self, responses, error=None):
        self.responses, self.error, self.requests = list(responses), error, []
        self.chat = self
        self.completions = self

    def create(self, **request):
        self.requests.append(copy.deepcopy(request))
        if self.error:
            raise self.error
        return Response(self.responses.pop(0))


def test_openai_request_shape_and_parsing():
    first = {
        "id": "c1",
        "model": "gpt-x",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "note", "arguments": '{"a": "b"}'}}
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 20}},
    }
    second = {
        "id": "c2",
        "model": "gpt-x",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1},
    }
    client = FakeOpenAI([first, second])
    provider = OpenAIProvider("gpt-5", client=client)
    provider.start("system text", TOOLS)
    turn = provider.user("card", [ImageContent(PNG, "[v001]")])
    assert turn.stop == "tool_use" and turn.tool_calls[0].arguments == {"a": "b"}
    assert turn.usage.input_tokens == 100 and turn.usage.cache_read_tokens == 20
    request = client.requests[0]
    assert request["messages"][0] == {"role": "system", "content": "system text"}
    assert request["tools"][0]["function"]["name"] == "note"
    assert request["messages"][1]["content"][-1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "temperature" not in request  # the official API keeps its own sampling; a local server answers greedily
    local = FakeOpenAI([second])
    OpenAIProvider("m", base_url="http://localhost:8000/v1", client=local).user("card", [])
    assert local.requests[0]["temperature"] == 0
    turn = provider.tool_results([ToolResult("t1", "ok", [ImageContent(PNG, "[v002]")])])
    messages = client.requests[1]["messages"]
    assert (
        messages[-2]["role"] == "tool"
        and messages[-2]["tool_call_id"] == "t1"
        and "image(s)" in messages[-2]["content"]
    )
    assert messages[-1]["role"] == "user" and messages[-1]["content"][-1]["type"] == "image_url"
    assert turn.stop == "end_turn" and turn.text == "done"
    assert provider.transcript()[-2]["content"][-1]["type"] == "image"


def test_openai_errors_and_locality():
    import openai

    response = http_response(openai, 429)
    provider = OpenAIProvider(
        "m", client=FakeOpenAI([], error=openai.RateLimitError("rl", response=response, body=None))
    )
    provider.start("s", TOOLS)
    with pytest.raises(ProviderError) as error:
        provider.user("hi")
    assert error.value.retryable
    assert OpenAIProvider("m", base_url="http://localhost:8000/v1", client=object()).remote is False
    assert OpenAIProvider("m", base_url="https://api.example.com/v1", client=object()).remote is True
    assert OpenAIProvider("m", base_url="http://10.0.0.5:8000/v1", local=True, client=object()).remote is False
    assert OpenAIProvider("m", local=True, client=object()).remote is True  # no base_url: the flag names no server
    assert AnthropicProvider("m", base_url="http://localhost:8080", client=object()).remote is False
    assert AnthropicProvider("m", local=True, client=object()).remote is True
    assert is_loopback("http://127.0.0.1:11434/v1") and not is_loopback(None)


def test_the_privacy_gate():
    assert is_remote(ScoutConfig(provider="anthropic"))
    with pytest.raises(ProviderError) as error:
        check_privacy(ScoutConfig(provider="anthropic", model="claude-opus-5-5"))
    assert "allow_cloud_images" in str(error.value)
    check_privacy(ScoutConfig(provider="anthropic", allow_cloud_images=True))
    check_privacy(ScoutConfig(provider="openai", base_url="http://localhost:11434/v1"))
    check_privacy(ScoutConfig(provider="openai", base_url="http://gpu-box:8000/v1", local_provider=True))
    with pytest.raises(ProviderError):
        check_privacy(ScoutConfig(provider="openai", base_url="http://gpu-box:8000/v1"))
    # the flag describes a server named by base_url: without one it changes nothing, for any provider
    for provider in ("anthropic", "openai", "claude-code", "codex"):
        assert is_remote(ScoutConfig(provider=provider, local_provider=True))
    assert not is_remote(ScoutConfig(provider="anthropic", base_url="http://gpu-box:8080", local_provider=True))
    assert is_remote(ScoutConfig(provider="claude-code", base_url="http://localhost:1", local_provider=True))
    check_privacy(ScoutConfig(provider="mock"))
    assert make_provider(ScoutConfig(provider="mock")).name == "mock"
    assert ScoutConfig(provider="anthropic").model == "claude-opus-5-5"


def test_scouts_own_model_is_local_and_reads_as_measured(monkeypatch):
    config = ScoutConfig(provider="scout", max_output_tokens=16000)
    assert (config.model, config.max_output_tokens, config.budget.max_context_tokens) == ("VBoussot/Scout", 4096, 26000)
    check_privacy(config)  # served on this machine: no image leaves it
    with pytest.raises(ValueError, match="standard depth"):
        ScoutConfig(provider="scout", depth="quick")
    monkeypatch.setattr("konfai_scout.providers.scout.served", lambda repository: f"http://127.0.0.1:1/{repository}")
    provider = make_provider(config, client=object())
    assert (provider.model, provider.base_url, provider.remote) == ("scout", "http://127.0.0.1:1/VBoussot/Scout", False)


def test_scouts_own_model_is_served_once_and_started_again_when_it_stops(tmp_path, monkeypatch):
    """The server of Scout's own model, with a stand-in for vLLM: reused while it runs, started again once it has
    stopped or when another GPU is asked, and not waited for beyond the time a start may take."""
    pytest.importorskip("huggingface_hub")
    import os
    import time

    from konfai_scout.providers import scout as own

    answering = (
        "#!/usr/bin/env python3\nimport http.server, sys\n"
        "class Models(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n        self.send_response(200)\n        self.end_headers()\n"
        "    def log_message(self, *a):\n        pass\n"
        "http.server.HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), Models).serve_forever()\n"
    )
    vllm = tmp_path / "bin" / "vllm"
    vllm.parent.mkdir()
    vllm.write_text(answering)
    vllm.chmod(0o755)
    monkeypatch.setenv("PATH", f"{vllm.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repository, **_: str(tmp_path))
    monkeypatch.setattr(own, "_SERVERS", {})
    pause = time.sleep
    monkeypatch.setattr(own.time, "sleep", lambda seconds: pause(0.05))
    try:
        address = own.served("someone/Model")
        first = own._SERVERS["someone/Model"][0]
        assert own.served("someone/Model") == address and own._SERVERS["someone/Model"][0] is first
        first.terminate()
        first.wait(10)
        own.served("someone/Model")
        second = own._SERVERS["someone/Model"][0]
        assert second is not first  # stopped since: another is started
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        own.served("someone/Model")
        assert own._SERVERS["someone/Model"][0] is not second  # asked on another GPU: not the one that runs
        assert second.wait(10) is not None  # which has left its own
        vllm.write_text("#!/bin/sh\nsleep 60\n")  # a server that never answers
        monkeypatch.setattr(own, "STARTUP", 0.3)
        with pytest.raises(ProviderError, match="did not answer within"):
            own.served("another/Model")
    finally:
        for server, *_ in own._SERVERS.values():
            server.terminate()


def test_a_retried_turn_is_sent_once():
    import openai

    rate_limited = openai.RateLimitError("rl", response=http_response(openai, 429), body=None)
    anthropic_ok = {"stop_reason": "end_turn", "content": [], "usage": {}}
    openai_ok = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "x"}}], "usage": {}}
    for make, fake in (
        (AnthropicProvider, FakeAnthropic([anthropic_ok], error=anthropic_error(429))),
        (OpenAIProvider, FakeOpenAI([openai_ok], error=rate_limited)),
    ):
        provider = make("m", client=fake)
        provider.start("s", TOOLS)
        kept = len(provider.messages)  # OpenAI's system message
        with pytest.raises(ProviderError):
            provider.user("hi")
        assert len(provider.messages) == kept
        fake.error = None
        provider.user("hi")
        assert len(fake.requests[-1]["messages"]) == kept + 1 and len(provider.messages) == kept + 2
