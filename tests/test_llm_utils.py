import pytest

from unmute.llm.llm_utils import (
    preprocess_messages_for_llm,
    rechunk_to_words,
    uses_prefilled_thinking,
)


async def make_iterator(s: str):
    parts = s.split("|")
    for part in parts:
        yield part


@pytest.mark.asyncio
async def test_rechunk_to_words():
    test_strings = [
        "hel|lo| |w|orld",
        "hello world",
        "hello \nworld",
        "hello| |world",
        "hello| |world|.",
        "h|e|l|l|o| |\tw|o|r|l|d|.",
        "h|e|l|l|o\n| |w|o|r|l|d|.",
    ]

    for s in test_strings:
        parts = [x async for x in rechunk_to_words(make_iterator(s))]
        assert parts[0] == "hello"
        assert parts[1] == " world" or parts[1] == " world."

    async def f(s: str):
        x = [x async for x in rechunk_to_words(make_iterator(s))]
        print(x)
        return x

    assert await f("i am ok") == ["i", " am", " ok"]
    assert await f(" i am ok") == [" i", " am", " ok"]
    assert await f(" they are ok") == [" they", " are", " ok"]
    assert await f("  foo bar") == [" foo", " bar"]
    assert await f(" \t foo  bar") == [" foo", " bar"]


def test_preprocess_messages_for_llm_removes_user_silence_marker_from_output_only():
    chat_history = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "...hello again"},
        {"role": "assistant", "content": "Sure."},
    ]

    processed = preprocess_messages_for_llm(chat_history)

    assert processed[1]["content"] == "hello again"
    # Ensure the original chat history is not mutated.
    assert chat_history[1]["content"] == "...hello again"


class _StubCompletions:
    """Captures the kwargs of the one chat.completions.create call."""

    def __init__(self, stream=None):
        self.kwargs = None
        self.stream = stream or _EmptyStream()

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self.stream


class _EmptyStream:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class _StubClient:
    def __init__(self, stream=None):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _StubCompletions(stream)


class _ChunkStream(_EmptyStream):
    def __init__(self, *contents):
        self.contents = iter(contents)

    async def __anext__(self):
        from types import SimpleNamespace

        try:
            content = next(self.contents)
        except StopIteration:
            raise StopAsyncIteration from None
        return SimpleNamespace(
            choices=[
                SimpleNamespace(delta=SimpleNamespace(content=content)),
            ]
        )


async def _request_body(monkeypatch, enable_thinking, guided_grammar=None):
    """Build a VLLMStream and return the extra_body it would send."""
    from unmute.llm import llm_utils

    monkeypatch.setattr(llm_utils, "LLM_ENABLE_THINKING", enable_thinking)
    monkeypatch.setattr(llm_utils, "autoselect_model", lambda: "stub-model")
    client = _StubClient()
    stream = llm_utils.VLLMStream(client, guided_grammar=guided_grammar)
    async for _ in stream.chat_completion([{"role": "user", "content": "hi"}]):
        pass
    # `extra_body or None` is passed to the client, so an empty body arrives as None.
    return client.chat.completions.kwargs["extra_body"] or {}


@pytest.mark.asyncio
async def test_thinking_is_requested_by_default(monkeypatch):
    """Qwen3.5 gates reasoning on enable_thinking; nothing set it, so it was off."""
    extra_body = await _request_body(monkeypatch, "auto")
    assert extra_body["chat_template_kwargs"] == {"enable_thinking": True}


@pytest.mark.asyncio
async def test_thinking_can_be_disabled_for_an_ab_comparison(monkeypatch):
    extra_body = await _request_body(monkeypatch, "0")
    assert "chat_template_kwargs" not in extra_body


@pytest.mark.asyncio
async def test_thinking_coexists_with_guided_decoding(monkeypatch):
    """Both are on in the default config; neither may clobber the other."""
    extra_body = await _request_body(monkeypatch, "auto", guided_grammar="root ::= x")
    assert extra_body["chat_template_kwargs"] == {"enable_thinking": True}
    assert extra_body["structured_outputs"] == {"grammar": "root ::= x"}
    assert "guided_grammar" not in extra_body
    assert "guided_decoding_backend" not in extra_body


def test_prefilled_thinking_detection_is_qwen_specific(monkeypatch):
    from unmute.llm import llm_utils

    monkeypatch.setattr(llm_utils, "LLM_ENABLE_THINKING", "auto")
    assert uses_prefilled_thinking("Qwen3.5-0_8B-gpsr-lora-v0")
    assert not uses_prefilled_thinking("Qwen2.5-7B-Instruct")

    monkeypatch.setattr(llm_utils, "LLM_ENABLE_THINKING", "0")
    assert not uses_prefilled_thinking("Qwen3.5-0_8B-gpsr-lora-v0")


@pytest.mark.asyncio
async def test_qwen_prefilled_think_opener_is_restored(monkeypatch):
    from unmute.llm import llm_utils

    monkeypatch.setattr(llm_utils, "LLM_ENABLE_THINKING", "auto")
    client = _StubClient(_ChunkStream("Reasoning text", "</think>"))
    stream = llm_utils.VLLMStream(
        client,
        model="Qwen3.5-0_8B-gpsr-lora-v0",
    )
    deltas = [
        delta
        async for delta in stream.chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]
    assert deltas == ["<think>", "Reasoning text", "</think>"]


@pytest.mark.asyncio
async def test_other_models_do_not_get_synthetic_think_prefix(monkeypatch):
    from unmute.llm import llm_utils

    monkeypatch.setattr(llm_utils, "LLM_ENABLE_THINKING", "auto")
    client = _StubClient(_ChunkStream("ordinary response"))
    stream = llm_utils.VLLMStream(client, model="Qwen2.5-7B-Instruct")
    deltas = [
        delta
        async for delta in stream.chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]
    assert deltas == ["ordinary response"]


# The two Qwen3.5 template polarities, copied verbatim from the real
# tokenizer_config.json files. They are the reason the kwarg must be sent
# explicitly rather than left to the template default.
_QWEN35_08B_TAIL = """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- ' thinking\\n' }}
    {%- else %}
        {{- ' thinking\\n\\n</think>\\n\\n' }}
    {%- endif %}
{%- endif %}"""

_QWEN35_4B_TAIL = """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- ' thinking\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- ' thinking\\n' }}
    {%- endif %}
{%- endif %}"""


def _render_tail(template, **kwargs):
    import jinja2

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    out = env.from_string(template).render(add_generation_prompt=True, **kwargs)
    return out[out.rfind("<|im_start|>assistant") :]


def test_qwen35_08b_defaults_thinking_off():
    """The served family pre-closes  thinking, so the default emits no reasoning.

    This is the bug: leaving enable_thinking unset silently disables thinking.
    """
    assert "</think>" in _render_tail(_QWEN35_08B_TAIL)


def test_qwen35_08b_thinking_on_when_requested():
    assert "</think>" not in _render_tail(_QWEN35_08B_TAIL, enable_thinking=True)


def test_qwen35_4b_has_the_opposite_polarity():
    """Why the kwarg cannot be left to the template default: the sizes disagree."""
    assert "</think>" not in _render_tail(_QWEN35_4B_TAIL)
    assert "</think>" in _render_tail(_QWEN35_4B_TAIL, enable_thinking=False)


def test_enable_thinking_true_means_on_for_both_polarities():
    """One request body must produce thinking on either template."""
    assert "</think>" not in _render_tail(_QWEN35_08B_TAIL, enable_thinking=True)
    assert "</think>" not in _render_tail(_QWEN35_4B_TAIL, enable_thinking=True)
