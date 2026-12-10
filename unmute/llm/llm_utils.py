import hashlib
import logging
import os
import re
from copy import deepcopy
from functools import cache
from typing import Any, AsyncIterator, Protocol, cast

from openai import AsyncOpenAI, OpenAI

from unmute.kyutai_constants import LLM_SERVER

from ..kyutai_constants import KYUTAI_LLM_API_KEY, KYUTAI_LLM_MODEL

logger = logging.getLogger(__name__)

INTERRUPTION_CHAR = "—"  # em-dash
USER_SILENCE_MARKER = "..."

# Anti-degeneration guardrails for the LLM sampling. A confused/ambiguous state can make
# the model collapse into repeating a phrase ("I will proceed to the kitchen." xN with an
# unclosed <speech>); the low continuation temperature makes it worse.
#
# WHY frequency_penalty AND NOT repetition_penalty (measured 2026-09-03/05):
#   vLLM's repetition_penalty is computed over the PROMPT *and* the generated text. The
#   domestic-robot system prompt is huge, so at 1.1 it pre-penalises the natural
#   continuation and the model closes <speech> after ~2 tokens -- the robot says a stub
#   like "I wi" (10/10 turns truncated at 1.1, 0/10 at 1.0; also with guided decoding
#   off, so the grammar is not the cause). Setting it to 1.0 fixes the truncation but
#   disables the logit processor entirely, leaving NO loop guardrail -- which is how the
#   repetition loops come back. The two ends of that one dial are the two bugs.
#   frequency_penalty is computed over the GENERATED tokens only, so it damps a runaway
#   loop without ever seeing the prompt. That is the knob to use here.
#
# Defaults therefore: repetition_penalty OFF (1.0), frequency_penalty mild, and
# max_tokens as a HARD BACKSTOP set above the longest legitimate turn (a multi-action
# <plan> + <think>/<speech>/<exec> is ~500-900 tokens) so it never truncates a real plan
# and only stops a runaway. All three are env-tunable.
#
# These live in code, NOT in a hand-edited remote docker-compose: an unversioned
# remote-only override does not survive a sync/redeploy, and the eval harness must be
# able to record the effective sampling config per run (EVALUATION_DESIGN.md sec. 5).
LLM_MAX_TOKENS = int(os.environ.get("UNMUTE_LLM_MAX_TOKENS", "768"))
LLM_REPETITION_PENALTY = float(os.environ.get("UNMUTE_LLM_REPETITION_PENALTY", "1.0"))
LLM_FREQUENCY_PENALTY = float(os.environ.get("UNMUTE_LLM_FREQUENCY_PENALTY", "0.4"))


def preprocess_messages_for_llm(
    chat_history: list[dict[str, str]],
) -> list[dict[str, str]]:
    output = []

    def _is_action_result_message(content: str) -> bool:
        return content.lstrip().startswith("<action_result>")

    for message in chat_history:
        message = deepcopy(message)

        # Sometimes, an interruption happens before the LLM can say anything at all.
        # In that case, we're left with a message with only INTERRUPTION_CHAR.
        # Simplify by removing.
        if message["content"].replace(INTERRUPTION_CHAR, "") == "":
            continue

        # If the llm was interrupted we don't want to insert the INTERRUPTION_CHAR
        # into the context, otherwise the LLM might want to repeat it.
        message["content"] = message["content"].strip().removesuffix(INTERRUPTION_CHAR)

        if (
            output
            and message["role"] == output[-1]["role"]
            and not _is_action_result_message(message["content"])
            and not _is_action_result_message(output[-1]["content"])
        ):
            output[-1]["content"] += " " + message["content"]
        else:
            output.append(message)

    def role_at(index: int) -> str | None:
        if index >= len(output):
            return None
        return output[index]["role"]

    for message in chat_history:
        if (
            message["role"] == "user"
            and message["content"].startswith(USER_SILENCE_MARKER)
            and message["content"] != USER_SILENCE_MARKER
        ):
            # This happens when the user is silent but then starts talking again after
            # the silence marker was inserted but before the LLM could respond.
            # There are special instructions in the system prompt about how to handle
            # the silence marker, so remove the marker from the message to not confuse
            # the LLM
            message["content"] = message["content"][len(USER_SILENCE_MARKER) :]

    return output


async def rechunk_to_words(iterator: AsyncIterator[str]) -> AsyncIterator[str]:
    """Rechunk the stream of text to whole words.

    Otherwise the TTS doesn't know where word boundaries are and will mispronounce
    split words.

    The spaces will be included with the next word, so "foo bar baz" will be split into
    "foo", " bar", " baz".
    Multiple space-like characters will be merged to a single space.
    """
    buffer = ""
    space_re = re.compile(r"\s+")
    prefix = ""
    async for delta in iterator:
        buffer = buffer + delta
        while True:
            match = space_re.search(buffer)
            if match is None:
                break
            chunk = buffer[: match.start()]
            buffer = buffer[match.end() :]
            if chunk != "":
                yield prefix + chunk
            prefix = " "

    if buffer != "":
        yield prefix + buffer


class LLMStream(Protocol):
    async def chat_completion(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        """Get a chat completion from the LLM."""
        ...


def get_openai_client(
    server_url: str = LLM_SERVER, api_key: str | None = KYUTAI_LLM_API_KEY
) -> AsyncOpenAI:
    # AsyncOpenAI() will complain if the API key is not set, so set a dummy string if it's None.
    # This still makes sense when using vLLM because it doesn't care about the API key.
    return AsyncOpenAI(api_key=api_key or "EMPTY", base_url=server_url + "/v1")


@cache
def autoselect_model() -> str:
    if KYUTAI_LLM_MODEL is not None:
        return KYUTAI_LLM_MODEL
    openai_client = get_openai_client()
    # OpenAI() will complain if the API key is not set, so set a dummy string if it's None.
    # This still makes sense when using vLLM because it doesn't care about the API key.
    client_sync = OpenAI(
        api_key=openai_client.api_key or "EMPTY", base_url=openai_client.base_url
    )
    models = client_sync.models.list()
    if len(models.data) != 1:
        raise ValueError("There are multiple models available. Please specify one.")
    return models.data[0].id


def _log_grammar_once(guided_grammar: str | None) -> None:
    """Log the exact grammar sent to vLLM, once per distinct grammar.

    The grammar is rendered per session from the scene vocabulary, so it changes
    when the world does. Logging every turn would flood the log; logging the
    first occurrence of each distinct grammar is enough to answer "what is
    actually being enforced right now" and to diff against an offline render
    (`python -m unmute.scripts.print_robot_grammar`).

    UNMUTE_LOG_GRAMMAR=0 silences it; UNMUTE_LOG_GRAMMAR=full prints the whole
    grammar instead of just its fingerprint and rule count.
    """
    if os.environ.get("UNMUTE_LOG_GRAMMAR", "1") == "0":
        return
    if guided_grammar is None:
        logger.info("Guided decoding: OFF (no grammar sent to vLLM)")
        return

    digest = hashlib.sha256(guided_grammar.encode()).hexdigest()[:16]
    if digest in _logged_grammar_digests:
        return
    _logged_grammar_digests.add(digest)

    rules = sum(
        1 for line in guided_grammar.splitlines() if "::=" in line and line.strip()
    )
    logger.info(
        "Guided decoding: ON (sha256=%s, %d rules, %d bytes)",
        digest,
        rules,
        len(guided_grammar),
    )
    if os.environ.get("UNMUTE_LOG_GRAMMAR") == "full":
        logger.info("Guided grammar:\n%s", guided_grammar)


_logged_grammar_digests: set[str] = set()


class VLLMStream:
    def __init__(
        self,
        client: AsyncOpenAI,
        temperature: float = 1.0,
        guided_grammar: str | None = None,
    ):
        """
        If `model` is None, it will look at the available models, and if there is only
        one model, it will use that one. Otherwise, it will raise.

        If `guided_grammar` is provided, vLLM's structured-output backend (xgrammar) is
        used to constrain decoding to outputs matching the GBNF grammar.
        """
        self.client = client
        self.model = autoselect_model()
        self.temperature = temperature
        self.guided_grammar = guided_grammar
        _log_grammar_once(guided_grammar)

    async def chat_completion(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        extra_body: dict[str, Any] = {}
        if self.guided_grammar is not None:
            extra_body["guided_grammar"] = self.guided_grammar
            extra_body["guided_decoding_backend"] = "xgrammar"
        if LLM_REPETITION_PENALTY != 1.0:
            # vLLM extension. Off by default: it also counts prompt tokens, which
            # truncates <speech> against this system prompt (see the note above).
            extra_body["repetition_penalty"] = LLM_REPETITION_PENALTY

        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=cast(Any, messages),  # Cast and hope for the best
            stream=True,
            temperature=self.temperature,
            max_tokens=LLM_MAX_TOKENS,
            # Generated-tokens-only penalty: the actual loop guardrail.
            frequency_penalty=LLM_FREQUENCY_PENALTY,
            extra_body=extra_body or None,
        )

        async with stream:
            async for chunk in stream:
                if len(chunk.choices) == 0:
                    # OpenRouter sometimes does this, some kind of keep-alive chunk with no content. Just ignore it.
                    continue

                chunk_content = chunk.choices[0].delta.content

                if not chunk_content:
                    # This happens on the first message, see:
                    # https://platform.openai.com/docs/guides/streaming-responses#read-the-responses
                    # Also ignore `null` chunks, which is what llama.cpp does:
                    # https://github.com/ggml-org/llama.cpp/blob/6491d6e4f1caf0ad2221865b4249ae6938a6308c/tools/server/tests/unit/test_chat_completion.py#L338
                    continue

                yield chunk_content
