"""The served domestic-robot prompt and grammar must match the training contract.

`cancel` is a control action the model was fine-tuned on (BACKEND_ALIGNMENT
sec. 2-3): it must be advertised in the prompt, legal in the grammar, and its
`action` argument pinned to the nine non-cancel actions. The prompt scaffold
itself must stay byte-identical to the dataset-side renderer, or train/serve
drift degrades the model.
"""

import difflib
import importlib.util
import os
from pathlib import Path

import pytest

from unmute.llm.system_prompt import (
    _DOMESTIC_ROBOT_PROMPT_TEMPLATE,
    ACTIONS,
    DomesticRobotInstructions,
    _render_action_signatures,
)

# The dataset repo is a sibling checkout, not a dependency. Skip the byte-diff
# when it is absent rather than failing on a machine that only serves.
DATASET_PROMPT = Path(
    os.environ.get(
        "DATASET_ROBOT_PROMPT",
        Path.home() / "dataset_creation" / "src" / "robot_prompt.py",
    )
)


def _grammar(
    *, prefilled_think: bool = False, in_flight_action: str | None = None
) -> str:
    return DomesticRobotInstructions(
        rooms=["kitchen", "living room"],
        surfaces=["counter", "sofa"],
        in_flight_action=in_flight_action,
    ).make_guided_grammar(prefilled_think=prefilled_think)


def test_cancel_is_advertised():
    names = [a.name for a in ACTIONS]
    assert "cancel" in names
    assert len(names) == 10
    assert "find_people" not in names
    assert "def cancel(action: str) -> None:" in _render_action_signatures(ACTIONS)


def test_cancel_binds_nothing():
    cancel = next(a for a in ACTIONS if a.name == "cancel")
    assert cancel.output is None
    assert [a.name for a in cancel.args] == ["action"]


def test_grammar_has_cancel_rule():
    grammar = _grammar()
    assert "cancel ::=" in grammar
    assert '"\\"cancel\\""' in grammar
    # cancel is a legal action, so it appears in the action alternation.
    action_rule = next(
        line for line in grammar.splitlines() if line.startswith("action ::=")
    )
    assert action_rule.rstrip().endswith("| cancel")


def test_cancel_action_choice_set_excludes_cancel():
    grammar = _grammar()
    actions_rule = next(
        line for line in grammar.splitlines() if line.startswith("actions ::=")
    )
    assert '"\\"move\\""' in actions_rule
    assert '"\\"deliver\\""' in actions_rule
    # You cannot cancel a cancel.
    assert '"\\"cancel\\""' not in actions_rule


def test_cancel_rule_pins_the_actions_choice_set():
    grammar = _grammar()
    cancel_rule = next(
        line for line in grammar.splitlines() if line.startswith("cancel ::=")
    )
    assert '"\\"action\\"" ws ":" ws actions' in cancel_rule
    assert '"output\\"" ws ":" ws "null"' in cancel_rule


def test_prompt_documents_the_cancel_flow():
    prompt = DomesticRobotInstructions().make_system_prompt()
    assert "## 6. INTERRUPTIONS" in prompt
    assert "EXECUTE cancel, naming the action that is currently running." in prompt
    assert "A cancelled action did NOT complete." in prompt
    assert '"status": "CANCELLED"' in prompt


@pytest.mark.skipif(
    not DATASET_PROMPT.exists(), reason="dataset_creation checkout not available"
)
def test_prompt_is_byte_identical_to_the_dataset():
    spec = importlib.util.spec_from_file_location("_ds_robot_prompt", DATASET_PROMPT)
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)

    diff = list(
        difflib.unified_diff(
            ds._DOMESTIC_ROBOT_PROMPT_TEMPLATE.splitlines(),
            _DOMESTIC_ROBOT_PROMPT_TEMPLATE.splitlines(),
            "dataset",
            "serving",
            lineterm="",
        )
    )
    assert not diff, "\n".join(diff)

    diff = list(
        difflib.unified_diff(
            ds._render_action_signatures(ds.ACTIONS).splitlines(),
            _render_action_signatures(ACTIONS).splitlines(),
            "dataset",
            "serving",
            lineterm="",
        )
    )
    assert not diff, "\n".join(diff)


def test_prefilled_think_grammar_starts_inside_think_block():
    grammar = _grammar(prefilled_think=True)
    root = next(line for line in grammar.splitlines() if line.startswith("root ::="))
    assert root.count('thought-body "</think>" ws') == 4
    assert "thought-body ::= [^<]+" in grammar
    assert 'think ::= "<think>" inner-text "</think>"' not in grammar


def test_regular_grammar_still_emits_the_complete_think_tag():
    grammar = _grammar()
    root = next(line for line in grammar.splitlines() if line.startswith("root ::="))
    assert "think ws plan ws speech ws exec" in root
    assert 'think ::= "<think>" inner-text "</think>"' in grammar


@pytest.mark.parametrize("prefilled_think", [False, True])
def test_grammar_is_structurally_valid(prefilled_think):
    """Every rule referenced by another must be defined, and none may be empty.

    A malformed grammar is rejected by vLLM's structured-output backend at
    request time, which would take the whole planner down rather than degrade.
    """
    import re

    grammar = _grammar(prefilled_think=prefilled_think)
    rules: dict[str, str] = {}
    for line in grammar.splitlines():
        if " ::= " not in line:
            continue
        name, body = line.split(" ::= ", 1)
        name = name.strip()
        assert name not in rules, f"duplicate rule {name!r}"
        assert body.strip(), f"empty rule {name!r}"
        rules[name] = body

    for name, body in rules.items():
        stripped = re.sub(r'"(?:[^"\\]|\\.)*"', "", body)  # string literals
        stripped = re.sub(r"\[(?:\\.|[^\]])*\]", "", stripped)  # char classes
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_-]*", stripped):
            if token == "ws":
                continue
            assert token in rules, f"rule {name!r} references undefined {token!r}"


def test_in_flight_grammar_admits_only_cancel_naming_the_running_action():
    grammar = _grammar(in_flight_action="place")
    rules = {
        line.split(" ::= ", 1)[0].strip(): line.split(" ::= ", 1)[1]
        for line in grammar.splitlines()
        if " ::= " in line
    }
    exec_rule = rules["exec"]
    assert "cancel_in_flight" in exec_rule
    assert "action" not in exec_rule.replace("cancel_in_flight", "")
    cancel_rule = rules["cancel_in_flight"]
    assert '"\\"action\\"" ws ":" ws "\\"place\\""' in cancel_rule


def test_in_flight_grammar_has_no_plan_alternative():
    grammar = _grammar(in_flight_action="place")
    root = next(line for line in grammar.splitlines() if line.startswith("root ::="))
    assert "plan" not in root


@pytest.mark.parametrize("prefilled_think", [False, True])
def test_in_flight_grammar_is_structurally_valid(prefilled_think):
    import re

    grammar = _grammar(prefilled_think=prefilled_think, in_flight_action="place")
    rules: dict[str, str] = {}
    for line in grammar.splitlines():
        if " ::= " not in line:
            continue
        name, body = line.split(" ::= ", 1)
        name = name.strip()
        assert name not in rules, f"duplicate rule {name!r}"
        assert body.strip(), f"empty rule {name!r}"
        rules[name] = body

    for name, body in rules.items():
        stripped = re.sub(r'"(?:[^"\\]|\\.)*"', "", body)
        stripped = re.sub(r"\[(?:\\.|[^\]])*\]", "", stripped)
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_-]*", stripped):
            if token == "ws":
                continue
            assert token in rules, f"rule {name!r} references undefined {token!r}"
