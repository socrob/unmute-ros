"""Print the GBNF grammar enforced on the domestic-robot LLM output.

Run from the unmute-ros/ root:

    uv run python -m unmute.scripts.print_robot_grammar
    uv run python -m unmute.scripts.print_robot_grammar --object-set sim
    uv run python -m unmute.scripts.print_robot_grammar --object-set sim \
        --rooms "bedroom,kitchen" --surfaces "bed,counter top"
    uv run python -m unmute.scripts.print_robot_grammar --object-set sim \
        --prefilled-think --rooms "bedroom,kitchen" --surfaces "bed,counter top"

--rooms/--surfaces (comma-separated) scope the place vocabulary to a specific
world, mirroring what the bridge forwards from the backend's world_vocab(); omit
them to see the static robot_world tuples.

--sha256 prints only the fingerprint of the rendered grammar, which is the same
value the backend logs as ``Guided decoding: ON (sha256=...)``. Use it to prove
that what you rendered offline is byte-identical to what vLLM was given:

    uv run python -m unmute.scripts.print_robot_grammar --object-set sim \
        --rooms "bathroom,bedroom,kitchen,living room" \
        --surfaces "arm chair,bed,counter top,dining table,dresser,shelf,sofa" \
        --prefilled-think \
        --sha256

See also print_robot_combinations.sh, which dumps every combination at once.
"""

import argparse
import hashlib

from unmute.llm.robot_world import objects_for
from unmute.llm.system_prompt import ACTIONS, _render_domestic_robot_grammar


def _split(value: str | None) -> tuple[str, ...] | None:
    if not value:
        return None
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    return items or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-set", choices=["sim", "real"], default=None)
    parser.add_argument("--rooms", default=None, help="comma-separated room vocabulary")
    parser.add_argument(
        "--surfaces", default=None, help="comma-separated surface vocabulary"
    )
    parser.add_argument(
        "--prefilled-think",
        action="store_true",
        help="render the continuation grammar for templates that prefill <think>",
    )
    parser.add_argument(
        "--in-flight",
        default=None,
        help="render the in-flight grammar for this running action (cancel-only)",
    )
    parser.add_argument(
        "--sha256",
        action="store_true",
        help="print only the grammar fingerprint (matches the backend log line)",
    )
    args = parser.parse_args()

    grammar = _render_domestic_robot_grammar(
        ACTIONS,
        objects_for(args.object_set),
        _split(args.rooms),
        _split(args.surfaces),
        prefilled_think=args.prefilled_think,
        in_flight_action=args.in_flight,
    )

    if args.sha256:
        print(hashlib.sha256(grammar.encode()).hexdigest()[:16])
        return

    print(grammar)


if __name__ == "__main__":
    main()
