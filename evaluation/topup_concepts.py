"""Step 2 -- bring the concept pool up to the graph's demand.

Demand per community is its intra-link count in output/graph.json, because
assign_concepts.py hands every intra link one concept and never reuses a
concept within a community. The pool is output/concepts_pool.json: the
round-0 concepts from gen_concepts.py (output/concepts.json) plus those of the
top-up rounds. Existing concepts are never regenerated, edited or deleted;
ones that fail the admission rule stay in the pool with an `excluded_reason`.

Readmission
-----------
Concepts with excluded_reason "trap_stem" (an anchor stem equal to one of the
words in gen_concepts.TRAP_WORDS). Before any top-up, each is offered to
the admission rule (concept_pool.AdmissionState.try_admit) in (round,
concept_id) order, exactly as a newcomer would be: admitted only if it has a
unique anchor stem and every usable concept keeps one. It then records
previous_excluded_reason "trap_stem", its readmitted_round, and its new
usable / excluded_reason.

Top-up
------
A community still below demand + TARGET_SLACK gets up to MAX_ROUNDS rounds of
new concepts, generated per sub-area by gen_concepts.generate_concepts_for_
subarea and admitted one at a time. Each call gets its own seed,

    seed = 42 + 1000 * round + call_index_within_round

because a sub-area called again with an unchanged prompt would otherwise
return the identical concepts. The seed of every call is recorded in
supply_report.json. A community still below demand after the last round is
reported, and assign_concepts.py then refuses to assign.

Usage:
    conda run --no-capture-output -n thesis python evaluation/topup_concepts.py
    conda run --no-capture-output -n thesis python evaluation/topup_concepts.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ollama  # noqa: E402

import concept_pool as cp  # noqa: E402
import gen_concepts  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = EVAL_DIR / "output"
GRAPH = OUT_DIR / "graph.json"
ROUND0_POOL = OUT_DIR / "concepts.json"
POOL = OUT_DIR / "concepts_pool.json"
REPORT = OUT_DIR / "supply_report.json"

# Enough usable concepts to cover every intra link, plus a small buffer so the
# assignment is not forced into the one arrangement that happens to fit.
TARGET_SLACK = 3
MAX_ROUNDS = 3
SEED_ROUND_STRIDE = 1000
# Concepts with this excluded_reason are re-offered to the admission rule.
READMIT_REASON = "trap_stem"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bring the concept pool up to the graph's demand")
    p.add_argument("--dry-run", action="store_true",
                   help="Report supply vs demand, the readmission and the planned calls, "
                        "without contacting Ollama or writing files.")
    p.add_argument("--community", type=int, default=None,
                   help="Work on this community only. Every other community is copied through "
                        "untouched, keeping its concepts and usable/excluded_reason flags exactly "
                        "as the base pool has them.")
    p.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    p.add_argument("--model", type=str, default=gen_concepts.GenConfig.model)
    p.add_argument("--base-pool", type=Path, default=POOL)
    p.add_argument("--out", type=Path, default=POOL)
    p.add_argument("--report", type=Path, default=REPORT)
    return p


def pending_readmission(c: dict) -> bool:
    return c.get("excluded_reason") == READMIT_REASON and "readmitted_round" not in c


def effective_round(c: dict) -> int:
    """The round a concept was (last) offered in."""
    return c.get("readmitted_round", c.get("round", 0))


def plan_calls(entry: dict, state: cp.AdmissionState, target: int, exhausted: set[str]) -> list[str]:
    """Sub-areas to call this round, fewest-usable first, ties by the
    community's own sub_areas order. Each sub-area is called at most once per
    round, so a round's reach is bounded by the taxonomy's width.

    Sub-areas that already returned a round's worth of concepts without a
    single admission are skipped: "fewest usable" is exactly the sub-area a
    failed round leaves smallest, so without the rule later rounds keep
    re-picking it (community 5's "Memory Documentation" returned the identical
    five concept names under three different seeds).
    """
    need = target - state.usable_count()
    if need <= 0:
        return []
    available = [sa for sa in entry["sub_areas"] if sa not in exhausted]
    if not available:
        return []
    n_calls = min(-(-need // gen_concepts.CONCEPTS_TARGET), len(available))  # ceil
    usable_per_sa = {sa: 0 for sa in entry["sub_areas"]}
    for c in entry["concepts"]:
        if c["concept_id"] in state.usable and c["sub_area"] in usable_per_sa:
            usable_per_sa[c["sub_area"]] += 1
    ordered = sorted(available, key=lambda sa: (usable_per_sa[sa], entry["sub_areas"].index(sa)))
    return ordered[:n_calls]


def exhausted_sub_areas(entry: dict) -> set[str]:
    """Sub-areas that produced concepts in some top-up round but had none
    admitted in that round. Derived from the pool itself, so a resumed run
    inherits what earlier rounds already learned; a later readmission does
    not count as an admission in the concept's original round."""
    per_round: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for c in entry["concepts"]:
        rnd = c.get("round", 0)
        if rnd == 0:
            continue
        cell = per_round[rnd][c["sub_area"]]
        cell[0] += 1
        cell[1] += 1 if c.get("usable") and "readmitted_round" not in c else 0
    return {sa for sas in per_round.values() for sa, (returned, admitted) in sas.items()
            if returned and not admitted}


def replay_state(entry: dict) -> cp.AdmissionState:
    """Rebuild a community's AdmissionState by replaying its history: the
    round-0 concepts as the starting pool, then every later concept in the
    order it was offered -- top-up concepts in their round, re-offered
    concepts in their readmission round. A concept still awaiting
    readmission is left out: it was rejected when it was offered, and a
    rejected concept leaves no trace in the stem counts.

    A one-shot evaluate_community over everything would NOT give the same
    answer: admission is incremental and order-dependent by design.
    Replaying is what makes a resumed run continue the same pool rather than
    quietly redefine it, and every recorded reason is asserted along the way.
    """
    concepts = entry["concepts"]
    round0 = [c for c in concepts
              if c.get("round", 0) == 0 and "readmitted_round" not in c and not pending_readmission(c)]
    later = sorted((c for c in concepts
                    if (c.get("round", 0) > 0 or "readmitted_round" in c) and not pending_readmission(c)),
                   key=lambda c: (effective_round(c), c.get("round", 0), c["concept_id"]))

    state = cp.AdmissionState(round0)
    for c in round0:
        if "excluded_reason" in c and c["excluded_reason"] != state.reasons[c["concept_id"]]:
            raise SystemExit(
                f"STOP: round-0 concept {c['concept_id']} judges {state.reasons[c['concept_id']]!r} "
                f"but the pool records {c['excluded_reason']!r}. Not continuing on top of it."
            )
    for c in later:
        reason = state.try_admit(c)
        if "excluded_reason" in c and c["excluded_reason"] != reason:
            raise SystemExit(
                f"STOP: replaying {c['concept_id']} gave {reason!r} but the pool records "
                f"{c['excluded_reason']!r}. The pool and the admission rule disagree; "
                "not continuing on top of it."
            )
        c["usable"] = reason is None
        c["excluded_reason"] = reason
    return state


def readmit(entry: dict, state: cp.AdmissionState, rnd: int) -> list[dict]:
    """Offer every concept still carrying READMIT_REASON to the admission
    rule, in (round, concept_id) order. Returns the concepts offered."""
    offered = sorted((c for c in entry["concepts"] if pending_readmission(c)),
                     key=lambda c: (c.get("round", 0), c["concept_id"]))
    for c in offered:
        reason = state.try_admit(c)
        c["previous_excluded_reason"] = READMIT_REASON
        c["readmitted_round"] = rnd
        c["usable"] = reason is None
        c["excluded_reason"] = reason
    return offered


def readmission_record(communities: dict[int, dict]) -> dict:
    """The readmission as the pool records it -- derived from the concepts'
    own fields, so rerunning the script reproduces it."""
    per_community = {}
    rounds: set[int] = set()
    for cid, entry in sorted(communities.items()):
        offered = sorted((c for c in entry["concepts"] if "readmitted_round" in c),
                         key=lambda c: (c.get("round", 0), c["concept_id"]))
        if not offered:
            continue
        rounds.update(c["readmitted_round"] for c in offered)
        per_community[str(cid)] = {
            "offered": len(offered),
            "admitted": [c["concept_id"] for c in offered if c["usable"]],
            "rejected": [{"concept_id": c["concept_id"], "name": c["name"], "reason": c["excluded_reason"]}
                         for c in offered if not c["usable"]],
        }
    return {
        "rule": (f"concepts excluded as {READMIT_REASON!r} by the removed reserved-word rule, "
                 "offered to concept_pool.AdmissionState.try_admit in (round, concept_id) order"),
        "readmitted_round": sorted(rounds),
        "per_community": per_community,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    demand = cp.intra_demand(GRAPH)
    base = json.loads(args.base_pool.read_text(encoding="utf-8"))
    communities = {int(cid): entry for cid, entry in base["communities"].items()}
    base_seed = base.get("generation_params", {}).get("seed", gen_concepts.GenConfig.seed)

    if args.community is not None and args.community not in communities:
        raise SystemExit(f"STOP: community {args.community} is not in {args.base_pool}")
    targets = sorted(communities) if args.community is None else [args.community]

    states: dict[int, cp.AdmissionState] = {}
    exhausted: dict[int, set[str]] = {}
    for cid in targets:
        entry = communities[cid]
        for c in entry["concepts"]:
            c.setdefault("origin", "round0")
            c.setdefault("round", 0)
            c.setdefault("seed", base_seed)
        states[cid] = replay_state(entry)
        exhausted[cid] = exhausted_sub_areas(entry)
        if exhausted[cid]:
            print(f"community {cid}: skipping exhausted sub-areas {sorted(exhausted[cid])}")

    if args.community is not None:
        print(f"Only community {args.community} is worked on; "
              f"{', '.join(str(c) for c in sorted(communities) if c != args.community)} "
              "pass through untouched.")

    print_supply("BEFORE", {str(cid): cp.supply_row(communities[cid], demand[cid])
                            for cid in sorted(communities)})

    last_round = max((max(c.get("round", 0), c.get("readmitted_round", 0))
                      for entry in communities.values() for c in entry["concepts"]), default=0)
    if any(pending_readmission(c) for cid in targets for c in communities[cid]["concepts"]):
        readmit_round = last_round + 1
        print(f"\n--- Readmission (round {readmit_round}) ---")
        for cid in targets:
            offered = readmit(communities[cid], states[cid], readmit_round)
            if offered:
                admitted = [c["concept_id"] for c in offered if c["usable"]]
                rejected = [f"{c['concept_id']} ({c['excluded_reason']})" for c in offered if not c["usable"]]
                print(f"  community {cid}: {len(admitted)}/{len(offered)} admitted, usable now "
                      f"{states[cid].usable_count()}" + (f"; rejected {rejected}" if rejected else ""))

    prev_report = json.loads(args.report.read_text(encoding="utf-8")) if args.report.exists() else {}
    history = prev_report.get("topup_history") or {
        "supply_before_first_round": prev_report.get("supply_before"),
        "rounds": prev_report.get("rounds", []),
        "calls": prev_report.get("calls", []),
    }
    rounds_log: list[dict] = list(history["rounds"])
    calls_log: list[dict] = list(history["calls"])

    client = None
    cfg = replace(gen_concepts.GenConfig(), model=args.model)

    # Round numbering continues past everything the pool already holds, so a
    # resumed run cannot reuse a seed or collide with an existing concept_id.
    start_round = 1 + max((max(c.get("round", 0), c.get("readmitted_round", 0))
                           for cid in targets for c in communities[cid]["concepts"]), default=0)

    for rnd in range(start_round, start_round + args.max_rounds):
        short = [cid for cid in targets
                 if states[cid].usable_count() < demand[cid] + TARGET_SLACK]
        if not short:
            print(f"\nEvery targeted community is at demand+{TARGET_SLACK}; no top-up needed.")
            break

        planned = {cid: plan_calls(communities[cid], states[cid], demand[cid] + TARGET_SLACK,
                                   exhausted[cid])
                   for cid in short}
        if not any(planned.values()):
            print(f"\nRound {rnd}: every sub-area of every short community is exhausted. Stopping.")
            break
        total_calls = sum(len(v) for v in planned.values())
        print(f"\n--- Round {rnd}: {len(short)} communities short, {total_calls} sub-area calls planned ---")
        for cid in short:
            print(f"  community {cid}: usable={states[cid].usable_count()} "
                  f"target={demand[cid] + TARGET_SLACK} -> {planned[cid]}")

        if args.dry_run:
            print("  (dry run -- no Ollama calls made)")
            break

        if client is None:
            client = ollama.Client()
            gen_concepts.preflight_check(cfg.model, client)

        call_index = 0
        for cid in short:
            entry = communities[cid]
            state = states[cid]
            added_this_round = 0
            for sub_area in planned[cid]:
                seed = base_seed + SEED_ROUND_STRIDE * rnd + call_index
                call_index += 1
                call_cfg = replace(cfg, seed=seed)
                other = [s for s in entry["sub_areas"] if s != sub_area]

                returned = gen_concepts.generate_concepts_for_subarea(
                    client, call_cfg, entry["topic"], sub_area, other, entry["concepts"],
                )

                admitted, rejected = [], []
                for c in returned:
                    added_this_round += 1
                    c["concept_id"] = f"{cid}-t{rnd}-{added_this_round:02d}"
                    c["community_id"] = cid
                    c["sub_area"] = sub_area
                    c["origin"] = "topup"
                    c["round"] = rnd
                    c["seed"] = seed
                    reason = state.try_admit(c)
                    c["usable"] = reason is None
                    c["excluded_reason"] = reason
                    entry["concepts"].append(c)
                    (admitted if reason is None else rejected).append(c)

                if returned and not admitted:
                    exhausted[cid].add(sub_area)

                calls_log.append({
                    "round": rnd,
                    "call_index_within_round": call_index - 1,
                    "community_id": cid,
                    "sub_area": sub_area,
                    "seed": seed,
                    "n_returned": len(returned),
                    "n_admitted": len(admitted),
                    "admitted_ids": [c["concept_id"] for c in admitted],
                    "rejected": [{"concept_id": c["concept_id"], "name": c["name"],
                                  "reason": c["excluded_reason"]} for c in rejected],
                    "usable_after": state.usable_count(),
                })
                print(f"  [r{rnd} c{cid} seed={seed}] {sub_area}: "
                      f"{len(admitted)}/{len(returned)} admitted, usable now {state.usable_count()}",
                      flush=True)

        after_round = {str(cid): cp.supply_row(communities[cid], demand[cid]) for cid in sorted(communities)}
        rounds_log.append({"round": rnd, "supply_after": after_round})
        print_supply(f"AFTER ROUND {rnd}", after_round)

    after = {str(cid): cp.supply_row(communities[cid], demand[cid]) for cid in sorted(communities)}
    print_supply("AFTER", after)

    # Counted from the stored flags, not from `states`, because a --community
    # run has no state object for the communities it passed through.
    usable_now = {cid: after[str(cid)]["usable"] for cid in sorted(communities)}
    still_short = [cid for cid in sorted(communities) if usable_now[cid] < demand[cid]]
    if still_short:
        print(f"\nSTILL BELOW DEMAND: "
              f"{', '.join(f'c{c} {usable_now[c]}/{demand[c]}' for c in still_short)}")

    if args.dry_run:
        print("\nDry run: no files written.")
        return 0

    pool = {
        "source_pool": str(ROUND0_POOL.relative_to(EVAL_DIR.parent)).replace("\\", "/"),
        "generation_params": base.get("generation_params", {}),
        "topup_params": {
            "model": cfg.model,
            "base_seed": base_seed,
            "seed_formula": "base_seed + 1000 * round + call_index_within_round",
            "max_rounds": args.max_rounds,
            "target_slack": TARGET_SLACK,
            "concepts_per_call": gen_concepts.CONCEPTS_TARGET,
        },
        "communities": {str(cid): communities[cid] for cid in sorted(communities)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(pool, indent=2, sort_keys=True), encoding="utf-8")

    report = {
        "source_graph": str(GRAPH.relative_to(EVAL_DIR.parent)).replace("\\", "/"),
        "demand": {str(cid): demand[cid] for cid in sorted(communities)},
        "target_slack": TARGET_SLACK,
        "supply": after,
        "still_below_demand": still_short,
        "readmission": readmission_record(communities),
        "topup_history": {
            "note": ("LLM top-up calls as they were run, with the seed of every call. Each supply "
                     "snapshot carries the demand it was computed against."),
            "supply_before_first_round": history.get("supply_before_first_round"),
            "rounds": rounds_log,
            "calls": calls_log,
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print(f"\nWrote {args.out}")
    print(f"Wrote {args.report}")
    return 0


def print_supply(label: str, rows: dict[str, dict]) -> None:
    print(f"\n{'=' * 64}\n{label}\n{'=' * 64}")
    print(f"{'cid':>3} {'total':>6} {'usable':>7} {'demand':>7} {'slack':>6} {'vs d+3':>7}")
    for cid, r in rows.items():
        print(f"{cid:>3} {r['total']:>6} {r['usable']:>7} {r['demand']:>7} "
              f"{r['slack_vs_demand']:>6} {r['slack_vs_target']:>7}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
