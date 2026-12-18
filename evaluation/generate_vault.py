"""Steps 4-5 -- generate the vault's 120 notes in one wording mode.

    conda run --no-capture-output -n thesis python evaluation/generate_vault.py --wording different
    conda run --no-capture-output -n thesis python evaluation/generate_vault.py --wording same

Rebuilds the structure (vaultgen.graph.build_structure) and stops before any
Ollama call unless it equals output/graph.json exactly and
output/edge_concepts.json was assigned on that graph. Then every note is
prompted (vaultgen.prose.build_prompt) with its assigned concepts as the
wording mode shows them -- the whole concept (same) or the note's own side of
it (different) -- and run through the attempt schedule and the gate
(vaultgen.prose.generate_note_body). Writes, under output/<wording>_wording/:

  notes/*.md              the 120 notes: frontmatter + body
  ground_truth.json       graph + bodies + concept per intra link + generation log
  generation_report.json  per note: prompt, concepts, every attempt, the kept
                          body and its gate result; corpus metrics
  generation_report.md    the same, readable
  notes_sample.md         different-wording only: 10 notes drawn at random and
                          the 3 with the most concepts, with their concepts

Progress is checkpointed after every note in evaluation/.cache/ (gitignored),
keyed by a fingerprint of all 120 prompts, the schedule, the model and the
sampling parameters, so an interrupted run resumes instead of starting over.
If every attempt of some note is over the word-piece limit, no body may be
kept: nothing is written, the note is reported, and the checkpoint keeps all
its attempts.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import statistics
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ollama  # noqa: E402

from vaultgen import outputs as outputs_mod  # noqa: E402
from vaultgen import prose, text_pipeline, wordpieces  # noqa: E402
from vaultgen.config import COMMUNITY_TOPICS, Config  # noqa: E402
from vaultgen.graph import build_structure  # noqa: E402
from vaultgen.ollama_client import gpu_engagement_check, preflight_check  # noqa: E402
from vaultgen.schema import graph_dict  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = EVAL_DIR / "output"
GRAPH = OUT_DIR / "graph.json"
POOL = OUT_DIR / "concepts_pool.json"
EDGE_CONCEPTS = OUT_DIR / "edge_concepts.json"
CACHE_DIR = EVAL_DIR / ".cache"

SAMPLE_SEED = 42
SAMPLE_RANDOM = 10
SAMPLE_MOST_CONCEPTS = 3


def variant_dir(wording: str) -> Path:
    return OUT_DIR / f"{wording}_wording"


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(EVAL_DIR.parent)).replace("\\", "/")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate the vault's notes in one wording mode")
    p.add_argument("--wording", choices=prose.WORDINGS, required=True)
    p.add_argument("--model", type=str, default=Config.model)
    p.add_argument("--gpu-check-mode", choices=["warn", "hard-fail", "skip"], default=Config.gpu_check_mode)
    return p


def check_inputs(structure, cfg: Config, edge_concepts: dict) -> None:
    """Hard gate: generation runs only on the graph the concepts were
    assigned on, and only if this code still builds exactly that graph."""
    stored = json.loads(GRAPH.read_text(encoding="utf-8"))
    rebuilt = graph_dict(cfg, structure.node_records, structure.edge_records, COMMUNITY_TOPICS)
    problems = [f"graph.json field {k!r} differs from the rebuilt graph"
                for k in sorted(set(stored) | set(rebuilt)) if stored.get(k) != rebuilt.get(k)]
    graph_hash = outputs_mod.sha256_file(GRAPH)
    if edge_concepts.get("graph_sha256") != graph_hash:
        problems.append("edge_concepts.json was assigned on a different graph.json "
                        f"({edge_concepts.get('graph_sha256')} != {graph_hash})")
    if problems:
        print("STOP: nothing generated.")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(2)
    print(f"Inputs verified: the rebuilt graph equals graph.json (sha256 {graph_hash[:12]}...), "
          "and edge_concepts.json was assigned on it.")


def note_concepts(edge_concepts: dict, concepts_by_id: dict, nid: int, wording: str) -> list[dict]:
    """A note's assigned concepts as the wording mode shows them to it."""
    ids = edge_concepts["node_concepts"].get(str(nid), [])
    sides = edge_concepts["node_concept_sides"].get(str(nid), {})
    return [prose.concept_view(concepts_by_id[cid], wording, sides.get(cid)) for cid in ids]


def reason_family(violation: str) -> str:
    return violation.split(":", 1)[0]


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    wording = args.wording
    out_dir = variant_dir(wording)
    cfg = replace(Config(), model=args.model, gpu_check_mode=args.gpu_check_mode)

    edge_concepts = json.loads(EDGE_CONCEPTS.read_text(encoding="utf-8"))
    structure = build_structure(cfg)
    check_inputs(structure, cfg, edge_concepts)
    records = structure.node_records

    pool = json.loads(POOL.read_text(encoding="utf-8"))
    concepts_by_id = {c["concept_id"]: c for e in pool["communities"].values() for c in e["concepts"]}
    views = {nid: note_concepts(edge_concepts, concepts_by_id, nid, wording) for nid in records}
    prompts = {nid: prose.build_prompt(rec, COMMUNITY_TOPICS[rec.community_id], views[nid])
               for nid, rec in records.items()}

    # Title-leak patterns come from all 120 titles; each note is checked
    # against every title but its own.
    patterns = prose.compile_title_patterns({nid: r.title for nid, r in records.items()})

    def patterns_for(nid: int) -> dict:
        return {other: p for other, p in patterns.items() if other != nid}

    sampling = {"model": cfg.model, "temperature": cfg.temperature, "top_p": cfg.top_p,
                "top_k": cfg.top_k, "presence_penalty": cfg.presence_penalty,
                "num_predict": cfg.num_predict, "thinking": False}
    prompts_sha256 = hashlib.sha256(json.dumps(
        {str(nid): prompts[nid] for nid in sorted(prompts)}, sort_keys=True).encode("utf-8")).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(
        {"prompts_sha256": prompts_sha256, "base_seed": cfg.seed, "first_attempts": prose.FIRST_ATTEMPTS,
         "max_attempts": prose.MAX_ATTEMPTS, "min_words": cfg.min_words, "sampling": sampling,
         "concepts": {str(nid): views[nid] for nid in sorted(views)}},
        sort_keys=True).encode("utf-8")).hexdigest()
    checkpoint = CACHE_DIR / f"generate_{wording}.checkpoint.json"
    done: dict[str, dict] = {}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("fingerprint") == fingerprint:
            done = saved["done"]
            print(f"Resuming from checkpoint: {len(done)} notes already done.")
        else:
            print("Checkpoint is from different prompts or settings; ignoring it.")

    client = ollama.Client()
    preflight_check(cfg.model, client)
    gpu_info = gpu_engagement_check(client, cfg.model, cfg.gpu_check_mode, cfg.min_gpu_vram_fraction)

    print(f"\nGenerating {len(records)} notes, {wording} wording, up to {prose.FIRST_ATTEMPTS} + "
          f"{prose.EXTENSION_ATTEMPTS} attempts each.\n")

    def show(n: int, seed: int, gate: prose.GateResult) -> None:
        print(f"    attempt {n} seed={seed}: " + ("PASS" if gate.ok else f"fail {gate.violations}"), flush=True)

    for i, nid in enumerate(sorted(records), start=1):
        if str(nid) in done:
            continue
        rec = records[nid]
        print(f"[{i}/{len(records)}] node {nid} {rec.title!r} (k={len(views[nid])})", flush=True)
        done[str(nid)] = prose.generate_note_body(client, prompts[nid], patterns_for(nid), cfg,
                                                  views[nid], on_attempt=show)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text(json.dumps({"fingerprint": fingerprint, "done": done}), encoding="utf-8")

    stuck = sorted(int(n) for n, r in done.items() if r["body"] is None)
    if stuck:
        print(f"STOP: every attempt for nodes {stuck} exceeded the word-piece limit, so no body may "
              f"be kept. Nothing written; the checkpoint at {checkpoint} holds all attempts.")
        return 3

    notes = []
    for nid in sorted(records):
        rec = records[nid]
        rec.body = done[str(nid)]["body"]
        notes.append(note_entry(rec, prompts[nid], views[nid], done[str(nid)], patterns_for(nid), cfg))

    graph = json.loads(GRAPH.read_text(encoding="utf-8"))
    generation_params = {
        **sampling, "min_words": cfg.min_words, "base_seed": cfg.seed,
        "seed_formula": "base_seed + (attempt - 1)",
        "first_attempts": prose.FIRST_ATTEMPTS, "extension_attempts": prose.EXTENSION_ATTEMPTS,
        "schedule": (f"up to {prose.FIRST_ATTEMPTS} attempts (seeds {cfg.seed}-"
                     f"{cfg.seed + prose.FIRST_ATTEMPTS - 1}), then up to {prose.EXTENSION_ATTEMPTS} more "
                     f"(seeds {cfg.seed + prose.FIRST_ATTEMPTS}-{cfg.seed + prose.MAX_ATTEMPTS - 1}) "
                     "for a note still failing, stopping at the first attempt that passes"),
        "fallback": (f"a note that never passes keeps the best of its first {prose.FIRST_ATTEMPTS} "
                     "attempts by score_attempt, never one over the word-piece limit; if all of those "
                     "are over it, the best admissible attempt of the extension"),
    }
    report = {
        "wording": wording,
        "generation_params": generation_params,
        "wordpiece_limit": wordpieces.max_wordpieces(),
        "gpu_info": gpu_info,
        "prompts_sha256": prompts_sha256,
        "summary": summarize(notes),
        "metrics": corpus_metrics(notes, concepts_by_id, edge_concepts, graph, wording),
        "notes": notes,
    }

    notes_dir = out_dir / "notes"
    if notes_dir.exists():
        for stale in notes_dir.glob("*.md"):
            stale.unlink()
    outputs_mod.write_notes(out_dir, records)
    outputs_mod.write_json(out_dir / "ground_truth.json",
                           build_ground_truth(cfg, structure, edge_concepts, report, wording))
    outputs_mod.write_json(out_dir / "generation_report.json", report)
    write_markdown(out_dir / "generation_report.md", report)
    written = ["notes/ (120 .md files)", "ground_truth.json", "generation_report.json", "generation_report.md"]
    if wording == "different":
        write_notes_sample(out_dir / "notes_sample.md", report)
        written.append("notes_sample.md")
    checkpoint.unlink(missing_ok=True)

    s, m = report["summary"], report["metrics"]
    print(f"\n--- {wording} wording ---")
    print(f"notes={s['n_notes']} capped={s['n_capped']} {s['capped_node_ids']} "
          f"retry_rate={s['aggregate_retry_rate']:.2f} extended={s['extended_node_ids']}")
    print(f"concepts expressed={m['concepts_expressed']}/{m['concepts_assigned']} "
          f"missing={s['total_missing_concepts']} (in {s['notes_with_missing_concepts']} notes)")
    print(f"name echo {m['name_echo_hits']}/{m['name_echo_total']} ({m['name_echo_rate']:.1%})")
    print(f"jaccard linked {m['jaccard_linked']:.4f} / unlinked {m['jaccard_unlinked']:.4f} "
          f"= {m['jaccard_ratio']:.2f}x")
    print(f"corr(k, word_count) = {m['corr_k_wordcount']:.3f}")
    print(f"rejections by reason: {s['rejections_by_reason']}")
    print(f"max word-pieces: {s['max_wordpiece_count']} (limit {report['wordpiece_limit']})")
    print(f"\nWrote {rel(out_dir)}/: {', '.join(written)}")
    return 0


def note_entry(rec, prompt: str, concepts: list[dict], result: dict, patterns: dict, cfg: Config) -> dict:
    """One per-note record. Everything derivable from the kept body is
    recomputed through the same gate rather than copied, so the record cannot
    disagree with the text -- and is checked against what the run saw."""
    body = result["body"]
    gate = prose.passes_gate(body, patterns, cfg.min_words, concepts)
    kept = result["per_attempt"][result["kept_attempt"] - 1]
    assert gate.violations == kept["violations"], f"node {rec.node_id}: gate disagrees with the run"
    assert gate.ok == result["passed"], f"node {rec.node_id}: pass status disagrees with the run"
    views = {c["concept_id"]: c for c in concepts}
    rejections = Counter(v for a in result["per_attempt"] for v in a["violations"])
    return {
        "node_id": rec.node_id,
        "title": rec.title,
        "role_type": rec.role_type,
        "community_id": rec.community_id,
        "is_moc": rec.is_moc,
        "n_concepts": len(concepts),
        "concepts": [
            {**match,
             **({"side": views[match["concept_id"]]["side"]} if "side" in views[match["concept_id"]] else {}),
             "sub_area": views[match["concept_id"]]["sub_area"],
             "phrasings": prose.concept_phrasings(views[match["concept_id"]]),
             "anchor_terms": prose.concept_anchor_terms(views[match["concept_id"]])}
            for match in gate.concept_matches
        ],
        "missing_concepts": gate.missing_concepts,
        "prompt": prompt,
        "body": body,
        "word_count": gate.word_count,
        "wordpiece_count": gate.wordpiece_count,
        "attempts": len(result["per_attempt"]),
        "retries": len(result["per_attempt"]) - 1,
        "capped": not result["passed"],
        "kept_attempt": result["kept_attempt"],
        "kept_seed": result["kept_seed"],
        "final_violations": gate.violations,
        "rejections_by_reason": dict(sorted(rejections.items())),
        "per_attempt": result["per_attempt"],
    }


def summarize(notes: list[dict]) -> dict:
    families: Counter = Counter()
    for x in notes:
        for reason, count in x["rejections_by_reason"].items():
            families[reason_family(reason)] += count
    n = len(notes)
    total_attempts = sum(x["attempts"] for x in notes)
    return {
        "n_notes": n,
        "n_capped": sum(1 for x in notes if x["capped"]),
        "capped_node_ids": [x["node_id"] for x in notes if x["capped"]],
        "extended_node_ids": [x["node_id"] for x in notes if x["attempts"] > prose.FIRST_ATTEMPTS],
        "total_attempts": total_attempts,
        "aggregate_retry_rate": (total_attempts - n) / n if n else 0.0,
        "notes_with_missing_concepts": sum(1 for x in notes if x["missing_concepts"]),
        "total_missing_concepts": sum(len(x["missing_concepts"]) for x in notes),
        "total_concepts_assigned": sum(x["n_concepts"] for x in notes),
        "rejections_by_reason": dict(sorted(families.items())),
        "title_leak_rejections": families.get("title_leak", 0),
        "max_wordpiece_count": max((x["wordpiece_count"] for x in notes), default=0),
        "concepts_per_note": {str(k): v for k, v in sorted(Counter(x["n_concepts"] for x in notes).items())},
    }


def corpus_metrics(notes: list[dict], concepts_by_id: dict, edge_concepts: dict, graph: dict,
                   wording: str) -> dict:
    """Concept-name echo, concepts expressed, linked-vs-unlinked lexical
    overlap, and how strongly body length tracks concept count.

    Linked pairs are intra links; unlinked pairs are every other pair of
    notes in the same community (so a note's pair with its MOC counts as
    unlinked). Cross-community pairs are excluded because they are trivially
    dissimilar and would flatter the ratio -- the question is whether a linked
    pair stands out from its own community's background, which is what a
    retriever has to do.
    """
    bodies = {x["node_id"]: x["body"] for x in notes}
    stems = {nid: frozenset(text_pipeline.process(b)) for nid, b in bodies.items()}

    echo_hits = echo_total = 0
    echoed_names: Counter = Counter()
    for x in notes:
        lowered = x["body"].lower()
        for c in x["concepts"]:
            echo_total += 1
            name = concepts_by_id[c["concept_id"]]["name"]
            if re.search(r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)", lowered):
                echo_hits += 1
                echoed_names[name] += 1

    expressed = sum(1 for x in notes for c in x["concepts"] if c["satisfied"])

    community_of = {n["node_id"]: n["community_id"] for n in graph["nodes"]}
    linked = {(e["source"], e["target"]) for e in graph["edge_list"] if e["edge_type"] == "intra"}
    by_community: dict[int, list[int]] = {}
    for nid in bodies:
        by_community.setdefault(community_of[nid], []).append(nid)
    unlinked = {pair for members in by_community.values()
                for pair in itertools.combinations(sorted(members), 2)} - linked

    def jaccard(a: int, b: int) -> float:
        union = stems[a] | stems[b]
        return len(stems[a] & stems[b]) / len(union) if union else 0.0

    j_linked = statistics.mean(jaccard(a, b) for a, b in linked) if linked else 0.0
    j_unlinked = statistics.mean(jaccard(a, b) for a, b in unlinked) if unlinked else 0.0

    per_community = {}
    for cid, members in sorted(by_community.items()):
        assigned = sum(x["n_concepts"] for x in notes if x["community_id"] == cid)
        got = sum(1 for x in notes if x["community_id"] == cid
                  for c in x["concepts"] if c["satisfied"])
        c_linked = [p for p in linked if community_of[p[0]] == cid]
        c_unlinked = [p for p in unlinked if community_of[p[0]] == cid]
        cj_l = statistics.mean(jaccard(a, b) for a, b in c_linked) if c_linked else 0.0
        cj_u = statistics.mean(jaccard(a, b) for a, b in c_unlinked) if c_unlinked else 0.0
        per_community[str(cid)] = {
            "concepts_assigned": assigned,
            "concepts_expressed": got,
            "concepts_expressed_rate": got / assigned if assigned else 1.0,
            "n_linked_pairs": len(c_linked),
            "n_unlinked_pairs": len(c_unlinked),
            "jaccard_linked": cj_l,
            "jaccard_unlinked": cj_u,
            "jaccard_ratio": cj_l / cj_u if cj_u else None,
            "n_capped": sum(1 for x in notes if x["community_id"] == cid and x["capped"]),
            "max_wordpiece_count": max(x["wordpiece_count"] for x in notes if x["community_id"] == cid),
        }

    ks = [x["n_concepts"] for x in notes]
    ws = [x["word_count"] for x in notes]
    corr = statistics.correlation(ks, ws) if len(set(ks)) > 1 and len(set(ws)) > 1 else 0.0

    sides = edge_concepts["node_concept_sides"]

    def view(nid: int, cid: str) -> dict:
        return prose.concept_view(concepts_by_id[cid], wording, sides[str(nid)][cid])

    both = one = neither = 0
    for entry in edge_concepts["communities"].values():
        for e in entry["edges"]:
            a = bool(prose.match_concept(view(e["source"], e["concept_id"]), stems[e["source"]]))
            b = bool(prose.match_concept(view(e["target"], e["concept_id"]), stems[e["target"]]))
            both += a and b
            one += a ^ b
            neither += not (a or b)

    # A satisfied concept whose every matching anchor reduces to one content
    # stem passed on a single word, which is weak evidence of the idea.
    single_stem_only = [
        {"node_id": x["node_id"], "concept_id": c["concept_id"],
         "anchors": [m["term"] for m in c["matched_anchors"]]}
        for x in notes for c in x["concepts"]
        if c["satisfied"] and all(m["n_stems"] == 1 for m in c["matched_anchors"])
    ]

    return {
        "name_echo_hits": echo_hits,
        "name_echo_total": echo_total,
        "name_echo_rate": echo_hits / echo_total if echo_total else 0.0,
        "names_still_echoed": dict(echoed_names.most_common()),
        "concepts_assigned": echo_total,
        "concepts_expressed": expressed,
        "concepts_expressed_rate": expressed / echo_total if echo_total else 1.0,
        "jaccard_linked": j_linked,
        "jaccard_unlinked": j_unlinked,
        "jaccard_ratio": j_linked / j_unlinked if j_unlinked else None,
        "n_linked_pairs": len(linked),
        "n_unlinked_pairs": len(unlinked),
        "corr_k_wordcount": corr,
        "edges_with_concept_in_both_endpoints": both,
        "edges_with_concept_in_one_endpoint": one,
        "edges_with_concept_in_neither_endpoint": neither,
        "concepts_satisfied_only_by_single_stem_anchor": len(single_stem_only),
        "single_stem_only": single_stem_only,
        "per_community": per_community,
    }


def build_ground_truth(cfg: Config, structure, edge_concepts: dict, report: dict, wording: str) -> dict:
    """graph.json's content plus the bodies, the concept on every intra link
    (and, in the different-wording mode, which note got which side), and the
    generation log."""
    gt = graph_dict(cfg, structure.node_records, structure.edge_records, COMMUNITY_TOPICS)
    for n in gt["nodes"]:
        n["body"] = structure.node_records[n["node_id"]].body

    rows = {(e["source"], e["target"]): e
            for entry in edge_concepts["communities"].values() for e in entry["edges"]}
    for e in gt["edge_list"]:
        if e["edge_type"] == "intra":
            row = rows[(e["source"], e["target"])]
            e["concept_id"] = row["concept_id"]
            if wording == "different":
                e["high"], e["low"] = row["high"], row["low"]

    s = report["summary"]
    gt["wording"] = wording
    gt["generation_params"] = report["generation_params"]
    gt["concept_assignment"] = {
        "source_pool": edge_concepts["source_pool"],
        "source_edge_concepts": rel(EDGE_CONCEPTS),
        "assignment": edge_concepts["assignment"],
        "node_concepts": edge_concepts["node_concepts"],
        **({"node_concept_sides": edge_concepts["node_concept_sides"]} if wording == "different" else {}),
    }
    gt["generation_log"] = {
        "aggregate_retry_rate": s["aggregate_retry_rate"],
        "cap_hits": [{"node_id": x["node_id"], "violations": x["final_violations"]}
                     for x in report["notes"] if x["capped"]],
        "extended_node_ids": s["extended_node_ids"],
        "title_leak_rejections": s["title_leak_rejections"],
        "rejections_by_reason": s["rejections_by_reason"],
        "per_node_attempts": {str(x["node_id"]): x["attempts"] for x in report["notes"]},
        "missing_concepts": {str(x["node_id"]): x["missing_concepts"]
                             for x in report["notes"] if x["missing_concepts"]},
        "total_missing_concepts": s["total_missing_concepts"],
        "max_wordpiece_count": s["max_wordpiece_count"],
        "wordpiece_limit": report["wordpiece_limit"],
        "prompts_sha256": report["prompts_sha256"],
        "metrics": report["metrics"],
    }
    return gt


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_markdown(path: Path, report: dict) -> None:
    s, m = report["summary"], report["metrics"]
    L: list[str] = []
    L.append(f"# Generation report -- {report['wording']}-wording vault ({s['n_notes']} notes)\n")
    L.append(f"Generated by `evaluation/generate_vault.py --wording {report['wording']}`. "
             f"Schedule: {report['generation_params']['schedule']}. "
             f"Fallback: {report['generation_params']['fallback']}.\n")
    L.append(f"- notes: {s['n_notes']}, capped: {s['n_capped']}"
             + (f" ({', '.join(map(str, s['capped_node_ids']))})" if s["capped_node_ids"] else "")
             + f", needed attempts past the first {report['generation_params']['first_attempts']}: "
             + (", ".join(map(str, s["extended_node_ids"])) or "none")
             + f"; aggregate retry rate {s['aggregate_retry_rate']:.2f} ({s['total_attempts']} attempts)")
    L.append(f"- concepts expressed: {m['concepts_expressed']}/{m['concepts_assigned']} "
             f"({m['concepts_expressed_rate']:.1%}); missing "
             f"{s['total_missing_concepts']} across {s['notes_with_missing_concepts']} notes")
    L.append(f"- concept-name echo: {m['name_echo_hits']}/{m['name_echo_total']} "
             f"({m['name_echo_rate']:.1%})")
    L.append(f"- mean stemmed-body Jaccard: linked {m['jaccard_linked']:.4f} "
             f"({m['n_linked_pairs']} pairs), unlinked {m['jaccard_unlinked']:.4f} "
             f"({m['n_unlinked_pairs']} pairs), ratio "
             + (f"{m['jaccard_ratio']:.2f}x" if m["jaccard_ratio"] else "n/a"))
    L.append(f"- corr(concepts per note, word count): {m['corr_k_wordcount']:.3f} (n={s['n_notes']})")
    L.append(f"- intra links with the concept in both notes: "
             f"{m['edges_with_concept_in_both_endpoints']} "
             f"(one: {m['edges_with_concept_in_one_endpoint']}, "
             f"neither: {m['edges_with_concept_in_neither_endpoint']})")
    L.append(f"- concepts satisfied only by a single-stem anchor: "
             f"{m['concepts_satisfied_only_by_single_stem_anchor']}/{m['concepts_expressed']}")
    L.append(f"- gate rejections by reason (all attempts): `{s['rejections_by_reason']}`")
    L.append(f"- max word-pieces: {s['max_wordpiece_count']} (limit {report['wordpiece_limit']})")
    L.append(f"- concepts per note: `{s['concepts_per_note']}`")
    L.append(f"- prompts sha256: `{report['prompts_sha256']}`\n")

    L.append("## Per community\n")
    L.append("Unlinked pairs are same-community pairs without an intra link, including each note's "
             "pair with its MOC.\n")
    L.append("| community | topic | concepts expressed | rate | Jaccard linked (pairs) | "
             "unlinked (pairs) | ratio | capped | max wp |")
    L.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for cid, c in m["per_community"].items():
        L.append(f"| {cid} | {COMMUNITY_TOPICS[int(cid)]} | "
                 f"{c['concepts_expressed']}/{c['concepts_assigned']} | "
                 f"{c['concepts_expressed_rate']:.1%} | {c['jaccard_linked']:.4f} ({c['n_linked_pairs']}) | "
                 f"{c['jaccard_unlinked']:.4f} ({c['n_unlinked_pairs']}) | "
                 + (f"{c['jaccard_ratio']:.2f}x" if c["jaccard_ratio"] else "n/a")
                 + f" | {c['n_capped']} | {c['max_wordpiece_count']} |")
    L.append("")

    L.append("## Per-note summary\n")
    L.append("| node | c | title | role | k | words | wp | attempts | capped | missing |")
    L.append("|---:|---:|---|---|---:|---:|---:|---:|---|---|")
    for x in report["notes"]:
        L.append(f"| {x['node_id']} | {x['community_id']} | {x['title']} | {x['role_type']} | "
                 f"{x['n_concepts']} | {x['word_count']} | {x['wordpiece_count']} | "
                 f"{x['attempts']} | {'yes' if x['capped'] else 'no'} | "
                 f"{', '.join(x['missing_concepts']) or '-'} |")
    L.append("")

    L.append("## Notes\n")
    for x in report["notes"]:
        L.append(f"### {x['node_id']}. {x['title']}\n")
        L.append(f"topic {x['community_id']} ({COMMUNITY_TOPICS[x['community_id']]}) | role: {x['role_type']}"
                 f" | words: {x['word_count']} | word-pieces: {x['wordpiece_count']}"
                 f" | attempts: {x['attempts']} (kept {x['kept_attempt']}, seed {x['kept_seed']})"
                 + (" | **capped**" if x["capped"] else ""))
        if x["rejections_by_reason"]:
            L.append(f"\nrejections: `{x['rejections_by_reason']}`")
        L.append("")
        if x["concepts"]:
            L.append("| concept | sub-area | satisfied by | stems |")
            L.append("|---|---|---|---:|")
            for c in x["concepts"]:
                label = f"{c['concept_id']} {c['name']}" + (f" ({c['side']})" if c.get("side") else "")
                if c["matched_anchors"]:
                    for a in c["matched_anchors"]:
                        L.append(f"| {_cell(label)} | {_cell(c['sub_area'])} | {_cell(a['term'])} | {a['n_stems']} |")
                else:
                    L.append(f"| {_cell(label)} | {_cell(c['sub_area'])} | **MISSING** | - |")
        else:
            L.append("_no assigned concepts (no intra links)_")
        L.append("")
        L.append(x["body"])
        L.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")


def write_notes_sample(path: Path, report: dict) -> None:
    """Ten notes drawn at random from all 120 (random.Random(42)), then the
    three notes with the most concepts that were not already drawn (ties to
    the lowest node id), each with its concepts as the note saw them."""
    notes = {x["node_id"]: x for x in report["notes"]}
    drawn = sorted(random.Random(SAMPLE_SEED).sample(sorted(notes), SAMPLE_RANDOM))
    most = [x["node_id"] for x in sorted((x for x in notes.values() if x["node_id"] not in drawn),
                                         key=lambda x: (-x["n_concepts"], x["node_id"]))[:SAMPLE_MOST_CONCEPTS]]

    def render(x: dict) -> list[str]:
        out = [f"### {x['node_id']}. {x['title']}\n",
               f"topic {x['community_id']} ({COMMUNITY_TOPICS[x['community_id']]}) | role: {x['role_type']} | "
               f"concepts: {x['n_concepts']} | words: {x['word_count']} | word-pieces: {x['wordpiece_count']} | "
               f"attempts: {x['attempts']}" + (" | **capped**" if x["capped"] else ""), ""]
        if x["concepts"]:
            out.append("| concept | side | phrasings given | anchor found in the body |")
            out.append("|---|---|---|---|")
            for c in x["concepts"]:
                found = ", ".join(a["term"] for a in c["matched_anchors"]) or "**MISSING**"
                out.append(f"| {_cell(c['concept_id'] + ' ' + c['name'])} | {c.get('side', '-')} | "
                           f"{_cell('; '.join(c['phrasings']))} | {_cell(found)} |")
        else:
            out.append("_no assigned concepts_" + (" (MOC)" if x["is_moc"] else " (no intra links)"))
        out += ["", x["body"], ""]
        return out

    L = [f"# Notes sample -- {report['wording']}-wording vault\n",
         f"{SAMPLE_RANDOM} notes drawn at random from all {len(notes)} "
         f"(`random.Random({SAMPLE_SEED}).sample`), then the {SAMPLE_MOST_CONCEPTS} notes with the most "
         "concepts that were not already drawn (ties to the lowest node id). Each concept is shown with "
         "the side of it the note was given, the phrasings its prompt listed, and the anchor terms the "
         "gate found in the body. The concept's name is never in the prompt.\n",
         "## Drawn at random\n"]
    for nid in drawn:
        L += render(notes[nid])
    L.append("## Most concepts\n")
    for nid in most:
        L += render(notes[nid])
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
