"""Round-0 concept generator -- how output/concepts.json was made.

Generates, per community, a small taxonomy of sub-areas and a pool of
concepts. Each concept carries two vocabularies -- vocab_high and vocab_low --
that express the same idea in different words, plus a subset of each marked as
"anchor" terms (the words that must appear for the concept to count as
expressed). assign_concepts.py later gives every intra link one concept; in
the same-wording mode both notes of the link get both vocabularies, in the
different-wording mode one note gets vocab_high and the other vocab_low.

The pool is a fixed input: this script is not rerun. topup_concepts.py reuses
generate_concepts_for_subarea (with the prompt below, unchanged) for any
community whose supply falls short.

Imports only config and text_pipeline from vaultgen, so the validation checks
use the same text processing as the generation gate and BM25.

Output: evaluation/output/concepts.json.

Usage:
    conda run -n thesis python evaluation/gen_concepts.py
    conda run -n thesis python evaluation/gen_concepts.py --community 2
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import httpx
import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vaultgen.config import COMMUNITY_TOPICS  # noqa: E402
from vaultgen import text_pipeline  # noqa: E402

DEFAULT_ORDER = [2, 5, 0, 1, 3, 4]  # communities 2 and 5 first
CONCEPTS_TARGET = 5  # per sub-area; schema allows 4-6, ~5-6 sub-areas -> ~25-36 concepts/community
OUT_PATH_DEFAULT = Path("evaluation/output/concepts.json")

# Words the prompt bans from concept vocabularies (check V4 reports any that
# appear). The pool was generated with this ban and the top-up reuses the prompt.
TRAP_WORDS = ["kernel", "bias", "attention", "model", "character"]
TRAP_STEMS: frozenset[str] = frozenset(text_pipeline.stem(TRAP_WORDS))


@dataclass(frozen=True)
class GenConfig:
    model: str = "qwen3:14b"
    seed: int = 42
    temperature: float = 0.2
    top_p: float = 0.85
    top_k: int = 30
    num_predict: int = 1500
    num_ctx: int = 8192
    max_json_retries: int = 3
    out_path: Path = OUT_PATH_DEFAULT


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Round-0 concept generator")
    p.add_argument(
        "--community", type=int, choices=sorted(COMMUNITY_TOPICS), default=None,
        help="Regenerate only this community, leaving all others in the existing "
             "output file untouched (idempotent iteration).",
    )
    p.add_argument("--model", type=str, default=GenConfig.model)
    p.add_argument("--seed", type=int, default=GenConfig.seed)
    p.add_argument("--temperature", type=float, default=GenConfig.temperature)
    p.add_argument("--top-p", type=float, default=GenConfig.top_p)
    p.add_argument("--top-k", type=int, default=GenConfig.top_k)
    p.add_argument("--num-predict", type=int, default=GenConfig.num_predict)
    p.add_argument("--num-ctx", type=int, default=GenConfig.num_ctx)
    p.add_argument("--max-json-retries", type=int, default=GenConfig.max_json_retries)
    p.add_argument("--out", type=Path, default=OUT_PATH_DEFAULT)
    return p


def config_from_args(argv: list[str] | None = None) -> tuple[GenConfig, int | None]:
    args = build_arg_parser().parse_args(argv)
    cfg = GenConfig(
        model=args.model, seed=args.seed, temperature=args.temperature, top_p=args.top_p,
        top_k=args.top_k, num_predict=args.num_predict, num_ctx=args.num_ctx,
        max_json_retries=args.max_json_retries, out_path=args.out,
    )
    return cfg, args.community


def preflight_check(model: str, client: ollama.Client) -> None:
    try:
        resp = client.list()
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        raise SystemExit(
            f"Ollama server not reachable. Start it with `ollama serve` and retry. ({e})"
        ) from e
    names = {m.model for m in resp.models}
    if model not in names:
        raise SystemExit(
            f"Model '{model}' not pulled. Run `ollama pull {model}` and retry. "
            f"Currently pulled: {sorted(names)}"
        )


SUBAREA_SCHEMA = {
    "type": "object",
    "properties": {
        "sub_areas": {
            "type": "array",
            "minItems": 5,
            "maxItems": 6,
            "items": {"type": "string", "minLength": 1},
        }
    },
    "required": ["sub_areas"],
    "additionalProperties": False,
}

CONCEPT_SCHEMA = {
    "type": "object",
    "properties": {
        "concepts": {
            "type": "array",
            "minItems": 4,
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "vocab_high": {
                        "type": "array", "minItems": 3, "maxItems": 5,
                        "items": {"type": "string", "minLength": 1},
                    },
                    "vocab_low": {
                        "type": "array", "minItems": 3, "maxItems": 5,
                        "items": {"type": "string", "minLength": 1},
                    },
                    "anchors_high": {
                        "type": "array", "minItems": 2, "maxItems": 4,
                        "items": {"type": "string", "minLength": 1},
                    },
                    "anchors_low": {
                        "type": "array", "minItems": 2, "maxItems": 4,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
                "required": ["name", "vocab_high", "vocab_low", "anchors_high", "anchors_low"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["concepts"],
    "additionalProperties": False,
}


def call_structured(client: ollama.Client, cfg: GenConfig, prompt: str, schema: dict) -> dict:
    """Ollama's format=<json schema> constrains decoding via grammar, so
    malformed JSON should be rare -- this retry loop is a safety net, not the
    primary correctness mechanism."""
    options = {
        "seed": cfg.seed,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "top_k": cfg.top_k,
        "num_predict": cfg.num_predict,
        "num_ctx": cfg.num_ctx,
    }
    last_err: Exception | None = None
    for _ in range(cfg.max_json_retries + 1):
        resp = client.generate(model=cfg.model, prompt=prompt, think=False, format=schema, options=options)
        text = (resp.response or "").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            last_err = e
    raise SystemExit(
        f"Ollama returned malformed JSON after {cfg.max_json_retries + 1} attempts. "
        f"Last error: {last_err}. Prompt (first 200 chars): {prompt[:200]!r}"
    )


SUBAREA_PROMPT = """You are designing a taxonomy for a synthetic knowledge-base benchmark.

Broad topic: "{topic}"

Partition this topic into 5 to 6 named SUB-AREAS that together cover the \
topic's main regions, with as little overlap between them as possible. Each \
sub-area name should be a short phrase (2-4 words) -- specific enough to \
organize many distinct concepts under it, not just a rephrasing of the topic \
itself.

Example, for "Machine learning": regularisation, optimisation, evaluation, \
architectures, representation.

Return JSON only, matching the schema."""

CONCEPT_PROMPT = """You are populating a taxonomy for a synthetic knowledge-base benchmark.

Community topic: "{topic}"
Sub-area: "{sub_area}"
Other sub-areas in this community (do NOT generate concepts about these): \
{other_sub_areas}

Already-generated concepts in this community -- do not repeat or closely \
rephrase any of these:
{existing_names}

Already-used anchor vocabulary in this community -- avoid reusing these \
words/phrases as your own vocab or anchors:
{existing_terms}

Generate {n} distinct CONCEPTS belonging to this sub-area. A concept is a \
specific idea two different notes could both discuss -- narrower than the \
sub-area, nameable in a short phrase.

For EACH concept, provide two small vocabularies that both express the SAME \
concept but in DIFFERENT WORDS:
- vocab_high: 3-5 precise technical/content terms or short phrases a careful \
writer would use.
- vocab_low: 3-5 DIFFERENT terms or phrases -- paraphrases, near-synonyms, a \
more casual register, or a different sub-discipline's vocabulary -- that \
convey the SAME concept WITHOUT reusing any word root from vocab_high. \
(Example: if vocab_high uses "regularisation", vocab_low must NOT use \
"regularise", "regularised", "regulariser", etc. -- use a genuinely \
different word, e.g. "keeping the model simple" / "penalising complexity".)

Then, for EACH of vocab_high and vocab_low, pick the 2-4 terms from that \
SAME list that are the ANCHOR terms -- the ones that, if absent from a note, \
mean the concept was NOT actually expressed. Anchors must be chosen FROM the \
vocab_high / vocab_low list you just wrote, not new terms.

None of your terms -- in vocab_high, vocab_low, or the anchors -- may be, or \
contain the word root of, any of: kernel, bias, attention, model, character. \
Pick a different concept or different terms if you would otherwise need one \
of those words.

Return JSON only, matching the schema."""


def generate_subareas(client: ollama.Client, cfg: GenConfig, topic: str) -> list[str]:
    prompt = SUBAREA_PROMPT.format(topic=topic)
    data = call_structured(client, cfg, prompt, SUBAREA_SCHEMA)
    return [s.strip() for s in data["sub_areas"]]


def generate_concepts_for_subarea(
    client: ollama.Client, cfg: GenConfig, topic: str, sub_area: str,
    other_sub_areas: list[str], existing_concepts: list[dict],
) -> list[dict]:
    existing_names = "\n".join(
        f"- {c['name']} (sub-area: {c['sub_area']})" for c in existing_concepts
    ) or "(none yet)"
    existing_anchor_terms = sorted({
        t for c in existing_concepts for t in (c["anchors_high"] + c["anchors_low"])
    })
    existing_terms = ", ".join(existing_anchor_terms) if existing_anchor_terms else "(none yet)"

    prompt = CONCEPT_PROMPT.format(
        topic=topic, sub_area=sub_area, n=CONCEPTS_TARGET,
        other_sub_areas=", ".join(other_sub_areas) if other_sub_areas else "(none)",
        existing_names=existing_names, existing_terms=existing_terms,
    )
    data = call_structured(client, cfg, prompt, CONCEPT_SCHEMA)
    concepts = data["concepts"]
    for c in concepts:
        c["name"] = c["name"].strip()
        c["vocab_high"] = [t.strip() for t in c["vocab_high"]]
        c["vocab_low"] = [t.strip() for t in c["vocab_low"]]
        c["anchors_high"] = [t.strip() for t in c["anchors_high"]]
        c["anchors_low"] = [t.strip() for t in c["anchors_low"]]
    return concepts


def generate_community(client: ollama.Client, cfg: GenConfig, community_id: int) -> dict:
    topic = COMMUNITY_TOPICS[community_id]
    sub_areas = generate_subareas(client, cfg, topic)

    concepts: list[dict] = []
    for sa in sub_areas:
        other = [s for s in sub_areas if s != sa]
        new_concepts = generate_concepts_for_subarea(client, cfg, topic, sa, other, concepts)
        for c in new_concepts:
            idx = len(concepts) + 1
            c["concept_id"] = f"{community_id}-{idx:02d}"
            c["community_id"] = community_id
            c["sub_area"] = sa
            concepts.append(c)

    return {"community_id": community_id, "topic": topic, "sub_areas": sub_areas, "concepts": concepts}


def print_community(entry: dict) -> None:
    print(f"\n{'=' * 78}")
    print(f"COMMUNITY {entry['community_id']}: {entry['topic']}")
    print(f"{'=' * 78}")
    print(f"Sub-areas ({len(entry['sub_areas'])}): {', '.join(entry['sub_areas'])}\n")
    for c in entry["concepts"]:
        print(f"[{c['concept_id']}] {c['name']}  (sub-area: {c['sub_area']})")
        print(f"    vocab_high:   {c['vocab_high']}")
        print(f"    vocab_low:    {c['vocab_low']}")
        print(f"    anchors_high: {c['anchors_high']}")
        print(f"    anchors_low:  {c['anchors_low']}")
    print(f"\n{len(entry['concepts'])} concepts total for community {entry['community_id']}.")


def _stems(term: str) -> frozenset[str]:
    return frozenset(text_pipeline.process(term))


def _concept_anchor_stems(c: dict) -> frozenset[str]:
    return frozenset().union(*(_stems(t) for t in (c["anchors_high"] + c["anchors_low"])))


def check_v1_stem_disjointness(communities: dict[int, dict]) -> dict:
    violations = []
    for cid, entry in communities.items():
        for c in entry["concepts"]:
            high_stems = frozenset().union(*(_stems(t) for t in c["vocab_high"]))
            low_stems = frozenset().union(*(_stems(t) for t in c["vocab_low"]))
            overlap = high_stems & low_stems
            if overlap:
                violations.append({
                    "community_id": cid, "concept_id": c["concept_id"], "name": c["name"],
                    "overlapping_stems": sorted(overlap),
                    "vocab_high": c["vocab_high"], "vocab_low": c["vocab_low"],
                })
    violations.sort(key=lambda v: v["concept_id"])
    n_checked = sum(len(e["concepts"]) for e in communities.values())
    return {"n_concepts_checked": n_checked, "n_violations": len(violations), "violations": violations}


def check_v2_concept_distinctness(communities: dict[int, dict]) -> dict:
    violations = []
    n_pairs = 0
    for cid, entry in communities.items():
        concepts = entry["concepts"]
        stems_by_id = {c["concept_id"]: _concept_anchor_stems(c) for c in concepts}
        ids = list(stems_by_id)
        n_pairs += len(ids) * (len(ids) - 1) // 2
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                overlap = stems_by_id[a] & stems_by_id[b]
                if overlap:
                    violations.append({
                        "community_id": cid, "concept_a": a, "concept_b": b,
                        "overlapping_stems": sorted(overlap),
                    })
    violations.sort(key=lambda v: (v["community_id"], v["concept_a"], v["concept_b"]))
    return {"n_pairs_checked": n_pairs, "n_violations": len(violations), "violations": violations}


def check_v3_cross_community_leak(communities: dict[int, dict]) -> dict:
    stem_locations: dict[str, list[dict]] = defaultdict(list)
    for cid, entry in communities.items():
        for c in entry["concepts"]:
            for tier, terms in (("high", c["anchors_high"]), ("low", c["anchors_low"])):
                for term in terms:
                    for stem in _stems(term):
                        stem_locations[stem].append(
                            {"community_id": cid, "concept_id": c["concept_id"], "tier": tier, "term": term}
                        )
    leaks = []
    for stem, locs in stem_locations.items():
        cids = sorted({loc["community_id"] for loc in locs})
        if len(cids) > 1:
            leaks.append({
                "stem": stem, "communities": cids,
                "occurrences": sorted(locs, key=lambda loc: (loc["community_id"], loc["concept_id"])),
            })
    leaks.sort(key=lambda leak: leak["stem"])
    return {"n_distinct_anchor_stems": len(stem_locations), "n_leaking_stems": len(leaks), "leaks": leaks}


def check_v4_trap_term_collision(communities: dict[int, dict]) -> dict:
    violations = []
    for cid, entry in communities.items():
        for c in entry["concepts"]:
            for tier, terms in (("high", c["anchors_high"]), ("low", c["anchors_low"])):
                for term in terms:
                    hit = _stems(term) & TRAP_STEMS
                    if hit:
                        violations.append({
                            "community_id": cid, "concept_id": c["concept_id"], "tier": tier,
                            "term": term, "trap_stems_hit": sorted(hit),
                        })
    violations.sort(key=lambda v: (v["community_id"], v["concept_id"]))
    return {
        "trap_words": TRAP_WORDS, "trap_stems": sorted(TRAP_STEMS),
        "n_violations": len(violations), "violations": violations,
    }


def check_v5_anchor_survival(communities: dict[int, dict]) -> dict:
    fully_removed = []
    partial = []
    n_checked = 0
    for cid, entry in communities.items():
        for c in entry["concepts"]:
            for tier, terms in (("high", c["anchors_high"]), ("low", c["anchors_low"])):
                for term in terms:
                    n_checked += 1
                    tokens = text_pipeline.tokenize(term)
                    survived = text_pipeline.remove_stopwords(tokens)
                    if not survived:
                        fully_removed.append({
                            "community_id": cid, "concept_id": c["concept_id"], "tier": tier,
                            "term": term, "tokens": tokens,
                        })
                    elif len(survived) < len(tokens):
                        partial.append({
                            "community_id": cid, "concept_id": c["concept_id"], "tier": tier,
                            "term": term, "tokens": tokens, "survived": survived,
                        })
    fully_removed.sort(key=lambda v: (v["community_id"], v["concept_id"]))
    partial.sort(key=lambda v: (v["community_id"], v["concept_id"]))
    return {
        "n_anchor_terms_checked": n_checked,
        "n_fully_removed": len(fully_removed), "fully_removed": fully_removed,
        "n_partial_strip_info": len(partial), "partial_strip_info": partial,
    }


def check_v6_counts(communities: dict[int, dict]) -> dict:
    per_community = {}
    for cid, entry in communities.items():
        counts = Counter(c["sub_area"] for c in entry["concepts"])
        for sa in entry["sub_areas"]:
            counts.setdefault(sa, 0)
        under_floor = sorted(sa for sa in entry["sub_areas"] if counts[sa] < 4)
        per_community[cid] = {
            "n_sub_areas": len(entry["sub_areas"]),
            "n_concepts": len(entry["concepts"]),
            "concepts_per_sub_area": {sa: counts[sa] for sa in entry["sub_areas"]},
            "sub_areas_under_floor_of_4": under_floor,
        }
    return {"per_community": per_community}


def build_validation_report(communities: dict[int, dict]) -> dict:
    return {
        "V1_stem_disjointness": check_v1_stem_disjointness(communities),
        "V2_concept_distinctness_within_community": check_v2_concept_distinctness(communities),
        "V3_cross_community_leak": check_v3_cross_community_leak(communities),
        "V4_trap_term_collision": check_v4_trap_term_collision(communities),
        "V5_anchor_survival": check_v5_anchor_survival(communities),
        "V6_counts": check_v6_counts(communities),
    }


def load_existing_communities(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(cid): entry for cid, entry in data.get("communities", {}).items()}


def main(argv: list[str] | None = None) -> int:
    cfg, only_community = config_from_args(argv)

    client = ollama.Client()
    preflight_check(cfg.model, client)  # fail loudly if unreachable / model not pulled

    if only_community is not None:
        communities = load_existing_communities(cfg.out_path)
        entry = generate_community(client, cfg, only_community)
        communities[only_community] = entry
        print_community(entry)
        scoped = build_validation_report({only_community: entry})
        print(f"\n--- Scoped validation for community {only_community} only "
              f"(V3 cross-community leak deferred to the full report below) ---")
        print(json.dumps(scoped, indent=2, sort_keys=True))
    else:
        communities = {}
        for cid in DEFAULT_ORDER:
            entry = generate_community(client, cfg, cid)
            communities[cid] = entry
            print_community(entry)
            if cid in (2, 5):
                scoped = build_validation_report({cid: entry})
                print(f"\n--- Scoped validation for community {cid} ({COMMUNITY_TOPICS[cid]}) "
                      f"only (V3 cross-community leak deferred to the full report below) ---")
                print(json.dumps(scoped, indent=2, sort_keys=True))

    full_report = build_validation_report(communities)
    print(f"\n{'=' * 78}")
    print(f"FULL VALIDATION REPORT (V1-V6, {len(communities)} communities present)")
    print(f"{'=' * 78}")
    print(json.dumps(full_report, indent=2, sort_keys=True))

    output = {
        "generation_params": {
            "model": cfg.model, "seed": cfg.seed, "temperature": cfg.temperature,
            "top_p": cfg.top_p, "top_k": cfg.top_k, "num_predict": cfg.num_predict,
            "num_ctx": cfg.num_ctx, "think": False,
        },
        "communities": communities,
        "validation_report": full_report,
    }
    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_path.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nWrote {cfg.out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
