"""Step 6 -- retrieval evaluation of the vault variants.

    conda run --no-capture-output -n thesis python evaluation/retrieval_harness.py
    conda run --no-capture-output -n thesis python evaluation/retrieval_harness.py --wording different

Reads output/<wording>_wording/ground_truth.json and notes/*.md (both variants
by default), stops unless every note file's body equals the ground truth's,
and writes results.json and results.md next to them. results.md is generated
from results.json, never written by hand.

Protocol
  - Corpus: note bodies only (frontmatter stripped, titles not included).
  - Relevant set of a note: its intra neighbours; moc_hub links are not
    scored. A note with an empty relevant set -- a MOC, or a note without an
    intra link -- is not a query, but a note without an intra link stays a
    candidate for every query.
  - Each query ranks every other note except the MOCs. A MOC links to every
    note in its topic but is never relevant, so suggesting one would be
    scored as a miss. BM25 still indexes all 120 bodies. Ties go to the lower
    node id.
  - Rankers:
      bm25    rank_bm25.BM25Okapi (k1 1.5, b 0.75) over text_pipeline.process
              tokens: lowercased, stopwords removed, Snowball-stemmed
      minilm  all-MiniLM-L6-v2 (sentence-transformers), cosine similarity of
              L2-normalized embeddings
      rrf     reciprocal rank fusion of the two (Cormack, Clarke & Büttcher,
              SIGIR 2009): a candidate scores 1/(60 + its BM25 rank) +
              1/(60 + its MiniLM rank), ranks 1-based within the query's
              candidate list; k = 60 as in the paper, not tuned. Scores are
              compared exactly, as fractions.
  - Per query: recall@5 = |top5 & R| / |R|, precision@5 = |top5 & R| / 5,
    recall@10 = |top10 & R| / |R|; averaged over queries.
  - 95% percentile-bootstrap intervals: queries resampled, 10,000 resamples,
    seed 42, one index matrix shared by every ranker and metric, so the
    differences between rankers are paired.
  - Topic reference: the exact expected scores of a ranker that knows each
    note's topic and orders that topic's candidates randomly, ahead of all
    other notes.
  - Word-overlap groups: intra links sorted by the stemmed Jaccard of their
    two bodies and split into three groups; per group and ranker, the
    fraction of links found in the top 5 / top 10, each link counted in both
    directions. Per group, MiniLM - BM25 gets a paired 95% percentile-
    bootstrap interval that resamples the group's links (a link scores the
    average of its two directions), 10,000 resamples, seed 42.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import mean as _mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vaultgen import prose, text_pipeline  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "output"

SEED = 42
N_NOTES = 120
SCORED_LINK_TYPES = ("intra",)
UNSCORED_LINK_TYPES = ("moc_hub",)
BM25_K1, BM25_B = 1.5, 0.75
MINILM_MODEL = "all-MiniLM-L6-v2"
RRF_K = 60
RANKERS = ("bm25", "minilm", "rrf")
RANKER_LABELS = {"bm25": "BM25", "minilm": "MiniLM", "rrf": "RRF (BM25 + MiniLM)"}
# Paired differences reported, as (a, b) for a - b.
DIFFERENCES = (("bm25", "minilm"), ("rrf", "bm25"), ("rrf", "minilm"))
# The paired difference given an interval in each word-overlap group.
OVERLAP_DIFFERENCE = ("minilm", "bm25")
METRICS = ("recall_at_5", "precision_at_5", "recall_at_10")
OVERLAP_GROUPS = ("low", "middle", "high")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = SEED
CI_LEVEL = 0.95


def diff_key(a: str, b: str) -> str:
    return f"{a}_minus_{b}"


def mean(xs) -> float | None:
    xs = list(xs)
    return float(_mean(xs)) if xs else None


def load_corpus(notes_dir: Path) -> tuple[dict[int, str], dict[int, str]]:
    """Bodies only, frontmatter stripped, node_id read from the frontmatter."""
    bodies, titles = {}, {}
    for path in sorted(notes_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            raise SystemExit(f"STOP: {path.name} has no YAML frontmatter delimiter.")
        parts = text.split("---", 2)
        if len(parts) != 3:
            raise SystemExit(f"STOP: {path.name} frontmatter is malformed.")
        m = re.search(r"^node_id:\s*(\d+)", parts[1], re.M)
        if not m:
            raise SystemExit(f"STOP: {path.name} frontmatter has no node_id.")
        node_id = int(m.group(1))
        bodies[node_id] = parts[2].strip()
        titles[node_id] = path.stem
    return bodies, titles


def integrity_check(bodies: dict[int, str], nodes: dict[int, dict]) -> None:
    """The note files must hold exactly the ground truth's bodies."""
    if sorted(bodies) != list(range(N_NOTES)):
        raise SystemExit(f"STOP: expected node_ids 0-{N_NOTES - 1}, got {sorted(bodies)}")
    mismatches = [nid for nid in range(N_NOTES) if bodies[nid] != nodes[nid]["body"].strip()]
    if mismatches:
        raise SystemExit("STOP: notes/*.md bodies disagree with ground_truth.json for nodes "
                         f"{mismatches}. The corpus looks wrong -- not adjusting it.")


def corpus_hash(bodies: dict[int, str]) -> str:
    h = hashlib.sha256()
    for nid in range(N_NOTES):
        h.update(f"{nid}\n".encode())
        h.update(bodies[nid].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def relevant_sets(edge_list: list[dict]) -> dict[int, set[int]]:
    relevant: dict[int, set[int]] = defaultdict(set)
    for e in edge_list:
        if e["edge_type"] in SCORED_LINK_TYPES:
            relevant[e["source"]].add(e["target"])
            relevant[e["target"]].add(e["source"])
    return relevant


def stem_overlap(a: str, b: str) -> tuple[int, int]:
    """(shared, union) sizes of the text_pipeline.process stem sets."""
    sa, sb = set(text_pipeline.process(a)), set(text_pipeline.process(b))
    return len(sa & sb), len(sa | sb)


def body_jaccard(a: str, b: str) -> float:
    shared, union = stem_overlap(a, b)
    return shared / union if union else 0.0


class Ranking:
    """Per-query ranked candidate lists with O(1) rank lookup."""

    def __init__(self, ranked: dict[int, list[int]], n_candidates: int):
        self.ranked = ranked
        self.pos = {q: {n: i + 1 for i, n in enumerate(lst)} for q, lst in ranked.items()}
        for q, lst in ranked.items():
            assert q not in self.pos[q], f"self-retrieval leak at node {q}"
            assert len(lst) == n_candidates, f"node {q} has {len(lst)} candidates, expected {n_candidates}"

    def rank(self, q: int, target: int) -> int:
        return self.pos[q][target]

    def topk(self, q: int, k: int) -> list[int]:
        return self.ranked[q][:k]


def rank_by_scores(candidates: dict[int, list[int]], score_of) -> Ranking:
    """score_of(q) -> scores indexed by node_id. Descending score, ties to
    the lower node_id."""
    ranked = {}
    for q, cands in candidates.items():
        scores = score_of(q)
        ranked[q] = sorted(cands, key=lambda n: (-scores[n], n))
    return Ranking(ranked, len(next(iter(candidates.values()))))


def build_bm25(bodies: dict[int, str], candidates: dict[int, list[int]]) -> Ranking:
    from rank_bm25 import BM25Okapi
    docs = [text_pipeline.process(bodies[nid]) for nid in range(N_NOTES)]
    bm25 = BM25Okapi(docs, k1=BM25_K1, b=BM25_B)  # fit on all 120 bodies
    return rank_by_scores(candidates, lambda q: bm25.get_scores(docs[q]))


@lru_cache(maxsize=1)
def load_minilm():
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(MINILM_MODEL, device=device), device


def build_minilm(bodies: dict[int, str], candidates: dict[int, list[int]]) -> tuple[Ranking, dict]:
    model, device = load_minilm()
    texts = [bodies[nid] for nid in range(N_NOTES)]
    emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    sims = emb @ emb.T  # cosine: the embeddings are unit-normalized
    ranking = rank_by_scores(candidates, lambda q: sims[q].astype(float))
    return ranking, minilm_metadata(model, texts, device)


def minilm_metadata(model, texts: list[str], device: str) -> dict:
    meta = {"model": MINILM_MODEL, "normalized": True, "device": device}
    try:
        import sentence_transformers
        import torch
        meta["sentence_transformers_version"] = sentence_transformers.__version__
        meta["torch_version"] = torch.__version__
    except Exception:
        pass
    try:
        cfg = model[0].auto_model.config
        meta["revision_commit_hash"] = getattr(cfg, "_commit_hash", None)
        meta["name_or_path"] = getattr(cfg, "_name_or_path", None)
    except Exception as e:
        meta["revision_introspect_error"] = str(e)
    # Longest body in word-pieces: the generation gate keeps every body under
    # the limit, so no truncation is expected.
    try:
        tok = model[0].tokenizer
        lengths = [len(tok(t, add_special_tokens=True, truncation=False)["input_ids"]) for t in texts]
        meta["max_tokens_seen"] = int(max(lengths))
        meta["max_seq_length"] = int(model.max_seq_length)
        meta["truncation_occurred"] = bool(max(lengths) > model.max_seq_length)
    except Exception as e:
        meta["max_tokens_error"] = str(e)
    return meta


def build_rrf(bm25: Ranking, minilm: Ranking, k: int = RRF_K) -> Ranking:
    """Reciprocal rank fusion over the same candidate lists, exact scores,
    ties to the lower node_id."""
    ranked = {}
    for q, cands in bm25.ranked.items():
        score = {n: Fraction(1, k + bm25.rank(q, n)) + Fraction(1, k + minilm.rank(q, n)) for n in cands}
        ranked[q] = sorted(cands, key=lambda n: (-score[n], n))
    return Ranking(ranked, len(next(iter(ranked.values()))))


def per_query(ranking: Ranking, relevant: dict, queries: list[int]) -> dict[str, list[float]]:
    """Per-query values, in `queries` order."""
    hits = {k: [len(set(ranking.topk(q, k)) & relevant[q]) for q in queries] for k in (5, 10)}
    sizes = [len(relevant[q]) for q in queries]
    return {
        "recall_at_5": [h / s for h, s in zip(hits[5], sizes)],
        "precision_at_5": [h / 5 for h in hits[5]],
        "recall_at_10": [h / s for h, s in zip(hits[10], sizes)],
    }


def percentile_ci(samples: np.ndarray) -> list[float]:
    tail = (1 - CI_LEVEL) / 2 * 100
    lo, hi = np.percentile(samples, [tail, 100 - tail])
    return [float(lo), float(hi)]


def bootstrap(values: dict[str, dict[str, list[float]]], n_queries: int) -> dict:
    """Percentile bootstrap over queries. One index matrix is drawn and used
    for every metric and every ranker, so each resample scores all rankers on
    the same queries and the differences are paired."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n_queries, size=(BOOTSTRAP_RESAMPLES, n_queries))
    out = {}
    for metric in METRICS:
        arr = {name: np.asarray(values[name][metric]) for name in RANKERS}
        out[metric] = {name: percentile_ci(arr[name][idx].mean(axis=1)) for name in RANKERS}
        for a, b in DIFFERENCES:
            out[metric][diff_key(a, b)] = percentile_ci((arr[a] - arr[b])[idx].mean(axis=1))
    return out


def topic_reference(ranking: Ranking, relevant: dict, queries: list[int], nodes: dict) -> dict:
    """Expected scores of a ranker that knows each note's topic: the query's
    same-topic candidates first, in uniformly random order, then everything
    else. With m same-topic candidates of which a are relevant, the expected
    number of relevant notes in the top k is k*a/m for k <= m (the mean of a
    hypergeometric draw), so the expectations are exact, not simulated:

        E[recall@k] = (k*a/m) / |R|        E[precision@5] = a/m

    Every relevant note is in the query's topic (no link crosses topics).
    """
    per_q: dict[str, list[float]] = {m: [] for m in METRICS}
    m_values, a_values = [], []
    for q in queries:
        topic = nodes[q]["community_id"]
        same = {n for n in ranking.ranked[q] if nodes[n]["community_id"] == topic}
        m, a, size = len(same), len(relevant[q] & same), len(relevant[q])
        assert m >= 10, f"query {q}: only {m} same-topic candidates"
        assert a == size, f"query {q}: a relevant note outside its topic"
        per_q["recall_at_5"].append(5 * a / m / size)
        per_q["precision_at_5"].append(a / m)
        per_q["recall_at_10"].append(10 * a / m / size)
        m_values.append(m)
        a_values.append(a)
    return {
        **{metric: mean(per_q[metric]) for metric in METRICS},
        "n_queries": len(queries),
        "same_topic_candidates_per_query": sorted(set(m_values)),
        "mean_same_topic_relevant": mean(a_values),
        "per_query": per_q,
    }


def link_recovery(ranking: Ranking, links: list[tuple[int, int]]) -> dict:
    """Fraction of links found in the top 5 / top 10, each link counted in
    both directions."""
    ranks = [ranking.rank(u, v) for a, b in links for u, v in ((a, b), (b, a))]
    return {"top5": mean(1 if r <= 5 else 0 for r in ranks),
            "top10": mean(1 if r <= 10 else 0 for r in ranks),
            "hits_top5": sum(1 for r in ranks if r <= 5),
            "hits_top10": sum(1 for r in ranks if r <= 10),
            "n_directed": len(ranks)}


def link_scores(ranking: Ranking, links: list[tuple[int, int]], k: int) -> np.ndarray:
    """Each link's score at k: the average of its two directions (0, 0.5 or
    1). Their mean over a group is the group's link_recovery fraction."""
    return np.array([((ranking.rank(a, b) <= k) + (ranking.rank(b, a) <= k)) / 2 for a, b in links])


def paired_link_bootstrap(a: Ranking, b: Ranking, links: list[tuple[int, int]]) -> dict:
    """a - b over one group of links, with 95% percentile-bootstrap
    intervals: the group's links are resampled with replacement, with one
    index matrix shared by top 5 and top 10 and by both rankers, so the
    difference is paired. Links, not queries, are the resampled unit."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(links), size=(BOOTSTRAP_RESAMPLES, len(links)))
    out: dict = {"n_links": len(links)}
    ci: dict = {}
    for k in (5, 10):
        d = link_scores(a, links, k) - link_scores(b, links, k)
        out[f"top{k}"] = mean(d.tolist())
        ci[f"top{k}"] = percentile_ci(d[idx].mean(axis=1))
    out["ci95"] = ci
    return out


def evaluate(gt: dict, bodies: dict[int, str]) -> dict:
    """Everything except file I/O. `bodies` must already have passed the
    integrity check."""
    nodes = {n["node_id"]: n for n in gt["nodes"]}
    node_ids = list(range(N_NOTES))
    moc_ids = sorted(n for n in node_ids if nodes[n]["is_moc"])

    relevant = relevant_sets(gt["edge_list"])
    queries = [q for q in node_ids if relevant[q]]
    skipped = [q for q in node_ids if not relevant[q]]
    unlinked_candidates = [q for q in skipped if not nodes[q]["is_moc"]]
    assert not set(moc_ids) & set(queries), "a MOC has a non-empty relevant set"

    # Every non-MOC note gets a candidate list: the 113 other non-MOC notes.
    candidates = {q: [n for n in node_ids if n != q and n not in moc_ids]
                  for q in node_ids if q not in moc_ids}
    n_candidates = N_NOTES - 1 - len(moc_ids)

    rankers = {"bm25": build_bm25(bodies, candidates)}
    rankers["minilm"], minilm_meta = build_minilm(bodies, candidates)
    rankers["rrf"] = build_rrf(rankers["bm25"], rankers["minilm"])

    # 1. overall, with bootstrap intervals and the topic reference
    values = {name: per_query(r, relevant, queries) for name, r in rankers.items()}
    intervals = bootstrap(values, len(queries))
    overall: dict[str, dict] = {}
    for name in RANKERS:
        overall[name] = {**{metric: mean(values[name][metric]) for metric in METRICS},
                         "n_queries": len(queries),
                         "ci95": {metric: intervals[metric][name] for metric in METRICS}}
    for a, b in DIFFERENCES:
        key = diff_key(a, b)
        overall[key] = {**{metric: mean(x - y for x, y in zip(values[a][metric], values[b][metric]))
                           for metric in METRICS},
                        "n_queries": len(queries),
                        "ci95": {metric: intervals[metric][key] for metric in METRICS}}
    reference = topic_reference(rankers["bm25"], relevant, queries, nodes)
    reference_per_query = reference.pop("per_query")

    # 2. intra links by word overlap
    links = [(e["source"], e["target"]) for e in gt["edge_list"] if e["edge_type"] == "intra"]
    scored = sorted((body_jaccard(bodies[a], bodies[b]), a, b) for a, b in links)
    chunks = np.array_split(np.arange(len(scored)), len(OVERLAP_GROUPS))
    groups = []
    for label, idx in zip(OVERLAP_GROUPS, chunks):
        members = [scored[i] for i in idx]
        pairs = [(a, b) for _, a, b in members]
        jac = [j for j, _, _ in members]
        row = {"group": label, "n_links": len(pairs), "n_directed": 2 * len(pairs),
               "jaccard_min": min(jac), "jaccard_max": max(jac), "jaccard_mean": mean(jac)}
        for name, r in rankers.items():
            row[name] = link_recovery(r, pairs)
        first, second = OVERLAP_DIFFERENCE
        diff = paired_link_bootstrap(rankers[first], rankers[second], pairs)
        for k in (5, 10):
            assert abs(diff[f"top{k}"] - (row[first][f"top{k}"] - row[second][f"top{k}"])) < 1e-12
        row[diff_key(first, second)] = diff
        groups.append(row)
    boundary_ties = [
        {"between": [groups[i]["group"], groups[i + 1]["group"]], "jaccard": groups[i]["jaccard_max"]}
        for i in range(len(groups) - 1)
        if groups[i]["jaccard_max"] == groups[i + 1]["jaccard_min"]
    ]
    sizes = [g["n_links"] for g in groups]
    split_note = (f"{len(links)} links divide by three, so each group has {sizes[0]}"
                  if len(set(sizes)) == 1 else
                  f"{len(links)} links do not divide by three, so the sizes are "
                  f"{', '.join(map(str, sizes))}")

    rel_sizes = [len(relevant[q]) for q in queries]
    return {
        "run_params": {
            "seed": SEED,
            "self_retrieval_excluded": True,
            "mocs_excluded_from_candidates": True,
            "excluded_candidate_node_ids": moc_ids,
            "candidates_per_query": n_candidates,
            "tie_break": "ascending node_id",
            "corpus_text": "note bodies only (frontmatter stripped, titles not included)",
            "scored_link_types": list(SCORED_LINK_TYPES),
            "unscored_link_types": list(UNSCORED_LINK_TYPES),
            "bm25": {"tokens": "text_pipeline.process (lowercase, stopwords removed, Snowball stem)",
                     "k1": BM25_K1, "b": BM25_B, "implementation": "rank_bm25.BM25Okapi",
                     "indexed_notes": N_NOTES},
            "minilm": {**minilm_meta, "similarity": "cosine (dot product of L2-normalized embeddings)"},
            "rrf": {"k": RRF_K, "inputs": ["bm25", "minilm"],
                    "score": "1/(k + BM25 rank) + 1/(k + MiniLM rank)",
                    "ranks": "1-based within the query's candidate list",
                    "arithmetic": "scores compared exactly, as fractions",
                    "reference": "Cormack, Clarke & Büttcher, SIGIR 2009; k = 60 as in the paper, not tuned"},
            "bootstrap": {"method": "percentile", "level": CI_LEVEL, "resampled_unit": "query",
                          "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
                          "rng": "numpy.random.default_rng",
                          "paired": "one resample index matrix shared by every ranker and metric"},
            "overlap_measure": "Jaccard of the text_pipeline.process stem sets of the two bodies",
        },
        "queries": {
            "n_scored": len(queries),
            "n_skipped": len(skipped),
            "skipped": [{"node_id": q, "title": nodes[q]["title"], "role_type": nodes[q]["role_type"],
                         "community_id": nodes[q]["community_id"], "is_moc": nodes[q]["is_moc"]}
                        for q in skipped],
            "unlinked_candidates": unlinked_candidates,
            "mean_relevant_set_size": mean(rel_sizes),
            "relevant_set_size_histogram": {str(k): rel_sizes.count(k) for k in sorted(set(rel_sizes))},
            # A perfect ranker's precision@5 is |R|/5 when |R| < 5, so the
            # achievable mean is below 1; stated so P@5 is read against it.
            "precision_at_5_ceiling": mean(min(s, 5) / 5 for s in rel_sizes),
        },
        "overall": overall,
        "topic_reference": reference,
        "by_overlap": {
            "links": "intra",
            "method": ("intra links sorted by stemmed-body Jaccard (ties by source, then target "
                       f"node_id) and split into three groups with numpy.array_split; {split_note}"),
            "groups": groups,
            "boundary_ties": boundary_ties,
            "bootstrap": {"method": "percentile", "level": CI_LEVEL, "resampled_unit": "link",
                          "difference": diff_key(*OVERLAP_DIFFERENCE),
                          "link_score": "the average of the link's two directions (0, 0.5 or 1)",
                          "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
                          "rng": "numpy.random.default_rng, seeded afresh for each group",
                          "paired": "one resample index matrix per group, shared by top 5 and top 10 "
                                    "and by both rankers"},
        },
        # The values the intervals are computed from, so they can be checked
        # or recomputed from this file alone.
        "per_query": {"query_ids": queries, **values, "topic_reference": reference_per_query},
    }


def _f(x, nd=3) -> str:
    # round(...) + 0.0 turns floating-point dust like -1e-17 into 0.000, not -0.000
    return "-" if x is None else f"{round(x, nd) + 0.0:.{nd}f}"


def _ci(point: float, ci: list[float]) -> str:
    return f"{_f(point)} [{_f(ci[0])}, {_f(ci[1])}]"


def _frac(rec: dict, k: int) -> str:
    return f"{_f(rec[f'top{k}'])} ({rec[f'hits_top{k}']}/{rec['n_directed']})"


def render_markdown(r: dict) -> str:
    rp, qs, bs = r["run_params"], r["queries"], r["run_params"]["bootstrap"]
    ml, rrf = rp["minilm"], rp["rrf"]
    n_q = qs["n_scored"]
    skipped = {s["node_id"]: s for s in qs["skipped"]}
    L: list[str] = []
    L.append(f"# Retrieval results -- {r['source']['wording']}-wording vault\n")
    L.append("Generated by `evaluation/retrieval_harness.py` from `results.json`. Every number is shown "
             "with the n it was computed over.\n")

    L.append("## Protocol\n")
    L.append(f"- Corpus: `{r['source']['notes']}`, {rp['corpus_text']}; ground truth "
             f"`{r['source']['ground_truth']}`; corpus sha256 `{r['source']['corpus_sha256']}`.")
    L.append(f"- Each query ranks the other **{rp['candidates_per_query']}** notes: itself and the "
             f"{len(rp['excluded_candidate_node_ids'])} MOC notes "
             f"({', '.join(str(n) for n in rp['excluded_candidate_node_ids'])}) are removed from every "
             "candidate list. A MOC links to every note in its topic but is never in a relevant set, so "
             f"suggesting one would be scored as a miss. BM25 still indexes all {rp['bm25']['indexed_notes']} "
             f"notes. Ties broken by {rp['tie_break']}.")
    L.append(f"- Relevant set: a note's {' and '.join(rp['scored_link_types'])} neighbours. "
             f"Not scored: {', '.join(rp['unscored_link_types'])}.")
    if qs["unlinked_candidates"]:
        L.append(f"- The {len(qs['unlinked_candidates'])} notes without intra links ("
                 + "; ".join(f"{n} *{skipped[n]['title']}*, topic {skipped[n]['community_id']}"
                             for n in qs["unlinked_candidates"])
                 + ") are not queries, but they stay in every candidate list, so they act as distractors.")
    L.append(f"- BM25: {rp['bm25']['tokens']}, k1={rp['bm25']['k1']}, b={rp['bm25']['b']} "
             f"({rp['bm25']['implementation']}).")
    L.append(f"- MiniLM: `{ml.get('model')}`, {ml.get('similarity')}, on {ml.get('device')}; "
             f"sentence-transformers {ml.get('sentence_transformers_version')}, torch "
             f"{ml.get('torch_version')}, revision `{ml.get('revision_commit_hash')}`.")
    L.append(f"- RRF: reciprocal rank fusion of BM25 and MiniLM ({rrf['reference']}). Each candidate "
             f"scores {rrf['score']} with k = {rrf['k']}; ranks are {rrf['ranks']}; "
             f"{rrf['arithmetic']}; ties broken by {rp['tie_break']}.")
    L.append(f"- Longest body: {ml.get('max_tokens_seen')} word-pieces (MiniLM limit "
             f"{ml.get('max_seq_length')}); truncation: {'yes' if ml.get('truncation_occurred') else 'no'}.")
    L.append(f"- Intervals: {int(bs['level'] * 100)}% {bs['method']} bootstrap over queries, "
             f"{bs['resamples']:,} resamples, seed {bs['seed']}; each resample scores every ranker on "
             "the same queries, so the differences are paired.\n")

    L.append("## Queries\n")
    L.append(f"**{n_q} scored, {qs['n_skipped']} skipped** (empty relevant set). "
             f"Mean relevant-set size {_f(qs['mean_relevant_set_size'], 2)} (n={n_q}); distribution "
             f"`{qs['relevant_set_size_histogram']}`.\n")
    L.append("Skipped: " + "; ".join(
        f"{s['node_id']} *{s['title']}* ({'MOC' if s['is_moc'] else s['role_type']}, topic {s['community_id']})"
        for s in qs["skipped"]) + ".\n")

    ref = r["topic_reference"]
    L.append("## 1. Overall (averaged over scored queries)\n")
    L.append(f"Point estimate, then the {int(bs['level'] * 100)}% interval in brackets.\n")
    L.append("| ranker | n (queries) | recall@5 | precision@5 | recall@10 |")
    L.append("|---|---:|---|---|---|")
    rows = [(name, RANKER_LABELS[name]) for name in RANKERS]
    rows += [(diff_key(a, b), f"{RANKER_LABELS[a].split(' ')[0]} − {RANKER_LABELS[b].split(' ')[0]} (paired)")
             for a, b in DIFFERENCES]
    for key, label in rows:
        o = r["overall"][key]
        L.append(f"| {label} | {o['n_queries']} | " + " | ".join(
            _ci(o[m], o["ci95"][m]) for m in METRICS) + " |")
    L.append(f"| topic reference (exact expectation) | {ref['n_queries']} | " + " | ".join(
        _f(ref[m]) for m in METRICS) + " |")
    L.append("\nThe intervals treat queries as independent, which linked queries are not (a link "
             "puts each of its two notes in the other's relevant set), so they are likely somewhat "
             "narrow.")
    L.append(f"\n**Topic reference:** a ranker that knows each note's topic and puts that topic's notes "
             f"first, in random order, ahead of all others. Each query has "
             f"{', '.join(str(m) for m in ref['same_topic_candidates_per_query'])} same-topic candidates, "
             f"of which on average {_f(ref['mean_same_topic_relevant'], 2)} are relevant (n={ref['n_queries']}). "
             "Its expected scores are computed exactly per query, not simulated, then averaged.\n")
    L.append(f"Precision@5 ceiling: most relevant sets have fewer than 5 notes, so a perfect ranker "
             f"would score {_f(qs['precision_at_5_ceiling'])} (n={n_q}), not 1.\n")

    bo = r["by_overlap"]
    L.append("## 2. Intra links by word overlap\n")
    L.append(f"Overlap is the {rp['overlap_measure']}. {bo['method'][0].upper()}{bo['method'][1:]}. "
             "Each link is counted in both directions; fractions are shown with hits / directed links.\n")
    first, second = OVERLAP_DIFFERENCE
    dkey = diff_key(first, second)
    dlabel = f"{RANKER_LABELS[first].split(' ')[0]} − {RANKER_LABELS[second].split(' ')[0]}"
    header = "| overlap | links (n) | Jaccard range | mean Jaccard | " + " | ".join(
        f"{RANKER_LABELS[name].split(' ')[0]} top {k}" for name in RANKERS for k in (5, 10)) + " | " + " | ".join(
        f"{dlabel} top {k} [95%]" for k in (5, 10)) + " |"
    L.append(header)
    L.append("|---|---:|---|---:|" + "---:|" * (2 * len(RANKERS)) + "---|" * 2)
    for g in bo["groups"]:
        d = g[dkey]
        L.append(f"| {g['group']} | {g['n_links']} | {_f(g['jaccard_min'], 4)} – {_f(g['jaccard_max'], 4)} | "
                 f"{_f(g['jaccard_mean'], 4)} | " + " | ".join(
                     _frac(g[name], k) for name in RANKERS for k in (5, 10)) + " | " + " | ".join(
                     _ci(d[f"top{k}"], d["ci95"][f"top{k}"]) for k in (5, 10)) + " |")
    if bo["boundary_ties"]:
        L.append("\nTied Jaccard values straddle a group boundary: " + "; ".join(
            f"{t['between'][0]}/{t['between'][1]} at {_f(t['jaccard'], 4)}" for t in bo["boundary_ties"])
            + ". The node-id tie-break decides which group those links fall in.")
    ob = bo["bootstrap"]
    L.append(f"\nThe {dlabel} intervals resample links, not queries: each link scores the average of its "
             f"two directions, and a group's links are resampled with replacement ({ob['resamples']:,} "
             f"resamples, seed {ob['seed']}), both retrievers scored on the same resamples. The overlap "
             "table counts links while the main table averages over queries, so the two don't match.")
    L.append("")
    return "\n".join(L)


def run(wording: str) -> dict:
    variant = OUT_DIR / f"{wording}_wording"
    gt_path, notes_dir = variant / "ground_truth.json", variant / "notes"
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    nodes = {n["node_id"]: n for n in gt["nodes"]}
    bodies, _titles = load_corpus(notes_dir)
    integrity_check(bodies, nodes)

    results = {
        "source": {
            "wording": wording,
            "ground_truth": str(gt_path.relative_to(HERE.parent)).replace("\\", "/"),
            "notes": str(notes_dir.relative_to(HERE.parent)).replace("\\", "/"),
            "corpus_sha256": corpus_hash(bodies),
        },
        **evaluate(gt, bodies),
    }
    if results["run_params"]["minilm"].get("truncation_occurred"):
        print("WARNING: a body exceeds MiniLM's limit and was truncated at embedding time.")

    (variant / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (variant / "results.md").write_text(render_markdown(results), encoding="utf-8")

    q = results["queries"]
    print(f"\n=== {wording} wording: {q['n_scored']} queries scored, {q['n_skipped']} skipped "
          f"{[s['node_id'] for s in q['skipped']]}; candidates per query: "
          f"{results['run_params']['candidates_per_query']}")
    for key in list(RANKERS) + [diff_key(a, b) for a, b in DIFFERENCES]:
        o = results["overall"][key]
        print(f"{key:>16}: " + "  ".join(
            f"{m} {o[m]:+.4f} [{o['ci95'][m][0]:+.4f}, {o['ci95'][m][1]:+.4f}]" for m in METRICS))
    ref = results["topic_reference"]
    print(f"{'topic reference':>16}: " + "  ".join(f"{m} {ref[m]:.4f}" for m in METRICS))
    print(f"Wrote {variant / 'results.json'}\nWrote {variant / 'results.md'}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Retrieval evaluation of the vault variants")
    ap.add_argument("--wording", choices=prose.WORDINGS, default=None,
                    help="Evaluate one variant; by default both.")
    args = ap.parse_args(argv)
    for wording in ([args.wording] if args.wording else list(prose.WORDINGS)):
        run(wording)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
