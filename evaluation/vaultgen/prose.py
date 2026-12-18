"""Prompt construction, the generation gate, and the attempt schedule.

Every non-MOC note is prompted the same way: the base instruction, a line
grounding it in its topic and title, the role appendix, and -- if it has any
intra links -- a block with its assigned concepts, one per link. A MOC gets the
base instruction and the overview appendix for its topic. The prompt never
mentions other notes, links or neighbours. That two linked notes were handed
the same idea is what makes the link recoverable, and neither note is told so.

Wording modes -- what a note sees of each assigned concept (concept_view):
  same       the whole concept: vocab_high then vocab_low as its phrasings,
             and an anchor from either side satisfies the gate.
  different  one side: the two notes of a link get different sides
             (assign_concepts.py records which), each prompted with its own
             side's phrasings and gated on its own side's anchors.

Gate (passes_gate) -- a body passes only if all of these hold:
  - at least min_words words;
  - no other note's full title, as a whole phrase, case-insensitive;
  - every assigned concept is present: at least one of its anchor terms is,
    and a term is present iff all of its content stems appear in the stemmed
    body (text_pipeline, the same pipeline the BM25 baseline uses);
  - fewer word-pieces than MiniLM's limit (256). Anything longer is silently
    truncated at embedding time, dropping whatever the body says past it.

Attempts (generate_note_body): up to FIRST_ATTEMPTS with seeds seed+0.., then
up to EXTENSION_ATTEMPTS more for a note still failing, stopping at the first
attempt that passes. Each attempt has its own seed: the prompt is
deterministic, so with a fixed seed every retry would be a byte-identical
request. A note that never passes keeps the best of its first FIRST_ATTEMPTS
attempts (fallback_attempt), never one over the word-piece limit; if all of
those are over it, the best admissible attempt from the extension; if every
attempt is over it, no body may be kept and the result's body is None.
"""

import re
from dataclasses import dataclass
from typing import Callable

import ollama

from . import text_pipeline, wordpieces
from .config import Config
from .ollama_client import call_ollama
from .schema import NodeRecord

BASE_INSTRUCTION = (
    "Write ONLY the body of a single note: one topical paragraph of 90-150 words "
    "about the subject below. Do NOT mention, list, or reference any other note or "
    "any note titles. Do NOT use wikilinks or brackets. No headings, no title. "
    "Natural prose only."
)

ROLE_APPENDIX: dict[str, str] = {
    "MOC": (
        "This is an index/overview note for '{topic}'. Write a genuine descriptive "
        "overview of the subject area as a whole -- its main themes and how they "
        "connect -- like a knowledgeable person's map of the topic. Do NOT enumerate "
        "links."
    ),
    "Resource": (
        "This note summarizes an external authored work (book, paper, or article) "
        "about an aspect of '{topic}'. Write as a reader's summary of that source's "
        "key ideas."
    ),
    "Fleeting": (
        "This is the author's own short working reflection on an aspect of "
        "'{topic}'. Personal, thinking-aloud register."
    ),
}

# Keeps each note on its topic's domain.
PLAIN_GROUNDING = (
    "This note lives in a personal knowledge vault on {community_topic}. "
    "Write specifically about {title} within that domain."
)

# The prompt never says that the ideas are shared with other notes.
CONCEPT_BLOCK_PLURAL = (
    "This note touches on the following {n} ideas. Weave them into one flowing "
    "paragraph, connecting them to each other where they relate, rather than "
    "introducing each in turn. Use any of the phrasings given, or close variants "
    "of them. Do not list them, label them, or quote this instruction."
)
CONCEPT_BLOCK_SINGULAR = (
    "This note touches on the following idea. Work it into the paragraph "
    "naturally. Use any of the phrasings given, or close variants of them. Do "
    "not list it, label it, or quote this instruction."
)

TARGET_WORD_RANGE = (90, 150)

FIRST_ATTEMPTS = 6
EXTENSION_ATTEMPTS = 15
MAX_ATTEMPTS = FIRST_ATTEMPTS + EXTENSION_ATTEMPTS

WORDINGS = ("different", "same")
SIDES = ("high", "low")


def concept_phrasings(concept: dict) -> list[str]:
    """vocab_high followed by vocab_low, de-duplicated, order preserved. The
    high/low names are just labels for the concept's two wordings."""
    seen: set[str] = set()
    out: list[str] = []
    for term in list(concept["vocab_high"]) + list(concept["vocab_low"]):
        key = term.lower()
        if key not in seen:
            seen.add(key)
            out.append(term)
    return out


def concept_anchor_terms(concept: dict) -> list[str]:
    return list(concept["anchors_high"]) + list(concept["anchors_low"])


def side_view(concept: dict, side: str) -> dict:
    """The concept as one endpoint of its link sees it in the different-
    wording mode: the other side's lists are emptied, so concept_phrasings,
    concept_anchor_terms, match_concept and the gate all see only this
    note's side, unchanged."""
    if side not in SIDES:
        raise ValueError(f"unknown side {side!r}")
    other = "low" if side == "high" else "high"
    return {**concept, "side": side, f"vocab_{other}": [], f"anchors_{other}": []}


def concept_view(concept: dict, wording: str, side: str) -> dict:
    """What a note sees of one assigned concept: the whole concept in the
    same-wording mode, its own side in the different-wording mode."""
    if wording == "same":
        return concept
    if wording == "different":
        return side_view(concept, side)
    raise ValueError(f"unknown wording {wording!r}")


def build_concept_block(concepts: list[dict]) -> str:
    """Phrasings only -- the concept's `name` is deliberately not passed.

    The names are taxonomy labels invented during pool generation. Given as a
    prefix, most bodies echoed them verbatim, so two linked notes sharing one
    would be an artifact of how the corpus was made, not the kind of
    relatedness real notes have -- and a rare exact phrase like that would
    dominate the lexical retrieval scores. The phrasings are natural language
    and are what should be shared. The gate matches anchors, never names.
    """
    header = (CONCEPT_BLOCK_SINGULAR if len(concepts) == 1
              else CONCEPT_BLOCK_PLURAL.format(n=len(concepts)))
    lines = [f"- {'; '.join(concept_phrasings(c))}" for c in concepts]
    return header + "\n" + "\n".join(lines)


def build_prompt(node: NodeRecord, community_topic: str, concepts: list[dict]) -> str:
    """A MOC is prompted on its topic; every other note on its title within
    its topic, plus its concept block when it has concepts. A note's body
    containing its own title's words is not a leak -- the leak check only
    tests other notes' titles."""
    if node.is_moc:
        parts = [BASE_INSTRUCTION, ROLE_APPENDIX["MOC"].format(topic=community_topic)]
    else:
        parts = [
            BASE_INSTRUCTION,
            PLAIN_GROUNDING.format(community_topic=community_topic, title=node.title),
            ROLE_APPENDIX[node.role_type].format(topic=node.title),
        ]
    if concepts:
        parts.append(build_concept_block(concepts))
    return "\n\n".join(parts)


def compile_title_patterns(titles: dict[int, str]) -> dict[int, re.Pattern]:
    """Whole-phrase, word-boundary, case-insensitive pattern per title."""
    return {nid: re.compile(r"(?<!\w)" + re.escape(title.lower()) + r"(?!\w)") for nid, title in titles.items()}


def match_concept(concept: dict, body_stems: frozenset[str]) -> list[dict]:
    """Every anchor term of `concept` that is present in the body, in
    anchors_high-then-anchors_low order. A term is present iff all of its
    content stems appear in the stemmed body.

    The stems are reported alongside each match because stopword removal can
    collapse a term to a single common stem (e.g. "not wrong" -> {wrong}), and
    a concept satisfied only by a 1-stem generic word is much weaker evidence
    of a shared idea than one satisfied by a distinctive phrase.
    """
    matched = []
    for term in concept_anchor_terms(concept):
        stems = frozenset(text_pipeline.process(term))
        if stems and stems <= body_stems:
            matched.append({"term": term, "stems": sorted(stems), "n_stems": len(stems)})
    return matched


@dataclass
class GateResult:
    ok: bool
    violations: list[str]
    word_count: int
    wordpiece_count: int
    concept_matches: list[dict]

    @property
    def missing_concepts(self) -> list[str]:
        return [m["concept_id"] for m in self.concept_matches if not m["satisfied"]]


def passes_gate(
    body: str,
    other_patterns: dict[int, re.Pattern],
    min_words: int,
    concepts: list[dict],
) -> GateResult:
    """`other_patterns` must exclude the note's own title."""
    violations: list[str] = []
    words = body.split()
    if not body.strip() or len(words) < min_words:
        violations.append("empty_or_short")

    lowered = body.lower()
    if any(p.search(lowered) for p in other_patterns.values()):
        violations.append("title_leak")

    wp = wordpieces.count_wordpieces(body)
    if wp >= wordpieces.max_wordpieces():
        violations.append("too_long_wordpieces")

    body_stems = frozenset(text_pipeline.process(body))
    concept_matches = []
    for c in sorted(concepts, key=lambda c: c["concept_id"]):
        matched = match_concept(c, body_stems)
        concept_matches.append({
            "concept_id": c["concept_id"],
            "name": c["name"],
            "satisfied": bool(matched),
            "matched_anchors": matched,
        })
        if not matched:
            violations.append(f"concept_missing:{c['concept_id']}")

    return GateResult(
        ok=not violations,
        violations=violations,
        word_count=len(words),
        wordpiece_count=wp,
        concept_matches=concept_matches,
    )


def score_attempt(word_count: int, violations: list[str]) -> tuple[int, int]:
    """Lexicographic: fewest gate violations wins, ties broken by closeness
    to the 90-150 word target range. Because it counts violations, an
    attempt that covers more concepts automatically wins."""
    lo, hi = TARGET_WORD_RANGE
    if word_count < lo:
        dist = lo - word_count
    elif word_count > hi:
        dist = word_count - hi
    else:
        dist = 0
    return (len(violations), dist)


@dataclass
class Attempt:
    body: str
    seed: int
    gate: GateResult


def fallback_attempt(attempts: list[Attempt]) -> Attempt | None:
    """The attempt a note that never passed keeps: fewest gate violations,
    then closest to the word target (score_attempt) -- but never one over
    MiniLM's word-piece limit. score_attempt counts too_long_wordpieces as
    one violation like any other, so without this an over-long body could tie
    with one missing a concept; an over-long body is truncated at embedding
    time, so it is excluded outright. None if every attempt is over the limit.
    """
    admissible = [a for a in attempts if "too_long_wordpieces" not in a.gate.violations]
    if not admissible:
        return None
    return min(admissible, key=lambda a: score_attempt(a.gate.word_count, a.gate.violations))


def generate_note_body(
    client: ollama.Client,
    prompt: str,
    other_patterns: dict[int, re.Pattern],
    cfg: Config,
    concepts: list[dict],
    on_attempt: Callable[[int, int, GateResult], None] | None = None,
) -> dict:
    """One note's whole schedule for `prompt` (build_prompt's output), gated
    on `concepts` as the note sees them. Returns a JSON-serializable record:
    the kept body (None if no attempt may be kept), whether it passed, which
    attempt and seed it came from, and every attempt's gate outcome."""
    attempts: list[Attempt] = []
    for i in range(MAX_ATTEMPTS):
        seed = cfg.seed + i
        body = call_ollama(client, prompt, cfg, seed)
        gate = passes_gate(body, other_patterns, cfg.min_words, concepts)
        attempts.append(Attempt(body, seed, gate))
        if on_attempt is not None:
            on_attempt(i + 1, seed, gate)
        if gate.ok:
            break

    passed = attempts[-1].gate.ok
    if passed:
        kept = attempts[-1]
    else:
        kept = fallback_attempt(attempts[:FIRST_ATTEMPTS]) or fallback_attempt(attempts)
    kept_index = next((i for i, a in enumerate(attempts) if a is kept), None)
    return {
        "body": kept.body if kept else None,
        "passed": passed,
        "kept_attempt": kept_index + 1 if kept_index is not None else None,
        "kept_seed": kept.seed if kept else None,
        "per_attempt": [
            {"attempt": n, "seed": a.seed, "word_count": a.gate.word_count,
             "wordpiece_count": a.gate.wordpiece_count, "violations": a.gate.violations}
            for n, a in enumerate(attempts, start=1)
        ],
    }
