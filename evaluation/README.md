# Evaluation pipeline

A synthetic 120-note vault with a known link graph, written by a local LLM (qwen3:14b through
Ollama) in two wording modes, and a retrieval evaluation of BM25, MiniLM and their reciprocal
rank fusion on each. It is independent of the plugin.

Environment: conda env `thesis`, Python 3.11 — [`requirements.txt`](requirements.txt) lists
the direct imports, [`environment.yml`](environment.yml) the full environment. Run every
script from the repo root as `conda run --no-capture-output -n thesis python evaluation/<script>`.
Steps 2, 4 and 5 need `ollama serve` with `qwen3:14b` pulled (step 2 only if a topic is short).
The notes were generated with model digest `bdbd181c33f2` and the Ollama Python client 0.6.2;
the Ollama server version was not recorded.

## Run order

| step | command | writes (under `evaluation/output/`) |
|---|---|---|
| 0 | `gen_concepts.py` — not rerun: the concept pool is a fixed input | `concepts.json` |
| 1 | `build_graph.py` | `graph.json`, `stats.json`, `graph.png` |
| 2 | `topup_concepts.py` | `concepts_pool.json`, `supply_report.json` |
| 3 | `assign_concepts.py` | `edge_concepts.json` |
| 4 | `generate_vault.py --wording different` | `different_wording/`: notes, ground truth, reports, notes sample |
| 5 | `generate_vault.py --wording same` | `same_wording/`: notes, ground truth, reports |
| 6 | `retrieval_harness.py` (both variants; `--wording` for one) | `results.json`, `results.md` in each variant folder |

Steps 1-3 are exact: rerunning them gives byte-identical files. Step 2 would call the LLM
only for a topic short of its demand, which the current graph has none of. Steps 4-5 are
exact up to the text the LLM returns: prompts, seeds and sampling parameters are fixed, but
the text is only reproducible on the same model, runtime and hardware. Step 6 is exact given
the notes.

## Scripts

- `build_graph.py` — builds the graph (SBM links inside each topic, one MOC per topic, roles, titles) and writes it with its statistics and a drawing.
- `gen_concepts.py` — generated the round-0 concept pool: per topic, sub-areas and concepts, each with two wordings (vocab_high, vocab_low) and their anchor terms.
- `concept_pool.py` — library: the rule for a usable concept (a unique anchor stem within its topic) and monotone admission of new concepts.
- `topup_concepts.py` — re-offers concepts excluded as `trap_stem` to the admission rule, then tops up any topic below its demand (up to 3 rounds).
- `assign_concepts.py` — gives each intra link one usable concept (never reused within a topic) and each of its two notes one side of it.
- `generate_vault.py` — prompts, gates and writes all 120 notes of one wording mode, with the ground truth and the generation report.
- `retrieval_harness.py` — ranks every note's candidates with BM25, MiniLM and RRF and scores them against the intra links.
- `vaultgen/` — the generator's modules: `config` (parameters, topics), `graph` (structure), `roles`, `vocab` (titles), `schema` (records, graph.json), `prose` (prompt, gate, attempt schedule), `ollama_client`, `text_pipeline` (the one tokenizer/stemmer), `wordpieces` (MiniLM word-piece count), `outputs` (notes, stats, drawing).
- `runtime_equivalence/` — results of comparing the harness's MiniLM (PyTorch fp32) with the plugin's (ONNX/WASM, int8 and fp32) (see its [README](runtime_equivalence/README.md)).

## Output files

Shared by both variants (`evaluation/output/`):

- `graph.json` — the graph: every note (topic, title, role, MOC flag, degree, neighbours; no body) and every link with its type (`intra` scored, `moc_hub` not).
- `stats.json` — graph statistics: degrees, modularity, links per topic, concepts per note, notes without an intra link, roles.
- `graph.png` — drawing of the graph, MOCs outlined.
- `concepts.json` — the round-0 concepts from `gen_concepts.py`, with its validation report; a fixed input.
- `concepts_pool.json` — every concept ever generated (round 0 and top-ups), each marked usable or with its `excluded_reason`; re-offered concepts carry `previous_excluded_reason` and `readmitted_round`.
- `supply_report.json` — demand (intra links) and usable supply per topic, the readmission outcome, and the history of LLM top-up calls with their seeds.
- `edge_concepts.json` — the concept on every intra link, which note got which side, and the hash of the graph it was assigned on.

Per variant (`evaluation/output/different_wording/` and `evaluation/output/same_wording/`):

- `notes/*.md` — the 120 notes: YAML frontmatter (role, topic, node id) and the body; the title is the filename.
- `ground_truth.json` — the graph with each note's body, the concept on every intra link (and, in `different_wording`, which note got which side), and the generation log.
- `generation_report.json` — per note: the exact prompt, the concepts as the note saw them, every attempt's seed and gate outcome, the kept body; plus the corpus metrics.
- `generation_report.md` — the same, readable: corpus metrics, per-topic table, per-note table, every note with its concepts and body.
- `results.json` — retrieval results with every parameter and the per-query values the main intervals are computed from (the overlap-group intervals resample links and are recomputed by rerunning the harness).
- `results.md` — the results tables, generated from `results.json`.
- `notes_sample.md` — `different_wording` only: 10 notes drawn at random (seed 42) and the 3 notes with the most concepts, each with its concepts and body.

`evaluation/.cache/` (ignored) holds generation checkpoints while a run is in progress.
