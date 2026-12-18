# Runtime check: PyTorch vs. ONNX/WASM, fp32 vs. int8

The evaluation computes MiniLM (`all-MiniLM-L6-v2`) embeddings with sentence-transformers
(PyTorch, fp32, CPU). The plugin computes them with Transformers.js (ONNX, WASM), which loads
int8-quantised weights by default. This check compared three setups on identical input text
from a separate development set of 120 synthetic notes, with each note ranking the other 119:

- **Path A:** PyTorch fp32, as in the evaluation
- **Path B:** Transformers.js int8, the library default
- **Path C:** Transformers.js fp32, as in the plugin

| compared with Path A | Path C (fp32) | Path B (int8) |
|---|---|---|
| cosine, mean (lowest) | > 0.999999 | 0.9928 (0.9858) |
| queries whose top 5 differs | 0 | 43 (36%) |
| queries whose first result differs | 0 | 12 |
| queries with an identical top 10 | 120 | 50 |
| model size | 90.4 MB | 23.0 MB |
| time per note | 80.5 ms | 53.6 ms |

All of the difference comes from int8 quantisation, so the plugin loads the fp32 weights.

- `runtime_equivalence.json`: Path A vs. Path B
- `runtime_equivalence_quantisation.json`: A vs. C, C vs. B and A vs. B, plus model sizes and timing
