"""Configuration for the synthetic vault generator.

A note's title is its filename and is not part of the body. The generation
gate rejects any body that contains another note's title.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    seed: int = 42
    # Links are drawn only inside a topic: p_out is 0, so the graph has no
    # links between topics.
    p_in: float = 0.15
    p_out: float = 0.0
    n_communities: int = 6
    community_size: int = 20
    resource_fraction: float = 0.30
    model: str = "qwen3:14b"
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    presence_penalty: float = 1.5
    # Sized generously for the 90-150 word target.
    num_predict: int = 350
    min_words: int = 60
    # The GPU-engagement check is warn-only by default: offload affects
    # wall-clock speed, not correctness.
    gpu_check_mode: str = "warn"
    min_gpu_vram_fraction: float = 0.9


# Community topics -- chosen to occupy different regions of vector space. The
# SBM graph itself is domain-agnostic; the near/far semantic structure comes
# from the prose, not from the graph.
COMMUNITY_TOPICS: dict[int, str] = {
    0: "Machine learning",
    1: "Systems / programming",
    2: "Philosophy / ideas",
    3: "Literature / film",
    4: "Climbing",
    5: "Personal / journaling",
}
