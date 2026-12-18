"""Ollama preflight (reachability + model pulled, hard fail), GPU-engagement
check (warn-only by default), and the generation call.

API shapes verified against the installed `ollama` 0.6.2 client:
Client.list() -> ListResponse(models=[Model(model=..., size=..., ...)]),
Client.ps() -> ProcessResponse(models=[Model(model=..., size=..., size_vram=...)]),
Client.generate(..., think=False, options={...}) -> GenerateResponse(response=..., thinking=None).
`think=False` alone fully suppresses the Qwen3 reasoning block: `thinking` is
None and `response` is clean prose with no leaked <think> tags.
"""

import httpx
import ollama

from .config import Config


def preflight_check(model: str, client: ollama.Client) -> None:
    """Hard-fail if the server is unreachable or the model isn't pulled."""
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


def gpu_engagement_check(client: ollama.Client, model: str, mode: str, threshold: float) -> dict:
    """A warmup call forces the model to load, then `ps()` reports VRAM
    residency. Warn-only by default: GPU offload affects wall-clock speed,
    not correctness. `vram_fraction` is always returned so it can be logged
    in the generation report."""
    if mode == "skip":
        return {"vram_fraction": None, "note": "gpu check skipped"}

    client.generate(
        model=model,
        prompt="/no_think Reply with the single word OK.",
        think=False,
        options={"num_predict": 8},
    )
    ps = client.ps()
    entry = next((m for m in ps.models if m.model == model), None)

    if entry is None or not entry.size:
        info = {"vram_fraction": None, "note": "model not resident after warmup"}
    else:
        frac = (entry.size_vram or 0) / entry.size
        info = {"vram_fraction": frac, "size": entry.size, "size_vram": entry.size_vram}

    frac = info.get("vram_fraction")
    if frac is not None and frac < threshold:
        msg = f"GPU engagement low: {frac:.0%} resident in VRAM (threshold {threshold:.0%})."
        if mode == "hard-fail":
            raise SystemExit(msg)
        print(f"WARNING: {msg}")
    return info


def call_ollama(client: ollama.Client, prompt: str, cfg: Config, seed: int) -> str:
    """One generation. think=False suppresses the Qwen3 reasoning block; the
    script writes the frontmatter, the model writes only the paragraph body.
    The seed is per attempt (see prose.attempt_seeds), every other sampling
    parameter comes from cfg."""
    resp = client.generate(
        model=cfg.model,
        prompt=prompt,
        think=False,
        options={
            "seed": seed,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "presence_penalty": cfg.presence_penalty,
            "num_predict": cfg.num_predict,
        },
    )
    return (resp.response or "").strip()
