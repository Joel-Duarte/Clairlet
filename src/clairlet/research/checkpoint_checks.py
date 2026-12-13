"""Effective LoRA update geometry and checkpoint compatibility checks.

Selectively integrated from Clairlet-Surgery (`research/surgery/weight_inspection/inspect.py`
and `research/surgery/checkpoint_drift.py`, commit `0a44005`).
"""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np


class LoRAAdapterReader:
    """Lazy reader for uniform-scale PEFT LoRA adapters via safetensors."""

    def __init__(self, directory: Path, stack: ExitStack) -> None:
        from safetensors import safe_open

        self.directory = Path(directory)
        self.config = json.loads((self.directory / "adapter_config.json").read_text(encoding="utf-8"))
        c = self.config
        if c.get("peft_type") != "LORA" or c.get("bias", "none") != "none":
            raise ValueError("Requires ordinary uniform-scale PEFT LoRA adapter")
        for unsupported in (
            "use_dora",
            "use_rslora",
            "fan_in_fan_out",
            "modules_to_save",
            "rank_pattern",
            "alpha_pattern",
            "lora_bias",
        ):
            if c.get(unsupported):
                raise ValueError(f"Unsupported LoRA option enabled: {unsupported}")

        self.file = stack.enter_context(safe_open(self.directory / "adapter_model.safetensors", framework="np"))
        suffix = ".lora_A.weight"
        self.names = {k.removesuffix(suffix) for k in self.file.keys() if k.endswith(suffix)}
        expected = {f"{n}.lora_{side}.weight" for n in self.names for side in "AB"}
        if expected != set(self.file.keys()):
            raise ValueError("Unpaired or unsupported tensors in adapter_model.safetensors")

    def scaled_factors(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        a = self.file.get_tensor(f"{name}.lora_A.weight")
        b = self.file.get_tensor(f"{name}.lora_B.weight")
        rank = int(self.config["r"])
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"Rank mismatch in {name}: expected {rank}, got A={a.shape}, B={b.shape}")
        scale = float(self.config["lora_alpha"]) / rank
        return (scale * b).astype(np.float64), a.astype(np.float64)


def _delta_frobenius_inner(b1: np.ndarray, a1: np.ndarray, b2: np.ndarray, a2: np.ndarray) -> float:
    return float(np.sum((b1.T @ b2) * (a1 @ a2.T)))


def compare_lora_adapters(ref_dir: Path, cand_dir: Path) -> dict[str, Any]:
    """Compare two LoRA adapters in effective ΔW = (alpha/r) B @ A space without loading a backbone."""
    with ExitStack() as stack:
        ref = LoRAAdapterReader(ref_dir, stack)
        cand = LoRAAdapterReader(cand_dir, stack)
        if ref.names != cand.names:
            raise ValueError("LoRA target module sets do not match")

        modules: dict[str, dict[str, Any]] = {}
        for name in sorted(ref.names):
            b1, a1 = ref.scaled_factors(name)
            b2, a2 = cand.scaled_factors(name)
            aa = _delta_frobenius_inner(b1, a1, b1, a1)
            bb = _delta_frobenius_inner(b2, a2, b2, a2)
            ab = _delta_frobenius_inner(b1, a1, b2, a2)
            denom = (aa * bb) ** 0.5
            modules[name] = {
                "reference_norm": float(aa**0.5),
                "candidate_norm": float(bb**0.5),
                "cosine": float(ab / denom) if denom > 0 else None,
                "difference_norm": float(max(0.0, aa + bb - 2.0 * ab) ** 0.5),
            }

    total_ref = float(sum(m["reference_norm"] ** 2 for m in modules.values()) ** 0.5)
    total_cand = float(sum(m["candidate_norm"] ** 2 for m in modules.values()) ** 0.5)
    total_diff = float(sum(m["difference_norm"] ** 2 for m in modules.values()) ** 0.5)
    cosines = [m["cosine"] for m in modules.values() if m["cosine"] is not None]
    top_drift = sorted(modules, key=lambda n: modules[n]["difference_norm"], reverse=True)[:5]

    return {
        "reference": str(ref_dir),
        "candidate": str(cand_dir),
        "module_count": len(modules),
        "reference_total_norm": total_ref,
        "candidate_total_norm": total_cand,
        "difference_total_norm": total_diff,
        "median_cosine": float(np.median(cosines)) if cosines else None,
        "largest_drift_modules": top_drift,
        "modules": modules,
    }


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint_sha256_manifest(checkpoint_dir: Path) -> dict[str, dict[str, Any]]:
    """Record byte size and SHA-256 digests for standard files inside a checkpoint directory."""
    rel_paths = [
        "config.json",
        "calibration.json",
        "clairlet_head.pt",
        "adapter_config.json",
        "adapter_model.safetensors",
        "lora_adapter/adapter_config.json",
        "lora_adapter/adapter_model.safetensors",
    ]
    manifest: dict[str, dict[str, Any]] = {}
    root = Path(checkpoint_dir)
    for rel in rel_paths:
        p = root / rel
        if p.exists():
            manifest[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    return manifest
