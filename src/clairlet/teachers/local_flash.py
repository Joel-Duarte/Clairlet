"""Local Clairic-flash teacher adapter (deprioritized on RTX 3060 12 GB in favor of Cloudflare free tier)."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

from clairlet.constants import TEACHER_MODELS
from clairlet.schemas.canonical import CanonicalRecord, TeacherRun
from clairlet.teachers.base import (
    BaseTeacher,
    TeacherSpec,
    build_clairic_payload,
    compute_request_hash,
)


def probe_gpu_vram() -> dict[str, Any]:
    """Query nvidia-smi without requiring PyTorch to be installed."""
    if not shutil.which("nvidia-smi"):
        return {"gpu_detected": False, "reason": "nvidia-smi not found"}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {
            "gpu_detected": True,
            "gpu_name": first[0].strip(),
            "vram_total_mb": int(first[1].strip()),
            "vram_free_mb": int(first[2].strip()),
        }
    except Exception as exc:
        return {"gpu_detected": False, "reason": str(exc)}


class LocalClairicFlashTeacher(BaseTeacher):
    """Local inference adapter for Cloudflare/clairic-flash (preserving ClairicHead)."""

    def __init__(self, quantized_id: str | None = None) -> None:
        meta = TEACHER_MODELS["local-flash"]
        self.quantized_candidate = quantized_id or str(meta["quantized_candidate"])
        self.spec = TeacherSpec(
            name="local-flash",
            model_id=str(meta["model_id"]),
            revision=str(meta["revision"]),
            backend="local_transformers_clairic",
            quantization="w4a16_autoround_or_bf16_offload",
            is_paid_api=False,
        )

    def dry_run_estimate(self, records: list[CanonicalRecord]) -> dict[str, Any]:
        gpu = probe_gpu_vram()
        # Verified figures from stuchapin/Clairic-Flash-W4A16-AutoRound@de2efcb23434:
        #   Disk size: 10.94 GB (BF16 linear_attn + embeddings + vision + 249 MB clair_head.safetensors)
        #   RTX 3090 measured: 11.1 GiB GPU weights, 14.2 GiB peak VRAM during inference.
        #   Local RTX 3060 has 12.0 GiB total (~10.5 GiB free) -> exceeds single-GPU VRAM.
        vram_total = gpu.get("vram_total_mb", 0)
        return {
            "teacher": self.spec.name,
            "upstream_model": self.spec.model_id,
            "upstream_revision": self.spec.revision,
            "quantized_candidate_with_head": self.quantized_candidate,
            "quantized_revision": "de2efcb23434b8e49a32398ac367275a38b797f6",
            "gguf_warning": "GGUF conversions (e.g. Xylolabs/clairic-flash-GGUF) omit clair_head.safetensors and are NOT full Clairic equivalents.",
            "records": len(records),
            "gpu": gpu,
            "verified_w4a16_disk_gb": 10.94,
            "verified_w4a16_gpu_weights_mib": 11366,
            "verified_w4a16_peak_vram_mib": 14541,
            "estimated_bf16_vram_mb": 20300,
            "estimated_w4a16_vram_mb": 14541,
            "fits_rtx3060_12gb_without_offload": vram_total >= 14541,
            "status": "Deprioritized on RTX 3060 12 GB in favor of Cloudflare Workers AI free tier (10,000 neurons/day).",
        }

    def predict(self, record: CanonicalRecord, *, dry_run: bool = True) -> TeacherRun:
        req_hash = compute_request_hash(record, self.spec)
        payload = build_clairic_payload(record, "clairic-flash")
        if dry_run:
            return TeacherRun(
                run_id=f"dryrun_{self.spec.name}_{req_hash[:12]}",
                teacher_name=self.spec.name,
                teacher_model_id=self.spec.model_id,
                teacher_revision=self.spec.revision,
                backend=self.spec.backend,
                quantization=self.spec.quantization,
                request_hash=req_hash,
                latency_ms=0.0,
                raw_response={"dry_run": True, "payload_preview": payload, "dry_run_info": self.dry_run_estimate([record])},
            )
        raise RuntimeError(
            "Local Clairic-Flash W4A16 requires ~11.1 GiB weights / ~14.2 GiB peak VRAM and is deprioritized on RTX 3060 12 GB. "
            "Use Cloudflare Workers AI hosted teachers (`cloudflare-27b` / `cloudflare-flash-9b`) under free-tier budget."
        )
