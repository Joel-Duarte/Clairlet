"""Phase 7 local GPU time and peak VRAM accounting ledger with hard 6.0 GPU-hour cap."""

from __future__ import annotations

import datetime as dt
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DEFAULT_LEDGER_PATH = Path("artifacts/phase7_gpu_ledger.json")
DEFAULT_GPU_HOUR_BUDGET = 6.0
PHASE8_LEDGER_PATH = Path("artifacts/phase8_gpu_ledger.json")
PHASE8_GPU_HOUR_BUDGET = 8.0
PHASE10_LEDGER_PATH = Path("artifacts/phase10_gpu_ledger.json")
PHASE10_GPU_HOUR_BUDGET = 2.0
PHASE11_LEDGER_PATH = Path("artifacts/phase11_gpu_ledger.json")
PHASE11_GPU_HOUR_BUDGET = 6.0
PHASE12_LEDGER_PATH = Path("artifacts/phase12_gpu_ledger.json")
PHASE12_GPU_HOUR_BUDGET = 4.0
PHASE13_LEDGER_PATH = Path("artifacts/phase13_gpu_ledger.json")
PHASE13_GPU_HOUR_BUDGET = 2.0


def _load_ledger(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "budget_gpu_hours": DEFAULT_GPU_HOUR_BUDGET,
        "total_wall_s": 0.0,
        "total_gpu_hours": 0.0,
        "jobs": [],
    }


def read_gpu_ledger_summary(path: Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    """Return current cumulative GPU usage and remaining budget."""
    data = _load_ledger(path)
    total_h = float(data.get("total_gpu_hours", 0.0))
    budget_h = float(data.get("budget_gpu_hours", DEFAULT_GPU_HOUR_BUDGET))
    return {
        "ledger_path": str(path),
        "job_count": len(data.get("jobs", [])),
        "total_wall_s": round(float(data.get("total_wall_s", 0.0)), 2),
        "total_gpu_hours": round(total_h, 4),
        "budget_gpu_hours": budget_h,
        "remaining_gpu_hours": round(max(0.0, budget_h - total_h), 4),
    }


class Phase7GpuLedger:
    """Context manager recording timed local GPU jobs and enforcing the Phase 7 GPU-hour ceiling."""

    def __init__(
        self,
        job_name: str,
        *,
        ledger_path: Path = DEFAULT_LEDGER_PATH,
        backend: str = "reference",
        output_path: str | None = None,
        budget_gpu_hours: float = DEFAULT_GPU_HOUR_BUDGET,
        notes: str | None = None,
    ) -> None:
        self.job_name = job_name
        self.ledger_path = Path(ledger_path)
        self.backend = backend
        self.output_path = output_path
        self.budget_gpu_hours = budget_gpu_hours
        self.notes = notes
        self._start_ts: str | None = None
        self._t0: float = 0.0

    @contextmanager
    def track(self) -> Iterator[dict[str, Any]]:
        data = _load_ledger(self.ledger_path)
        current_h = float(data.get("total_gpu_hours", 0.0))
        if current_h >= self.budget_gpu_hours:
            raise RuntimeError(
                f"Phase 7 GPU budget reached ({current_h:.4f} >= {self.budget_gpu_hours:.2f} h). Refusing to launch {self.job_name}."
            )
        try:
            import torch

            has_cuda = torch.cuda.is_available()
        except ImportError:
            torch = None  # type: ignore[assignment]
            has_cuda = False

        if has_cuda and torch is not None:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        self._start_ts = dt.datetime.now(dt.timezone.utc).isoformat()
        self._t0 = time.perf_counter()
        meta: dict[str, Any] = {"status": "running"}
        try:
            yield meta
            meta["status"] = "completed"
        except Exception as exc:
            meta["status"] = f"failed:{type(exc).__name__}"
            raise
        finally:
            if has_cuda and torch is not None:
                torch.cuda.synchronize()
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
            else:
                peak_mb = 0.0
            wall_s = round(time.perf_counter() - self._t0, 3)
            end_ts = dt.datetime.now(dt.timezone.utc).isoformat()

            fresh = _load_ledger(self.ledger_path)
            fresh["budget_gpu_hours"] = self.budget_gpu_hours
            entry = {
                "job_name": self.job_name,
                "status": meta["status"],
                "backend": self.backend,
                "started_at": self._start_ts,
                "ended_at": end_ts,
                "wall_s": wall_s,
                "gpu_hours": round(wall_s / 3600.0, 5),
                "peak_vram_mb": peak_mb,
                "output_path": self.output_path,
                **({"notes": self.notes} if self.notes else {}),
                **({"extra": meta["extra"]} if "extra" in meta else {}),
            }
            fresh["jobs"].append(entry)
            total_s = sum(float(j["wall_s"]) for j in fresh["jobs"])
            fresh["total_wall_s"] = round(total_s, 3)
            fresh["total_gpu_hours"] = round(total_s / 3600.0, 5)
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self.ledger_path.write_text(json.dumps(fresh, indent=2), encoding="utf-8")


class Phase8GpuLedger(Phase7GpuLedger):
    """GPU time and peak VRAM ledger defaulting to artifacts/phase8_gpu_ledger.json and 8.0h cap."""

    def __init__(
        self,
        job_name: str,
        *,
        ledger_path: Path = PHASE8_LEDGER_PATH,
        backend: str = "reference",
        output_path: str | None = None,
        budget_gpu_hours: float = PHASE8_GPU_HOUR_BUDGET,
        notes: str | None = None,
    ) -> None:
        super().__init__(
            job_name,
            ledger_path=ledger_path,
            backend=backend,
            output_path=output_path,
            budget_gpu_hours=budget_gpu_hours,
            notes=notes,
        )


class Phase10GpuLedger(Phase7GpuLedger):
    """GPU time and peak VRAM ledger defaulting to artifacts/phase10_gpu_ledger.json and 2.0h cap."""

    def __init__(
        self,
        job_name: str,
        *,
        ledger_path: Path = PHASE10_LEDGER_PATH,
        backend: str = "sdpa",
        output_path: str | None = None,
        budget_gpu_hours: float = PHASE10_GPU_HOUR_BUDGET,
        notes: str | None = None,
    ) -> None:
        super().__init__(
            job_name,
            ledger_path=ledger_path,
            backend=backend,
            output_path=output_path,
            budget_gpu_hours=budget_gpu_hours,
            notes=notes,
        )


class Phase11GpuLedger(Phase7GpuLedger):
    """GPU time and peak VRAM ledger defaulting to artifacts/phase11_gpu_ledger.json and 6.0h cap."""

    def __init__(
        self,
        job_name: str,
        *,
        ledger_path: Path = PHASE11_LEDGER_PATH,
        backend: str = "sdpa",
        output_path: str | None = None,
        budget_gpu_hours: float = PHASE11_GPU_HOUR_BUDGET,
        notes: str | None = None,
    ) -> None:
        super().__init__(
            job_name,
            ledger_path=ledger_path,
            backend=backend,
            output_path=output_path,
            budget_gpu_hours=budget_gpu_hours,
            notes=notes,
        )


class Phase12GpuLedger(Phase7GpuLedger):
    """GPU time and peak VRAM ledger defaulting to artifacts/phase12_gpu_ledger.json and 4.0h cap."""

    def __init__(
        self,
        job_name: str,
        *,
        ledger_path: Path = PHASE12_LEDGER_PATH,
        backend: str = "reference_sdpa",
        output_path: str | None = None,
        budget_gpu_hours: float = PHASE12_GPU_HOUR_BUDGET,
        notes: str | None = None,
    ) -> None:
        super().__init__(
            job_name,
            ledger_path=ledger_path,
            backend=backend,
            output_path=output_path,
            budget_gpu_hours=budget_gpu_hours,
            notes=notes,
        )


class Phase13GpuLedger(Phase7GpuLedger):
    """GPU time and peak VRAM ledger defaulting to artifacts/phase13_gpu_ledger.json and 2.0h cap."""

    def __init__(
        self,
        job_name: str,
        *,
        ledger_path: Path = PHASE13_LEDGER_PATH,
        backend: str = "reference_sdpa_text_only",
        output_path: str | None = None,
        budget_gpu_hours: float = PHASE13_GPU_HOUR_BUDGET,
        notes: str | None = None,
    ) -> None:
        super().__init__(
            job_name,
            ledger_path=ledger_path,
            backend=backend,
            output_path=output_path,
            budget_gpu_hours=budget_gpu_hours,
            notes=notes,
        )
