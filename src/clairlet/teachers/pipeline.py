"""Resumable, concurrent, budget-aware disk-cached teacher annotation pipeline."""

from __future__ import annotations

import concurrent.futures
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel

from clairlet.schemas.canonical import CanonicalRecord, TeacherRun
from clairlet.teachers.base import BaseTeacher, compute_request_hash
from clairlet.teachers.neuron_budget import DailyNeuronBudgetExhausted


class AnnotationSummary(BaseModel):
    teacher_name: str
    total_considered: int
    executed_new: int
    resumed_from_cache: int
    already_attached: int
    errors: int
    stopped_for_daily_budget: bool = False
    dry_run: bool


class AnnotationPipeline:
    """Executes teacher predictions with persistent request-hash caching, concurrency, and graceful budget stops."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir / "teacher_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, teacher_name: str, req_hash: str) -> Path:
        return self.cache_dir / teacher_name / f"{req_hash}.json"

    def _load_cached(self, teacher_name: str, req_hash: str) -> TeacherRun | None:
        p = self._cache_path(teacher_name, req_hash)
        if not p.exists():
            return None
        return TeacherRun.model_validate_json(p.read_text(encoding="utf-8"))

    def _save_cached(self, teacher_name: str, req_hash: str, run: TeacherRun) -> None:
        p = self._cache_path(teacher_name, req_hash)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".cache_", suffix=".json", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(run.model_dump_json())
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def annotate(
        self,
        records: list[CanonicalRecord],
        teacher: BaseTeacher,
        *,
        limit: int | None = None,
        dry_run: bool = False,
        concurrency: int = 1,
    ) -> AnnotationSummary:
        target = records[:limit] if limit is not None else records
        executed_new = 0
        resumed = 0
        already_attached = 0
        errors = 0
        stopped_budget = False

        pending: list[tuple[CanonicalRecord, str]] = []
        for rec in target:
            req_hash = compute_request_hash(rec, teacher.spec)
            if any(r.request_hash == req_hash and r.error is None for r in rec.teacher_runs):
                already_attached += 1
                continue
            if not dry_run:
                cached = self._load_cached(teacher.spec.name, req_hash)
                if cached is not None and cached.error is None:
                    rec.append_teacher_run(cached)
                    resumed += 1
                    continue
            pending.append((rec, req_hash))

        if concurrency <= 1 or dry_run or len(pending) <= 1:
            for rec, req_hash in pending:
                try:
                    run = teacher.predict(rec, dry_run=dry_run)
                except DailyNeuronBudgetExhausted:
                    stopped_budget = True
                    break
                if run.error is not None:
                    errors += 1
                if not dry_run and run.error is None:
                    self._save_cached(teacher.spec.name, req_hash, run)
                    rec.append_teacher_run(run)
                elif not dry_run and run.error is not None:
                    rec.append_teacher_run(run)
                executed_new += 1
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                for i in range(0, len(pending), concurrency):
                    chunk = pending[i : i + concurrency]
                    futures = {
                        pool.submit(teacher.predict, rec, dry_run=False): (rec, req_hash)
                        for rec, req_hash in chunk
                    }
                    for fut in concurrent.futures.as_completed(futures):
                        rec, req_hash = futures[fut]
                        try:
                            run = fut.result()
                        except DailyNeuronBudgetExhausted:
                            stopped_budget = True
                            continue
                        if run.error is not None:
                            errors += 1
                        else:
                            self._save_cached(teacher.spec.name, req_hash, run)
                        rec.append_teacher_run(run)
                        executed_new += 1
                    if stopped_budget:
                        break

        return AnnotationSummary(
            teacher_name=teacher.spec.name,
            total_considered=len(target),
            executed_new=executed_new,
            resumed_from_cache=resumed,
            already_attached=already_attached,
            errors=errors,
            stopped_for_daily_budget=stopped_budget,
            dry_run=dry_run,
        )
