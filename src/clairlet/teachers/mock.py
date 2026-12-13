"""Deterministic offline mock teacher for end-to-end verification and calibration testing."""

from __future__ import annotations

import hashlib
import random
import time
from typing import Any

from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldType,
    TeacherFieldPrediction,
    TeacherRun,
    ValueStatus,
)
from clairlet.teachers.base import BaseTeacher, TeacherSpec, compute_request_hash


class MockTeacher(BaseTeacher):
    """Offline mock teacher producing realistic predictions, confidence scores, and controlled errors."""

    def __init__(self, seed: int = 42, error_rate: float = 0.12) -> None:
        self.seed = seed
        self.error_rate = error_rate
        self.spec = TeacherSpec(
            name="mock",
            model_id="clairlet/mock-teacher-v1",
            revision="local",
            backend="mock_offline",
            quantization=None,
            is_paid_api=False,
        )

    def dry_run_estimate(self, records: list[CanonicalRecord]) -> dict[str, Any]:
        return {
            "teacher": self.spec.name,
            "model_id": self.spec.model_id,
            "records": len(records),
            "estimated_cost_usd": 0.0,
            "estimated_vram_mb": 0.0,
            "ready": True,
        }

    def predict(self, record: CanonicalRecord, *, dry_run: bool = False) -> TeacherRun:
        t0 = time.perf_counter()
        req_hash = compute_request_hash(record, self.spec)
        rng = random.Random(int(hashlib.sha256(f"{self.seed}:{req_hash}".encode()).hexdigest()[:12], 16))
        labels = record.effective_labels()
        preds: dict[str, TeacherFieldPrediction] = {}

        for fname, fspec in record.fields.items():
            lbl = labels.get(fname)
            if fspec.type in {FieldType.ESTIMATE, FieldType.FORECAST}:
                preds[fname] = TeacherFieldPrediction(
                    value=None,
                    status=ValueStatus.UNSUPPORTED,
                    confidence=None,
                    p_null=None,
                )
                continue

            if lbl is None:
                preds[fname] = TeacherFieldPrediction(
                    value=None,
                    status=ValueStatus.MISSING,
                    confidence=0.80,
                    p_null=0.85,
                )
                continue

            corrupt = rng.random() < self.error_rate
            is_null = lbl.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or lbl.value is None

            if not corrupt:
                conf = round(rng.uniform(0.84, 0.99), 4)
                p_null = round(rng.uniform(0.85, 0.98) if is_null else rng.uniform(0.01, 0.12), 4)
                preds[fname] = TeacherFieldPrediction(
                    value=lbl.value,
                    status=lbl.status,
                    confidence=conf,
                    p_null=p_null,
                    evidence_spans=lbl.evidence_spans,
                    normalized_value=lbl.normalized_value,
                )
            else:
                # Realistic failure modes: false null, wrong number, or distractor swap
                conf = round(rng.uniform(0.42, 0.88), 4)
                if not is_null and fspec.type in {FieldType.NUMBER, FieldType.COMPUTE, FieldType.DURATION}:
                    bad_val = (float(lbl.value) + 17.5) if isinstance(lbl.value, (int, float)) else 0.0
                    preds[fname] = TeacherFieldPrediction(
                        value=bad_val,
                        status=ValueStatus.PRESENT,
                        confidence=conf,
                        p_null=0.08,
                    )
                elif not is_null and fspec.type == FieldType.BOOLEAN and isinstance(lbl.value, bool):
                    preds[fname] = TeacherFieldPrediction(
                        value=not lbl.value,
                        status=ValueStatus.PRESENT,
                        confidence=conf,
                        p_null=0.05,
                    )
                else:
                    preds[fname] = TeacherFieldPrediction(
                        value=None,
                        status=ValueStatus.EXPLICIT_NULL,
                        confidence=conf,
                        p_null=0.72,
                    )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        in_tok = max(32, len(record.document_text) // 4 + len(record.fields) * 18)
        out_tok = max(8, len(record.fields) * 12)
        return TeacherRun(
            run_id=f"run_{self.spec.name}_{req_hash[:12]}",
            teacher_name=self.spec.name,
            teacher_model_id=self.spec.model_id,
            teacher_revision=self.spec.revision,
            backend=self.spec.backend,
            quantization=self.spec.quantization,
            request_hash=req_hash,
            latency_ms=elapsed_ms,
            peak_vram_mb=0.0,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=0.0,
            predictions=preds,
            raw_response={"mode": "mock", "dry_run": dry_run, "fields": len(preds)},
        )
