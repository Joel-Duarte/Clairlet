"""Confidence-only Nano + Flash cascade runtime for Clairlet.

Implements cooperative Nano-to-Flash correction without the unsuccessful frozen
seven-way Qwen verifier (preserved strictly as a negative research finding from
`research/surgery@83ff70b`, `docs/research/VERIFICATION_LOOP_RESULTS.md`).

Supported operating policies:
- `C0` (Nano only): zero-generation mmBERT-small native extraction + calibrated confidence.
- `C1` (Flash only): independent constrained parallel-slot extraction on Qwen3.5-0.8B.
- `C2` (Confidence-only cascade): Nano extracts all supported common-5 fields; fields
  whose calibrated confidence falls at or below a calibration-selected threshold (or
  invalid fields) are re-extracted independently by Flash up to `max_corrections` per request.
- `C2-typed` (Type-aware confidence cascade): per-type calibrated confidence cutoffs
  (plus optional Nano date preservation / Flash non-C5 container delegation).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from clairlet.preparation.system1_targets import (
    TargetAdmissionPolicy,
    collate_typed,
    compile_schema,
    compile_targets,
)
from clairlet.research.p11_calibration import (
    FieldCalibrationRecord,
    Phase11CalibrationParams,
    predict_obs_and_correct,
)
from clairlet.runtime.flash import (
    FLASH_COMMON_TYPES,
    FlashExtractor,
    match_flash_prediction,
)
from clairlet.runtime.system1 import _decode_scores_for_example, score_and_normalize
from clairlet.schemas.canonical import CanonicalRecord, ValueStatus

_STATUS_STR = {
    ValueStatus.PRESENT: "present",
    ValueStatus.EXPLICIT_NULL: "missing",
    ValueStatus.MISSING: "missing",
    ValueStatus.AMBIGUOUS: "ambiguous",
}


@dataclass
class CascadePolicy:
    """Calibration-locked confidence routing policy for Nano + Flash."""

    confidence_threshold: float = 0.3702
    per_type_thresholds: dict[str, float] = field(default_factory=dict)
    max_corrections_per_doc: int = 3
    flash_arm: str = "s2-boundary"
    flash_adapted: bool = True
    flash_date_route: str = "slot_iso"
    route_unsupported_to_flash: bool = False
    preserve_nano_dates: bool = False
    abstain_on_invalid_correction: bool = True

    def threshold_for(self, field_type: str) -> float:
        return float(self.per_type_thresholds.get(field_type, self.confidence_threshold))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CascadePolicy:
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


def select_calibration_quantile(scores: list[float], fraction: float) -> float:
    """Return the calibration quantile cutoff selecting approximately `fraction` lowest scores."""
    if not scores:
        return 0.0
    ordered = sorted(float(s) for s in scores)
    idx = min(len(ordered) - 1, max(0, int(fraction * len(ordered)) - 1))
    return ordered[idx]


def select_fields_for_correction(
    record: CanonicalRecord,
    nano_fields: dict[str, dict[str, Any]],
    policy: CascadePolicy,
) -> list[str]:
    """Deterministically select up to `max_corrections_per_doc` fields for Flash correction."""
    candidates: list[tuple[float, str]] = []
    for name, spec in record.fields.items():
        ftype = spec.type.value
        if ftype in FLASH_COMMON_TYPES:
            if policy.preserve_nano_dates and ftype == "date":
                continue
            row = nano_fields.get(name)
            if row is None:
                continue
            conf = float(row.get("confidence", 0.0))
            if not row.get("valid", False) or conf <= policy.threshold_for(ftype):
                candidates.append((conf, name))
        elif policy.route_unsupported_to_flash and ftype in {"list", "object"}:
            candidates.append((-1.0, name))

    candidates.sort(key=lambda item: (item[0], item[1]))
    return [name for _, name in candidates[: policy.max_corrections_per_doc]]


def extract_nano_single(
    model: Any,
    tokenizer: Any,
    params: Phase11CalibrationParams,
    record: CanonicalRecord,
    device: Any,
    *,
    max_doc_tokens: int = 1024,
) -> dict[str, Any]:
    """Run Nano (`System1ExtractorModel`) once on an unlabeled view with calibrated confidence."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    admission = TargetAdmissionPolicy(
        max_doc_tokens=max_doc_tokens,
        allow_train_positive_injection=False,
    )
    compiled = compile_schema(record.fields)
    unlabeled = record.model_copy(
        update={"original_labels": {}, "verified_labels": {}, "teacher_runs": []}
    )
    ex = compile_targets(unlabeled, tokenizer, compiled, admission=admission)
    bt = collate_typed(
        [ex],
        pad_token_id=tokenizer.pad_token_id or 0,
        max_span_width=admission.max_span_width,
    )
    with torch.inference_mode():
        mem, features = model(bt, device=device, use_amp_bf16=(device.type == "cuda"))
        decoded = _decode_scores_for_example(features, ex, batch_idx=0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    boundary = time.perf_counter()

    fields_out: dict[str, dict[str, Any]] = {}
    for index, field_meta in enumerate(compiled.fields):
        if not field_meta.supported:
            continue
        name = field_meta.name
        raw = decoded[name]
        force_present = replace(raw, obs_probs=(1.0, 0.0, 0.0), obs_pred=0)
        present = score_and_normalize(
            force_present,
            field_meta,
            record.document_text,
            ex.doc_offsets,
            reference_date=record.reference_date,
        )
        obs_logits = tuple(features.obs_logits[0, index].float().tolist())
        profile = FieldCalibrationRecord(
            doc_id=record.record_id,
            field_name=name,
            field_type=field_meta.field_type.value,
            source_dataset=record.source_dataset,
            expected_obs=-1,
            obs_logits=obs_logits,
            value_correct_if_present=False,
            value_prob_if_present=float(present.p_correct),
        )
        pred_obs, obs_probs, _, raw_p, cal_p = predict_obs_and_correct(profile, params)
        state = (
            ["present", "missing", "ambiguous"][pred_obs]
            if pred_obs
            else _STATUS_STR.get(present.status, "invalid")
        )
        value = present.value if pred_obs == 0 else None
        spans = [(s.start, s.end) for s in present.evidence_spans] if state == "present" else []
        fields_out[name] = {
            "value": value,
            "state": state,
            "spans": spans,
            "confidence": float(cal_p),
            "raw_confidence": float(raw_p),
            "obs_probs": list(obs_probs),
            "value_conf": float(present.p_correct),
            "valid": (
                bool(present.schema_valid)
                if pred_obs == 0
                else (state == "ambiguous" or field_meta.nullable)
            ),
            "route": "nano",
        }
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "fields": fields_out,
        "forward_decode_ms": (boundary - start) * 1000.0,
        "latency_ms": elapsed_ms,
        "document_encodings": mem.encoder_passes,
        "query_encoder_passes": (
            1 + int(any(any(opt) for fld in bt.option_mask[0] for opt in fld))
            if model.config.use_backbone_query_encoder
            else 0
        ),
    }


class NanoFlashCascade:
    """Resident confidence-only Nano + Flash extractor."""

    def __init__(
        self,
        nano_model: Any,
        nano_tokenizer: Any,
        nano_calibration: Phase11CalibrationParams,
        flash: FlashExtractor,
        policy: CascadePolicy | None = None,
    ) -> None:
        self.nano_model = nano_model
        self.nano_tokenizer = nano_tokenizer
        self.nano_calibration = nano_calibration
        self.flash = flash
        self.policy = policy or CascadePolicy()

    def resident_idle_vram_mib(self) -> float:
        import torch

        if self.flash.device.type != "cuda":
            return 0.0
        torch.cuda.synchronize(self.flash.device)
        return float(torch.cuda.memory_allocated(self.flash.device) / 2**20)

    def extract(
        self,
        record: CanonicalRecord,
        *,
        policy: CascadePolicy | None = None,
    ) -> dict[str, Any]:
        """Run Nano followed by optional confidence-routed Flash correction."""
        import torch

        pol = policy or self.policy
        dev = self.flash.device
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        nano_res = extract_nano_single(
            self.nano_model,
            self.nano_tokenizer,
            self.nano_calibration,
            record,
            dev,
        )
        nano_peak_mib = (
            float(torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else 0.0
        )

        selected = select_fields_for_correction(record, nano_res["fields"], pol)
        self.flash.sync()
        corr_start = time.perf_counter()
        if selected:
            restricted = record.model_copy(
                update={"fields": {k: record.fields[k] for k in selected}}
            )
            correction = self.flash.extract(
                restricted,
                arm=pol.flash_arm,
                adapted=pol.flash_adapted,
                date_route=pol.flash_date_route,
            )
            qwen_invoked = True
        else:
            correction = {
                "fields": {},
                "generated_tokens": 0,
                "prefill_tokens": 0,
                "padded_prefill_tokens": 0,
                "document_encodings": 0,
                "decode_steps": 0,
                "decode_rows": 0,
            }
            qwen_invoked = False
        self.flash.sync()
        corr_ms = (time.perf_counter() - corr_start) * 1000.0

        final_fields: dict[str, dict[str, Any]] = {}
        labels = record.effective_labels()
        transitions = {"wrong_to_right": 0, "right_to_wrong": 0, "abstained": 0}
        for name, spec in record.fields.items():
            orig = nano_res["fields"].get(name)
            upd = correction["fields"].get(name)
            if upd is not None:
                if upd.get("valid", False):
                    final_row = {
                        **upd,
                        "spans": upd["spans"] if len(upd.get("spans", [])) == 1 else [],
                        "route": f"flash:{pol.flash_arm}",
                    }
                elif pol.abstain_on_invalid_correction:
                    final_row = {
                        "value": None,
                        "state": "abstain",
                        "spans": [],
                        "valid": False,
                        "confidence": 0.0,
                        "route": "abstain",
                    }
                    transitions["abstained"] += 1
                else:
                    final_row = orig or {
                        "value": None,
                        "state": "invalid",
                        "spans": [],
                        "valid": False,
                        "confidence": None,
                        "route": "invalid",
                    }
            elif orig is not None:
                final_row = orig
            else:
                final_row = {
                    "value": None,
                    "state": "unsupported",
                    "spans": [],
                    "valid": False,
                    "confidence": None,
                    "route": "unsupported",
                }
            final_fields[name] = final_row

            if name in labels and orig is not None and spec.type.value in FLASH_COMMON_TYPES:
                before_ok = match_flash_prediction(spec, labels[name], orig, record.reference_date)
                after_ok = match_flash_prediction(
                    spec, labels[name], final_row, record.reference_date
                )
                if not before_ok and after_ok:
                    transitions["wrong_to_right"] += 1
                elif before_ok and not after_ok:
                    transitions["right_to_wrong"] += 1

        peak_alloc_mib = (
            max(nano_peak_mib, float(torch.cuda.max_memory_allocated(dev) / 2**20))
            if dev.type == "cuda"
            else 0.0
        )
        peak_res_mib = (
            float(torch.cuda.max_memory_reserved(dev) / 2**20) if dev.type == "cuda" else 0.0
        )

        return {
            "fields": final_fields,
            "selected_for_flash": selected,
            "qwen_invoked": qwen_invoked,
            "nano_latency_ms": nano_res["latency_ms"],
            "correction_overhead_ms": corr_ms,
            "latency_ms": nano_res["latency_ms"] + corr_ms,
            "time_to_first_field_ms": nano_res["latency_ms"],
            "generated_tokens": int(correction.get("generated_tokens", 0)),
            "prefill_tokens": int(correction.get("prefill_tokens", 0)),
            "document_encodings_flash": int(correction.get("document_encodings", 0)),
            "transitions": transitions,
            "allocated_mib": peak_alloc_mib,
            "reserved_mib": peak_res_mib,
        }
