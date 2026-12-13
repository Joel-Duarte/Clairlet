"""Deterministic world-state solvers & rendered-document evidence verifier for Forge v2.

Computes and verifies every extraction target directly from the structured world state,
replays exact character evidence spans (`document_text[start:end] == span.text`),
checks rendered-document unambiguity (rejecting defective or leaked renderings even
if the underlying world state is valid), and validates canonical Phase 19 semantics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from clairlet.data_factory.contracts import (
    field_spec_from_dict,
    is_valid_iso_date,
    is_valid_iso_time,
    stable_hash,
    validate_slot_semantics,
)
from clairlet.data_factory.forge_v2.renderers import RenderedDocument, style_to_dict
from clairlet.data_factory.forge_v2.world_state import ScenarioBundle, SlotTargetSpec
from clairlet.data_factory.schema import (
    TRAINING_COMPATIBLE_OBSERVABILITY,
    EvidenceSpanRecord,
    Phase19SlotRecord,
    infer_observability_state,
)
from clairlet.runtime.duration_extractor import (
    ISO_DURATION_PATTERN,
    normalize_surface_duration_for_spec,
)

GENERATOR_VERSION: str = "forge-v2.0"
RENDERER_VERSION: str = "forge-v2.0"
SOLVER_VERSION: str = "forge-v2.0"
SOURCE_DATASET: str = "clairlet_forge_v2"
SOURCE_LICENSE: str = "apache-2.0"

_STRICT_ISO_DUR_RE = re.compile(ISO_DURATION_PATTERN)


@dataclass
class VerifiedSlotOutcome:
    """Result of solving and verifying one slot from a rendered document."""

    record: dict[str, Any]
    status: str  # "admitted" | "unsupported_state" | "rejected"
    errors: list[str]


def is_strict_iso_duration(value: Any) -> bool:
    """Strictly validate ISO 8601 duration strings (rejects 'P', 'PT', 'P1Y2W', etc.)."""
    if not isinstance(value, str) or value in ("P", "PT"):
        return False
    if "W" in value and any(ch in value for ch in ("Y", "D", "T", "H", "S")):
        return False
    if "W" in value and "M" in value:
        return False
    return bool(_STRICT_ISO_DUR_RE.match(value))


def _locate_exact_spans(doc_text: str, anchors: list[str]) -> tuple[list[EvidenceSpanRecord], list[str]]:
    """Find exact character evidence spans for every anchor string in `doc_text`."""
    spans: list[EvidenceSpanRecord] = []
    missing: list[str] = []
    seen_ranges: set[tuple[int, int]] = set()
    for anchor in anchors:
        if not anchor:
            continue
        pos = doc_text.find(anchor)
        if pos < 0:
            missing.append(anchor)
            continue
        end = pos + len(anchor)
        if (pos, end) not in seen_ranges:
            seen_ranges.add((pos, end))
            # Exact substring invariant
            assert doc_text[pos:end] == anchor
            spans.append(EvidenceSpanRecord(start=pos, end=end, text=anchor))
    return spans, missing


def _verify_target_semantics(target: SlotTargetSpec) -> list[str]:
    """Verify strict domain semantic rules directly against the structured target."""
    errs: list[str] = []
    ftype = target.field_type
    val = target.expected_value
    obs = infer_observability_state(
        field_type=ftype,
        expected_status=target.expected_status,
        expected_value=val,
    )
    if obs != target.observability_state:
        errs.append(f"solver_observability_mismatch:{target.observability_state}!={obs}")

    if target.expected_status != "present":
        return errs

    if ftype == "date" and not is_valid_iso_date(val):
        errs.append(f"solver_invalid_date:{val!r}")
    elif ftype == "time" and not is_valid_iso_time(val):
        errs.append(f"solver_invalid_time:{val!r}")
    elif ftype == "duration":
        spec = field_spec_from_dict(target.field_name, target.field_spec)
        if isinstance(val, str):
            if not is_strict_iso_duration(val):
                errs.append(f"solver_invalid_iso_duration:{val!r}")
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            if not math.isfinite(float(val)) or float(val) < 0:
                errs.append(f"solver_invalid_numeric_duration:{val!r}")
        else:
            errs.append(f"solver_unsupported_duration_type:{type(val).__name__}")
        sem_state, sem_val = normalize_surface_duration_for_spec(val, spec)
        if sem_state != "present" or sem_val is None:
            errs.append(f"solver_duration_norm_failed:{val!r}")
    elif ftype == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            errs.append(f"solver_invalid_number:{val!r}")
    elif ftype == "boolean":
        if not isinstance(val, bool):
            errs.append(f"solver_invalid_boolean:{val!r}")
    elif ftype == "enum":
        allowed = target.field_spec.get("enum") or []
        if val not in allowed:
            errs.append(f"solver_invalid_enum:{val!r}")
    elif ftype == "text":
        if not isinstance(val, str) or not val.strip():
            errs.append("solver_empty_text")
    elif ftype == "list":
        if not isinstance(val, list):
            errs.append("solver_non_list")
        elif any(item is None for item in val):
            errs.append("solver_null_list_element")
    elif ftype == "object":
        if not isinstance(val, dict):
            errs.append("solver_non_dict")
        else:
            props = target.field_spec.get("properties") or {}
            if set(val.keys()) != set(props.keys()):
                errs.append("solver_object_key_mismatch")
    return errs


def _verify_rendered_communication(
    target: SlotTargetSpec,
    doc_text: str,
    spans: list[EvidenceSpanRecord],
    missing_anchors: list[str],
) -> list[str]:
    """Verify the rendered document actually communicates the target unambiguously."""
    errs: list[str] = []
    if not doc_text or not doc_text.strip():
        return ["rendered_document_empty"]

    if missing_anchors:
        errs.append(f"rendered_evidence_missing:{len(missing_anchors)}")

    for req in target.required_surface_markers:
        if req and req not in doc_text:
            errs.append(f"rendered_required_marker_missing:{req[:32]}")

    doc_low = doc_text.casefold()
    for forb in target.forbidden_surface_markers:
        if forb and forb.casefold() in doc_low:
            errs.append(f"rendered_forbidden_leak:{forb}")

    if target.expected_status == "present" and not spans:
        errs.append("rendered_present_without_evidence_span")

    if target.observability_state in ("explicit_null", "explicit_empty", "ambiguous") and not spans:
        errs.append(f"rendered_{target.observability_state}_without_evidence_span")

    # Verify ordered list source order in rendered document when items are distinct strings
    if (
        target.field_type == "list"
        and target.expected_status == "present"
        and target.field_spec.get("ordered", True)
        and isinstance(target.expected_value, list)
        and len(target.expected_value) >= 2
        and all(isinstance(x, str) for x in target.expected_value)
    ):
        # Verify sequence order monotonically using incremental search
        cursor = 0
        for item in target.expected_value:
            idx = doc_text.find(item, cursor)
            if idx < 0:
                errs.append(f"rendered_ordered_list_order_mismatch:{item}")
                break
            cursor = idx + len(item)

    return errs


def solve_and_verify_bundle(
    bundle: ScenarioBundle,
    rendered: RenderedDocument,
    *,
    partition_role: str = "train",
    reservoir_category: str = "B_forge_v2_synthetic",
    target_filter: set[str] | None = None,
    counterfactual_group: str | None = None,
    counterfactual_role: str = "none",
    counterfactual_deltas: dict[str, str] | None = None,
    family_key_override: str | None = None,
) -> list[VerifiedSlotOutcome]:
    """Solve every slot in `bundle` against `rendered`, returning verified canonical records."""
    w = bundle.world
    doc_text = rendered.text
    doc_hash = stable_hash(doc_text)[:16]
    document_id = f"fv2_doc_{w.scenario_family}_{rendered.renderer_family}_{w.seed}_{doc_hash[:8]}"
    family_key = family_key_override or f"forge_v2/{w.scenario_family}__{rendered.renderer_family}"

    outcomes: list[VerifiedSlotOutcome] = []
    for target in bundle.targets:
        if target_filter is not None and target.field_name not in target_filter:
            continue

        sem_errs = _verify_target_semantics(target)
        spans, missing_anchors = _locate_exact_spans(doc_text, target.evidence_anchors)
        comm_errs = _verify_rendered_communication(target, doc_text, spans, missing_anchors)
        all_errs = [*sem_errs, *comm_errs]

        is_training_compat = target.observability_state in TRAINING_COMPATIBLE_OBSERVABILITY
        eff_partition = partition_role if is_training_compat else "unsupported_state"
        eff_admission = "solver_verified_synthetic" if not all_errs else "quarantined"
        eff_verif_tier = "gold" if not all_errs else "rejected"

        if all_errs:
            eff_partition = "rejected"

        cf_delta = (
            counterfactual_deltas.get(target.field_name, "none")
            if counterfactual_deltas is not None
            else "none"
        )
        record_id = (
            f"fv2_{w.scenario_family[:8]}_{rendered.renderer_family[:8]}_{w.seed}_{target.field_name}"
        )
        if counterfactual_role != "none":
            record_id = f"{record_id}_{counterfactual_role}"

        try:
            rec = Phase19SlotRecord(
                record_id=record_id,
                document_id=document_id,
                source_record_id=f"{w.world_id}:{target.field_name}",
                source_dataset=SOURCE_DATASET,
                source_revision=GENERATOR_VERSION,
                source_split=eff_partition,
                source_license=SOURCE_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=doc_text,
                reference_date=bundle.reference_date,
                field_name=target.field_name,
                field_type=target.field_type,
                field_instructions=target.field_instructions,
                field_spec=target.field_spec,
                expected_status=target.expected_status,
                expected_value=target.expected_value,
                observability_state=target.observability_state,
                accepted_alternatives=list(target.accepted_alternatives),
                evidence_spans=spans,
                language=w.language,
                document_genre=rendered.document_genre,
                semantic_skill=target.semantic_skill,
                semantic_skills=list(target.semantic_skills),
                schema_family=w.scenario_family,
                source_family=family_key,
                family_key=family_key,
                generator_family=w.scenario_family,
                renderer_family=rendered.renderer_family,
                generator_version=GENERATOR_VERSION,
                renderer_version=RENDERER_VERSION,
                solver_version=SOLVER_VERSION,
                generation_seed=w.seed,
                counterfactual_group=counterfactual_group,
                counterfactual_role=counterfactual_role,
                counterfactual_expected_delta=cf_delta,
                difficulty=target.difficulty,
                annotation_provenance="solver_verified_synthetic",
                admission_tier=eff_admission,
                verification_method="deterministic_world_solver_and_rendered_evidence",
                verification_tier=eff_verif_tier,
                training_compatible=is_training_compat and not all_errs,
                partition_role=eff_partition,
                reservoir_category=reservoir_category,
                pool_origin="forge_v2_procedural",
                rejection_reason=";".join(all_errs) if all_errs else None,
                provenance={
                    "world_id": w.world_id,
                    "world_fingerprint": w.to_fingerprint(),
                    "doc_code": bundle.doc_code,
                    "render_style": style_to_dict(rendered.style),
                },
            )
            slot_errs = validate_slot_semantics(rec)
            if slot_errs:
                all_errs.extend(slot_errs)
                rec.rejection_reason = ";".join(all_errs)
                rec.partition_role = "rejected"
                rec.admission_tier = "quarantined"
                rec.verification_tier = "rejected"
                rec.training_compatible = False
            row = rec.to_slot_dict()
        except Exception as exc:  # noqa: BLE001
            all_errs.append(f"record_build_error:{exc}")
            row = {
                "record_id": record_id,
                "document_id": document_id,
                "field_name": target.field_name,
                "field_type": target.field_type,
                "rejection_reason": ";".join(all_errs),
                "partition_role": "rejected",
            }

        if all_errs:
            outcomes.append(VerifiedSlotOutcome(record=row, status="rejected", errors=all_errs))
        elif not is_training_compat:
            outcomes.append(VerifiedSlotOutcome(record=row, status="unsupported_state", errors=[]))
        else:
            outcomes.append(VerifiedSlotOutcome(record=row, status="admitted", errors=[]))

    return outcomes
