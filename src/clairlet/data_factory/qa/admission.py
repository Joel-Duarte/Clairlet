"""Machine-readable tiered admission engine for Clairlet Phase 19 Dataset Factory.

Implements the exact 6 canonical Phase 19 admission tiers:
1. `solver_verified_synthetic`
2. `qualified_upstream_human`
3. `source_verified_generated`
4. `independently_ai_reviewed`
5. `independently_human_adjudicated`
6. `quarantined`

Enforces stricter assurance gates for `confirmation` / release-eligible evaluation
partitions than for controlled research training pools, while admitting reliable
`qualified_upstream_human` training corpora without requiring manual reannotation.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import sha256_file
from clairlet.data_factory.qa.leakage import EVAL_PARTITION_ROLES, LeakageReport
from clairlet.data_factory.qa.metamorphic import CounterfactualAuditReport
from clairlet.data_factory.qa.verifier import (
    AUTOMATED_METHOD_RE,
    BatchVerificationReport,
    RecordVerificationResult,
)
from clairlet.data_factory.schema import ADMISSION_TIERS, PHASE19_SCHEMA_VERSION, Phase19SlotRecord

TRAINING_ELIGIBLE_TIERS: frozenset[str] = frozenset(
    {
        "solver_verified_synthetic",
        "qualified_upstream_human",
        "source_verified_generated",
        "independently_ai_reviewed",
        "independently_human_adjudicated",
    }
)

# Confirmation / release-eligible tiers exclude unreviewed generated or AI-only labels
CONFIRMATION_ELIGIBLE_TIERS: frozenset[str] = frozenset(
    {
        "independently_human_adjudicated",
        "qualified_upstream_human",
        "solver_verified_synthetic",
    }
)

NATURAL_CONFIRMATION_TIERS: frozenset[str] = frozenset(
    {
        "independently_human_adjudicated",
        "qualified_upstream_human",
    }
)

# Error prefixes that ALWAYS trigger quarantine/rejection regardless of error-rate budget
ZERO_TOLERANCE_ERROR_PREFIXES: frozenset[str] = frozenset(
    {
        "false_human_adjudication_claim",
        "unsubstantiated_human_adjudication_claim",
        "prompt_gold_json_leakage",
        "prompt_system_annotation_leakage",
        "instruction_annotation_category_leakage",
        "invalid_or_missing_license",
        "license_commercial_mismatch",
        "unverified_provenance_claimed_admitted",
    }
)

# Tier ranking from highest assurance to lowest (used for batch minimum-assurance roll-up)
TIER_ASSURANCE_RANK: dict[str, int] = {
    "independently_human_adjudicated": 5,
    "qualified_upstream_human": 4,
    "solver_verified_synthetic": 4,
    "independently_ai_reviewed": 3,
    "source_verified_generated": 2,
    "quarantined": 0,
}


@dataclass(frozen=True)
class AdmissionPolicy:
    """Configurable tiered admission thresholds for training vs confirmation/release partitions."""

    max_train_error_rate: float = 0.005
    max_eval_error_rate: float = 0.0
    max_train_within_exact_slot_dup_rate: float = 0.001
    max_eval_within_exact_slot_dup_rate: float = 0.0
    max_top1_skeleton_share_warning: float = 0.25
    allow_solver_synthetic_for_confirmation: bool = True
    fail_on_cross_partition_cf_split: bool = True
    block_historical_confirmation_leakage: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_train_error_rate": self.max_train_error_rate,
            "max_eval_error_rate": self.max_eval_error_rate,
            "max_train_within_exact_slot_dup_rate": self.max_train_within_exact_slot_dup_rate,
            "max_eval_within_exact_slot_dup_rate": self.max_eval_within_exact_slot_dup_rate,
            "max_top1_skeleton_share_warning": self.max_top1_skeleton_share_warning,
            "allow_solver_synthetic_for_confirmation": self.allow_solver_synthetic_for_confirmation,
            "fail_on_cross_partition_cf_split": self.fail_on_cross_partition_cf_split,
            "block_historical_confirmation_leakage": self.block_historical_confirmation_leakage,
        }


def classify_record_admission_tier(
    record: Phase19SlotRecord | dict[str, Any],
    verification: RecordVerificationResult,
) -> tuple[str, list[str]]:
    """Assign one of the 6 canonical admission tiers to a single verified slot record.

    NEVER assigns `independently_human_adjudicated` based on automated or AI checks.
    """
    row = record.to_slot_dict() if isinstance(record, Phase19SlotRecord) else dict(record)
    if not verification.passed:
        return "quarantined", [f"verification_failed:{','.join(verification.errors[:5])}"]

    prov_kind = str(row.get("annotation_provenance") or "unverified")
    v_method = str(row.get("verification_method") or "")
    prov_meta = row.get("provenance") or {}
    declared_tier = str(row.get("admission_tier") or "quarantined")

    if prov_kind == "unverified" or declared_tier == "quarantined":
        return "quarantined", ["unverified_or_quarantined"]

    if prov_kind == "independently_human_adjudicated":
        # Double-check anti-misrepresentation invariant even if caller passed custom result
        if AUTOMATED_METHOD_RE.search(v_method) or not prov_meta.get("human_adjudicated"):
            return "quarantined", ["false_or_unsubstantiated_human_adjudication_claim"]
        return "independently_human_adjudicated", ["verified_human_adjudication"]

    if prov_kind == "solver_verified_synthetic":
        return "solver_verified_synthetic", ["deterministic_solver_verified"]

    if prov_kind == "upstream_human_annotation":
        return "qualified_upstream_human", ["qualified_upstream_human_verified_conversion"]

    if prov_kind == "independently_ai_reviewed":
        return "independently_ai_reviewed", ["independent_ai_review_verified"]

    if prov_kind == "source_verified_generated":
        return "source_verified_generated", ["source_grounded_programmatic_verification"]

    return "quarantined", [f"unrecognized_provenance:{prov_kind}"]


@dataclass
class BatchAdmissionDecision:
    """Machine-readable admission decision artifact for one dataset or batch."""

    dataset_name: str
    file_path: str
    file_sha256: str | None
    partition_role: str
    decision: str  # "admitted" | "admitted_with_warnings" | "quarantined" | "rejected"
    assigned_tier: str
    training_eligible: bool
    confirmation_eligible: bool
    release_eligible: bool
    row_counts: dict[str, int]
    tier_breakdown: dict[str, int]
    pass_reasons: list[str] = field(default_factory=list)
    fail_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics_summary: dict[str, Any] = field(default_factory=dict)
    policy_applied: dict[str, Any] = field(default_factory=dict)
    schema_version: str = PHASE19_SCHEMA_VERSION
    evaluated_at_utc: str = field(
        default_factory=lambda: dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    )
    sealed_test_accessed: bool = False

    def to_dict(self) -> dict[str, Any]:
        if self.assigned_tier not in ADMISSION_TIERS:
            raise ValueError(f"Invalid assigned_tier: {self.assigned_tier!r}")
        return {
            "schema_version": self.schema_version,
            "evaluated_at_utc": self.evaluated_at_utc,
            "sealed_test_accessed": self.sealed_test_accessed,
            "dataset_name": self.dataset_name,
            "file_path": self.file_path,
            "file_sha256": self.file_sha256,
            "partition_role": self.partition_role,
            "decision": self.decision,
            "assigned_tier": self.assigned_tier,
            "training_eligible": self.training_eligible,
            "confirmation_eligible": self.confirmation_eligible,
            "release_eligible": self.release_eligible,
            "row_counts": dict(self.row_counts),
            "tier_breakdown": dict(sorted(self.tier_breakdown.items())),
            "pass_reasons": list(self.pass_reasons),
            "fail_reasons": list(self.fail_reasons),
            "warnings": list(self.warnings),
            "metrics_summary": dict(self.metrics_summary),
            "policy_applied": dict(self.policy_applied),
        }


def _resolve_batch_tier(tier_counts: Counter[str], *, quarantined_override: bool) -> str:
    """Resolve a single batch-level canonical tier (weakest admitted tier present, or quarantined)."""
    if quarantined_override or not tier_counts:
        return "quarantined"
    admitted_tiers = {t for t, c in tier_counts.items() if c > 0 and t != "quarantined"}
    if not admitted_tiers:
        return "quarantined"
    if len(admitted_tiers) == 1:
        return next(iter(admitted_tiers))
    # Conservative roll-up: weakest assurance tier among non-quarantined rows
    return min(admitted_tiers, key=lambda t: (TIER_ASSURANCE_RANK.get(t, 0), t))


def evaluate_batch_admission(
    *,
    dataset_name: str,
    partition_role: str,
    verification_report: BatchVerificationReport,
    leakage_report: LeakageReport,
    cf_report: CounterfactualAuditReport | None = None,
    diversity_report: dict[str, Any] | None = None,
    record_tier_counts: Mapping[str, int] | Counter[str] | None = None,
    records_and_results: Sequence[tuple[dict[str, Any], RecordVerificationResult]] | None = None,
    file_path: Path | str | None = None,
    policy: AdmissionPolicy | None = None,
) -> BatchAdmissionDecision:
    """Evaluate all independent QA signals and emit a machine-readable `BatchAdmissionDecision`."""
    pol = policy or AdmissionPolicy()
    is_eval_partition = partition_role in EVAL_PARTITION_ROLES
    is_confirmation_role = partition_role in {"confirmation", "unseen_family_eval", "authored_robustness"}

    tier_counter: Counter[str] = Counter()
    if record_tier_counts is not None:
        tier_counter.update(record_tier_counts)
    elif records_and_results is not None:
        for row, vres in records_and_results:
            t, _ = classify_record_admission_tier(row, vres)
            tier_counter[t] += 1
    elif verification_report.results:
        for vres in verification_report.results:
            tier_counter[vres.admission_tier if vres.passed else "quarantined"] += 1

    pass_reasons: list[str] = []
    fail_reasons: list[str] = []
    warnings: list[str] = []

    total = verification_report.total_records
    if total == 0:
        fail_reasons.append("empty_dataset")

    # 1. Zero-tolerance verification errors (anti-misrepresentation, leakage, license)
    zero_tol_hits = {
        err: cnt
        for err, cnt in verification_report.error_counts.items()
        if err in ZERO_TOLERANCE_ERROR_PREFIXES and cnt > 0
    }
    if zero_tol_hits:
        for err, cnt in sorted(zero_tol_hits.items()):
            fail_reasons.append(f"zero_tolerance_error:{err}:{cnt}")
    else:
        pass_reasons.append("zero_tolerance_checks_clean")

    # 2. Verification error-rate gate (stricter for eval/confirmation vs training)
    max_err_rate = pol.max_eval_error_rate if is_eval_partition else pol.max_train_error_rate
    if verification_report.error_rate > max_err_rate:
        fail_reasons.append(
            f"verification_error_rate_exceeded:{verification_report.error_rate:.4f}>{max_err_rate:.4f}"
        )
    elif total > 0:
        pass_reasons.append(
            f"verification_error_rate_ok:{verification_report.error_rate:.4f}<={max_err_rate:.4f}"
        )

    if verification_report.records_with_warnings > 0:
        warnings.append(
            f"verification_warnings_present:{verification_report.records_with_warnings}/{total}"
        )

    # 3. Leakage & duplicate gates
    if leakage_report.has_critical_leakage:
        fail_reasons.append(
            "critical_cross_partition_leakage:"
            f"slot_cross={leakage_report.exact_slot_duplicates_cross},"
            f"doc_cross={leakage_report.exact_doc_text_duplicates_cross},"
            f"near_cross={leakage_report.near_duplicate_pairs_cross},"
            f"forbidden_overlaps={len(leakage_report.forbidden_partition_overlaps)}"
        )
    else:
        pass_reasons.append("cross_partition_isolation_clean")

    within_dup_rate = (leakage_report.exact_slot_duplicates_within / total) if total else 0.0
    max_dup_rate = (
        pol.max_eval_within_exact_slot_dup_rate
        if is_eval_partition
        else pol.max_train_within_exact_slot_dup_rate
    )
    if within_dup_rate > max_dup_rate:
        fail_reasons.append(
            f"within_partition_slot_duplicates_exceeded:{leakage_report.exact_slot_duplicates_within}"
        )

    if leakage_report.exact_doc_text_duplicates_within > 0:
        warnings.append(
            f"within_partition_duplicate_doc_texts:{leakage_report.exact_doc_text_duplicates_within}"
        )
    if leakage_report.near_duplicate_pairs_within > 0:
        warnings.append(
            f"within_partition_near_duplicate_pairs:{leakage_report.near_duplicate_pairs_within}"
        )

    # Historical Phase 13-18 eval leakage screening
    if pol.block_historical_confirmation_leakage and leakage_report.historical_eval_overlaps:
        hist_conf_hits = {
            cohort: counts
            for cohort, counts in leakage_report.historical_eval_overlaps.items()
            if "confirmation" in cohort or "calibration" in cohort
        }
        if hist_conf_hits and not is_confirmation_role:
            fail_reasons.append(
                f"historical_eval_cohort_leakage:{sorted(hist_conf_hits.keys())}"
            )
        elif leakage_report.historical_eval_overlaps:
            warnings.append(
                f"historical_eval_overlap_noted:{sorted(leakage_report.historical_eval_overlaps.keys())}"
            )
    else:
        pass_reasons.append("historical_eval_screening_clean")

    if leakage_report.historical_near_duplicate_hits:
        if not is_confirmation_role:
            conf_near = {
                k: v
                for k, v in leakage_report.historical_near_duplicate_hits.items()
                if "confirmation" in k or "calibration" in k
            }
            if conf_near:
                fail_reasons.append(f"historical_eval_near_duplicate_leakage:{conf_near}")
            else:
                warnings.append(f"historical_search_near_duplicates:{leakage_report.historical_near_duplicate_hits}")

    # 4. Counterfactual consistency gate
    if cf_report is not None and cf_report.total_groups > 0:
        if cf_report.groups_crossing_partitions and pol.fail_on_cross_partition_cf_split:
            if is_eval_partition:
                fail_reasons.append(
                    f"counterfactual_groups_cross_partitions:{len(cf_report.groups_crossing_partitions)}"
                )
            else:
                warnings.append(
                    f"counterfactual_groups_cross_partitions:{len(cf_report.groups_crossing_partitions)}"
                )
        if cf_report.invalid_groups > 0:
            non_split_invalid = sum(
                cnt
                for k, cnt in cf_report.violation_counts.items()
                if k != "counterfactual_group_crosses_partitions"
            )
            if non_split_invalid > 0:
                if is_eval_partition:
                    fail_reasons.append(f"counterfactual_pair_violations:{non_split_invalid}")
                else:
                    warnings.append(f"counterfactual_pair_violations:{non_split_invalid}")
        if cf_report.passed:
            pass_reasons.append(f"counterfactual_groups_valid:{cf_report.total_groups}")

    # 5. Template concentration advisory warning
    if diversity_report is not None:
        tc = diversity_report.get("template_concentration") or {}
        top1 = float(tc.get("top1_skeleton_share", 0.0))
        if top1 > pol.max_top1_skeleton_share_warning and total >= 20:
            warnings.append(f"high_template_concentration:top1_skeleton_share={top1:.4f}")

    # 6. Tier assurance check
    admitted_non_q = sum(c for t, c in tier_counter.items() if t != "quarantined")
    quarantined_rows = tier_counter.get("quarantined", 0)
    if total > 0 and admitted_non_q == 0:
        fail_reasons.append("all_rows_quarantined")

    provisional_tier = _resolve_batch_tier(tier_counter, quarantined_override=bool(fail_reasons))

    # Stricter tier gate for confirmation/release partitions
    if is_eval_partition:
        if provisional_tier not in CONFIRMATION_ELIGIBLE_TIERS:
            fail_reasons.append(
                f"tier_insufficient_for_eval_partition:tier={provisional_tier},role={partition_role}"
            )
        if (
            partition_role == "confirmation"
            and provisional_tier == "solver_verified_synthetic"
            and not pol.allow_solver_synthetic_for_confirmation
        ):
            fail_reasons.append("synthetic_tier_disallowed_for_primary_confirmation")
        if quarantined_rows > 0:
            fail_reasons.append(f"quarantined_rows_in_eval_partition:{quarantined_rows}")

    # Final decision & eligibility flags
    has_zero_tol = bool(zero_tol_hits)
    if fail_reasons:
        decision = "rejected" if (has_zero_tol or total == 0) else "quarantined"
        assigned_tier = "quarantined"
    elif warnings:
        decision = "admitted_with_warnings"
        assigned_tier = provisional_tier
    else:
        decision = "admitted"
        assigned_tier = provisional_tier

    training_eligible = (
        decision in {"admitted", "admitted_with_warnings"}
        and assigned_tier in TRAINING_ELIGIBLE_TIERS
        and not is_confirmation_role
    )

    confirmation_eligible = (
        decision in {"admitted", "admitted_with_warnings"}
        and assigned_tier in CONFIRMATION_ELIGIBLE_TIERS
        and verification_report.failed_records == 0
        and quarantined_rows == 0
        and not leakage_report.has_critical_leakage
        and (cf_report is None or cf_report.passed)
    )

    # Release eligibility requires zero errors, zero leakage, clean license, and high-assurance tier
    release_eligible = (
        confirmation_eligible
        and (
            assigned_tier in NATURAL_CONFIRMATION_TIERS
            or (assigned_tier == "solver_verified_synthetic" and partition_role != "confirmation")
        )
        and not leakage_report.historical_eval_overlaps
    )

    file_sha = None
    file_path_str = ""
    if file_path is not None:
        p = Path(file_path)
        file_path_str = str(p)
        if p.is_file():
            file_sha = sha256_file(p)

    return BatchAdmissionDecision(
        dataset_name=dataset_name,
        file_path=file_path_str,
        file_sha256=file_sha,
        partition_role=partition_role,
        decision=decision,
        assigned_tier=assigned_tier,
        training_eligible=training_eligible,
        confirmation_eligible=confirmation_eligible,
        release_eligible=release_eligible,
        row_counts={
            "total": total,
            "passed": verification_report.passed_records,
            "failed": verification_report.failed_records,
            "warnings": verification_report.records_with_warnings,
            "quarantined_rows": quarantined_rows,
        },
        tier_breakdown=dict(tier_counter),
        pass_reasons=pass_reasons,
        fail_reasons=fail_reasons,
        warnings=warnings,
        metrics_summary={
            "verification_error_rate": round(verification_report.error_rate, 6),
            "exact_slot_duplicates_within": leakage_report.exact_slot_duplicates_within,
            "exact_slot_duplicates_cross": leakage_report.exact_slot_duplicates_cross,
            "exact_doc_text_duplicates_cross": leakage_report.exact_doc_text_duplicates_cross,
            "near_duplicate_pairs_within": leakage_report.near_duplicate_pairs_within,
            "near_duplicate_pairs_cross": leakage_report.near_duplicate_pairs_cross,
            "historical_eval_overlap_cohorts": sorted(leakage_report.historical_eval_overlaps.keys()),
            "counterfactual_groups": cf_report.total_groups if cf_report else 0,
            "counterfactual_passed": cf_report.passed if cf_report else True,
            "unique_documents": (
                diversity_report.get("unique_documents")
                if diversity_report is not None
                else leakage_report.unique_documents
            ),
            "effective_family_diversity_exp_h": (
                (diversity_report.get("template_concentration") or {}).get(
                    "effective_family_diversity_exp_h"
                )
                if diversity_report is not None
                else None
            ),
        },
        policy_applied=pol.to_dict(),
        sealed_test_accessed=False,
    )
