"""Frozen synthetic-only development contract for the Phase 27 pilot."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

CONTRACT_ID = "phase27-qwen35-4b-synthetic-exploratory-v1"
QWEN35_4B_INSTRUCT_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MINICPM5_2B_REVISION = "e09861095569642c3cf632d80e3200ee1d30b547"
QWEN35_08B_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"


@dataclass(frozen=True)
class ModelCandidate:
    key: str
    model_id: str
    revision: str
    role: str
    adapter_path: str | None
    checkpoint_type: str
    loader: str


@dataclass(frozen=True)
class Phase27EvaluationContract:
    contract_id: str
    scope: str
    source_reservoir: str
    family_unit: str
    source_family_count: int
    excluded_phase25_families: int
    selected_family_count: int
    primary_metric: str
    secondary_metrics: tuple[str, ...]
    natural_results_policy: str
    all_history_claim: bool
    phase25_screen_natural_identity_available: bool
    phase25_screen_natural_caveat: str
    phase26_protected_partitions_policy: str
    candidates: tuple[ModelCandidate, ...]
    baseline_before_training: str
    overfit_gate_min_examples: int
    overfit_gate_min_optimizer_steps: int
    overfit_gate_requires_loss_reduction: bool
    training_seed: int
    token_reference_model: str
    token_milestones: tuple[int, ...]
    training_seed_count: int
    matched_exposure_policy: str
    prohibited_actions: tuple[str, ...]


CONTRACT = Phase27EvaluationContract(
    contract_id=CONTRACT_ID,
    scope="exploratory synthetic-only pilot; no natural-performance estimate",
    source_reservoir="Phase 19 synthetic_unseen_family_eval; complete source-family bundles",
    family_unit="family_key with all associated documents, records, requested fields, and counterfactual siblings",
    source_family_count=36,
    excluded_phase25_families=6,
    selected_family_count=30,
    primary_metric="all-requested exact document accuracy",
    secondary_metrics=(
        "field exact value-plus-status accuracy, including every requested field in the denominator",
        "canonical status accuracy with missing and explicit-null separated",
        "structural validity, omission, completion, and invalid-output rates",
        "evidence support for present values",
        "descriptive slices by field type, language, source, status, and document length with denominators",
        "counterfactual consistency only where source metadata define a complete expected pair; report pair denominator",
        "source-family and duplicate/provenance audit counts",
    ),
    natural_results_policy="No natural rows or natural metrics in this pilot; do not substitute historical natural cohorts or combine synthetic and natural results.",
    all_history_claim=False,
    phase25_screen_natural_identity_available=False,
    phase25_screen_natural_caveat=(
        "Phase25 screen_natural identity membership is unavailable: the allowed request_id/document_id "
        "projection is inconsistent across the screen prediction JSONLs (some expose the full set, "
        "others expose no pairs), and the manifest contains aggregate counts/content hash only. "
        "Do not claim complete all-history disjointness."
    ),
    phase26_protected_partitions_policy=(
        "Phase26 confirmation and reserve payloads remain sealed. Use only Phase26 membership "
        "metadata and the Phase19 natural identity inventory for partition-disjointness checks."
    ),
    candidates=(
        ModelCandidate(
            key="qwen35_4b_instruct_unadapted",
            model_id="Qwen/Qwen3.5-4B",
            revision=QWEN35_4B_INSTRUCT_REVISION,
            role="unadapted full synthetic-development baseline before training",
            adapter_path=None,
            checkpoint_type="instruction_tuned",
            loader="qwen",
        ),
        ModelCandidate(
            key="phase26_minicpm5_2b_seed2502_72k",
            model_id="openbmb/MiniCPM5-2B-Base",
            revision=MINICPM5_2B_REVISION,
            role="Phase26 seed2502 continuation checkpoint at 63,064 actual supervised tokens",
            adapter_path=(
                "artifacts/phase26_training_matched_continue/"
                "minicpm5_2b_seed2502_to72000/step_01390_tokens_0063064/adapter"
            ),
            checkpoint_type="trained",
            loader="hf",
        ),
        ModelCandidate(
            key="phase26_qwen35_08b_seed2502_72k",
            model_id="Qwen/Qwen3.5-0.8B-Base",
            revision=QWEN35_08B_REVISION,
            role="Phase26 seed2502 continuation checkpoint at 72,013 actual supervised tokens",
            adapter_path=(
                "artifacts/phase26_training_matched_continue/"
                "qwen35_08b_seed2502_to72000/step_01390_tokens_0072013/adapter"
            ),
            checkpoint_type="trained",
            loader="qwen",
        ),
    ),
    baseline_before_training="Score unadapted Qwen3.5-4B Instruct on the full frozen synthetic development cohort before any adaptation step.",
    overfit_gate_min_examples=8,
    overfit_gate_min_optimizer_steps=3,
    overfit_gate_requires_loss_reduction=True,
    training_seed=2701,
    token_reference_model="Qwen3.5-4B Instruct tokenizer supervised target tokens",
    token_milestones=(24_000, 48_000, 72_000, 96_000),
    training_seed_count=1,
    matched_exposure_policy=(
        "Claim matched exposure only when compared checkpoints used the same examples, verified "
        "ordering, and batch/step boundaries, counted with the declared Qwen3.5-4B tokenizer. "
        "Otherwise report actual per-model exposure and label the comparison unmatched."
    ),
    prohibited_actions=(
        "No natural-data evaluation or natural-performance claim.",
        "No access to Phase26 confirmation, reserve, or canonical-test payloads.",
        "No targeted per-type curricula, per-type checkpoint selection, or type-specific training balancing.",
        "No confirmation score before candidate slate, prompt, decode, scorer, and analysis are hash-locked.",
    ),
)


def contract_dict() -> dict[str, Any]:
    """Return a JSON-serializable copy of the immutable protocol declaration."""
    return asdict(CONTRACT)


def validate_contract(contract: Phase27EvaluationContract = CONTRACT) -> None:
    """Fail closed if the synthetic pilot's frozen safeguards are weakened."""
    if contract.contract_id != CONTRACT_ID:
        raise ValueError("unexpected Phase 27 contract identifier")
    if contract.scope != "exploratory synthetic-only pilot; no natural-performance estimate":
        raise ValueError("Phase 27 must remain an exploratory synthetic-only pilot")
    if contract.source_family_count - contract.excluded_phase25_families != contract.selected_family_count:
        raise ValueError("selected family count does not equal the unallocated source families")
    if contract.selected_family_count != 30:
        raise ValueError("the contract must keep all 30 unallocated Phase19 synthetic families")
    if contract.all_history_claim or contract.phase25_screen_natural_identity_available:
        raise ValueError("do not claim complete all-history identity coverage")
    if "No natural rows" not in contract.natural_results_policy:
        raise ValueError("natural results must remain absent")
    if contract.primary_metric != "all-requested exact document accuracy":
        raise ValueError("primary metric must remain all-requested exact document accuracy")
    if tuple(sorted(set(contract.token_milestones))) != contract.token_milestones:
        raise ValueError("token milestones must be strictly increasing")
    if contract.training_seed_count != 1:
        raise ValueError("this pilot contract specifies exactly one training seed")
    if contract.overfit_gate_min_examples < 2 or contract.overfit_gate_min_optimizer_steps < 2:
        raise ValueError("overfit gate must require multiple examples and optimizer steps")
    if not contract.overfit_gate_requires_loss_reduction:
        raise ValueError("overfit gate must require observed training-loss reduction")
    if "before any adaptation step" not in contract.baseline_before_training:
        raise ValueError("unadapted full-development baseline must precede training")
    keys = {candidate.key for candidate in contract.candidates}
    if keys != {
        "qwen35_4b_instruct_unadapted",
        "phase26_minicpm5_2b_seed2502_72k",
        "phase26_qwen35_08b_seed2502_72k",
    }:
        raise ValueError("candidate slate differs from the frozen Phase27 comparison")
    if any("canonical-test" in item for item in contract.prohibited_actions) is False:
        raise ValueError("canonical-test access must be explicitly prohibited")
