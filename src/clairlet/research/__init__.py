"""Validated research utilities selectively integrated from independent prototypes.

Provenance:
- Representation stitching & streaming linear statistics (`stitching.py`)
- Multi-model oracle evaluation & aligned prediction serialization (`oracle.py`)
- Effective LoRA delta comparison & checkpoint compatibility checks (`checkpoint_checks.py`)
- Executable source-span & minimal-pair counterfactual generators (`counterfactuals.py`)
- Kernel dispatch inspection (`kernels.py`) and GPU resource ledger (`gpu_ledger.py`)

PyTorch/safetensors imports are kept lazy so the core non-ML `.venv` stays runnable without GPU dependencies.
"""

from __future__ import annotations

from clairlet.research.counterfactuals import (
    counterfactual_rows_to_canonical_records,
    generate_counterfactual_group,
    generate_p7d_counterfactual_suite,
    solve_counterfactual_text,
)
from clairlet.research.gpu_ledger import (
    Phase7GpuLedger,
    Phase8GpuLedger,
    Phase10GpuLedger,
    read_gpu_ledger_summary,
)
from clairlet.research.oracle import (
    evaluate_oracle_combinations,
    load_aligned_predictions,
    paired_document_bootstrap_ci,
    save_aligned_predictions,
)
from clairlet.research.p8_calibration import (
    apply_platt_logistic_calibrator,
    apply_temperature_scaling,
    evaluate_calibration_suite,
    fit_platt_logistic_calibrator,
    fit_temperature_scaling,
    select_platt_l2_doc_cv,
    selective_coverage_curve,
)
from clairlet.research.p8_counterfactuals import (
    P8_FAMILIES,
    P8_VARIANTS,
    assert_disjoint_pools,
    evaluate_counterfactual_metrics,
    generate_p8_counterfactual_suite,
    solve_p8_group,
)
from clairlet.research.p8_eval import (
    compare_arms_paired_bootstrap,
    evaluate_records_generative,
    extract_field_token_confidences,
)
from clairlet.research.progress import format_progress_line, progress_iter
from clairlet.research.stitching import (
    StreamingLinearStats,
    compress_residual_svd,
    fit_procrustes_bridge,
    fit_ridge_bridge,
    load_bridge_bundle,
    save_bridge_bundle,
)

SURGERY_PROVENANCE = {
    "source": "historical independent research prototypes",
    "status": "selected utilities integrated into Clairlet",
}

__all__ = [
    "P8_FAMILIES",
    "P8_VARIANTS",
    "SURGERY_PROVENANCE",
    "Phase7GpuLedger",
    "Phase8GpuLedger",
    "Phase10GpuLedger",
    "StreamingLinearStats",
    "apply_platt_logistic_calibrator",
    "apply_temperature_scaling",
    "assert_disjoint_pools",
    "compare_arms_paired_bootstrap",
    "compare_lora_adapters",
    "compress_residual_svd",
    "counterfactual_rows_to_canonical_records",
    "evaluate_calibration_suite",
    "evaluate_counterfactual_metrics",
    "evaluate_oracle_combinations",
    "evaluate_records_generative",
    "extract_field_token_confidences",
    "fit_platt_logistic_calibrator",
    "fit_procrustes_bridge",
    "fit_ridge_bridge",
    "fit_temperature_scaling",
    "format_progress_line",
    "generate_counterfactual_group",
    "generate_p7d_counterfactual_suite",
    "generate_p8_counterfactual_suite",
    "inspect_qwen35_kernel_dispatch",
    "load_aligned_predictions",
    "load_bridge_bundle",
    "paired_document_bootstrap_ci",
    "progress_iter",
    "read_gpu_ledger_summary",
    "save_aligned_predictions",
    "save_bridge_bundle",
    "select_platt_l2_doc_cv",
    "selective_coverage_curve",
    "solve_counterfactual_text",
    "solve_p8_group",
]


def __getattr__(name: str):
    if name in {"compare_lora_adapters", "checkpoint_sha256_manifest"}:
        from clairlet.research import checkpoint_checks

        return getattr(checkpoint_checks, name)
    if name == "inspect_qwen35_kernel_dispatch":
        from clairlet.research import kernels

        return getattr(kernels, name)
    if name in {
        "AffineBridge",
        "LowRankResidualBridge",
        "ResidualMLPBridge",
        "RouteSpecificBridge",
        "capture_layer_hidden_states",
    }:
        from clairlet.research import stitching

        return getattr(stitching, name)
    raise AttributeError(f"module 'clairlet.research' has no attribute {name!r}")
