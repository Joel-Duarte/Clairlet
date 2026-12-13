"""Planned training experiment specifications (Experiments A, B, C, D).

No full training run is executed in Phase 1; this module provides reproducible experiment
definitions for Phase 2 once the dataset pipeline and architecture audit are validated.
"""

from __future__ import annotations

from pydantic import BaseModel


class ExperimentSpec(BaseModel):
    code: str
    name: str
    backbone: str
    architecture_mode: str
    supervision: str
    adaptation: str
    target_hardware: str


PLANNED_EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        code="A",
        name="Clairlet-0.8B-SFT-Verified",
        backbone="Qwen/Qwen3.5-0.8B",
        architecture_mode="standard_sft_json",
        supervision="verified_labels_only",
        adaptation="bf16_lora",
        target_hardware="Local RTX 3060 12GB",
    ),
    ExperimentSpec(
        code="B",
        name="Clairlet-0.8B-Distill-Response",
        backbone="Qwen/Qwen3.5-0.8B",
        architecture_mode="standard_sft_json",
        supervision="verified_labels_plus_teacher_response_distillation",
        adaptation="bf16_lora",
        target_hardware="Local RTX 3060 12GB",
    ),
    ExperimentSpec(
        code="C",
        name="Clairlet-0.8B-ClairicHead",
        backbone="Qwen/Qwen3.5-0.8B",
        architecture_mode="field_level_parallel_plus_clairlet_head",
        supervision="verified_labels_plus_head_targets",
        adaptation="bf16_lora_backbone_plus_full_head",
        target_hardware="Local RTX 3060 12GB / Colab T4-L4",
    ),
    ExperimentSpec(
        code="D",
        name="Clairlet-2B-ClairicHead",
        backbone="Qwen/Qwen3.5-2B",
        architecture_mode="field_level_parallel_plus_clairlet_head",
        supervision="verified_labels_plus_head_targets",
        adaptation="qlora_or_bf16_lora_plus_full_head",
        target_hardware="Colab L4/A100 (from 200 CU pool)",
    ),
)

__all__ = ["ExperimentSpec", "PLANNED_EXPERIMENTS"]
