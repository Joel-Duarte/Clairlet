"""Model-family adapters for the architecture-neutral Clairlet runtime."""

from clairlet.runtime.backbones.base import (
    BackboneAdapter,
    BackboneLoader,
    BackboneLoadOptions,
    BackboneOutput,
    BackboneProfile,
    ConstrainedDecodingEngine,
    ConstraintSession,
    FineTuningLoader,
    FineTuningModel,
    LoRAOptions,
    MemorySnapshot,
    PromptMode,
    normalize_eos_token_ids,
    prompt_mode_for_checkpoint,
    resolve_torch_dtype,
)
from clairlet.runtime.backbones.confidence import ConfidenceSummary, summarize_token_logprobs
from clairlet.runtime.backbones.field_slots import (
    FieldBatchLimits,
    FieldSlotLike,
    IndependentFieldBatcher,
)
from clairlet.runtime.backbones.hf_causal import (
    HuggingFaceCausalBackbone,
    HuggingFaceCausalLoader,
)

__all__ = [
    "BackboneAdapter",
    "BackboneLoadOptions",
    "BackboneLoader",
    "BackboneOutput",
    "BackboneProfile",
    "ConstrainedDecodingEngine",
    "ConstraintSession",
    "FineTuningLoader",
    "FineTuningModel",
    "LoRAOptions",
    "FieldBatchLimits",
    "FieldSlotLike",
    "IndependentFieldBatcher",
    "HuggingFaceCausalBackbone",
    "HuggingFaceCausalLoader",
    "ConfidenceSummary",
    "summarize_token_logprobs",
    "MemorySnapshot",
    "PromptMode",
    "prompt_mode_for_checkpoint",
    "normalize_eos_token_ids",
    "resolve_torch_dtype",
]
