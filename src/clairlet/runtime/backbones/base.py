"""Backbone-neutral contracts for Clairlet inference and model adapters.

Architecture-specific adapters own loading, tokenization details, prompt templates,
forward calls, and native cache operations. Clairlet owns field routing, constrained
token selection, evidence handling, and deterministic output assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Protocol, runtime_checkable

PromptMode = Literal["instruct", "completion"]


def prompt_mode_for_checkpoint(checkpoint_type: str) -> PromptMode:
    """Use completion prompting for explicitly identified pretrained base checkpoints."""
    normalized = checkpoint_type.strip().lower().replace("_", "-")
    if normalized in {"base", "pretrained-base"} or normalized.endswith("-base"):
        return "completion"
    return "instruct"


def normalize_eos_token_ids(value: int | tuple[int, ...] | list[int] | None) -> tuple[int, ...]:
    """Normalize Transformers' scalar or multi-token EOS metadata to integer IDs."""
    if value is None:
        return ()
    values = value if isinstance(value, (tuple, list)) else (value,)
    return tuple(int(token_id) for token_id in values)


def resolve_torch_dtype(torch_module: Any, requested: str, device: str) -> Any:
    """Resolve shared precision names without tying callers to Transformers internals."""
    aliases = {
        "bf16": "bfloat16",
        "fp16": "float16",
        "fp32": "float32",
    }
    if requested == "auto":
        return torch_module.bfloat16 if str(device).startswith("cuda") else torch_module.float32
    name = aliases.get(requested.lower(), requested)
    try:
        return getattr(torch_module, name)
    except AttributeError as exc:
        raise ValueError(f"Unsupported model dtype: {requested!r}") from exc


@dataclass(frozen=True)
class BackboneLoadOptions:
    """Explicit, reproducible options for loading one local or public checkpoint."""

    model_id: str
    revision: str | None = None
    device: str = "cpu"
    dtype: str = "auto"
    local_files_only: bool = True
    trust_remote_code: bool = False
    adapter_path: str | None = None
    inherited_adapter_path: str | None = None
    text_only: bool = True
    checkpoint_type: str = "unknown"
    license_id: str | None = None


@dataclass(frozen=True)
class LoRAOptions:
    """Matched adapter-training settings; module names stay architecture-specific."""

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ()
    bias: str = "none"
    quantization: str = "none"
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("LoRA rank must be positive")
        if self.alpha < 1:
            raise ValueError("LoRA alpha must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("LoRA dropout must be in [0, 1)")
        if self.quantization not in {"none", "4bit", "8bit"}:
            raise ValueError("LoRA quantization must be none, 4bit, or 8bit")


@dataclass(frozen=True)
class FineTuningModel:
    """Prepared trainable model plus verified exposure metadata."""

    model: Any
    tokenizer: Any
    profile: BackboneProfile
    total_parameters: int
    trainable_parameters: int
    lora_options: LoRAOptions


@dataclass(frozen=True)
class BackboneProfile:
    """Verified or explicitly unknown metadata used by the tournament and runtime."""

    model_id: str
    revision: str | None
    architecture: str
    checkpoint_type: str
    total_parameters: int | None = None
    active_parameters: int | None = None
    context_length: int | None = None
    tokenizer_id: str | None = None
    license_id: str | None = None
    modalities: tuple[str, ...] = ("text",)
    supports_hidden_states: bool = True
    supports_cache: bool = True
    supports_cache_reorder: bool = False
    supports_cache_clone: bool = False
    supports_left_padding: bool = False
    supports_lora: bool = False
    quantization_formats: tuple[str, ...] = ()
    trust_remote_code: bool = False


@dataclass(frozen=True)
class BackboneOutput:
    """Normalized result of a prefill or decode-step forward call."""

    last_hidden_state: Any
    cache: Any = None
    logits: Any = None


@dataclass(frozen=True)
class MemorySnapshot:
    """Process and accelerator memory in MiB, where unavailable values are ``None``."""

    process_rss_mib: float | None = None
    gpu_allocated_mib: float | None = None
    gpu_reserved_mib: float | None = None
    gpu_peak_allocated_mib: float | None = None
    gpu_peak_reserved_mib: float | None = None


@runtime_checkable
class BackboneAdapter(Protocol):
    """Architecture-specific operations required by a Clairlet decoding runtime.

    The adapter returns its native cache unchanged inside :class:`BackboneOutput`.
    It must implement clone/reorder correctly for that cache before advertising
    those capabilities in ``profile``. Constrained decoding and token selection
    remain in Clairlet rather than calling a model's free-form ``generate`` path.
    """

    profile: BackboneProfile
    model: Any
    tokenizer: Any
    device: Any
    dtype: Any
    eos_token_id: int | tuple[int, ...] | list[int] | None
    pad_token_id: int | None
    vocab_size: int
    hidden_size: int

    def render_prompt(
        self,
        system_text: str,
        user_text: str,
        *,
        mode: PromptMode = "instruct",
        enable_thinking: bool = False,
    ) -> str: ...

    def tokenize(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]: ...

    def forward(
        self,
        input_ids: Any,
        *,
        attention_mask: Any = None,
        position_ids: Any = None,
        cache: Any = None,
        use_cache: bool = True,
        output_hidden_states: bool = False,
    ) -> BackboneOutput: ...

    def project_logits(self, hidden_states: Any) -> Any: ...

    def score_token_ids(self, hidden_states: Any, token_ids: Any) -> Any: ...

    def reorder_cache(self, cache: Any, indices: Any) -> Any: ...

    def clone_cache(self, cache: Any, count: int) -> Any: ...

    def parameter_count(self) -> int: ...

    def memory_snapshot(self) -> MemorySnapshot: ...


@runtime_checkable
class BackboneLoader(Protocol):
    """Factory contract for model-family loaders with explicit security options."""

    def load(self, options: BackboneLoadOptions) -> BackboneAdapter: ...


@runtime_checkable
class FineTuningLoader(Protocol):
    """Architecture-specific trainable loading behind a matched Clairlet contract."""

    def load_for_finetuning(
        self,
        load_options: BackboneLoadOptions,
        lora_options: LoRAOptions,
    ) -> FineTuningModel: ...


@runtime_checkable
class ConstraintSession(Protocol):
    """One schema matcher advancing alongside a single independent field lane."""

    def fill_next_token_bitmask(self, bitmask: Any, row: int) -> Any: ...

    def accept_token(self, token_id: int) -> bool: ...

    def is_completed(self) -> bool: ...


@runtime_checkable
class ConstrainedDecodingEngine(Protocol):
    """Tokenizer-aware schema compilation and token-mask operations."""

    def compile_json_schema(
        self,
        schema: Mapping[str, Any],
        *,
        object_close: bool = False,
    ) -> Any: ...

    def create_session(self, grammar: Any) -> ConstraintSession: ...

    def allocate_token_bitmask(self, batch_size: int, vocab_size: int) -> Any: ...

    def apply_token_bitmask(self, scores: Any, bitmask: Any, rows: list[int]) -> None: ...
