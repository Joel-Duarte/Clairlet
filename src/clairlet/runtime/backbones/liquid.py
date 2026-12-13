"""Transformers adapter for Liquid AI's compact text backbones."""

from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass, replace
from typing import Any, Mapping

from clairlet.runtime.backbones.base import (
    BackboneLoadOptions,
    BackboneOutput,
    BackboneProfile,
    MemorySnapshot,
    PromptMode,
    normalize_eos_token_ids,
    resolve_torch_dtype,
)

LFM3_1_7B = "LiquidAI/LFM3-1.7B"
LFM3_1_7B_BASE = "LiquidAI/LFM3-1.7B-Base"
LFM2_5_230M = "LiquidAI/LFM2.5-230M"
LFM2_5_230M_BASE = "LiquidAI/LFM2.5-230M-Base"
LFM2_5_350M = "LiquidAI/LFM2.5-350M"
LFM2_5_350M_BASE = "LiquidAI/LFM2.5-350M-Base"
LFM2_5_1_2B_BASE = "LiquidAI/LFM2.5-1.2B-Base"
LFM2_5_2_6B = "LiquidAI/LFM2.5-2.6B"
LFM2_5_2_6B_BASE = "LiquidAI/LFM2.5-2.6B-Base"

_CHECKPOINT_REVISIONS = {
    LFM3_1_7B: "f382538cba9c99c6706a608e91c567c7b530b751",
    LFM3_1_7B_BASE: "52affabf8b04f9e77dda82287582feff984472a0",
    LFM2_5_230M: "40cb2ad3b3044d5a41eee083a6103c8b523afa45",
    LFM2_5_230M_BASE: "9d2be5519834990d30996f878b6771cccbd24f2c",
    LFM2_5_350M: "9921cd4d82c0e3986887aa4b376f9446729ef8a3",
    LFM2_5_350M_BASE: "9960764e30892e01f29a6dc23df2533fcd8bd5ae",
    LFM2_5_1_2B_BASE: "7453bca97ca1e67754c4035a4b4c584e1c9dd725",
    LFM2_5_2_6B: "7141b56cd4650af95c7c7b86983443aed050c96a",
    LFM2_5_2_6B_BASE: "c57bdaed1ef166fe3095dda07f4a5e789ad5321e",
}

_LFM3_BASE_PROFILE = BackboneProfile(
    model_id=LFM3_1_7B,
    revision=None,
    architecture="lfm3",
    checkpoint_type="text-instruct",
    total_parameters=1_730_000_000,
    active_parameters=1_730_000_000,
    context_length=262_144,
    tokenizer_id=LFM3_1_7B,
    license_id="lfm1.0",
    supports_cache_reorder=True,
    supports_cache_clone=True,
    supports_lora=True,
    trust_remote_code=True,
)
_LFM2_5_230M_BASE_PROFILE = BackboneProfile(
    model_id=LFM2_5_230M,
    revision=None,
    architecture="lfm2",
    checkpoint_type="text-instruct",
    total_parameters=230_000_000,
    active_parameters=230_000_000,
    context_length=32_768,
    tokenizer_id=LFM2_5_230M,
    license_id="lfm1.0",
    supports_cache_reorder=True,
    supports_cache_clone=True,
    supports_lora=True,
)
_LFM2_5_350M_BASE_PROFILE = BackboneProfile(
    model_id=LFM2_5_350M,
    revision=None,
    architecture="lfm2",
    checkpoint_type="text-instruct",
    total_parameters=350_000_000,
    active_parameters=350_000_000,
    context_length=32_768,
    tokenizer_id=LFM2_5_350M,
    license_id="lfm1.0",
    supports_cache_reorder=True,
    supports_cache_clone=True,
    supports_lora=True,
)
_LFM2_5_1_2B_BASE_PROFILE = BackboneProfile(
    model_id=LFM2_5_1_2B_BASE,
    revision=None,
    architecture="lfm2",
    checkpoint_type="text-base",
    total_parameters=1_170_000_000,
    active_parameters=1_170_000_000,
    context_length=32_768,
    tokenizer_id=LFM2_5_1_2B_BASE,
    license_id="other",
    supports_cache_reorder=True,
    supports_cache_clone=True,
    supports_lora=True,
)
_LFM2_5_2_6B_BASE_PROFILE = BackboneProfile(
    model_id=LFM2_5_2_6B_BASE,
    revision=None,
    architecture="lfm2",
    checkpoint_type="text-base",
    total_parameters=2_690_000_000,
    active_parameters=2_690_000_000,
    context_length=128_000,
    tokenizer_id=LFM2_5_2_6B_BASE,
    license_id="lfm1.0",
    supports_cache_reorder=True,
    supports_cache_clone=True,
    supports_lora=True,
)
_LFM2_5_2_6B_PROFILE = BackboneProfile(
    **{
        **_LFM2_5_2_6B_BASE_PROFILE.__dict__,
        "model_id": LFM2_5_2_6B,
        "checkpoint_type": "text-instruct",
        "context_length": 131_072,
        "tokenizer_id": LFM2_5_2_6B,
    }
)


def profile_for_model(model_id: str) -> BackboneProfile:
    """Return official metadata for a supported Liquid text checkpoint."""
    profiles = {
        LFM3_1_7B: _LFM3_BASE_PROFILE,
        LFM3_1_7B_BASE: _LFM3_BASE_PROFILE,
        LFM2_5_230M: _LFM2_5_230M_BASE_PROFILE,
        LFM2_5_230M_BASE: _LFM2_5_230M_BASE_PROFILE,
        LFM2_5_350M: _LFM2_5_350M_BASE_PROFILE,
        LFM2_5_350M_BASE: _LFM2_5_350M_BASE_PROFILE,
        LFM2_5_1_2B_BASE: _LFM2_5_1_2B_BASE_PROFILE,
        LFM2_5_2_6B: _LFM2_5_2_6B_PROFILE,
        LFM2_5_2_6B_BASE: _LFM2_5_2_6B_BASE_PROFILE,
    }
    try:
        profile = profiles[model_id]
    except KeyError as exc:
        raise ValueError(f"Unsupported Liquid text checkpoint: {model_id!r}") from exc
    checkpoint_type = "text-base" if model_id.endswith("-Base") else "text-instruct"
    return BackboneProfile(
        **{
            **profile.__dict__,
            "model_id": model_id,
            "revision": _CHECKPOINT_REVISIONS[model_id],
            "checkpoint_type": checkpoint_type,
            "tokenizer_id": model_id,
        }
    )


@dataclass
class LiquidBackboneAdapter:
    """Thin model-specific wrapper over Transformers' Liquid causal LMs.

    Both LFM2.5 and LFM3 mix short-convolution and attention layers. The cache
    is model-native and carries recurrent convolution state as well as
    attention state; callers must pass it back intact.
    """

    model: Any
    tokenizer: Any
    model_id: str
    revision: str | None = None
    device: Any = "cpu"
    dtype: Any = "auto"
    profile: BackboneProfile | None = None

    def __post_init__(self) -> None:
        if self.profile is None:
            self.profile = profile_for_model(self.model_id)
        self.eos_token_id = normalize_eos_token_ids(self.tokenizer.eos_token_id)
        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None and self.eos_token_id:
            self.pad_token_id = self.eos_token_id[0]
            self.tokenizer.pad_token_id = self.pad_token_id
        base_model = (
            self.model.get_base_model()
            if hasattr(self.model, "get_base_model")
            else self.model
        )
        head = base_model.get_output_embeddings() if hasattr(base_model, "get_output_embeddings") else None
        config = getattr(base_model, "config", None)
        shape = getattr(getattr(head, "weight", None), "shape", None)
        self.head = head
        self.vocab_size = int(shape[0]) if shape else int(getattr(config, "vocab_size", 0))
        self.hidden_size = int(shape[1]) if shape else int(getattr(config, "hidden_size", 0))
        try:
            self.dtype = next(iter(self.model.parameters())).dtype
        except (AttributeError, StopIteration):
            pass

    @classmethod
    def from_pretrained(cls, options: BackboneLoadOptions) -> LiquidBackboneAdapter:
        """Load a Liquid checkpoint from Transformers using explicit options."""
        profile = profile_for_model(options.model_id)
        if profile.trust_remote_code and not options.trust_remote_code:
            raise ValueError(
                f"{options.model_id} requires explicit trust_remote_code=True after reviewing its code"
            )
        try:
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "LiquidBackboneAdapter requires the optional 'ml' dependencies "
                "(Transformers and PyTorch)."
            ) from exc

        if profile.architecture == "lfm3" and _version_tuple(transformers.__version__) < (5, 23, 0):
            raise RuntimeError(
                "LFM3 requires Transformers >=5.23.0; Liquid AI documents 5.23.0. "
                f"Found {transformers.__version__}."
            )
        common: dict[str, Any] = {"local_files_only": options.local_files_only}
        revision = options.revision or profile.revision
        profile = replace(profile, revision=revision)
        if revision is not None:
            common["revision"] = revision
        if profile.trust_remote_code:
            common["trust_remote_code"] = True

        model_kwargs = dict(common)
        if options.dtype != "auto":
            try:
                import torch
            except ImportError as exc:
                raise ImportError("An explicit model dtype requires the optional PyTorch dependency") from exc
            model_kwargs["dtype"] = resolve_torch_dtype(torch, options.dtype, options.device)

        model = AutoModelForCausalLM.from_pretrained(options.model_id, **model_kwargs)
        if options.inherited_adapter_path:
            raise NotImplementedError("Liquid adapter stacking is not verified for this checkpoint")
        if options.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError("Loading a Liquid LoRA adapter requires the optional PEFT package") from exc
            model = PeftModel.from_pretrained(model, options.adapter_path, is_trainable=False)
        tokenizer = AutoTokenizer.from_pretrained(options.model_id, **common)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            eos_ids = normalize_eos_token_ids(tokenizer.eos_token_id)
            if eos_ids:
                tokenizer.pad_token_id = eos_ids[0]
        model.to(options.device)
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            model_id=options.model_id,
            revision=revision,
            device=options.device,
            dtype=options.dtype,
            profile=profile,
        )

    def render_prompt(
        self,
        system_text: str,
        user_text: str,
        *,
        mode: PromptMode = "instruct",
        enable_thinking: bool = False,
    ) -> str:
        """Render extraction input in Liquid's tokenizer-defined ChatML style."""
        if mode not in {"instruct", "completion"}:
            raise ValueError(f"Unsupported Liquid prompt mode: {mode!r}")
        if mode == "completion":
            bos = getattr(self.tokenizer, "bos_token", None) or ""
            return f"{bos}{system_text}\n\n{user_text}\n" if system_text else f"{bos}{user_text}\n"
        messages = []
        if system_text:
            messages.append({"role": "system", "content": system_text})
        messages.append({"role": "user", "content": user_text})
        template_args: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
        if self.profile and self.profile.architecture == "lfm3":
            template_args["enable_thinking"] = enable_thinking
        return self.tokenizer.apply_chat_template(messages, **template_args)

    def tokenize(self, text: str, *, return_offsets_mapping: bool = False) -> Mapping[str, Any]:
        """Tokenize text to the native batch mapping consumed by Transformers."""
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            **({"return_offsets_mapping": True} if return_offsets_mapping else {}),
        )
        input_ids = encoded["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], (list, tuple)):
            if len(input_ids) != 1:
                raise ValueError("Liquid adapter tokenization expects exactly one prompt")
            input_ids = input_ids[0]
        encoded["input_ids"] = [int(token_id) for token_id in input_ids]
        return encoded

    def forward(
        self,
        input_ids: Any,
        *,
        attention_mask: Any = None,
        position_ids: Any = None,
        cache: Any = None,
        use_cache: bool = True,
        output_hidden_states: bool = False,
    ) -> BackboneOutput:
        """Run the decoder core and preserve its model-native recurrent cache."""
        base_model = (
            self.model.get_base_model()
            if hasattr(self.model, "get_base_model")
            else self.model
        )
        decoder = getattr(base_model, "model", None)
        if decoder is None:
            raise TypeError("Liquid causal LM does not expose its decoder as `.model`")
        parameters = inspect.signature(decoder.forward).parameters
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": use_cache}
        optional_values = {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "output_hidden_states": output_hidden_states,
        }
        for name, value in optional_values.items():
            if value is not None and (name in parameters or accepts_kwargs):
                kwargs[name] = value
            elif name == "output_hidden_states" and value and name in parameters:
                kwargs[name] = True
        if cache is not None:
            if "cache" in parameters:
                cache_name = "cache"
            elif "past_key_values" in parameters or accepts_kwargs:
                cache_name = "past_key_values"
            else:
                raise TypeError(
                    f"{type(decoder).__name__} forward does not accept a continuation cache"
                )
            kwargs[cache_name] = cache
        outputs = decoder(**kwargs)
        next_cache = getattr(outputs, "cache", None)
        if next_cache is None:
            next_cache = getattr(outputs, "past_key_values", None)
        return BackboneOutput(last_hidden_state=outputs.last_hidden_state, cache=next_cache)

    def project_logits(self, hidden_states: Any) -> Any:
        """Apply the checkpoint's output embedding projection."""
        return self.head(hidden_states)

    def score_token_ids(self, hidden_states: Any, token_ids: Any) -> Any:
        """Compute scores for only the vocabulary rows requested by a decoder."""
        import torch
        import torch.nn.functional as functional

        head = self.head
        if not hasattr(head, "weight"):
            return self.project_logits(hidden_states)[..., token_ids]
        ids = torch.as_tensor(token_ids, device=head.weight.device, dtype=torch.long)
        weights = head.weight.index_select(0, ids)
        bias = getattr(head, "bias", None)
        if bias is not None:
            bias = bias.index_select(0, ids.to(bias.device))
        return functional.linear(hidden_states, weights, bias)

    def reorder_cache(self, cache: Any, indices: Any) -> Any:
        """Select cache rows while preserving both convolution and attention state."""
        selector = getattr(cache, "batch_select_indices", None)
        if selector is None:
            raise NotImplementedError("Liquid cache does not support batch row selection")
        cloned = copy.deepcopy(cache)
        result = cloned.batch_select_indices(indices)
        return cloned if result is None else result

    def clone_cache(self, cache: Any, count: int) -> Any:
        """Duplicate a cache batch for independent decode branches."""
        if count < 1:
            raise ValueError("count must be positive")
        repeat = getattr(cache, "batch_repeat_interleave", None)
        if repeat is None:
            raise NotImplementedError("Liquid cache does not support batch repetition")
        cloned = copy.deepcopy(cache)
        result = cloned.batch_repeat_interleave(count)
        return cloned if result is None else result

    def parameter_count(self) -> int:
        """Count model parameters without depending on Transformers utilities."""
        return sum(parameter.numel() for parameter in self.model.parameters())

    def memory_snapshot(self) -> MemorySnapshot:
        """Report host and accelerator memory where those APIs are available."""
        try:
            import torch
        except ImportError:
            return MemorySnapshot()
        process_rss = None
        try:
            import psutil

            process_rss = psutil.Process().memory_info().rss / 1024**2
        except ImportError:
            pass
        device = torch.device(self.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            return MemorySnapshot(process_rss_mib=process_rss)
        mib = 1024**2
        return MemorySnapshot(
            process_rss_mib=process_rss,
            gpu_allocated_mib=torch.cuda.memory_allocated(device) / mib,
            gpu_reserved_mib=torch.cuda.memory_reserved(device) / mib,
            gpu_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / mib,
            gpu_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / mib,
        )


def _version_tuple(version: str) -> tuple[int, ...]:
    """Parse the numeric prefix of a package version without extra dependencies."""
    parts = []
    for component in version.split("."):
        digits = "".join(char for char in component if char.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)
