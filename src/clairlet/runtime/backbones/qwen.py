"""Optimized Qwen3.5 adapter used by the existing Flash runtime."""

from __future__ import annotations

import copy
import inspect
import resource
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from clairlet.runtime.backbones.base import (
    BackboneLoadOptions,
    BackboneOutput,
    BackboneProfile,
    MemorySnapshot,
    PromptMode,
    normalize_eos_token_ids,
    resolve_torch_dtype,
)


def _checkpoint_type_for_load(options: BackboneLoadOptions, adapter_path: Path | None) -> str:
    """Honor a caller's declared checkpoint type before inferring from load paths."""
    if options.checkpoint_type != "unknown":
        return options.checkpoint_type
    if adapter_path:
        return "task_tuned"
    if options.model_id.endswith("-Base"):
        return "base"
    return "instruction_tuned"


def _qwen_architecture_for_adapter_keys(keys: list[str]) -> str:
    """Identify the Qwen wrapper used when an adapter was trained."""
    conditional = any(".language_model.layers." in key for key in keys)
    causal = any(".model.layers." in key for key in keys)
    if conditional == causal:
        raise ValueError("Qwen adapter keys do not identify one supported model wrapper")
    return "conditional" if conditional else "causal"


def _qwen_adapter_architecture(adapter_path: str | None) -> str:
    """Read only safetensors metadata to choose the adapter's matching Qwen class."""
    if adapter_path is None:
        return "causal"
    adapter_dir = Path(adapter_path)
    weights = adapter_dir / "adapter_model.safetensors"
    if not adapter_dir.is_dir() or not weights.is_file():
        raise FileNotFoundError(f"Qwen adapter weights are missing: {adapter_dir}")
    from safetensors import safe_open

    with safe_open(str(weights), framework="pt", device="cpu") as checkpoint:
        return _qwen_architecture_for_adapter_keys(list(checkpoint.keys()))


class Qwen35Backbone:
    """Qwen3.5 model operations with the existing validated GDN fast path."""

    def __init__(self, model: Any, tokenizer: Any, trunk: Any, head: Any, device: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.trunk = trunk
        self.head = head
        self.device = device
        self.dtype = next(iter(model.parameters())).dtype
        self.eos_token_id = normalize_eos_token_ids(tokenizer.eos_token_id)
        self.pad_token_id = tokenizer.pad_token_id
        self.vocab_size = int(head.weight.shape[0])
        self.hidden_size = int(head.weight.shape[1])
        embed = getattr(trunk, "embed_tokens", None)
        embed_weight = getattr(embed, "weight", None)
        self.tied_weights_preserved = bool(
            embed_weight is not None
            and embed_weight.data_ptr() == head.weight.data_ptr()
        )
        params = {id(parameter): parameter.numel() for parameter in model.parameters()}
        config = getattr(model, "config", None)
        text_config = getattr(config, "text_config", config)
        self.profile = BackboneProfile(
            model_id=str(getattr(config, "_name_or_path", "Qwen/Qwen3.5-0.8B")),
            revision=None,
            architecture=type(model).__name__,
            checkpoint_type="task_tuned",
            total_parameters=sum(params.values()),
            active_parameters=sum(params.values()),
            context_length=getattr(text_config, "max_position_embeddings", None),
            tokenizer_id=str(getattr(tokenizer, "name_or_path", "")) or None,
            license_id="Apache-2.0",
            modalities=("text",),
            supports_hidden_states=True,
            supports_cache=True,
            supports_cache_reorder=True,
            supports_cache_clone=True,
            supports_left_padding=True,
            supports_lora=True,
            trust_remote_code=False,
        )

    @classmethod
    def from_components(
        cls,
        *,
        model: Any,
        tokenizer: Any,
        trunk: Any,
        head: Any,
        device: Any,
        model_id: str,
        revision: str,
        checkpoint_type: str,
    ) -> Qwen35Backbone:
        """Construct from loaded components; kept explicit for testable adapter loading."""
        adapter = cls(model, tokenizer, trunk, head, device)
        adapter.profile = BackboneProfile(
            **{
                **adapter.profile.__dict__,
                "model_id": model_id,
                "revision": revision,
                "checkpoint_type": checkpoint_type,
            }
        )
        return adapter

    def render_prompt(
        self,
        system_text: str,
        user_text: str,
        *,
        mode: PromptMode = "instruct",
        enable_thinking: bool = False,
    ) -> str:
        if mode == "completion":
            bos = getattr(self.tokenizer, "bos_token", None) or ""
            return f"{bos}{system_text}\n\n{user_text}\n"
        return self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def tokenize(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]:
        return self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=return_offsets_mapping,
        )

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
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "cache": cache,
            "use_cache": use_cache,
        }
        if output_hidden_states:
            kwargs["output_hidden_states"] = True
        output = self.trunk(**kwargs)
        return BackboneOutput(last_hidden_state=output.last_hidden_state, cache=output.cache)

    def project_logits(self, hidden_states: Any) -> Any:
        return self.head(hidden_states)

    def score_token_ids(self, hidden_states: Any, token_ids: Any) -> Any:
        import torch

        selected_ids = torch.as_tensor(token_ids, device=self.head.weight.device, dtype=torch.long)
        selected_weights = self.head.weight.index_select(0, selected_ids)
        return hidden_states @ selected_weights.transpose(0, 1)

    def reorder_cache(self, cache: Any, indices: Any) -> Any:
        result = cache.reorder_cache(indices)
        return cache if result is None else result

    def clone_cache(self, cache: Any, count: int) -> Any:
        import torch

        if count < 1:
            raise ValueError("A cloned cache batch must contain at least one row")
        cloned = copy.deepcopy(cache)
        indices = torch.zeros(count, device=self.device, dtype=torch.long)
        return self.reorder_cache(cloned, indices)

    def parameter_count(self) -> int:
        return int(self.profile.total_parameters or 0)

    def memory_snapshot(self) -> MemorySnapshot:
        import torch

        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if getattr(self.device, "type", None) != "cuda":
            return MemorySnapshot(process_rss_mib=float(rss_mib))
        return MemorySnapshot(
            process_rss_mib=float(rss_mib),
            gpu_allocated_mib=float(torch.cuda.memory_allocated(self.device) / 2**20),
            gpu_reserved_mib=float(torch.cuda.memory_reserved(self.device) / 2**20),
            gpu_peak_allocated_mib=float(torch.cuda.max_memory_allocated(self.device) / 2**20),
            gpu_peak_reserved_mib=float(torch.cuda.max_memory_reserved(self.device) / 2**20),
        )


class Qwen35BackboneLoader:
    """Load the pinned Qwen3.5 model and optional Clairlet PEFT adapters."""

    def load(self, options: BackboneLoadOptions) -> Qwen35Backbone:
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_mod

        if options.trust_remote_code:
            raise ValueError("Qwen3.5 uses native Transformers code; remote code is not required")
        for fn_name in (
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "torch_chunk_gated_delta_rule",
            "torch_recurrent_gated_delta_rule",
        ):
            setattr(qwen_mod, fn_name, inspect.unwrap(getattr(qwen_mod, fn_name)))

        device = torch.device(options.device)
        dtype = resolve_torch_dtype(torch, options.dtype, str(device))
        adapter_paths = [
            path for path in (options.inherited_adapter_path, options.adapter_path)
            if path is not None
        ]
        architectures = {_qwen_adapter_architecture(path) for path in adapter_paths}
        if len(architectures) > 1:
            raise ValueError("Qwen adapters trained against different model wrappers cannot be combined")
        architecture = next(iter(architectures), "causal")
        model_class = (
            Qwen3_5ForConditionalGeneration if architecture == "conditional"
            else Qwen3_5ForCausalLM
        )
        base = model_class.from_pretrained(
            options.model_id,
            revision=options.revision,
            dtype=dtype,
            local_files_only=options.local_files_only,
            attn_implementation="sdpa",
        )
        if architecture == "conditional" and options.text_only and hasattr(base.model, "visual"):
            base.model.visual = None

        adapter_path = Path(options.adapter_path) if options.adapter_path else None
        inherited_path = Path(options.inherited_adapter_path) if options.inherited_adapter_path else None
        if inherited_path:
            model = PeftModel.from_pretrained(
                base,
                inherited_path,
                adapter_name="inherited",
                is_trainable=False,
            )
            if adapter_path:
                model.load_adapter(adapter_path, adapter_name="slot_v2", is_trainable=False)
                model.base_model.set_adapter(["inherited", "slot_v2"])
        else:
            model = (
                PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
                if adapter_path
                else base
            )
        model.to(device).eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(
            options.model_id,
            revision=options.revision,
            local_files_only=options.local_files_only,
        )
        return Qwen35Backbone.from_components(
            model=model,
            tokenizer=tokenizer,
            trunk=base.model if architecture == "causal" else base.model.language_model,
            head=base.lm_head,
            device=device,
            model_id=options.model_id,
            revision=options.revision or "",
            checkpoint_type=_checkpoint_type_for_load(options, adapter_path),
        )
