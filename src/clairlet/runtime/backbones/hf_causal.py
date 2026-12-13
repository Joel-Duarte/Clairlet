"""Generic Hugging Face causal-LM adapter for standard decoder architectures."""

from __future__ import annotations

import copy
import inspect
import resource
from collections.abc import Mapping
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


class HuggingFaceCausalBackbone:
    """Normalize standard ``AutoModelForCausalLM`` decoder and cache APIs."""

    def __init__(
        self,
        *,
        model: Any,
        decoder: Any,
        tokenizer: Any,
        head: Any,
        device: Any,
        dtype: Any,
        profile: BackboneProfile,
    ) -> None:
        self.model = model
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.head = head
        self.device = device
        self.dtype = dtype
        self.profile = profile
        self.eos_token_id = normalize_eos_token_ids(tokenizer.eos_token_id)
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.eos_token_id[0] if self.eos_token_id else None
            tokenizer.pad_token_id = self.pad_token_id
        self.vocab_size = int(head.weight.shape[0])
        self.hidden_size = int(head.weight.shape[1])

    def render_prompt(
        self,
        system_text: str,
        user_text: str,
        *,
        mode: PromptMode = "instruct",
        enable_thinking: bool = False,
    ) -> str:
        if mode == "instruct" and getattr(self.tokenizer, "chat_template", None):
            messages = [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_text},
            ]
            template = self.tokenizer.apply_chat_template
            kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            try:
                supports_thinking_flag = "enable_thinking" in inspect.signature(template).parameters
            except (TypeError, ValueError):
                supports_thinking_flag = False
            if supports_thinking_flag:
                kwargs["enable_thinking"] = enable_thinking
            return str(template(messages, **kwargs))
        bos = getattr(self.tokenizer, "bos_token", None) or ""
        return f"{bos}{system_text}\n\n{user_text}\n"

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
        parameters = inspect.signature(self.decoder.forward).parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
        kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": use_cache}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        if output_hidden_states:
            kwargs["output_hidden_states"] = True
        if cache is not None:
            cache_name = "cache" if "cache" in parameters else "past_key_values"
            kwargs[cache_name] = cache
        if not accepts_kwargs:
            kwargs = {key: value for key, value in kwargs.items() if key in parameters}
        output = self.decoder(**kwargs)
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            hidden_states = getattr(output, "hidden_states", None)
            if not hidden_states:
                raise TypeError("Causal backbone returned no last_hidden_state or hidden_states")
            hidden = hidden_states[-1]
        native_cache = getattr(output, "cache", None)
        if native_cache is None:
            native_cache = getattr(output, "past_key_values", None)
        return BackboneOutput(
            last_hidden_state=hidden,
            cache=native_cache,
            logits=getattr(output, "logits", None),
        )

    def project_logits(self, hidden_states: Any) -> Any:
        return self.head(hidden_states)

    def score_token_ids(self, hidden_states: Any, token_ids: Any) -> Any:
        import torch

        selected_ids = torch.as_tensor(token_ids, device=self.head.weight.device, dtype=torch.long)
        selected_weights = self.head.weight.index_select(0, selected_ids)
        selected_bias = getattr(self.head, "bias", None)
        if selected_bias is not None:
            selected_bias = selected_bias.index_select(0, selected_ids.to(selected_bias.device))
        return torch.nn.functional.linear(hidden_states, selected_weights, selected_bias)

    def reorder_cache(self, cache: Any, indices: Any) -> Any:
        if cache is None:
            return None
        if hasattr(cache, "reorder_cache"):
            result = cache.reorder_cache(indices)
            return cache if result is None else result
        if hasattr(cache, "batch_select_indices"):
            result = cache.batch_select_indices(indices)
            return cache if result is None else result
        if isinstance(cache, (tuple, list)):
            reordered = []
            for layer in cache:
                reordered.append(
                    tuple(
                        tensor.index_select(0, indices.to(tensor.device))
                        for tensor in layer
                    )
                )
            return tuple(reordered) if isinstance(cache, tuple) else reordered
        raise TypeError(f"Unsupported cache type for batch reordering: {type(cache).__name__}")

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


class HuggingFaceCausalLoader:
    """Load standard Transformers causal LMs with safe defaults and pinned revisions."""

    def load(self, options: BackboneLoadOptions) -> HuggingFaceCausalBackbone:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.cache_utils import Cache

        if options.inherited_adapter_path:
            raise NotImplementedError("Generic loader supports one PEFT adapter at a time")
        device = torch.device(options.device)
        dtype = resolve_torch_dtype(torch, options.dtype, str(device))
        model = AutoModelForCausalLM.from_pretrained(
            options.model_id,
            revision=options.revision,
            dtype=dtype,
            local_files_only=options.local_files_only,
            trust_remote_code=options.trust_remote_code,
            use_safetensors=True,
        )
        if options.adapter_path:
            model = PeftModel.from_pretrained(model, options.adapter_path, is_trainable=False)
        model.to(device).eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(
            options.model_id,
            revision=options.revision,
            local_files_only=options.local_files_only,
            trust_remote_code=options.trust_remote_code,
        )
        base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
        decoder = getattr(base_model, "base_model", None)
        if decoder is None or decoder is base_model:
            prefix = getattr(base_model, "base_model_prefix", "model")
            decoder = getattr(base_model, prefix, None)
        if decoder is None:
            raise TypeError(f"Cannot identify decoder module in {type(base_model).__name__}")
        head = base_model.get_output_embeddings()
        if head is None or not hasattr(head, "weight"):
            raise TypeError(f"{type(base_model).__name__} has no weight-backed output projection")
        config = base_model.config
        text_config = getattr(config, "text_config", config)
        parameters = {id(parameter): parameter.numel() for parameter in model.parameters()}
        total_parameters = sum(parameters.values())
        sparse_parameter_fields = (
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "num_experts_per_tok",
        )
        is_sparse = any(getattr(text_config, field, None) is not None for field in sparse_parameter_fields)
        max_context = getattr(text_config, "max_position_embeddings", None)
        if max_context is None:
            max_context = getattr(text_config, "max_sequence_length", None)
        modalities = ["text"]
        if getattr(config, "vision_config", None) is not None:
            modalities.append("vision")
        if any(
            getattr(config, attribute, None) is not None
            for attribute in ("audio_config", "speech_config")
        ):
            modalities.append("audio")
        if options.text_only and len(modalities) > 1:
            raise ValueError(
                "Generic causal loader found non-text components; use an architecture-specific "
                "text-only adapter or set text_only=False explicitly"
            )
        layer_types = getattr(text_config, "layer_types", ()) or ()
        implementation_markers = " ".join(
            [type(base_model).__name__, str(getattr(text_config, "model_type", "")), *map(str, layer_types)]
        ).lower()
        recurrent_markers = ("mamba", "deltanet", "gated_delta", "linear_attention", "olmicro", "liquid", "lfm", "rwkv")
        supports_left_padding = not any(
            marker in implementation_markers for marker in recurrent_markers
        )
        return HuggingFaceCausalBackbone(
            model=model,
            decoder=decoder,
            tokenizer=tokenizer,
            head=head,
            device=device,
            dtype=dtype,
            profile=BackboneProfile(
                model_id=options.model_id,
                revision=options.revision,
                architecture=type(base_model).__name__,
                checkpoint_type=options.checkpoint_type,
                total_parameters=total_parameters,
                active_parameters=None if is_sparse else total_parameters,
                context_length=max_context,
                tokenizer_id=str(getattr(tokenizer, "name_or_path", options.model_id)),
                license_id=options.license_id,
                modalities=tuple(modalities),
                supports_hidden_states=True,
                supports_cache=True,
                supports_cache_reorder=hasattr(Cache, "reorder_cache")
                or hasattr(Cache, "batch_select_indices"),
                supports_cache_clone=False,
                supports_left_padding=supports_left_padding,
                supports_lora=True,
                trust_remote_code=options.trust_remote_code,
            ),
        )
