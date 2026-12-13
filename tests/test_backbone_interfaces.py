from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from clairlet.runtime.backbones import (
    BackboneLoader,
    BackboneLoadOptions,
    BackboneOutput,
    BackboneProfile,
    ConfidenceSummary,
    FieldBatchLimits,
    FineTuningLoader,
    HuggingFaceCausalBackbone,
    IndependentFieldBatcher,
    LoRAOptions,
    normalize_eos_token_ids,
    prompt_mode_for_checkpoint,
    resolve_torch_dtype,
    summarize_token_logprobs,
)
from clairlet.runtime.backbones.qwen import (
    Qwen35Backbone,
    Qwen35BackboneLoader,
    _checkpoint_type_for_load,
    _qwen_architecture_for_adapter_keys,
)


@pytest.mark.parametrize("architecture", ["causal", "conditional"])
def test_qwen_loader_uses_adapter_training_wrapper(monkeypatch, architecture: str) -> None:
    import sys

    calls = {}
    fake_trunk = object()
    wrapped_model = (
        SimpleNamespace(language_model=fake_trunk, visual=object())
        if architecture == "conditional"
        else fake_trunk
    )
    base = SimpleNamespace(model=wrapped_model, lm_head=object())
    fake_head = base.lm_head

    class FakeCausalModelClass:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["model_class"] = cls
            calls["model_id"] = model_id
            calls["model_kwargs"] = kwargs
            return base

    class FakeConditionalModelClass(FakeCausalModelClass):
        pass

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["tokenizer"] = (model_id, kwargs)
            return object()

    class FakeLoadedModel:
        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            return self

        def requires_grad_(self, enabled):
            calls["requires_grad"] = enabled
            return self

    fake_loaded = FakeLoadedModel()

    class FakePEFTLoader:
        @staticmethod
        def from_pretrained(model, adapter_path, **kwargs):
            calls["peft_model"] = model
            calls["adapter_path"] = adapter_path
            calls["peft_kwargs"] = kwargs
            return fake_loaded

    def kernel():
        return None

    modeling_qwen = ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")
    for name in (
        "causal_conv1d_fn", "causal_conv1d_update",
        "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
    ):
        setattr(modeling_qwen, name, kernel)
    qwen_package = ModuleType("transformers.models.qwen3_5")
    qwen_package.__path__ = []
    qwen_package.modeling_qwen3_5 = modeling_qwen
    models_package = ModuleType("transformers.models")
    models_package.__path__ = []
    models_package.qwen3_5 = qwen_package
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = FakeTokenizer
    transformers.Qwen3_5ForCausalLM = FakeCausalModelClass
    transformers.Qwen3_5ForConditionalGeneration = FakeConditionalModelClass
    transformers.models = models_package
    peft = ModuleType("peft")
    peft.PeftModel = FakePEFTLoader
    fake_device = SimpleNamespace(type="cuda", __str__=lambda self: "cuda")
    torch = ModuleType("torch")
    torch.device = lambda value: fake_device
    torch.bfloat16 = "bf16"
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.models", models_package)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_5", qwen_package)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_5.modeling_qwen3_5", modeling_qwen)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(
        Qwen35Backbone,
        "from_components",
        classmethod(lambda cls, **kwargs: calls.update(components=kwargs) or "loaded"),
    )
    monkeypatch.setattr(
        "clairlet.runtime.backbones.qwen._qwen_adapter_architecture",
        lambda _path: architecture,
    )

    result = Qwen35BackboneLoader().load(BackboneLoadOptions(
        model_id="Qwen/Qwen3.5-4B",
        revision="a" * 40,
        device="cuda",
        dtype="bfloat16",
        adapter_path="/tmp/adapter",
        checkpoint_type="trained",
    ))

    assert result == "loaded"
    expected_class = (
        FakeConditionalModelClass if architecture == "conditional" else FakeCausalModelClass
    )
    assert calls["model_class"] is expected_class
    assert calls["peft_model"] is base
    assert calls["adapter_path"].as_posix() == "/tmp/adapter"
    assert calls["components"]["trunk"] is fake_trunk
    assert calls["components"]["head"] is fake_head
    assert calls["device"] is fake_device
    if architecture == "conditional":
        assert base.model.visual is None


def test_qwen_adapter_metadata_selects_the_training_wrapper() -> None:
    assert _qwen_architecture_for_adapter_keys([
        "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.weight",
    ]) == "causal"
    assert _qwen_architecture_for_adapter_keys([
        "base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.lora_A.weight",
    ]) == "conditional"
    with pytest.raises(ValueError, match="do not identify"):
        _qwen_architecture_for_adapter_keys(["unrecognized.adapter.key"])


def test_backbone_profile_captures_verified_metadata_and_unknowns() -> None:
    profile = BackboneProfile(
        model_id="example/model",
        revision="abc123",
        architecture="ExampleForCausalLM",
        checkpoint_type="instruction_tuned",
        total_parameters=1_000_000_000,
        active_parameters=400_000_000,
        context_length=32_768,
        supports_cache_reorder=True,
        supports_cache_clone=True,
        quantization_formats=("int8", "int4"),
    )

    assert profile.total_parameters == 1_000_000_000
    assert profile.active_parameters == 400_000_000
    assert profile.modalities == ("text",)
    assert profile.supports_cache_clone is True
    with pytest.raises(FrozenInstanceError):
        profile.revision = "main"  # type: ignore[misc]


def test_backbone_load_options_default_to_local_without_remote_code() -> None:
    options = BackboneLoadOptions(model_id="example/model", revision="abc123")

    assert options.device == "cpu"
    assert options.local_files_only is True
    assert options.trust_remote_code is False


@pytest.mark.parametrize(
    ("checkpoint_type", "adapter_path", "model_id", "expected"),
    [
        ("trained", "adapter", "Qwen/Qwen3.5-0.8B-Base", "trained"),
        ("instruction_tuned", "adapter", "Qwen/Qwen3.5-0.8B-Base", "instruction_tuned"),
        ("unknown", "adapter", "Qwen/Qwen3.5-0.8B-Base", "task_tuned"),
        ("unknown", None, "Qwen/Qwen3.5-0.8B-Base", "base"),
        ("unknown", None, "Qwen/Qwen3.5-0.8B", "instruction_tuned"),
    ],
)
def test_qwen_checkpoint_type_honors_explicit_contract_before_inference(
    checkpoint_type: str,
    adapter_path: str | None,
    model_id: str,
    expected: str,
) -> None:
    options = BackboneLoadOptions(
        model_id=model_id,
        checkpoint_type=checkpoint_type,
    )

    assert _checkpoint_type_for_load(
        options,
        Path(adapter_path) if adapter_path is not None else None,
    ) == expected


@pytest.mark.parametrize("checkpoint_type", ["base", "pretrained_base", "text-base"])
def test_pretrained_base_checkpoint_uses_completion_prompt(checkpoint_type: str) -> None:
    assert prompt_mode_for_checkpoint(checkpoint_type) == "completion"


def test_instruction_checkpoint_uses_instruction_prompt() -> None:
    assert prompt_mode_for_checkpoint("text-instruct") == "instruct"


def test_eos_metadata_normalizes_scalar_and_multiple_ids() -> None:
    assert normalize_eos_token_ids(2) == (2,)
    assert normalize_eos_token_ids([2, 3]) == (2, 3)
    assert normalize_eos_token_ids(None) == ()


def test_dtype_resolution_uses_shared_names_and_device_defaults() -> None:
    fake_torch = SimpleNamespace(bfloat16="bf16", float32="fp32", float16="fp16")
    assert resolve_torch_dtype(fake_torch, "auto", "cuda:0") == "bf16"
    assert resolve_torch_dtype(fake_torch, "auto", "cpu") == "fp32"
    assert resolve_torch_dtype(fake_torch, "fp16", "cuda:0") == "fp16"


def test_lora_options_validate_matched_training_settings() -> None:
    options = LoRAOptions(rank=8, alpha=16, target_modules=("q_proj", "v_proj"))
    assert options.rank == 8
    assert options.target_modules == ("q_proj", "v_proj")
    with pytest.raises(ValueError, match="LoRA rank must be positive"):
        LoRAOptions(rank=0)


def test_finetuning_loader_protocol_exposes_family_specific_preparation() -> None:
    class Loader:
        def load_for_finetuning(self, load_options, lora_options):
            return load_options, lora_options

    assert isinstance(Loader(), FineTuningLoader)


def test_backbone_output_keeps_native_cache_and_optional_logits() -> None:
    cache = object()
    hidden = object()
    logits = object()

    result = BackboneOutput(last_hidden_state=hidden, cache=cache, logits=logits)

    assert result.last_hidden_state is hidden
    assert result.cache is cache
    assert result.logits is logits


def test_shared_confidence_summary_handles_empty_and_scored_sequences() -> None:
    assert summarize_token_logprobs([]) == ConfidenceSummary(None, None, 0)
    summary = summarize_token_logprobs([-0.1, -0.3])
    assert summary.mean_probability == pytest.approx(0.818731)
    assert summary.minimum_probability == pytest.approx(0.740818)
    assert summary.token_count == 2


def test_backbone_loader_protocol_uses_explicit_load_options() -> None:
    class Loader:
        def load(self, options: BackboneLoadOptions) -> object:
            return options

    loader = Loader()

    assert isinstance(loader, BackboneLoader)
    assert loader.load(BackboneLoadOptions(model_id="example/model")).model_id == "example/model"


def test_qwen_adapter_normalizes_forward_and_prompt_operations() -> None:
    class Parameter:
        dtype = "float32"

        def numel(self) -> int:
            return 12

    parameter = Parameter()

    class Model:
        config = SimpleNamespace(_name_or_path="Qwen/Qwen3.5-0.8B", max_position_embeddings=32_768)

        def parameters(self):
            return iter([parameter])

    class Tokenizer:
        eos_token_id = 2
        pad_token_id = 0
        all_special_ids = [0, 2]
        name_or_path = "qwen-tokenizer"

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return f"{messages[0]['content']}|{messages[1]['content']}"

        def __call__(self, text, **kwargs):
            assert kwargs["add_special_tokens"] is False
            return {"input_ids": [1, 2]}

    class Weight:
        shape = (5, 3)

        def data_ptr(self) -> int:
            return 0

    class Head:
        weight = Weight()

    class Trunk:
        embed_tokens = SimpleNamespace(weight=Weight())

        def __call__(self, **kwargs):
            assert kwargs["use_cache"] is True
            return SimpleNamespace(last_hidden_state="hidden", cache="native-cache")

    adapter = Qwen35Backbone.from_components(
        model=Model(),
        tokenizer=Tokenizer(),
        trunk=Trunk(),
        head=Head(),
        device=SimpleNamespace(type="cpu"),
        model_id="Qwen/Qwen3.5-0.8B",
        revision="abc123",
        checkpoint_type="task_tuned",
    )

    assert adapter.render_prompt("system", "request") == "system|request"
    assert adapter.render_prompt("system", "request", mode="completion").startswith("system\n")
    assert adapter.tokenize("prompt")["input_ids"] == [1, 2]
    output = adapter.forward([1, 2], use_cache=True)
    assert output.last_hidden_state == "hidden"
    assert output.cache == "native-cache"
    assert adapter.profile.revision == "abc123"
    assert adapter.profile.supports_cache_clone is True


def test_huggingface_adapter_normalizes_standard_past_key_values() -> None:
    class Decoder:
        def forward(
            self,
            input_ids,
            *,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            use_cache=True,
        ):
            assert past_key_values == "old-cache"
            assert attention_mask == [1, 1]
            assert use_cache is True
            return SimpleNamespace(last_hidden_state="hidden", past_key_values="new-cache")

        __call__ = forward

    class Tokenizer:
        eos_token_id = 2
        pad_token_id = 0
        bos_token = "<s>"
        chat_template = None

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2]}

    class Weight:
        shape = (5, 3)

    class Head:
        weight = Weight()

    profile = BackboneProfile(
        model_id="example/model",
        revision="abc123",
        architecture="LlamaForCausalLM",
        checkpoint_type="base",
        supports_cache_reorder=False,
        supports_cache_clone=False,
    )
    adapter = HuggingFaceCausalBackbone(
        model=object(),
        decoder=Decoder(),
        tokenizer=Tokenizer(),
        head=Head(),
        device=SimpleNamespace(type="cpu"),
        dtype="float32",
        profile=profile,
    )

    assert adapter.render_prompt("extract", "document", mode="completion") == (
        "<s>extract\n\ndocument\n"
    )
    output = adapter.forward(
        [1, 2],
        attention_mask=[1, 1],
        cache="old-cache",
        use_cache=True,
    )
    assert output.last_hidden_state == "hidden"
    assert output.cache == "new-cache"


def test_huggingface_finite_option_scores_include_output_bias() -> None:
    torch = pytest.importorskip("torch")

    class Tokenizer:
        eos_token_id = 2
        pad_token_id = 0

    class Head:
        weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        bias = torch.tensor([0.1, 0.2, 0.3])

    adapter = HuggingFaceCausalBackbone(
        model=object(),
        decoder=object(),
        tokenizer=Tokenizer(),
        head=Head(),
        device=SimpleNamespace(type="cpu"),
        dtype="float32",
        profile=BackboneProfile(
            model_id="example/model",
            revision="abc123",
            architecture="DenseForCausalLM",
            checkpoint_type="instruction_tuned",
        ),
    )
    hidden = torch.tensor([[2.0, 3.0]])
    scores = adapter.score_token_ids(hidden, [2, 0])
    assert torch.allclose(scores, torch.tensor([[5.3, 2.1]]))


def test_flash_accepts_family_adapter_without_qwen_loader(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import clairlet.runtime.flash as flash_module

    class Tokenizer:
        eos_token_id = [2, 3]
        pad_token_id = None
        all_special_ids = [2, 3, 4]
        name_or_path = "fake-tokenizer"

        def __call__(self, text, **kwargs):
            return {"input_ids": [1]}

        def decode(self, tokens, **kwargs):
            return "A"

    class Engine:
        def __init__(self, tokenizer, *, vocab_size, stop_token_ids):
            self.stop_token_ids = stop_token_ids
            self.xgr = SimpleNamespace()
            self.compiler = object()

    class Backend:
        profile = BackboneProfile(
            model_id="family/model",
            revision="abc123",
            architecture="FamilyForCausalLM",
            checkpoint_type="text-base",
            supports_left_padding=False,
        )
        model = object()
        tokenizer = Tokenizer()
        device = torch.device("cpu")
        dtype = torch.float32
        eos_token_id = (2, 3)
        pad_token_id = None
        vocab_size = 5
        hidden_size = 4

        def tokenize(self, text):
            return {"input_ids": [1]}

        def memory_snapshot(self):
            from clairlet.runtime.backbones import MemorySnapshot

            return MemorySnapshot(process_rss_mib=1.0)

    monkeypatch.setattr(flash_module, "XGrammarConstraintEngine", Engine)
    extractor = flash_module.FlashExtractor(
        device="cpu",
        config=flash_module.FlashConfig(model_id="family/model"),
        backbone=Backend(),
    )
    assert extractor.prompt_mode == "completion"
    assert extractor.eos_ids == (2, 3)
    assert extractor.pad == 2
    assert extractor.constraint_engine.stop_token_ids == [2, 3]
    assert extractor.batches(
        [SimpleNamespace(name="a", ids=[1, 2], grammar=None, cap=2),
         SimpleNamespace(name="b", ids=[1], grammar=None, cap=2)]
    ) == [
        [SimpleNamespace(name="a", ids=[1, 2], grammar=None, cap=2)],
        [SimpleNamespace(name="b", ids=[1], grammar=None, cap=2)],
    ]


def test_flash_rejects_non_qwen_checkpoint_without_explicit_adapter() -> None:
    pytest.importorskip("torch")
    from clairlet.runtime.flash import FlashConfig, FlashExtractor

    with pytest.raises(ValueError, match="requires an explicit family-specific backbone_loader"):
        FlashExtractor(device="cpu", config=FlashConfig(model_id="example/non-qwen"))


def test_independent_field_batching_respects_lane_and_padded_token_budgets() -> None:
    class Slot:
        def __init__(self, name: str, length: int) -> None:
            self.name = name
            self.ids = list(range(length))
            self.grammar = None
            self.cap = 8

    slots = [Slot("a", 5), Slot("b", 4), Slot("c", 3), Slot("d", 2)]
    limits = FieldBatchLimits(max_lanes=3, max_padded_tokens=10)
    batches = IndependentFieldBatcher(limits).batches(slots)

    assert [[slot.name for slot in batch] for batch in batches] == [["a", "b"], ["c", "d"]]
    assert all(len(batch) <= limits.max_lanes for batch in batches)
    assert all(max(len(slot.ids) for slot in batch) * len(batch) <= limits.max_padded_tokens for batch in batches)


def test_independent_field_batching_rejects_a_prompt_over_the_budget() -> None:
    class Slot:
        name = "too-long"
        ids = list(range(11))
        grammar = None
        cap = 8

    batcher = IndependentFieldBatcher(FieldBatchLimits(max_lanes=2, max_padded_tokens=10))

    with pytest.raises(ValueError, match="exceeding the 10-token batch budget"):
        batcher.batches([Slot()])


def test_independent_field_batching_can_protect_recurrent_state_from_padding() -> None:
    class Slot:
        def __init__(self, name: str, length: int) -> None:
            self.name = name
            self.ids = list(range(length))
            self.grammar = None
            self.cap = 8

    limits = FieldBatchLimits(max_lanes=4, max_padded_tokens=100, equal_length_only=True)
    batches = IndependentFieldBatcher(limits).batches(
        [Slot("a", 5), Slot("b", 5), Slot("c", 4)]
    )
    assert [[slot.name for slot in batch] for batch in batches] == [["a", "b"], ["c"]]
