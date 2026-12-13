from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from clairlet.runtime.backbones.base import BackboneAdapter
from clairlet.runtime.backbones.liquid import (
    LFM2_5_1_2B_BASE,
    LFM2_5_2_6B,
    LFM2_5_2_6B_BASE,
    LFM2_5_230M,
    LFM3_1_7B,
    LiquidBackboneAdapter,
    profile_for_model,
)


class FakeCache:
    def __init__(self, rows: list[int] | None = None):
        self.rows = rows or [0]

    def batch_select_indices(self, indices):
        self.rows = [self.rows[int(index)] for index in indices]

    def batch_repeat_interleave(self, count):
        self.rows = [row for row in self.rows for _ in range(count)]


class FakeTokenizer:
    pad_token_id = None
    eos_token_id = 2
    bos_token = ""
    vocab_size = 12

    def __call__(self, prompt: str, **kwargs):
        self.last_kwargs = kwargs
        return {"input_ids": [[10, 11]]}

    def apply_chat_template(self, messages, **kwargs):
        return {"messages": messages, **kwargs} if kwargs.get("tokenize") else "rendered"


class FakeModel:
    config = SimpleNamespace(model_type="lfm3", hidden_size=8, vocab_size=12)

    def __init__(self):
        self.calls = []
        self.model = self

    def to(self, device):
        self.calls.append(("to", device))
        return self

    def eval(self):
        self.calls.append(("eval",))
        return self

    def forward(
        self,
        input_ids,
        *,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=True,
        output_hidden_states=False,
    ):
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            "output_hidden_states": output_hidden_states,
        }
        self.calls.append(("forward", kwargs))
        return SimpleNamespace(last_hidden_state="hidden", cache=past_key_values)

    __call__ = forward

    def generate(self, **kwargs):
        return kwargs

    def parameters(self):
        return [SimpleNamespace(numel=lambda: 3), SimpleNamespace(numel=lambda: 4)]


def test_profiles_capture_liquid_architecture_facts():
    lfm3 = profile_for_model(LFM3_1_7B)
    lfm25 = profile_for_model(LFM2_5_230M)
    assert lfm3.architecture == "lfm3"
    assert lfm3.revision == "f382538cba9c99c6706a608e91c567c7b530b751"
    assert lfm3.total_parameters == 1_730_000_000
    assert lfm3.context_length == 262_144
    assert lfm3.supports_cache_reorder is True
    assert lfm3.supports_cache_clone is True
    assert lfm3.supports_lora is True
    assert lfm3.trust_remote_code is True
    assert lfm25.architecture == "lfm2"
    assert lfm25.context_length == 32_768
    assert profile_for_model(LFM2_5_1_2B_BASE).total_parameters == 1_170_000_000
    assert profile_for_model(LFM2_5_1_2B_BASE).context_length == 32_768
    assert profile_for_model(LFM2_5_2_6B_BASE).total_parameters == 2_690_000_000
    assert profile_for_model(LFM2_5_2_6B_BASE).context_length == 128_000
    assert profile_for_model(LFM2_5_2_6B).checkpoint_type == "text-instruct"
    assert profile_for_model(LFM2_5_2_6B).context_length == 131_072
    assert profile_for_model("LiquidAI/LFM3-1.7B-Base").checkpoint_type == "text-base"
    with pytest.raises(ValueError, match="Unsupported Liquid"):
        profile_for_model("LiquidAI/not-a-text-checkpoint")


def test_adapter_renders_and_tokenizes_messages_with_checkpoint_template():
    adapter = LiquidBackboneAdapter(FakeModel(), FakeTokenizer(), LFM3_1_7B)

    prompt = adapter.render_prompt("Extract the field.", "The answer is 42.", mode="instruct")
    encoded = adapter.tokenize(prompt)

    assert prompt == "rendered"
    assert encoded["input_ids"] == [10, 11]
    assert adapter.render_prompt("Extract the field.", "The answer is 42.", mode="completion") == (
        "Extract the field.\n\nThe answer is 42.\n"
    )
    assert adapter.tokenizer.last_kwargs["add_special_tokens"] is False
    assert adapter.profile.model_id == LFM3_1_7B
    assert isinstance(adapter, BackboneAdapter)


def test_loader_requires_and_uses_explicit_remote_code_options(monkeypatch):
    model = FakeModel()
    tokenizer = FakeTokenizer()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            assert model_id == LFM3_1_7B
            assert kwargs["trust_remote_code"] is True
            assert kwargs["local_files_only"] is True
            assert kwargs["revision"] == "f382538cba9c99c6706a608e91c567c7b530b751"
            return model

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            assert model_id == LFM3_1_7B
            assert kwargs["trust_remote_code"] is True
            return tokenizer

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.24.1",
            AutoModelForCausalLM=FakeAutoModel,
            AutoTokenizer=FakeAutoTokenizer,
        ),
    )

    from clairlet.runtime.backbones.base import BackboneLoadOptions

    with pytest.raises(ValueError, match="explicit trust_remote_code=True"):
        LiquidBackboneAdapter.from_pretrained(BackboneLoadOptions(model_id=LFM3_1_7B))
    adapter = LiquidBackboneAdapter.from_pretrained(
        BackboneLoadOptions(model_id=LFM3_1_7B, trust_remote_code=True)
    )

    assert adapter.model is model
    assert adapter.tokenizer is tokenizer
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert model.calls == [("to", "cpu"), ("eval",)]


def test_adapter_delegates_forward_and_native_cache_operations():
    model = FakeModel()
    adapter = LiquidBackboneAdapter(model, FakeTokenizer(), LFM3_1_7B)
    cache = FakeCache([10, 20])

    output = adapter.forward(input_ids=[1], attention_mask=[1], cache=cache, use_cache=True)
    reordered = adapter.reorder_cache(cache, [1, 0])
    duplicated = adapter.clone_cache(cache, 2)

    assert output.cache is cache
    assert output.last_hidden_state == "hidden"
    assert model.calls[0][1]["past_key_values"] is cache
    assert reordered.rows == [20, 10]
    assert cache.rows == [10, 20]
    assert duplicated.rows == [10, 10, 20, 20]
    assert adapter.parameter_count() == 7


def test_cache_helpers_fail_clearly_when_cache_cannot_batch_select():
    adapter = LiquidBackboneAdapter(FakeModel(), FakeTokenizer(), LFM3_1_7B)

    with pytest.raises(NotImplementedError, match="row selection"):
        adapter.reorder_cache(object(), [0])
    with pytest.raises(NotImplementedError, match="batch repetition"):
        adapter.clone_cache(object(), 2)
