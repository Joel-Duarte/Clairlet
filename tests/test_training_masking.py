"""Regression tests for audited Experiment A SFT masking, shuffling, loss weighting, and disjointness."""

from __future__ import annotations

import pytest

from clairlet.training.sft_trainer import (
    assert_disjoint_splits,
    build_masked_sft_tokens,
    shifted_supervised_token_count,
    shuffled_epoch_indices,
)


class _DummyTokenizer:
    eos_token_id = 999

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        eos = "<|im_end|>"
        if text.endswith(eos):
            body = text[: -len(eos)]
            return [ord(c) for c in body] + [self.eos_token_id]
        return [ord(c) for c in text]


def test_assistant_only_loss_masking_and_eos() -> None:
    tok = _DummyTokenizer()
    prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    completion = '{"ok": true}<|im_end|>'
    item = build_masked_sft_tokens(prompt, completion, tok, max_seq_len=256)
    assert item is not None
    p_len = len(tok.encode(prompt))
    c_ids = tok.encode(completion)
    assert item["labels"][:p_len] == [-100] * p_len
    assert item["labels"][p_len:] == c_ids
    assert item["input_ids"][-1] == tok.eos_token_id
    assert len(item["input_ids"]) == len(item["labels"]) == p_len + len(c_ids)


def test_over_max_seq_len_never_silently_truncates_completion() -> None:
    tok = _DummyTokenizer()
    prompt = "a" * 100
    completion = '{"ok": true}<|im_end|>'
    # Prompt fits in max_seq_len=105, but prompt+completion (113) does not -> must return None!
    assert build_masked_sft_tokens(prompt, completion, tok, max_seq_len=105) is None
    assert build_masked_sft_tokens(prompt, completion, tok, max_seq_len=50) is None
    assert build_masked_sft_tokens(prompt, '{"missing_eos": 1}', tok, max_seq_len=256, require_eos=True) is None


def test_assert_disjoint_splits_catches_overlap() -> None:
    train = [{"record_id": "r1", "document_id": "d1"}]
    val_ok = [{"record_id": "r2", "document_id": "d2"}]
    assert_disjoint_splits(train, val_ok)

    with pytest.raises(ValueError, match="record_id"):
        assert_disjoint_splits(train, [{"record_id": "r1", "document_id": "d9"}])
    with pytest.raises(ValueError, match="document_id"):
        assert_disjoint_splits(train, [{"record_id": "r9", "document_id": "d1"}])


def test_shuffled_epoch_resume_continuity() -> None:
    order0 = shuffled_epoch_indices(20, seed=42, epoch=0)
    order1 = shuffled_epoch_indices(20, seed=42, epoch=1)
    assert sorted(order0) == list(range(20))
    assert order0 != list(range(20))
    assert order0 != order1
    # Simulated interruption at cursor=12 -> resuming uses same permutation and sees remaining 8 without repeats
    seen_before = order0[:12]
    seen_after = order0[12:]
    assert len(set(seen_before) & set(seen_after)) == 0
    assert sorted(seen_before + seen_after) == list(range(20))


def test_shifted_supervised_token_count() -> None:
    pytest.importorskip("torch")

    from clairlet.training.sft_trainer import _collate_batch

    tok = _DummyTokenizer()
    a = build_masked_sft_tokens("abc", "xy<|im_end|>", tok, max_seq_len=32)
    b = build_masked_sft_tokens("abcdef", "z<|im_end|>", tok, max_seq_len=32)
    assert a is not None and b is not None
    batch = _collate_batch([a, b], pad_id=0)
    # Pad tokens at end of sequence a must have label -100
    assert batch["labels"][0, -2:].tolist() == [-100, -100]
    assert shifted_supervised_token_count(batch["labels"]) == 3 + 2
