"""PyTorch architecture tests for ClairletHead (skipped cleanly when torch is absent)."""

import pytest

torch = pytest.importorskip("torch")

from clairlet.models import (  # noqa: E402
    ClairletHead,
    ClairletHeadConfig,
    analyze_teacher_tensor_compatibility,
    compute_head_smoke_loss,
    estimate_clairlet_head_params,
    init_clairlet_head_from_teacher,
)


@pytest.mark.parametrize("route_width", [256, 512, 1024])
def test_clairlet_head_exact_param_counts_and_backward(route_width: int) -> None:
    cfg = ClairletHeadConfig(hidden_size=1024, route_width=route_width)
    expected = estimate_clairlet_head_params(cfg)["total_trainable_params"]
    head = ClairletHead(cfg)
    actual = sum(p.numel() for p in head.parameters())
    assert actual == expected

    hidden = torch.randn(40, 1024, requires_grad=True)
    views = {
        "query_positions": torch.tensor([32, 34, 36, 38]),
        "query_kinds": torch.tensor([0, 2, 3, 5]),
        "text_rows": torch.tensor([0]),
        "tags_rows": torch.empty(0, dtype=torch.long),
        "number_rows": torch.tensor([1]),
        "date_rows": torch.tensor([2]),
        "estimate_rows": torch.tensor([3]),
    }
    out = head.forward_lexical(hidden, 0, 30, views)
    loss = compute_head_smoke_loss(
        out,
        {
            "null": torch.tensor([0.0, 0.0, 1.0, 0.0]),
            "text_span": torch.tensor([5]),
            "number_sign": torch.tensor([0]),
            "number_exp": torch.tensor([14]),
            "date_month": torch.tensor([4]),
            "estimate_bin": torch.tensor([100]),
        },
    )
    loss.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()


def test_teacher_compatibility_report_shapes() -> None:
    rep = analyze_teacher_tensor_compatibility(1024, 4096)
    assert [r["route_width"] for r in rep] == [256, 512, 1024]
    assert rep[0]["router_decoder_shape_compatible"] is False
    assert rep[2]["router_decoder_shape_compatible"] is True


def test_init_clairlet_head_from_teacher_audit() -> None:
    teacher_like = ClairletHead(ClairletHeadConfig(hidden_size=2048, route_width=1024)).state_dict()
    student = ClairletHead(ClairletHeadConfig(hidden_size=1024, route_width=1024))
    audit = init_clairlet_head_from_teacher(student, teacher_like, freeze_copied_decoder=True)
    assert audit["copied_params"] > 30_000_000
    assert audit["frozen_params"] > 20_000_000
    assert "route_in.weight" in audit["randomly_initialized_names"]
    assert not student.route_layers[0].self_attn.in_proj_weight.requires_grad
    assert student.route_in.weight.requires_grad
