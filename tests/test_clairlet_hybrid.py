"""Tests for hybrid ClairletModel routing, unsupported flags, Extractor API, and save/load equivalence."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_hybrid_extractor_routing_constraints_and_save_load(tmp_path: Path) -> None:
    import os

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    from clairlet import Extractor
    from clairlet.models.clairlet_model import ClairletModel, build_head_config

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", revision="2fc06364715b", local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3.5-0.8B", revision="2fc06364715b", dtype=dtype, local_files_only=True
    ).to(dev)
    backbone = get_peft_model(
        backbone,
        LoraConfig(r=8, lora_alpha=16, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]),
    )

    cm = ClairletModel(backbone, tok, build_head_config(route_width=256))
    ckpt_dir = tmp_path / "hybrid_ckpt"
    Extractor.save_checkpoint(cm, ckpt_dir, calibration={"null_threshold": 0.48, "null_temperature": 1.1})
    assert (ckpt_dir / "config.json").exists()
    assert (ckpt_dir / "clairlet_head.pt").exists()
    assert (ckpt_dir / "lora_adapter").exists()
    assert (ckpt_dir / "calibration.json").exists()

    ext = Extractor.from_pretrained(ckpt_dir, device=str(dev))
    assert ext.null_threshold == pytest.approx(0.48)
    assert ext.null_temperature == pytest.approx(1.1)

    fields = {
        "vendor": {"type": "text", "instructions": "Supplier name"},
        "quantity": {"type": "number", "integer": True},
        "unit_price": {"type": "number", "unit": "EUR"},
        "delivery_date": {"type": "date"},
        "total": {"type": "compute", "instructions": "Quantity multiplied by unit price", "unit": "EUR"},
        "is_confirmed": {"type": "boolean"},
        "items": {"type": "list", "items": "object"},
        "forecast_demand": {"type": "estimate"},
    }
    res1 = ext.extract(
        state="CONFIRMED ORDER: Northwind Chairs supplied 12 chairs at EUR 25 each on 2026-04-10.",
        fields=fields,
        max_new_tokens=64,
    )
    assert set(res1.keys()) == set(fields.keys())
    assert res1["vendor"]["route_used"].startswith("clairlet_head:")
    assert res1["quantity"]["route_used"] == "clairlet_head:number"
    assert res1["delivery_date"]["route_used"] == "clairlet_head:date"
    assert res1["total"]["route_used"] == "field_generation"
    assert res1["is_confirmed"]["route_used"] == "field_generation"
    assert res1["items"]["route_used"] == "field_generation"
    assert res1["forecast_demand"]["status"] == "unsupported"
    assert res1["forecast_demand"]["value"] is None

    # Save/load determinism check
    res2 = ext.extract(
        state="CONFIRMED ORDER: Northwind Chairs supplied 12 chairs at EUR 25 each on 2026-04-10.",
        fields=fields,
        max_new_tokens=64,
    )
    assert res1["vendor"]["p_null"] == res2["vendor"]["p_null"]
    assert res1["quantity"]["value"] == res2["quantity"]["value"]
