"""Priority 1 converter: CORD-v2 (`naver-clova-ix/cord-v2`) receipt extraction.

Key guarantees:
- Pinned commit SHA `7f0115a4b758a71d6473b8d085751692da2fef98` (`CC-BY-4.0`).
- Official TRAIN split ONLY (4 parquet shards; never reads validation or test for training).
- Downloads ONLY the `ground_truth` JSON column via Parquet column pruning (ZERO image bytes!).
- Reconstructs realistic reading-order receipt text purely from `valid_line` OCR word quads,
  never exposing annotation categories, group IDs, or `gt_parse` metadata in `document_text`.
- Verifies every target value against reconstructed receipt text with exact character offsets.
- Keeps all slots from the same receipt and related merchant/template family under one `family_key`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from clairlet.data_factory.external.common import (
    ExternalSourceResult,
    SourceConversionStats,
    build_slot_dict,
    find_evidence_span,
    make_doc_id,
    make_stable_id,
)
from clairlet.data_factory.schema import EvidenceSpanRecord

CORD_DATASET = "naver-clova-ix/cord-v2"
CORD_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
CORD_LICENSE = "CC-BY-4.0 (NAVER Clova CORD-v2; anonymized Indonesian shop/restaurant receipts)"
CORD_TRAIN_SHARDS: tuple[str, ...] = (
    "data/train-00000-of-00004-b4aaeceff1d90ecb.parquet",
    "data/train-00001-of-00004-7dbbe248962764c5.parquet",
    "data/train-00002-of-00004-688fe1305a55e5cc.parquet",
    "data/train-00003-of-00004-2d0cd200555ed7fd.parquet",
)

# Regex for extracting numeric surface strings from receipt fields
_THOUSAND_DOT_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+$")
_THOUSAND_COMMA_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+$")
_DECIMAL_COMMA_RE = re.compile(r"^[+-]?\d+,\d{1,2}$")
_DECIMAL_DOT_RE = re.compile(r"^[+-]?\d+\.\d{1,2}$")
_MIXED_US_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+\.\d{1,2}$")
_MIXED_EU_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+,\d{1,2}$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?\d+$")

_PAYMENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "cash": ("CASH", "TUNAI", "TENDERED", "BAYAR", "CHANGE", "KEMBALI"),
    "credit_card": ("CARD", "CREDIT", "DEBIT", "VISA", "MASTER", "BCA", "MANDIRI", "BRI", "BNI", "EDC"),
    "emoney": ("E-MONEY", "EMONEY", "GOPAY", "GO-PAY", "OVO", "DANA", "FLAZZ", "SHOPEEPAY", "QRIS"),
}


def fetch_cord_v2_train_ground_truth(cache_path: Path, *, max_receipts: int | None = None) -> list[dict[str, Any]]:
    """Stream ONLY the `ground_truth` column from CORD-v2 official train shards (zero images)."""
    if cache_path.is_file():
        rows: list[dict[str, Any]] = []
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
                    if max_receipts is not None and len(rows) >= max_receipts:
                        break
        return rows

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with cache_path.open("w", encoding="utf-8") as out_fh:
        for shard in CORD_TRAIN_SHARDS:
            remote_path = f"datasets/{CORD_DATASET}@{CORD_REVISION}/{shard}"
            with fs.open(remote_path, "rb") as fh:
                pf = pq.ParquetFile(fh)
                tbl = pf.read(columns=["ground_truth"])
                for item in tbl["ground_truth"]:
                    raw_gt = item.as_py()
                    parsed = json.loads(raw_gt)
                    # Enforce official train split only!
                    meta_split = str((parsed.get("meta") or {}).get("split", "train")).lower()
                    if meta_split != "train":
                        continue
                    out_fh.write(json.dumps(parsed, ensure_ascii=False) + "\n")
                    rows.append(parsed)
                    if max_receipts is not None and len(rows) >= max_receipts:
                        return rows
    return rows


def reconstruct_receipt_text(gt_obj: dict[str, Any]) -> str:
    """Reconstruct reading-order receipt text from `valid_line` OCR word bounding quads.

    Never reads `category`, `group_id`, `gt_parse`, or any annotation labels.
    """
    words_info: list[tuple[float, float, float, float, str]] = []
    for entry in gt_obj.get("valid_line") or []:
        if not isinstance(entry, dict):
            continue
        for w in entry.get("words") or []:
            if not isinstance(w, dict):
                continue
            text = str(w.get("text", "")).strip()
            if not text:
                continue
            quad = w.get("quad") or {}
            try:
                x1 = float(quad.get("x1", 0))
                x2 = float(quad.get("x2", x1))
                x3 = float(quad.get("x3", x2))
                x4 = float(quad.get("x4", x1))
                y1 = float(quad.get("y1", 0))
                y2 = float(quad.get("y2", y1))
                y3 = float(quad.get("y3", y1))
                y4 = float(quad.get("y4", y3))
            except (TypeError, ValueError):
                continue
            x_left = min(x1, x4)
            x_right = max(x2, x3)
            y_center = (y1 + y2 + y3 + y4) / 4.0
            height = max(1.0, ((y3 + y4) - (y1 + y2)) / 2.0)
            words_info.append((y_center, x_left, x_right, height, text))

    if not words_info:
        return ""

    median_h = statistics.median(h for _, _, _, h, _ in words_info)
    y_tol = max(6.0, 0.55 * median_h)

    # Sort top-to-bottom, then cluster into visual lines
    words_info.sort(key=lambda item: (item[0], item[1]))
    lines: list[list[tuple[float, float, float, float, str]]] = []
    line_y_means: list[float] = []

    for item in words_info:
        yc = item[0]
        if not lines or abs(yc - line_y_means[-1]) > y_tol:
            lines.append([item])
            line_y_means.append(yc)
        else:
            lines[-1].append(item)
            line_y_means[-1] = sum(x[0] for x in lines[-1]) / len(lines[-1])

    rendered_lines: list[str] = []
    for line_words in lines:
        line_words.sort(key=lambda item: item[1])
        parts: list[str] = []
        prev_x_right: float | None = None
        for _, x_left, x_right, height, text in line_words:
            if prev_x_right is not None:
                gap = x_left - prev_x_right
                sep = "  " if gap > max(18.0, 1.5 * height) else " "
                parts.append(sep)
            parts.append(text)
            prev_x_right = x_right
        rendered_lines.append("".join(parts).strip())

    return "\n".join(line for line in rendered_lines if line)


def parse_receipt_number(raw: Any, *, allow_negative: bool = False) -> tuple[int | float | None, str | None]:
    """Parse Indonesian/US receipt price or quantity string to a JSON number + core numeric token."""
    if raw is None or isinstance(raw, bool):
        return None, None
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)):
            return None, None
        return raw, str(raw)

    s = str(raw).strip()
    if not s:
        return None, None

    # Handle parentheses negative like "(5,000)"
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()

    # Extract numeric surface core (strip currency prefixes/units like Rp, x, pcs, %)
    s_clean = re.sub(r"(?i)\b(?:rp|idr|usd|pcs|pc|qty|items?|item|ea)\b\.?", "", s)
    s_clean = re.sub(r"[xX×*@:$€£%]", " ", s_clean).strip()
    m = re.search(r"[+-]?\d+(?:[.,]\d+)*", s_clean)
    if m is None:
        return None, None
    token = m.group(0)
    if token.startswith("-"):
        neg = True
        unsigned = token[1:]
    elif token.startswith("+"):
        unsigned = token[1:]
    else:
        unsigned = token

    val: int | float | None = None
    if _PLAIN_NUM_RE.match(unsigned):
        val = int(unsigned)
    elif _THOUSAND_DOT_RE.match(unsigned):
        val = int(unsigned.replace(".", ""))
    elif _THOUSAND_COMMA_RE.match(unsigned):
        val = int(unsigned.replace(",", ""))
    elif _MIXED_US_RE.match(unsigned):
        val = float(unsigned.replace(",", ""))
    elif _MIXED_EU_RE.match(unsigned):
        val = float(unsigned.replace(".", "").replace(",", "."))
    elif _DECIMAL_DOT_RE.match(unsigned):
        val = float(unsigned)
    elif _DECIMAL_COMMA_RE.match(unsigned):
        val = float(unsigned.replace(",", "."))
    else:
        return None, None

    if isinstance(val, float) and val.is_integer():
        val = int(val)
    if neg:
        val = -abs(val) if allow_negative else abs(val)
    return val, token


def _scalar_str(val: Any) -> str | None:
    """Flatten CORD gt_parse string/list-of-string leaf safely."""
    if isinstance(val, str):
        s = val.strip()
        return s or None
    if isinstance(val, list) and len(val) == 1 and isinstance(val[0], str):
        s = val[0].strip()
        return s or None
    return None


def _verify_number_in_receipt(
    receipt_text: str,
    raw_surface: str,
    parsed_val: int | float,
    core_token: str | None,
) -> EvidenceSpanRecord | None:
    """Verify a parsed receipt number against the reconstructed receipt text."""
    for candidate in (raw_surface.strip(), core_token or "", str(parsed_val)):
        if not candidate:
            continue
        span = find_evidence_span(receipt_text, candidate, case_insensitive=True)
        if span is not None:
            return span
    return None


def _receipt_family_key(receipt_text: str, image_id: Any, menu_names: list[str]) -> str:
    """Group receipts sharing identical template/menu signature into one family_key."""
    lines = [ln.strip().lower() for ln in receipt_text.splitlines() if ln.strip()]
    header_sig = "|".join(re.sub(r"\d+", "#", ln) for ln in lines[:2])
    if len(header_sig) >= 12:
        digest = hashlib.sha256(header_sig.encode("utf-8")).hexdigest()[:12]
        return f"cord_v2:template_{digest}"
    if menu_names:
        sig = "|".join(sorted(n.lower() for n in menu_names[:3]))
        digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
        return f"cord_v2:menu_{digest}"
    return f"cord_v2:receipt_{image_id}"


def _detect_verified_payment_method(
    receipt_text: str,
    total_block: dict[str, Any],
) -> tuple[str, EvidenceSpanRecord] | None:
    """Return `(method, evidence_span)` ONLY when both gt_parse and explicit receipt keyword agree."""
    upper_text = receipt_text.upper()
    candidates: list[str] = []
    if total_block.get("cashprice") is not None:
        candidates.append("cash")
    if total_block.get("creditcardprice") is not None:
        candidates.append("credit_card")
    if total_block.get("emoneyprice") is not None:
        candidates.append("emoney")

    if len(candidates) != 1:
        return None
    method = candidates[0]
    for kw in _PAYMENT_KEYWORDS[method]:
        pos = upper_text.find(kw)
        if pos != -1:
            return method, EvidenceSpanRecord(
                start=pos,
                end=pos + len(kw),
                text=receipt_text[pos : pos + len(kw)],
            )
    return None


def convert_cord_v2_records(
    raw_receipts: Iterable[dict[str, Any]],
    *,
    max_slots: int | None = None,
) -> ExternalSourceResult:
    """Convert CORD-v2 `ground_truth` train objects into canonical Phase19SlotRecord dicts."""
    stats = SourceConversionStats(
        source_key="cord_v2",
        source_dataset=CORD_DATASET,
        source_revision=CORD_REVISION,
        source_split="train",
        source_license=CORD_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes="CC-BY-4.0 dataset by NAVER Clova; PII anonymized; official train split only; images omitted.",
    )
    result = ExternalSourceResult(stats=stats)

    line_item_obj_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "quantity": {"type": ["number", "null"]},
            "price": {"type": ["number", "null"]},
        },
        "required": ["name", "quantity", "price"],
        "additionalProperties": False,
    }

    for idx, gt_obj in enumerate(raw_receipts):
        stats.downloaded += 1
        meta = gt_obj.get("meta") or {}
        if str(meta.get("split", "train")).lower() != "train":
            stats.note_reject("non_train_split_excluded")
            continue

        image_id = meta.get("image_id", idx)
        receipt_text = reconstruct_receipt_text(gt_obj)
        if not receipt_text or len(receipt_text) < 12:
            stats.note_reject("empty_or_short_reconstructed_receipt")
            continue

        gt_parse = gt_obj.get("gt_parse") or {}
        if not isinstance(gt_parse, dict):
            stats.note_reject("missing_gt_parse")
            continue

        raw_menu = gt_parse.get("menu")
        menu_items: list[dict[str, Any]] = []
        if isinstance(raw_menu, dict):
            menu_items = [raw_menu]
        elif isinstance(raw_menu, list):
            menu_items = [m for m in raw_menu if isinstance(m, dict)]

        verified_items: list[dict[str, Any]] = []
        verified_item_spans: list[EvidenceSpanRecord] = []
        verified_item_names: list[str] = []
        verified_item_name_spans: list[EvidenceSpanRecord] = []
        per_item_details: list[dict[str, Any]] = []

        for m in menu_items:
            raw_nm = _scalar_str(m.get("nm"))
            if not raw_nm:
                continue
            nm_span = find_evidence_span(receipt_text, raw_nm, case_insensitive=True)
            if nm_span is None:
                continue
            # Use exact surface span text from reconstructed receipt so text replay is exact
            nm_val = nm_span.text
            verified_item_names.append(nm_val)
            verified_item_name_spans.append(nm_span)

            raw_cnt = _scalar_str(m.get("cnt"))
            cnt_val: int | float | None = None
            cnt_span: EvidenceSpanRecord | None = None
            if raw_cnt is not None:
                pv, tok = parse_receipt_number(raw_cnt)
                if pv is not None:
                    cnt_span = _verify_number_in_receipt(receipt_text, raw_cnt, pv, tok)
                    if cnt_span is not None:
                        cnt_val = pv

            raw_price = _scalar_str(m.get("price"))
            price_val: int | float | None = None
            price_span: EvidenceSpanRecord | None = None
            if raw_price is not None:
                pv, tok = parse_receipt_number(raw_price)
                if pv is not None:
                    price_span = _verify_number_in_receipt(receipt_text, raw_price, pv, tok)
                    if price_span is not None:
                        price_val = pv

            raw_unit = _scalar_str(m.get("unitprice"))
            unit_val: int | float | None = None
            unit_span: EvidenceSpanRecord | None = None
            if raw_unit is not None:
                pv, tok = parse_receipt_number(raw_unit)
                if pv is not None:
                    unit_span = _verify_number_in_receipt(receipt_text, raw_unit, pv, tok)
                    if unit_span is not None:
                        unit_val = pv

            raw_disc = _scalar_str(m.get("discountprice"))
            disc_val: int | float | None = None
            disc_span: EvidenceSpanRecord | None = None
            if raw_disc is not None:
                pv, tok = parse_receipt_number(raw_disc, allow_negative=False)
                if pv is not None:
                    disc_span = _verify_number_in_receipt(receipt_text, raw_disc, pv, tok)
                    if disc_span is not None:
                        disc_val = abs(pv)

            if price_val is not None or cnt_val is not None:
                verified_items.append({"name": nm_val, "quantity": cnt_val, "price": price_val})
                verified_item_spans.append(nm_span)
                if cnt_span is not None:
                    verified_item_spans.append(cnt_span)
                if price_span is not None:
                    verified_item_spans.append(price_span)

            per_item_details.append(
                {
                    "name": nm_val,
                    "name_span": nm_span,
                    "quantity": cnt_val,
                    "quantity_span": cnt_span,
                    "price": price_val,
                    "price_span": price_span,
                    "unit_price": unit_val,
                    "unit_price_span": unit_span,
                    "discount_price": disc_val,
                    "discount_span": disc_span,
                }
            )

        doc_id = make_doc_id(CORD_DATASET, "en", f"train_{image_id}", receipt_text)
        fam_key = _receipt_family_key(receipt_text, image_id, verified_item_names)

        def _emit_slot(
            *,
            slot_suffix: str,
            field_name: str,
            field_type: str,
            instructions: str,
            field_spec: dict[str, Any],
            expected_value: Any,
            evidence_spans: list[EvidenceSpanRecord],
            semantic_skill: str,
            semantic_skills: list[str] | None = None,
            difficulty: str = "medium",
            extra_prov: dict[str, Any] | None = None,
        ) -> bool:
            if max_slots is not None and stats.admitted >= max_slots:
                return False
            stats.candidate += 1
            src_rid = f"cord_v2_train_{image_id}:{slot_suffix}"
            rec_id = make_stable_id(CORD_DATASET, CORD_REVISION, src_rid)
            prov = {
                "image_id": image_id,
                "cord_version": meta.get("version", "2.0.0"),
                "reconstructed_from_ocr_quads": True,
                **(extra_prov or {}),
            }
            row, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=src_rid,
                source_dataset=CORD_DATASET,
                source_revision=CORD_REVISION,
                source_split="train",
                source_license=CORD_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=receipt_text,
                field_name=field_name,
                field_type=field_type,
                field_instructions=instructions,
                field_spec=field_spec,
                expected_status="present",
                expected_value=expected_value,
                evidence_spans=evidence_spans,
                language="en",
                document_genre="receipt",
                semantic_skill=semantic_skill,
                semantic_skills=semantic_skills or [semantic_skill, "receipt_line_item"],
                schema_family="cord_v2_receipt",
                family_key=fam_key,
                annotation_provenance="upstream_human_annotation",
                admission_tier="qualified_upstream_human",
                verification_method="cord_v2_ocr_quad_reconstruction_and_span_replay",
                verification_tier="gold",
                reservoir_category="C_natural_upstream_human",
                pool_origin="external:cord_v2",
                difficulty=difficulty,
                provenance=prov,
            )
            if errs or row is None:
                stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                return False
            result.admitted.append(row)
            stats.admitted += 1
            return True

        # 1. Product / menu item names (list of text)
        if verified_item_names and len(verified_item_names) <= 12:
            _emit_slot(
                slot_suffix="item_names",
                field_name="item_names",
                field_type="list",
                instructions="Extract all purchased menu or product item names on the receipt in source order.",
                field_spec={
                    "name": "item_names",
                    "type": "list",
                    "items": "text",
                    "ordered": True,
                    "nullable": True,
                    "instructions": "Extract all purchased menu or product item names on the receipt in source order.",
                },
                expected_value=verified_item_names,
                evidence_spans=verified_item_name_spans,
                semantic_skill="ordered_unordered_list",
                semantic_skills=["ordered_unordered_list", "receipt_line_item"],
                difficulty="medium" if len(verified_item_names) <= 4 else "hard",
            )

        # 2. Structured nested line_items (list of object)
        if 1 <= len(verified_items) <= 6:
            _emit_slot(
                slot_suffix="line_items",
                field_name="line_items",
                field_type="list",
                instructions=(
                    "Extract each purchased line item as an object with name, quantity (number or null), "
                    "and extended price (number or null), keeping each item's fields aligned to its row."
                ),
                field_spec={
                    "name": "line_items",
                    "type": "list",
                    "items": line_item_obj_schema,
                    "ordered": True,
                    "nullable": True,
                    "instructions": (
                        "Extract each purchased line item as an object with name, quantity (number or null), "
                        "and extended price (number or null), keeping each item's fields aligned to its row."
                    ),
                },
                expected_value=verified_items,
                evidence_spans=verified_item_spans,
                semantic_skill="line_item_association",
                semantic_skills=["line_item_association", "nested_object_association", "receipt_line_item"],
                difficulty="hard",
            )

        # 3. Single primary_line_item (object)
        if verified_items:
            first_item = verified_items[0]
            first_det = per_item_details[0]
            first_spans = [
                sp
                for sp in (first_det["name_span"], first_det["quantity_span"], first_det["price_span"])
                if sp is not None
            ]
            _emit_slot(
                slot_suffix="primary_line_item",
                field_name="primary_line_item",
                field_type="object",
                instructions=(
                    "Extract the first purchased line item on the receipt as an object with name, "
                    "quantity (number or null), and price (number or null)."
                ),
                field_spec={
                    "name": "primary_line_item",
                    "type": "object",
                    "nullable": True,
                    "instructions": (
                        "Extract the first purchased line item on the receipt as an object with name, "
                        "quantity (number or null), and price (number or null)."
                    ),
                    "properties": {
                        "name": {"name": "name", "type": "text", "nullable": False, "instructions": "Exact item name."},
                        "quantity": {
                            "name": "quantity",
                            "type": "number",
                            "nullable": True,
                            "instructions": "Purchased quantity for this item.",
                        },
                        "price": {
                            "name": "price",
                            "type": "number",
                            "nullable": True,
                            "instructions": "Extended line-item price for this item.",
                        },
                    },
                },
                expected_value=first_item,
                evidence_spans=first_spans,
                semantic_skill="nested_object_association",
                semantic_skills=["nested_object_association", "line_item_association", "receipt_line_item"],
                difficulty="medium" if len(verified_items) == 1 else "hard",
            )

        # 4. Targeted per-item quantity, unit price, extended price, item discount (up to 2 distinct items)
        seen_names: set[str] = set()
        targeted_emitted = 0
        for det in per_item_details:
            if targeted_emitted >= 2:
                break
            nm_low = det["name"].lower()
            if nm_low in seen_names:
                continue
            seen_names.add(nm_low)
            emitted_any = False

            if det["price"] is not None and det["price_span"] is not None:
                instr = f"Extract the line-item extended price for '{det['name']}' as a JSON number."
                _emit_slot(
                    slot_suffix=f"item_{targeted_emitted}_price",
                    field_name="item_extended_price",
                    field_type="number",
                    instructions=instr,
                    field_spec={"name": "item_extended_price", "type": "number", "nullable": True, "instructions": instr},
                    expected_value=det["price"],
                    evidence_spans=[det["name_span"], det["price_span"]],
                    semantic_skill="competing_numbers" if len(per_item_details) > 1 else "receipt_line_item",
                    difficulty="hard" if len(per_item_details) > 1 else "medium",
                )
                emitted_any = True

            if det["quantity"] is not None and det["quantity_span"] is not None:
                instr = f"Extract the purchased quantity for '{det['name']}' as a JSON number."
                _emit_slot(
                    slot_suffix=f"item_{targeted_emitted}_qty",
                    field_name="item_quantity",
                    field_type="number",
                    instructions=instr,
                    field_spec={"name": "item_quantity", "type": "number", "nullable": True, "instructions": instr},
                    expected_value=det["quantity"],
                    evidence_spans=[det["name_span"], det["quantity_span"]],
                    semantic_skill="receipt_line_item",
                    difficulty="medium",
                )
                emitted_any = True

            if det["unit_price"] is not None and det["unit_price_span"] is not None:
                instr = f"Extract the unit price for '{det['name']}' as a JSON number."
                _emit_slot(
                    slot_suffix=f"item_{targeted_emitted}_unit_price",
                    field_name="item_unit_price",
                    field_type="number",
                    instructions=instr,
                    field_spec={"name": "item_unit_price", "type": "number", "nullable": True, "instructions": instr},
                    expected_value=det["unit_price"],
                    evidence_spans=[det["name_span"], det["unit_price_span"]],
                    semantic_skill="competing_numbers",
                    difficulty="hard",
                )
                emitted_any = True

            if det["discount_price"] is not None and det["discount_span"] is not None:
                instr = f"Extract the discount amount applied to '{det['name']}' as a non-negative JSON number."
                _emit_slot(
                    slot_suffix=f"item_{targeted_emitted}_discount",
                    field_name="item_discount_amount",
                    field_type="number",
                    instructions=instr,
                    field_spec={"name": "item_discount_amount", "type": "number", "nullable": True, "instructions": instr},
                    expected_value=det["discount_price"],
                    evidence_spans=[det["name_span"], det["discount_span"]],
                    semantic_skill="competing_numbers",
                    difficulty="hard",
                )
                emitted_any = True

            if emitted_any:
                targeted_emitted += 1

        # 5. Sub-total block: subtotal_price, tax_price, service_price, discount_price
        sub_block = gt_parse.get("sub_total")
        if isinstance(sub_block, dict):
            sub_fields = (
                ("subtotal_price", "subtotal_amount", "Extract the receipt subtotal amount before tax and final total as a JSON number."),
                ("tax_price", "tax_amount", "Extract the tax amount charged on the receipt as a JSON number."),
                ("service_price", "service_charge_amount", "Extract the service charge amount on the receipt as a JSON number."),
                ("discount_price", "discount_amount", "Extract the receipt-level discount amount as a non-negative JSON number."),
            )
            for raw_k, fname, instr in sub_fields:
                raw_s = _scalar_str(sub_block.get(raw_k))
                if raw_s is None:
                    continue
                val, tok = parse_receipt_number(raw_s, allow_negative=False)
                if val is None:
                    continue
                span = _verify_number_in_receipt(receipt_text, raw_s, val, tok)
                if span is None:
                    continue
                _emit_slot(
                    slot_suffix=fname,
                    field_name=fname,
                    field_type="number",
                    instructions=instr,
                    field_spec={"name": fname, "type": "number", "nullable": True, "instructions": instr},
                    expected_value=abs(val) if raw_k == "discount_price" else val,
                    evidence_spans=[span],
                    semantic_skill="competing_numbers",
                    difficulty="medium",
                )

        # 6. Total & Payment block
        total_block = gt_parse.get("total")
        if isinstance(total_block, dict):
            tot_val: int | float | None = None
            tot_span: EvidenceSpanRecord | None = None
            raw_tot = _scalar_str(total_block.get("total_price"))
            if raw_tot is not None:
                pv, tok = parse_receipt_number(raw_tot)
                if pv is not None:
                    tot_span = _verify_number_in_receipt(receipt_text, raw_tot, pv, tok)
                    if tot_span is not None:
                        tot_val = pv
                        instr = "Extract the final total amount due on the receipt as a JSON number."
                        _emit_slot(
                            slot_suffix="total_amount",
                            field_name="total_amount",
                            field_type="number",
                            instructions=instr,
                            field_spec={"name": "total_amount", "type": "number", "nullable": True, "instructions": instr},
                            expected_value=tot_val,
                            evidence_spans=[tot_span],
                            semantic_skill="competing_numbers",
                            difficulty="medium",
                        )

            raw_qty_cnt = _scalar_str(total_block.get("menuqty_cnt"))
            if raw_qty_cnt is not None:
                pv, tok = parse_receipt_number(raw_qty_cnt)
                if isinstance(pv, int) or (isinstance(pv, float) and pv.is_integer()):
                    qspan = _verify_number_in_receipt(receipt_text, raw_qty_cnt, int(pv), tok)
                    if qspan is not None:
                        instr = "Extract the total item count printed on the receipt as an integer."
                        _emit_slot(
                            slot_suffix="total_item_count",
                            field_name="total_item_count",
                            field_type="number",
                            instructions=instr,
                            field_spec={
                                "name": "total_item_count",
                                "type": "number",
                                "integer": True,
                                "nullable": True,
                                "instructions": instr,
                            },
                            expected_value=int(pv),
                            evidence_spans=[qspan],
                            semantic_skill="receipt_line_item",
                            difficulty="medium",
                        )

            # Payment tendered & change -> payment_summary object
            tendered_val: int | float | None = None
            tendered_span: EvidenceSpanRecord | None = None
            for pay_k in ("cashprice", "creditcardprice", "emoneyprice"):
                raw_p = _scalar_str(total_block.get(pay_k))
                if raw_p is not None:
                    pv, tok = parse_receipt_number(raw_p)
                    if pv is not None:
                        pspan = _verify_number_in_receipt(receipt_text, raw_p, pv, tok)
                        if pspan is not None:
                            tendered_val = pv
                            tendered_span = pspan
                            break

            change_val: int | float | None = None
            change_span: EvidenceSpanRecord | None = None
            raw_chg = _scalar_str(total_block.get("changeprice"))
            if raw_chg is not None:
                pv, tok = parse_receipt_number(raw_chg)
                if pv is not None:
                    cspan = _verify_number_in_receipt(receipt_text, raw_chg, pv, tok)
                    if cspan is not None:
                        change_val = pv
                        change_span = cspan

            if tot_val is not None and tot_span is not None and (tendered_val is not None or change_val is not None):
                pay_spans = [sp for sp in (tot_span, tendered_span, change_span) if sp is not None]
                instr = (
                    "Extract the receipt payment summary as an object containing total_amount, "
                    "amount_tendered (or null), and change_due (or null)."
                )
                _emit_slot(
                    slot_suffix="payment_summary",
                    field_name="payment_summary",
                    field_type="object",
                    instructions=instr,
                    field_spec={
                        "name": "payment_summary",
                        "type": "object",
                        "nullable": True,
                        "instructions": instr,
                        "properties": {
                            "total_amount": {
                                "name": "total_amount",
                                "type": "number",
                                "nullable": False,
                                "instructions": "Final total amount due.",
                            },
                            "amount_tendered": {
                                "name": "amount_tendered",
                                "type": "number",
                                "nullable": True,
                                "instructions": "Amount paid/tendered by the customer.",
                            },
                            "change_due": {
                                "name": "change_due",
                                "type": "number",
                                "nullable": True,
                                "instructions": "Change returned to the customer.",
                            },
                        },
                    },
                    expected_value={
                        "total_amount": tot_val,
                        "amount_tendered": tendered_val,
                        "change_due": change_val,
                    },
                    evidence_spans=pay_spans,
                    semantic_skill="nested_object_association",
                    semantic_skills=["nested_object_association", "competing_numbers", "receipt_line_item"],
                    difficulty="hard",
                )

            pm = _detect_verified_payment_method(receipt_text, total_block)
            if pm is not None:
                method_val, method_span = pm
                instr = "Classify the payment method stated on the receipt as one of: cash, credit_card, emoney."
                _emit_slot(
                    slot_suffix="payment_method",
                    field_name="payment_method",
                    field_type="enum",
                    instructions=instr,
                    field_spec={
                        "name": "payment_method",
                        "type": "enum",
                        "enum": ["cash", "credit_card", "emoney"],
                        "nullable": True,
                        "instructions": instr,
                    },
                    expected_value=method_val,
                    evidence_spans=[method_span],
                    semantic_skill="receipt_line_item",
                    difficulty="easy",
                )

        if max_slots is not None and stats.admitted >= max_slots:
            break

    return result
