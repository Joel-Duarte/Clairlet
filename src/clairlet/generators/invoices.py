"""Generator family 1: Invoices, receipts, and purchase orders."""

from __future__ import annotations

import random
from decimal import Decimal
from typing import Any

from clairlet.generators.base import (
    BaseGenerator,
    GeneratorConfig,
    find_all_spans,
    format_money,
)
from clairlet.schemas.canonical import (
    Difficulty,
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
    VerificationTier,
)

VENDORS = [
    ("Northwind Supply Co.", "Northwind Logistics LLC"),
    ("Solstice Hardware Ltd.", "Solstice Cloud Services"),
    ("Atlântico Equipamentos S.A.", "Atlântico Transportes Ltda."),
    ("Vértice Papelaria e Escritório", "Vértice Distribuidora"),
    ("Kestrel Robotics Inc.", "Kestrel Maintenance Group"),
]
ITEMS_EN = ["Thermal Label Roll", "USB-C Dock", "Server Rack Rail", "Barcode Scanner", "NVMe Enclosure"]
ITEMS_PT = ["Bobina Térmica", "Estação USB-C", "Trilho de Rack", "Leitor de Código", "Caixa NVMe"]


class InvoiceReceiptGenerator(BaseGenerator):
    family_name = "invoices_and_pos"
    schema_family = "financial_document"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        vendor, distractor_vendor = rng.choice(VENDORS)
        currency = rng.choice(["USD", "EUR", "BRL"] if cfg.language == "pt" else ["USD", "EUR", "GBP"])
        locale = "eu" if (currency in {"EUR", "BRL"} and cfg.language == "pt") or (cfg.difficulty == Difficulty.HARD and currency == "EUR") else "us"
        inv_num = f"INV-{rng.randint(2024, 2026)}-{rng.randint(1000, 9999)}"
        old_inv_num = f"INV-{rng.randint(2024, 2026)}-{rng.randint(1000, 9999)}"
        po_present = cfg.difficulty != Difficulty.HARD or rng.random() > 0.4
        po_num = f"PO-{rng.randint(100, 999)}-{rng.randint(10, 99)}" if po_present else None

        pool = ITEMS_PT if cfg.language == "pt" else ITEMS_EN
        n_items = rng.randint(2, 4)
        chosen = rng.sample(pool, n_items)
        line_items = []
        subtotal = Decimal("0.00")
        for item_name in chosen:
            qty = rng.randint(1, 5)
            unit_price = Decimal(rng.randint(1500, 12000)) / Decimal("100")
            line_total = (unit_price * qty).quantize(Decimal("0.01"))
            subtotal += line_total
            line_items.append({"name": item_name, "qty": qty, "unit_price": unit_price, "line_total": line_total})

        tax_rate = Decimal(rng.choice(["0.08", "0.10", "0.21", "0.15"]))
        discount = Decimal(rng.choice(["0.00", "10.00", "25.00"])) if cfg.difficulty != Difficulty.EASY else Decimal("0.00")
        tax_amount = ((subtotal - discount) * tax_rate).quantize(Decimal("0.01"))
        grand_total = (subtotal - discount + tax_amount).quantize(Decimal("0.01"))
        is_paid = rng.choice([True, False])
        year = rng.randint(2024, 2026)
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        issue_date = f"{year:04d}-{month:02d}-{day:02d}"

        return {
            "template_variant": f"inv_{locale}_{cfg.language}_{rng.randint(0, 2)}",
            "vendor": vendor,
            "distractor_vendor": distractor_vendor,
            "currency": currency,
            "locale": locale,
            "invoice_number": inv_num,
            "superseded_invoice_number": old_inv_num,
            "po_number": po_num,
            "issue_date": issue_date,
            "line_items": line_items,
            "subtotal": subtotal,
            "discount": discount,
            "tax_rate": tax_rate,
            "tax_amount": tax_amount,
            "grand_total": grand_total,
            "is_paid": is_paid,
            "has_amendment": cfg.difficulty == Difficulty.HARD,
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        loc = world["locale"]
        cur = world["currency"]
        pt = cfg.language == "pt"
        lines: list[str] = []
        if pt:
            lines.append(f"FATURA COMERCIAL ({cur})")
            lines.append(f"Emitente: {world['vendor']}")
            if cfg.include_distractors:
                lines.append(f"Transportadora referenciada: {world['distractor_vendor']} (apenas entrega)")
            lines.append(f"Número da Fatura: {world['invoice_number']}")
            if world["has_amendment"]:
                lines.append(f"Substitui rascunho cancelado: {world['superseded_invoice_number']}")
            lines.append(f"Pedido de Compra (PO): {world['po_number'] if world['po_number'] else 'não informado'}")
            lines.append(f"Data de Emissão: {world['issue_date']}")
            lines.append(f"Situação do Pagamento: {'Pago integralmente' if world['is_paid'] else 'Em aberto (a pagar)'}")
            lines.append("Itens:")
            for it in world["line_items"]:
                lines.append(
                    f"- {it['name']} | Qtd: {it['qty']} | Unit: {format_money(it['unit_price'], cur, loc)} | Total linha: {format_money(it['line_total'], cur, loc)}"
                )
            lines.append(f"Subtotal: {format_money(world['subtotal'], cur, loc)}")
            if world["discount"] > 0:
                lines.append(f"Desconto aplicado: {format_money(world['discount'], cur, loc)}")
            lines.append(f"Imposto ({int(world['tax_rate']*100)}%): {format_money(world['tax_amount'], cur, loc)}")
            if cfg.include_distractors:
                fake_quote = world["grand_total"] + Decimal("145.50")
                lines.append(f"Nota: Orçamento preliminar anterior era {format_money(fake_quote, cur, loc)}.")
        else:
            lines.append(f"COMMERCIAL INVOICE ({cur})")
            lines.append(f"Vendor: {world['vendor']}")
            if cfg.include_distractors:
                lines.append(f"Carrier / Remit Reference: {world['distractor_vendor']} (freight only)")
            lines.append(f"Invoice Number: {world['invoice_number']}")
            if world["has_amendment"]:
                lines.append(f"Supersedes voided draft: {world['superseded_invoice_number']}")
            lines.append(f"Purchase Order: {world['po_number'] if world['po_number'] else 'N/A (not provided)'}")
            lines.append(f"Issue Date: {world['issue_date']}")
            lines.append(f"Payment Status: {'PAID in full' if world['is_paid'] else 'UNPAID / Balance Due'}")
            lines.append("Line Items:")
            for it in world["line_items"]:
                lines.append(
                    f"- {it['name']} | Qty: {it['qty']} | Unit: {format_money(it['unit_price'], cur, loc)} | Line: {format_money(it['line_total'], cur, loc)}"
                )
            lines.append(f"Subtotal: {format_money(world['subtotal'], cur, loc)}")
            if world["discount"] > 0:
                lines.append(f"Discount: {format_money(world['discount'], cur, loc)}")
            lines.append(f"Tax ({int(world['tax_rate']*100)}%): {format_money(world['tax_amount'], cur, loc)}")
            if cfg.include_distractors:
                fake_quote = world["grand_total"] + Decimal("145.50")
                lines.append(f"Memo: Earlier non-binding quote totaled {format_money(fake_quote, cur, loc)}.")

        doc = "\n".join(lines)
        instr_variants = {
            "vendor_name": (
                "Extract the issuing vendor legal name (not the carrier)."
                if not pt
                else "Extraia o nome da empresa emitente da fatura (não a transportadora)."
            ),
            "invoice_number": (
                "Active invoice identifier (exclude superseded drafts)."
                if not pt
                else "Identificador da fatura ativa (exclua rascunhos cancelados)."
            ),
            "purchase_order": (
                "Purchase order number if stated; null if absent."
                if not pt
                else "Número do pedido de compra se informado; nulo se ausente."
            ),
            "issue_date": "Invoice issue date in ISO format." if not pt else "Data de emissão em formato ISO.",
            "grand_total": (
                f"Compute final payable total in {cur}: subtotal - discount + tax."
                if not pt
                else f"Calcule o total líquido a pagar em {cur}: subtotal - desconto + imposto."
            ),
            "item_names": (
                "List of purchased item names in document order."
                if not pt
                else "Lista dos nomes dos itens comprados na ordem do documento."
            ),
            "is_paid": "Whether the invoice is already paid." if not pt else "Indica se a fatura já foi paga.",
            "currency": "Three-letter ISO currency code." if not pt else "Código ISO da moeda (3 letras).",
        }
        fields = {
            "vendor_name": FieldSpec(name="vendor_name", type=FieldType.TEXT, instructions=instr_variants["vendor_name"]),
            "invoice_number": FieldSpec(name="invoice_number", type=FieldType.TEXT, instructions=instr_variants["invoice_number"]),
            "purchase_order": FieldSpec(name="purchase_order", type=FieldType.TEXT, instructions=instr_variants["purchase_order"], nullable=True),
            "issue_date": FieldSpec(name="issue_date", type=FieldType.DATE, instructions=instr_variants["issue_date"]),
            "grand_total": FieldSpec(name="grand_total", type=FieldType.COMPUTE, decimals=2, unit=cur, instructions=instr_variants["grand_total"]),
            "item_names": FieldSpec(name="item_names", type=FieldType.LIST, items="text", instructions=instr_variants["item_names"]),
            "is_paid": FieldSpec(name="is_paid", type=FieldType.BOOLEAN, instructions=instr_variants["is_paid"]),
            "currency": FieldSpec(name="currency", type=FieldType.ENUM, enum=["USD", "EUR", "GBP", "BRL"], instructions=instr_variants["currency"]),
        }
        protected = [
            world["vendor"],
            world["invoice_number"],
            world["issue_date"],
            cur,
            *[it["name"] for it in world["line_items"]],
        ]
        if world["po_number"]:
            protected.append(world["po_number"])
        return doc, fields, protected

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        computed_total = (world["subtotal"] - world["discount"] + world["tax_amount"]).quantize(Decimal("0.01"))
        item_names = [it["name"] for it in world["line_items"]]
        item_spans = []
        for nm in item_names:
            item_spans.extend(find_all_spans(doc_text, nm)[:1])

        po = world["po_number"]
        return {
            "vendor_name": FieldLabel(
                value=world["vendor"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["vendor"])[:1],
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:invoices",
                solver_name="InvoiceReceiptSolver",
            ),
            "invoice_number": FieldLabel(
                value=world["invoice_number"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["invoice_number"])[:1],
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:invoices",
                solver_name="InvoiceReceiptSolver",
            ),
            "purchase_order": FieldLabel(
                value=po,
                status=ValueStatus.PRESENT if po else ValueStatus.EXPLICIT_NULL,
                evidence_spans=find_all_spans(doc_text, po)[:1] if po else [],
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:invoices",
                solver_name="InvoiceReceiptSolver",
            ),
            "issue_date": FieldLabel(
                value=world["issue_date"],
                status=ValueStatus.PRESENT,
                normalized_value=world["issue_date"],
                evidence_spans=find_all_spans(doc_text, world["issue_date"])[:1],
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:invoices",
                solver_name="InvoiceReceiptSolver",
            ),
            "grand_total": FieldLabel(
                value=float(computed_total),
                normalized_value=str(computed_total),
                unit=world["currency"],
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:invoices_arithmetic",
                solver_name="InvoiceReceiptSolver",
            ),
            "item_names": FieldLabel(
                value=item_names,
                status=ValueStatus.PRESENT,
                evidence_spans=item_spans,
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:invoices",
                solver_name="InvoiceReceiptSolver",
            ),
            "is_paid": FieldLabel(
                value=world["is_paid"],
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:invoices",
                solver_name="InvoiceReceiptSolver",
            ),
            "currency": FieldLabel(
                value=world["currency"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["currency"])[:1],
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:invoices",
                solver_name="InvoiceReceiptSolver",
            ),
        }
