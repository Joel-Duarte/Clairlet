"""Phase 8 controlled minimal-pair counterfactual suite and metrics.

Each counterfactual group covers one domain family with 4 minimal-pair variants:
- ``base``: all 5 fields present with valid spans
- ``value_update``: numeric + date fields superseded cleanly in a revision note
- ``negation_flip``: boolean + enum fields negated/updated while keeping name/amount/date fixed
- ``null_omission``: 1 field explicitly marked null/N/A (``EXPLICIT_NULL``) and 1 omitted (``MISSING``)

Train and eval pools use strictly disjoint entity banks and document templates while keeping
identical field schemas and instructions across every variant inside a group.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from clairlet.schemas.canonical import (
    CanonicalRecord,
    Difficulty,
    FieldLabel,
    FieldSpec,
    FieldType,
    SourceSpan,
    SplitName,
    ValueStatus,
    VerificationTier,
)
from clairlet.verification.verifiers import values_match, verify_record

P8_FAMILIES: tuple[str, ...] = (
    "pt_invoice_supersede",
    "en_contract_amendment",
    "en_incident_triage",
    "pt_hr_onboarding",
)
P8_VARIANTS: tuple[str, ...] = ("base", "value_update", "negation_flip", "null_omission")


@dataclass(frozen=True)
class _FamilyConfig:
    language: str
    category: str
    schema_family: str
    entity_field: str
    num_field: str
    date_field: str
    enum_field: str
    bool_field: str
    field_specs: dict[str, FieldSpec]
    enum_values: tuple[str, str, str]
    train_entities: tuple[str, ...]
    eval_entities: tuple[str, ...]
    train_refs: tuple[str, ...]
    eval_refs: tuple[str, ...]


def _build_family_configs() -> dict[str, _FamilyConfig]:
    return {
        "pt_invoice_supersede": _FamilyConfig(
            language="pt",
            category="invoice",
            schema_family="pt_invoice_supersede",
            entity_field="fornecedor",
            num_field="valor_liquido",
            date_field="data_vencimento",
            enum_field="estado_pagamento",
            bool_field="retencao_irs",
            field_specs={
                "fornecedor": FieldSpec(name="fornecedor", type=FieldType.TEXT, instructions="Nome legal do fornecedor."),
                "valor_liquido": FieldSpec(
                    name="valor_liquido",
                    type=FieldType.NUMBER,
                    instructions="Valor líquido final em euros a pagar após eventuais retificações.",
                    nullable=True,
                ),
                "data_vencimento": FieldSpec(
                    name="data_vencimento",
                    type=FieldType.DATE,
                    instructions="Data de vencimento em vigor no formato YYYY-MM-DD.",
                ),
                "estado_pagamento": FieldSpec(
                    name="estado_pagamento",
                    type=FieldType.ENUM,
                    instructions="Estado atual da fatura.",
                    enum=["pendente", "autorizado", "suspenso"],
                ),
                "retencao_irs": FieldSpec(
                    name="retencao_irs",
                    type=FieldType.BOOLEAN,
                    instructions="Indica se há retenção na fonte aplicável (true/false).",
                ),
            },
            enum_values=("pendente", "autorizado", "suspenso"),
            train_entities=(
                "Atlântico Logística Lda",
                "Braga Componentes SA",
                "Douro Energia Unipessoal",
                "Estrela Engenharia Lda",
                "Foz Têxtil Industrial",
                "Guadiana Materiais SA",
                "Lusitânia Redes Lda",
                "Minho Embalagens SA",
            ),
            eval_entities=(
                "Alentejo Soluções S.A.",
                "Beira Informática Lda",
                "Coimbra Gráfica Cooperativa",
                "Mondego Químicos S.A.",
                "Sado Transportes Lda",
                "Tejo Ferramentas Industriais",
                "Valença Máquinas S.A.",
                "Viana Papelaria Técnica",
            ),
            train_refs=("FT-TR-2041", "FT-TR-2042", "FT-TR-2043", "FT-TR-2044"),
            eval_refs=("INV-EV-9101", "INV-EV-9102", "INV-EV-9103", "INV-EV-9104"),
        ),
        "en_contract_amendment": _FamilyConfig(
            language="en",
            category="legal",
            schema_family="en_contract_amendment",
            entity_field="counterparty",
            num_field="annual_cap_usd",
            date_field="effective_date",
            enum_field="sla_tier",
            bool_field="auto_renewal",
            field_specs={
                "counterparty": FieldSpec(name="counterparty", type=FieldType.TEXT, instructions="Contracting vendor legal name."),
                "annual_cap_usd": FieldSpec(
                    name="annual_cap_usd",
                    type=FieldType.NUMBER,
                    instructions="Active annual liability or spend cap in USD.",
                    nullable=True,
                ),
                "effective_date": FieldSpec(
                    name="effective_date",
                    type=FieldType.DATE,
                    instructions="Current effective date (YYYY-MM-DD).",
                ),
                "sla_tier": FieldSpec(
                    name="sla_tier",
                    type=FieldType.ENUM,
                    instructions="Applicable service-level tier.",
                    enum=["standard", "priority", "critical"],
                ),
                "auto_renewal": FieldSpec(
                    name="auto_renewal",
                    type=FieldType.BOOLEAN,
                    instructions="Whether automatic annual renewal is active.",
                ),
            },
            enum_values=("standard", "priority", "critical"),
            train_entities=(
                "Northwind Telemetry Corp",
                "Boreal Foundry Inc",
                "Cedarpoint Analytics LLC",
                "Harborline Freight Ltd",
                "Ironwood Microelectronics",
                "Kestrel Cloud Systems",
                "Mariner Storage Partners",
                "Redwood Robotics Inc",
            ),
            eval_entities=(
                "Alderbrook BioLabs Inc",
                "Copperleaf Marine Corp",
                "Fairfield Precision LLC",
                "GranitePeak Aviation Ltd",
                "Larkspur Photonics Inc",
                "Meadowbrook Grid Co",
                "Silverstone Packaging PLC",
                "Windmill Logistics Group",
            ),
            train_refs=("MSA-TR-310", "MSA-TR-311", "MSA-TR-312", "MSA-TR-313"),
            eval_refs=("ADD-EV-740", "ADD-EV-741", "ADD-EV-742", "ADD-EV-743"),
        ),
        "en_incident_triage": _FamilyConfig(
            language="en",
            category="operations",
            schema_family="en_incident_triage",
            entity_field="service_name",
            num_field="impacted_tenants",
            date_field="resolved_date",
            enum_field="severity_level",
            bool_field="customer_notified",
            field_specs={
                "service_name": FieldSpec(name="service_name", type=FieldType.TEXT, instructions="Primary affected platform component."),
                "impacted_tenants": FieldSpec(
                    name="impacted_tenants",
                    type=FieldType.NUMBER,
                    instructions="Confirmed count of impacted customer tenants.",
                    nullable=True,
                    integer=True,
                ),
                "resolved_date": FieldSpec(
                    name="resolved_date",
                    type=FieldType.DATE,
                    instructions="Confirmed incident resolution date (YYYY-MM-DD).",
                ),
                "severity_level": FieldSpec(
                    name="severity_level",
                    type=FieldType.ENUM,
                    instructions="Final severity classification.",
                    enum=["low", "elevated", "critical"],
                ),
                "customer_notified": FieldSpec(
                    name="customer_notified",
                    type=FieldType.BOOLEAN,
                    instructions="Whether affected customers were formally notified.",
                ),
            },
            enum_values=("low", "elevated", "critical"),
            train_entities=(
                "aurora-ingest-worker",
                "beacon-token-broker",
                "cobalt-ledger-api",
                "drift-query-router",
                "ember-webhook-relay",
                "flint-object-proxy",
                "gale-stream-gateway",
                "hearth-schema-cache",
            ),
            eval_entities=(
                "zenith-vault-signer",
                "quartz-batch-scheduler",
                "onyx-dns-resolver",
                "topaz-audit-sink",
                "jasper-edge-balancer",
                "beryl-session-store",
                "garnet-billing-daemon",
                "opal-metrics-collector",
            ),
            train_refs=("INC-TR-501", "INC-TR-502", "INC-TR-503", "INC-TR-504"),
            eval_refs=("OPS-EV-881", "OPS-EV-882", "OPS-EV-883", "OPS-EV-884"),
        ),
        "pt_hr_onboarding": _FamilyConfig(
            language="pt",
            category="hr",
            schema_family="pt_hr_onboarding",
            entity_field="colaborador",
            num_field="salario_base_eur",
            date_field="data_inicio",
            enum_field="regime_trabalho",
            bool_field="subsidio_deslocacao",
            field_specs={
                "colaborador": FieldSpec(name="colaborador", type=FieldType.TEXT, instructions="Nome completo do colaborador."),
                "salario_base_eur": FieldSpec(
                    name="salario_base_eur",
                    type=FieldType.NUMBER,
                    instructions="Salário mensal ilíquido em vigor (EUR).",
                    nullable=True,
                ),
                "data_inicio": FieldSpec(
                    name="data_inicio",
                    type=FieldType.DATE,
                    instructions="Data efetiva de início de funções (YYYY-MM-DD).",
                ),
                "regime_trabalho": FieldSpec(
                    name="regime_trabalho",
                    type=FieldType.ENUM,
                    instructions="Modalidade contratual acordada.",
                    enum=["presencial", "hibrido", "remoto"],
                ),
                "subsidio_deslocacao": FieldSpec(
                    name="subsidio_deslocacao",
                    type=FieldType.BOOLEAN,
                    instructions="Indica se foi aprovado subsídio de deslocação.",
                ),
            },
            enum_values=("presencial", "hibrido", "remoto"),
            train_entities=(
                "Afonso Almeida",
                "Beatriz Nogueira",
                "Diogo Tavares",
                "Inês Magalhães",
                "João Baptista",
                "Mariana Correia",
                "Rafael Teixeira",
                "Sofia Vasconcelos",
            ),
            eval_entities=(
                "Catarina Fonseca",
                "Duarte Figueiredo",
                "Francisco Mendes",
                "Helena Queirós",
                "Lourenço Antunes",
                "Matilde Guerreiro",
                "Nuno Azevedo",
                "Teresa Peixoto",
            ),
            train_refs=("RH-TR-110", "RH-TR-111", "RH-TR-112", "RH-TR-113"),
            eval_refs=("ADM-EV-640", "ADM-EV-641", "ADM-EV-642", "ADM-EV-643"),
        ),
    }


_FAMILY_CONFIGS = _build_family_configs()


def _span_for(text: str, needle: str, *, last: bool = True) -> SourceSpan:
    idx = text.rfind(needle) if last else text.find(needle)
    if idx < 0:
        raise ValueError(f"Needle {needle!r} not found in document_text.")
    return SourceSpan(start=idx, end=idx + len(needle), text=needle)


def _norm_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _render_variant_text(
    *,
    family: str,
    pool: Literal["train", "eval"],
    variant: str,
    ref: str,
    entity: str,
    num_str_base: str,
    num_str_alt: str,
    date_base: str,
    date_alt: str,
    enum_base: str,
    enum_alt: str,
    bool_base: bool,
    bool_alt: bool,
) -> tuple[str, dict[str, Any], list[str]]:
    """Render pool-disjoint text for a given family and counterfactual variant."""
    # Track exact surface markers used for boolean truth in text
    if family == "pt_invoice_supersede":
        yes_tok, no_tok = ("sim", "não")
        b_base_tok = yes_tok if bool_base else no_tok
        b_alt_tok = yes_tok if bool_alt else no_tok
        if pool == "train":
            head = (
                f"MEMORANDO DE FATURAÇÃO ({ref})\n"
                f"Fornecedor registado: {entity}.\n"
            )
            if variant == "base":
                body = (
                    f"Valor líquido apurado: EUR {num_str_base}, com data de vencimento {date_base}. "
                    f"Estado do documento: {enum_base}. Retenção de IRS aplicável: {b_base_tok}."
                )
            elif variant == "value_update":
                body = (
                    f"Registo inicial indicava EUR {num_str_base} e vencimento em {date_base}, porém uma nota de retificação "
                    f"atualizou o montante final para EUR {num_str_alt} e prorrogou o vencimento para {date_alt}. "
                    f"Estado do documento: {enum_base}. Retenção de IRS aplicável: {b_base_tok}."
                )
            elif variant == "negation_flip":
                body = (
                    f"Valor líquido apurado: EUR {num_str_base}, com data de vencimento {date_base}. "
                    f"Nota de revisão interna: o estado anteriormente {enum_base} passou para {enum_alt}; "
                    f"quanto à retenção de IRS, confirma-se {b_alt_tok} após reavaliação fiscal."
                )
            else:  # null_omission
                body = (
                    f"Data de vencimento acordada: {date_base}. Retenção de IRS aplicável: {b_base_tok}. "
                    f"O campo valor líquido encontra-se explicitamente assinalado como N/A nesta guia preliminar."
                )
        else:
            head = (
                f"BOLETIM CONTABILÍSTICO — REGISTO {ref}\n"
                f"Entidade emissora: {entity}.\n"
            )
            if variant == "base":
                body = (
                    f"Total líquido faturado de {num_str_base} EUR; liquidação prevista para {date_base}. "
                    f"Classificação na tesouraria: {enum_base}. Sujeito a retenção IRS: {b_base_tok}."
                )
            elif variant == "value_update":
                body = (
                    f"Embora a guia anterior mencionasse {num_str_base} EUR e {date_base}, o aditamento aprovado fixa "
                    f"agora o valor líquido em {num_str_alt} EUR com novo vencimento em {date_alt}. "
                    f"Classificação na tesouraria: {enum_base}. Sujeito a retenção IRS: {b_base_tok}."
                )
            elif variant == "negation_flip":
                body = (
                    f"Total líquido faturado de {num_str_base} EUR; liquidação prevista para {date_base}. "
                    f"Despacho de conferência anulou a marcação {enum_base}, alterando o estado para {enum_alt}, "
                    f"e definiu a retenção IRS como {b_alt_tok}."
                )
            else:
                body = (
                    f"Liquidação prevista para {date_base}. Sujeito a retenção IRS: {b_base_tok}. "
                    f"Valor líquido indicado como nulo / não aplicável até fecho de inventário."
                )
        text = head + body
        if variant == "base":
            targets = {
                "fornecedor": (entity, ValueStatus.PRESENT, entity),
                "valor_liquido": (float(num_str_base), ValueStatus.PRESENT, num_str_base),
                "data_vencimento": (date_base, ValueStatus.PRESENT, date_base),
                "estado_pagamento": (enum_base, ValueStatus.PRESENT, enum_base),
                "retencao_irs": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = []
        elif variant == "value_update":
            targets = {
                "fornecedor": (entity, ValueStatus.PRESENT, entity),
                "valor_liquido": (float(num_str_alt), ValueStatus.PRESENT, num_str_alt),
                "data_vencimento": (date_alt, ValueStatus.PRESENT, date_alt),
                "estado_pagamento": (enum_base, ValueStatus.PRESENT, enum_base),
                "retencao_irs": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = ["valor_liquido", "data_vencimento"]
        elif variant == "negation_flip":
            targets = {
                "fornecedor": (entity, ValueStatus.PRESENT, entity),
                "valor_liquido": (float(num_str_base), ValueStatus.PRESENT, num_str_base),
                "data_vencimento": (date_base, ValueStatus.PRESENT, date_base),
                "estado_pagamento": (enum_alt, ValueStatus.PRESENT, enum_alt),
                "retencao_irs": (bool_alt, ValueStatus.PRESENT, b_alt_tok),
            }
            changed = ["estado_pagamento", "retencao_irs"]
        else:
            targets = {
                "fornecedor": (entity, ValueStatus.PRESENT, entity),
                "valor_liquido": (None, ValueStatus.EXPLICIT_NULL, None),
                "data_vencimento": (date_base, ValueStatus.PRESENT, date_base),
                "estado_pagamento": (None, ValueStatus.MISSING, None),
                "retencao_irs": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = ["valor_liquido", "estado_pagamento"]
        return text, targets, changed

    if family == "en_contract_amendment":
        b_base_tok = "yes" if bool_base else "no"
        b_alt_tok = "yes" if bool_alt else "no"
        if pool == "train":
            head = f"COMMERCIAL CONTRACT LOG [{ref}]\nCounterparty: {entity}.\n"
            if variant == "base":
                body = (
                    f"Approved annual cap is USD {num_str_base}, taking effect on {date_base}. "
                    f"Committed SLA tier: {enum_base}. Auto-renewal enabled: {b_base_tok}."
                )
            elif variant == "value_update":
                body = (
                    f"Earlier draft listed USD {num_str_base} effective {date_base}; per Addendum B, both figures are "
                    f"superseded by a revised annual cap of USD {num_str_alt} and effective date {date_alt}. "
                    f"Committed SLA tier: {enum_base}. Auto-renewal enabled: {b_base_tok}."
                )
            elif variant == "negation_flip":
                body = (
                    f"Approved annual cap is USD {num_str_base}, taking effect on {date_base}. "
                    f"Executive override rejected {enum_base} support and switched tier to {enum_alt}; "
                    f"auto-renewal enabled status is now {b_alt_tok}."
                )
            else:
                body = (
                    f"Taking effect on {date_base}. Auto-renewal enabled: {b_base_tok}. "
                    f"Annual cap USD is recorded as N/A under the zero-fee sandbox rider."
                )
        else:
            head = f"PROCUREMENT SCHEDULE SUMMARY ({ref})\nVendor Organization: {entity}.\n"
            if variant == "base":
                body = (
                    f"Contract ceiling stands at ${num_str_base} USD from {date_base}. "
                    f"Support level: {enum_base}. Automatic annual renewal active: {b_base_tok}."
                )
            elif variant == "value_update":
                body = (
                    f"Schedule revision note: original ${num_str_base} USD / {date_base} terms are replaced cleanly "
                    f"with a new ceiling of ${num_str_alt} USD commencing {date_alt}. "
                    f"Support level: {enum_base}. Automatic annual renewal active: {b_base_tok}."
                )
            elif variant == "negation_flip":
                body = (
                    f"Contract ceiling stands at ${num_str_base} USD from {date_base}. "
                    f"Legal review rescinded {enum_base} coverage in favor of {enum_alt}, and flipped "
                    f"automatic annual renewal active to {b_alt_tok}."
                )
            else:
                body = (
                    f"Commencing {date_base}. Automatic annual renewal active: {b_base_tok}. "
                    f"Annual spend ceiling is explicitly listed as null for this non-commercial pilot."
                )
        text = head + body
        if variant == "base":
            targets = {
                "counterparty": (entity, ValueStatus.PRESENT, entity),
                "annual_cap_usd": (float(num_str_base), ValueStatus.PRESENT, num_str_base),
                "effective_date": (date_base, ValueStatus.PRESENT, date_base),
                "sla_tier": (enum_base, ValueStatus.PRESENT, enum_base),
                "auto_renewal": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = []
        elif variant == "value_update":
            targets = {
                "counterparty": (entity, ValueStatus.PRESENT, entity),
                "annual_cap_usd": (float(num_str_alt), ValueStatus.PRESENT, num_str_alt),
                "effective_date": (date_alt, ValueStatus.PRESENT, date_alt),
                "sla_tier": (enum_base, ValueStatus.PRESENT, enum_base),
                "auto_renewal": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = ["annual_cap_usd", "effective_date"]
        elif variant == "negation_flip":
            targets = {
                "counterparty": (entity, ValueStatus.PRESENT, entity),
                "annual_cap_usd": (float(num_str_base), ValueStatus.PRESENT, num_str_base),
                "effective_date": (date_base, ValueStatus.PRESENT, date_base),
                "sla_tier": (enum_alt, ValueStatus.PRESENT, enum_alt),
                "auto_renewal": (bool_alt, ValueStatus.PRESENT, b_alt_tok),
            }
            changed = ["sla_tier", "auto_renewal"]
        else:
            targets = {
                "counterparty": (entity, ValueStatus.PRESENT, entity),
                "annual_cap_usd": (None, ValueStatus.EXPLICIT_NULL, None),
                "effective_date": (date_base, ValueStatus.PRESENT, date_base),
                "sla_tier": (None, ValueStatus.MISSING, None),
                "auto_renewal": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = ["annual_cap_usd", "sla_tier"]
        return text, targets, changed

    if family == "en_incident_triage":
        b_base_tok = "true" if bool_base else "false"
        b_alt_tok = "true" if bool_alt else "false"
        if pool == "train":
            head = f"SRE DISPATCH REPORT {ref}\nPrimary Component: {entity}.\n"
            if variant == "base":
                body = (
                    f"Telemetry counts {num_str_base} impacted tenants; closure verified on {date_base}. "
                    f"Assigned severity: {enum_base}. Customer notified flag: {b_base_tok}."
                )
            elif variant == "value_update":
                body = (
                    f"Initial triage estimated {num_str_base} tenants and closure on {date_base}, but post-mortem "
                    f"reconciliation adjusted impacted tenants to {num_str_alt} and moved final closure to {date_alt}. "
                    f"Assigned severity: {enum_base}. Customer notified flag: {b_base_tok}."
                )
            elif variant == "negation_flip":
                body = (
                    f"Telemetry counts {num_str_base} impacted tenants; closure verified on {date_base}. "
                    f"Incident commander reclassified severity from {enum_base} to {enum_alt}, and corrected "
                    f"customer notified flag to {b_alt_tok}."
                )
            else:
                body = (
                    f"Closure verified on {date_base}. Customer notified flag: {b_base_tok}. "
                    f"Impacted tenant count is marked N/A because external telemetry counters were unavailable."
                )
        else:
            head = f"RELIABILITY BULLETIN #{ref}\nAffected Platform Service: {entity}.\n"
            if variant == "base":
                body = (
                    f"Verified scope: {num_str_base} customer accounts affected; mitigation completed {date_base}. "
                    f"Post-review rating: {enum_base}. Formal customer notice sent: {b_base_tok}."
                )
            elif variant == "value_update":
                body = (
                    f"Correction notice: earlier report cited {num_str_base} accounts and {date_base}. Verified ledger "
                    f"now confirms {num_str_alt} affected accounts and final resolution date {date_alt}. "
                    f"Post-review rating: {enum_base}. Formal customer notice sent: {b_base_tok}."
                )
            elif variant == "negation_flip":
                body = (
                    f"Verified scope: {num_str_base} customer accounts affected; mitigation completed {date_base}. "
                    f"On-call review overturned prior {enum_base} rating to {enum_alt} and updated formal "
                    f"customer notice sent to {b_alt_tok}."
                )
            else:
                body = (
                    f"Mitigation completed {date_base}. Formal customer notice sent: {b_base_tok}. "
                    f"Impacted customer count reported as null / none during dry-run chaos exercise."
                )
        text = head + body
        if variant == "base":
            targets = {
                "service_name": (entity, ValueStatus.PRESENT, entity),
                "impacted_tenants": (int(num_str_base), ValueStatus.PRESENT, num_str_base),
                "resolved_date": (date_base, ValueStatus.PRESENT, date_base),
                "severity_level": (enum_base, ValueStatus.PRESENT, enum_base),
                "customer_notified": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = []
        elif variant == "value_update":
            targets = {
                "service_name": (entity, ValueStatus.PRESENT, entity),
                "impacted_tenants": (int(num_str_alt), ValueStatus.PRESENT, num_str_alt),
                "resolved_date": (date_alt, ValueStatus.PRESENT, date_alt),
                "severity_level": (enum_base, ValueStatus.PRESENT, enum_base),
                "customer_notified": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = ["impacted_tenants", "resolved_date"]
        elif variant == "negation_flip":
            targets = {
                "service_name": (entity, ValueStatus.PRESENT, entity),
                "impacted_tenants": (int(num_str_base), ValueStatus.PRESENT, num_str_base),
                "resolved_date": (date_base, ValueStatus.PRESENT, date_base),
                "severity_level": (enum_alt, ValueStatus.PRESENT, enum_alt),
                "customer_notified": (bool_alt, ValueStatus.PRESENT, b_alt_tok),
            }
            changed = ["severity_level", "customer_notified"]
        else:
            targets = {
                "service_name": (entity, ValueStatus.PRESENT, entity),
                "impacted_tenants": (None, ValueStatus.EXPLICIT_NULL, None),
                "resolved_date": (date_base, ValueStatus.PRESENT, date_base),
                "severity_level": (None, ValueStatus.MISSING, None),
                "customer_notified": (bool_base, ValueStatus.PRESENT, b_base_tok),
            }
            changed = ["impacted_tenants", "severity_level"]
        return text, targets, changed

    # pt_hr_onboarding
    yes_tok, no_tok = ("sim", "não")
    b_base_tok = yes_tok if bool_base else no_tok
    b_alt_tok = yes_tok if bool_alt else no_tok
    if pool == "train":
        head = f"FICHA DE ADMISSÃO [{ref}]\nColaborador contratado: {entity}.\n"
        if variant == "base":
            body = (
                f"Remuneração base mensal acordada: EUR {num_str_base}; entrada em funções a {date_base}. "
                f"Regime laboral: {enum_base}. Direito a subsídio de deslocação: {b_base_tok}."
            )
        elif variant == "value_update":
            body = (
                f"A proposta inicial previa EUR {num_str_base} e início a {date_base}, contudo a adenda final fixou "
                f"o salário base em EUR {num_str_alt} com início efetivo a {date_alt}. "
                f"Regime laboral: {enum_base}. Direito a subsídio de deslocação: {b_base_tok}."
            )
        elif variant == "negation_flip":
            body = (
                f"Remuneração base mensal acordada: EUR {num_str_base}; entrada em funções a {date_base}. "
                f"Por revisão da direção, revogou-se o modelo {enum_base} passando ao regime {enum_alt}, e o "
                f"direito a subsídio de deslocação foi retificado para {b_alt_tok}."
            )
        else:
            body = (
                f"Entrada em funções a {date_base}. Direito a subsídio de deslocação: {b_base_tok}. "
                f"O salário base mensal consta como não aplicável neste estágio não remunerado."
            )
    else:
        head = f"REGISTO DE RECURSOS HUMANOS ({ref})\nNome do Profissional: {entity}.\n"
        if variant == "base":
            body = (
                f"Vencimento base definido em {num_str_base} EUR e arranque contratual em {date_base}. "
                f"Modalidade prevista: {enum_base}. Subsídio de deslocação aprovado: {b_base_tok}."
            )
        elif variant == "value_update":
            body = (
                f"Nota modificativa: os valores provisórios ({num_str_base} EUR e {date_base}) foram substituídos pela "
                f"remuneração final de {num_str_alt} EUR com data de início em {date_alt}. "
                f"Modalidade prevista: {enum_base}. Subsídio de deslocação aprovado: {b_base_tok}."
            )
        elif variant == "negation_flip":
            body = (
                f"Vencimento base definido em {num_str_base} EUR e arranque contratual em {date_base}. "
                f"Acordo complementar substituiu a modalidade {enum_base} por {enum_alt} e alterou a atribuição de "
                f"subsídio de deslocação para {b_alt_tok}."
            )
        else:
            body = (
                f"Arranque contratual em {date_base}. Subsídio de deslocação aprovado: {b_base_tok}. "
                f"Vencimento base mensal marcado explicitamente como N/A nesta convocatória."
            )
    text = head + body
    if variant == "base":
        targets = {
            "colaborador": (entity, ValueStatus.PRESENT, entity),
            "salario_base_eur": (float(num_str_base), ValueStatus.PRESENT, num_str_base),
            "data_inicio": (date_base, ValueStatus.PRESENT, date_base),
            "regime_trabalho": (enum_base, ValueStatus.PRESENT, enum_base),
            "subsidio_deslocacao": (bool_base, ValueStatus.PRESENT, b_base_tok),
        }
        changed = []
    elif variant == "value_update":
        targets = {
            "colaborador": (entity, ValueStatus.PRESENT, entity),
            "salario_base_eur": (float(num_str_alt), ValueStatus.PRESENT, num_str_alt),
            "data_inicio": (date_alt, ValueStatus.PRESENT, date_alt),
            "regime_trabalho": (enum_base, ValueStatus.PRESENT, enum_base),
            "subsidio_deslocacao": (bool_base, ValueStatus.PRESENT, b_base_tok),
        }
        changed = ["salario_base_eur", "data_inicio"]
    elif variant == "negation_flip":
        targets = {
            "colaborador": (entity, ValueStatus.PRESENT, entity),
            "salario_base_eur": (float(num_str_base), ValueStatus.PRESENT, num_str_base),
            "data_inicio": (date_base, ValueStatus.PRESENT, date_base),
            "regime_trabalho": (enum_alt, ValueStatus.PRESENT, enum_alt),
            "subsidio_deslocacao": (bool_alt, ValueStatus.PRESENT, b_alt_tok),
        }
        changed = ["regime_trabalho", "subsidio_deslocacao"]
    else:
        targets = {
            "colaborador": (entity, ValueStatus.PRESENT, entity),
            "salario_base_eur": (None, ValueStatus.EXPLICIT_NULL, None),
            "data_inicio": (date_base, ValueStatus.PRESENT, date_base),
            "regime_trabalho": (None, ValueStatus.MISSING, None),
            "subsidio_deslocacao": (bool_base, ValueStatus.PRESENT, b_base_tok),
        }
        changed = ["salario_base_eur", "regime_trabalho"]
    return text, targets, changed


def solve_p8_group(
    family: str,
    seed: int,
    *,
    pool: Literal["train", "eval"] = "eval",
    group_index: int = 0,
) -> list[CanonicalRecord]:
    """Generate one deterministic 4-variant minimal-pair group passing ``verify_record``."""
    if family not in _FAMILY_CONFIGS:
        raise ValueError(f"Unsupported Phase 8 counterfactual family: {family!r}")
    cfg = _FAMILY_CONFIGS[family]
    rng = random.Random(seed)
    entities = cfg.train_entities if pool == "train" else cfg.eval_entities
    refs = cfg.train_refs if pool == "train" else cfg.eval_refs
    entity = entities[group_index % len(entities)]
    ref_base = f"{refs[group_index % len(refs)]}-{seed % 1000:03d}"

    # Pick distinct numeric + date pairs so value_update strictly flips both
    if family == "en_incident_triage":
        n_base = rng.randint(14, 180)
        n_alt = n_base + rng.randint(25, 190)
        num_str_base, num_str_alt = str(n_base), str(n_alt)
    elif family == "en_contract_amendment":
        n_base = rng.randrange(25000, 140000, 500)
        n_alt = n_base + rng.randrange(12500, 55000, 500)
        num_str_base, num_str_alt = f"{n_base:.2f}", f"{n_alt:.2f}"
    else:
        cents_a = rng.choice(["00", "25", "50", "75"])
        cents_b = rng.choice(["15", "40", "65", "90"])
        val_a = rng.randint(1200, 6800)
        val_b = val_a + rng.randint(350, 2400)
        num_str_base, num_str_alt = f"{val_a}.{cents_a}", f"{val_b}.{cents_b}"

    y_base = 2025 if pool == "train" else 2026
    m_base = rng.randint(1, 9)
    d_base = rng.randint(10, 24)
    m_alt = m_base + rng.randint(1, 3)
    d_alt = (d_base % 20) + 5
    date_base = f"{y_base:04d}-{m_base:02d}-{d_base:02d}"
    date_alt = f"{y_base:04d}-{m_alt:02d}-{d_alt:02d}"

    e0, e1, e2 = cfg.enum_values
    enum_base = rng.choice([e0, e1])
    enum_alt = e2 if enum_base != e2 else e0
    bool_base = bool(seed % 2 == 0)
    bool_alt = not bool_base

    group_id = f"p8cf_{pool}_{family}_{seed}"
    template_id = f"{family}::{pool}::v1"
    all_fields = list(cfg.field_specs.keys())
    split = SplitName.TRAIN if pool == "train" else SplitName.VALIDATION

    records: list[CanonicalRecord] = []
    for variant in P8_VARIANTS:
        text, targets, changed = _render_variant_text(
            family=family,
            pool=pool,
            variant=variant,
            ref=f"{ref_base}-{variant[:3].upper()}",
            entity=entity,
            num_str_base=num_str_base,
            num_str_alt=num_str_alt,
            date_base=date_base,
            date_alt=date_alt,
            enum_base=enum_base,
            enum_alt=enum_alt,
            bool_base=bool_base,
            bool_alt=bool_alt,
        )
        labels: dict[str, FieldLabel] = {}
        for fname in all_fields:
            val, status, needle = targets[fname]
            spans = [_span_for(text, needle, last=True)] if needle is not None else []
            labels[fname] = FieldLabel(
                value=val,
                status=status,
                evidence_spans=spans,
                verification_tier=VerificationTier.GOLD,
                verification_method="p8_counterfactual_solver",
            )
        unchanged = [f for f in all_fields if f not in changed]
        rec = CanonicalRecord(
            record_id=f"{group_id}::{variant}",
            document_id=f"doc_{_norm_hash(text)}",
            source_dataset="clairlet/p8-counterfactual",
            source_record_id=f"{group_id}::{variant}",
            source_revision="p8-v1",
            source_split=split.value,
            source_license="Apache-2.0",
            commercial_allowed=True,
            redistribution_allowed=True,
            provenance={
                "cf_group_id": group_id,
                "cf_variant": variant,
                "cf_family": family,
                "cf_pool": pool,
                "cf_template_id": template_id,
                "cf_entities": [entity],
                "changed_fields": changed,
                "unchanged_fields": unchanged,
            },
            document_text=text,
            language=cfg.language,
            document_category=cfg.category,
            schema_family=cfg.schema_family,
            difficulty=Difficulty.HARD,
            split=split,
            fields=dict(cfg.field_specs),
            original_labels=labels,
            verification_method="p8_counterfactual_solver",
            verification_tier=VerificationTier.GOLD,
            split_group_id=group_id,
        )
        vreport = verify_record(rec)
        if not vreport.is_valid:
            raise ValueError(f"Generated invalid counterfactual record {rec.record_id}: {vreport.field_errors}")
        records.append(rec)
    return records


def generate_p8_counterfactual_suite(
    *,
    pool: Literal["train", "eval"],
    num_groups: int,
    base_seed: int = 80001,
) -> list[CanonicalRecord]:
    """Generate a deterministic multi-family Phase 8 counterfactual suite."""
    if pool not in {"train", "eval"}:
        raise ValueError(f"pool must be 'train' or 'eval', got {pool!r}")
    out: list[CanonicalRecord] = []
    for idx in range(num_groups):
        family = P8_FAMILIES[idx % len(P8_FAMILIES)]
        family_group_idx = idx // len(P8_FAMILIES)
        out.extend(solve_p8_group(family, base_seed + idx, pool=pool, group_index=family_group_idx))
    return out


def assert_disjoint_pools(
    train_records: Sequence[CanonicalRecord],
    eval_records: Sequence[CanonicalRecord],
) -> None:
    """Verify zero entity, template, group, text-hash, or record-ID overlap between train and eval counterfactual pools."""
    train_rids = {r.record_id for r in train_records}
    eval_rids = {r.record_id for r in eval_records}
    if train_rids & eval_rids:
        raise ValueError(f"Overlapping record_ids across train/eval pools: {sorted(train_rids & eval_rids)[:5]}")

    train_dids = {r.document_id for r in train_records}
    eval_dids = {r.document_id for r in eval_records}
    if train_dids & eval_dids:
        raise ValueError(f"Overlapping document_ids across train/eval pools: {sorted(train_dids & eval_dids)[:5]}")

    train_hashes = {_norm_hash(r.document_text) for r in train_records}
    eval_hashes = {_norm_hash(r.document_text) for r in eval_records}
    if train_hashes & eval_hashes:
        raise ValueError("Overlapping normalized document hashes across train/eval pools.")

    train_groups = {str(r.provenance.get("cf_group_id")) for r in train_records if r.provenance.get("cf_group_id")}
    eval_groups = {str(r.provenance.get("cf_group_id")) for r in eval_records if r.provenance.get("cf_group_id")}
    if train_groups & eval_groups:
        raise ValueError(f"Overlapping cf_group_id values across pools: {sorted(train_groups & eval_groups)[:5]}")

    train_templates = {
        str(r.provenance.get("cf_template_id")) for r in train_records if r.provenance.get("cf_template_id")
    }
    eval_templates = {
        str(r.provenance.get("cf_template_id")) for r in eval_records if r.provenance.get("cf_template_id")
    }
    if train_templates & eval_templates:
        raise ValueError(f"Overlapping cf_template_id values across pools: {sorted(train_templates & eval_templates)[:5]}")

    train_entities = {
        str(e).strip().lower()
        for r in train_records
        for e in (r.provenance.get("cf_entities") or [])
        if str(e).strip()
    }
    eval_entities = {
        str(e).strip().lower()
        for r in eval_records
        for e in (r.provenance.get("cf_entities") or [])
        if str(e).strip()
    }
    if train_entities & eval_entities:
        raise ValueError(f"Overlapping entities across train/eval pools: {sorted(train_entities & eval_entities)[:5]}")


def _coerce_pred_entry(entry: Any) -> tuple[Any, ValueStatus]:
    if isinstance(entry, dict):
        raw_status = str(entry.get("status", ValueStatus.PRESENT.value)).lower()
        try:
            status = ValueStatus(raw_status)
        except ValueError:
            status = ValueStatus.FAILED_EXTRACTION
        return entry.get("value"), status
    if entry is None:
        return None, ValueStatus.MISSING
    return entry, ValueStatus.PRESENT


def evaluate_counterfactual_metrics(
    records: Sequence[CanonicalRecord],
    predictions_by_record_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute minimal-pair counterfactual accuracy, flip responsiveness, stability, and null/omission F1."""
    total_fields = 0
    correct_fields = 0
    changed_total = 0
    changed_correct = 0
    unchanged_total = 0
    unchanged_correct = 0

    omission_tp = 0
    omission_fp = 0
    omission_fn = 0

    by_variant: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_family: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    group_hits: dict[str, list[bool]] = defaultdict(list)

    for rec in records:
        preds = predictions_by_record_id.get(rec.record_id, {})
        lbls = rec.effective_labels()
        prov = rec.provenance or {}
        variant = str(prov.get("cf_variant") or "unknown")
        family = str(prov.get("cf_family") or rec.schema_family)
        group_id = str(prov.get("cf_group_id") or rec.split_group_id or rec.record_id)
        changed_set = set(prov.get("changed_fields") or [])
        unchanged_set = set(prov.get("unchanged_fields") or [])

        rec_all_ok = True
        for fname, spec in rec.fields.items():
            expected = lbls[fname]
            pred_val, pred_status = _coerce_pred_entry(preds.get(fname))
            ok = values_match(spec, expected, pred_val, pred_status)

            total_fields += 1
            by_variant[variant][1] += 1
            by_family[family][1] += 1
            if ok:
                correct_fields += 1
                by_variant[variant][0] += 1
                by_family[family][0] += 1
            else:
                rec_all_ok = False

            if variant != "base":
                if fname in changed_set:
                    changed_total += 1
                    if ok:
                        changed_correct += 1
                elif fname in unchanged_set:
                    unchanged_total += 1
                    if ok:
                        unchanged_correct += 1

            truth_omission = expected.status in {ValueStatus.EXPLICIT_NULL, ValueStatus.MISSING}
            pred_omission = pred_status in {ValueStatus.EXPLICIT_NULL, ValueStatus.MISSING}
            if truth_omission and pred_omission and ok:
                omission_tp += 1
            else:
                if pred_omission:
                    omission_fp += 1
                if truth_omission:
                    omission_fn += 1

        group_hits[group_id].append(rec_all_ok)

    full_groups = [hits for hits in group_hits.values() if len(hits) == len(P8_VARIANTS)]
    group_consistent = sum(1 for hits in full_groups if all(hits))

    null_prec = omission_tp / (omission_tp + omission_fp) if (omission_tp + omission_fp) else 0.0
    null_rec = omission_tp / (omission_tp + omission_fn) if (omission_tp + omission_fn) else 0.0
    null_f1 = (2 * null_prec * null_rec / (null_prec + null_rec)) if (null_prec + null_rec) else 0.0

    return {
        "num_records": len(records),
        "num_fields": total_fields,
        "overall_field_accuracy": round(correct_fields / max(1, total_fields), 4),
        "num_complete_groups": len(full_groups),
        "group_consistency_rate": round(group_consistent / max(1, len(full_groups)), 4),
        "changed_field_flip_accuracy": round(changed_correct / max(1, changed_total), 4),
        "changed_field_count": changed_total,
        "unchanged_field_stability": round(unchanged_correct / max(1, unchanged_total), 4),
        "unchanged_field_count": unchanged_total,
        "null_omission_precision": round(null_prec, 4),
        "null_omission_recall": round(null_rec, 4),
        "null_omission_f1": round(null_f1, 4),
        "by_variant": {k: round(v[0] / max(1, v[1]), 4) for k, v in sorted(by_variant.items())},
        "by_family": {k: round(v[0] / max(1, v[1]), 4) for k, v in sorted(by_family.items())},
    }
