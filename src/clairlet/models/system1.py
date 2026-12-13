"""Architecture A: Native single-pass System 1 structured-extraction model.

Zero autoregressive generation:
- One shared bidirectional document encoder pass (pinned mmBERT-small or causal control).
- Independent schema-conditioned field & enum-option encoder sharing lexical embeddings.
- Per-field cross-attention over shared document memory (zero cross-field coupling).
- Native typed heads: observability (3-way), bounded joint text spans, number/date
  candidate ranking, conditional boolean classification, and dynamic Clef-style enum ranking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from clairlet.preparation.system1_targets import TYPE_TO_ID, TypedBatch
from clairlet.schemas.canonical import FieldType

MMBERT_SMALL_ID = "jhu-clsp/mmBERT-small"
MMBERT_SMALL_REV = "abc32620dd4f6ab06f5fbe905dc25f310618e09f"
MMBERT_LORA_TARGETS = ("Wqkv", "Wo", "Wi")
QWEN08B_MODEL_ID = "Qwen/Qwen3.5-0.8B"
QWEN08B_REV = "2fc06364715b967f1860aea9cf38778875588b17"
QWEN_NATIVE_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class System1Config:
    backbone_model_id: str = MMBERT_SMALL_ID
    backbone_revision: str = MMBERT_SMALL_REV
    backbone_hidden_size: int = 384
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 512
    n_schema_layers: int = 2
    n_cross_layers: int = 2
    max_query_len: int = 64
    max_span_width: int = 48
    dropout: float = 0.1
    span_edge_dim: int = 64
    n_transform_types: int = 4
    use_backbone_query_encoder: bool = False
    use_multilayer_memory: bool = False
    use_table_pos_features: bool = False
    use_schema_conditioned_span: bool = False
    use_enum_lexical_features: bool = False
    use_rich_obs_features: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbone_model_id": self.backbone_model_id,
            "backbone_revision": self.backbone_revision,
            "backbone_hidden_size": self.backbone_hidden_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "n_schema_layers": self.n_schema_layers,
            "n_cross_layers": self.n_cross_layers,
            "max_query_len": self.max_query_len,
            "max_span_width": self.max_span_width,
            "dropout": self.dropout,
            "span_edge_dim": self.span_edge_dim,
            "n_transform_types": self.n_transform_types,
            "use_backbone_query_encoder": self.use_backbone_query_encoder,
            "use_multilayer_memory": self.use_multilayer_memory,
            "use_table_pos_features": self.use_table_pos_features,
            "use_schema_conditioned_span": self.use_schema_conditioned_span,
            "use_enum_lexical_features": self.use_enum_lexical_features,
            "use_rich_obs_features": self.use_rich_obs_features,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> System1Config:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class DocumentMemory:
    hidden: torch.Tensor  # [B, T, D_enc]
    memory: torch.Tensor  # [B, T, d_model]
    doc_mask: torch.Tensor  # [B, T] bool
    doc_content_mask: torch.Tensor  # [B, T] bool
    encoder_passes: int = 1
    doc_windows: int = 1


@dataclass
class QueryMemory:
    field_queries: torch.Tensor  # [B, F, d_model]
    option_queries: torch.Tensor  # [B, F, O, d_model]
    option_valid: torch.Tensor  # [B, F, O] bool


@dataclass
class TypedScores:
    field_states: torch.Tensor  # [B, F, d_model]
    obs_logits: torch.Tensor  # [B, F, 3]
    span_band_logits: torch.Tensor  # [B, F, T, W]
    span_band_valid: torch.Tensor  # [B, F, T, W] bool
    number_cand_logits: torch.Tensor  # [B, F, K]
    date_cand_logits: torch.Tensor  # [B, F, K]
    cand_valid: torch.Tensor  # [B, F, K] bool
    bool_logits: torch.Tensor  # [B, F, 2]
    enum_logits: torch.Tensor  # [B, F, O]
    option_valid: torch.Tensor  # [B, F, O] bool


@dataclass
class LossBreakdown:
    total: torch.Tensor
    obs_loss: float
    text_loss: float
    number_loss: float
    date_loss: float
    bool_loss: float
    enum_loss: float
    active_counts: dict[str, int]


class _PreNormSelfAttnBlock(nn.Module):
    """Independent sequence self-attention block used inside the schema/option encoder."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # valid_mask: [N, S] bool. Guard completely padded rows from NaN softmax.
        has_any = valid_mask.any(dim=-1, keepdim=True)
        safe_mask = valid_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | ~has_any.squeeze(-1)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=~safe_mask, need_weights=False)
        x = x + attn_out * has_any.unsqueeze(-1).to(x.dtype)
        x = x + self.ffn(self.norm2(x)) * has_any.unsqueeze(-1).to(x.dtype)
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class _PreNormCrossAttnBlock(nn.Module):
    """Per-field cross-attention over shared document memory with ZERO cross-field self-attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        doc_mask: torch.Tensor,
    ) -> torch.Tensor:
        # queries: [B, Q, d_model], memory: [B, T, d_model], doc_mask: [B, T] bool
        has_doc = doc_mask.any(dim=-1, keepdim=True)
        safe_doc = doc_mask.clone()
        safe_doc[:, 0] = safe_doc[:, 0] | ~has_doc.squeeze(-1)
        q = self.q_norm(queries)
        kv = self.kv_norm(memory)
        attn_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=~safe_doc, need_weights=False)
        queries = queries + attn_out * has_doc.unsqueeze(-1).to(queries.dtype)
        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries


class SchemaQueryEncoder(nn.Module):
    """Encodes field queries and enum options independently with reset positions and no field-index embeddings."""

    def __init__(self, config: System1Config) -> None:
        super().__init__()
        self.input_proj = nn.Linear(config.backbone_hidden_size, config.d_model)
        self.input_norm = nn.LayerNorm(config.d_model)
        self.pos_emb = nn.Embedding(config.max_query_len, config.d_model)
        self.layers = nn.ModuleList(
            [
                _PreNormSelfAttnBlock(config.d_model, config.n_heads, config.d_ff, config.dropout)
                for _ in range(config.n_schema_layers)
            ]
        )
        self.pool_gate = nn.Linear(config.d_model, 1)
        self.out_norm = nn.LayerNorm(config.d_model)
        self.max_query_len = config.max_query_len

    def encode_sequences(
        self,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        embedding_layer: nn.Embedding,
        *,
        backbone: nn.Module | None = None,
        use_amp_bf16: bool = False,
    ) -> torch.Tensor:
        """Encode [N, S] token sequences independently into [N, d_model].

        When `backbone` is provided (shared pretrained bi-encoder mode), encodes only active
        non-empty sequences independently through the pretrained backbone with reset positions,
        placing field queries and enum options in the exact same multilingual semantic space
        as the document memory while preserving exact field-order and neighbor independence.
        """
        n_seq, seq_len = token_ids.shape
        if seq_len > self.max_query_len:
            token_ids = token_ids[:, : self.max_query_len]
            token_mask = token_mask[:, : self.max_query_len]
            seq_len = self.max_query_len

        valid = token_mask.bool()
        has_any = valid.any(dim=-1)  # [N]
        head_dtype = self.input_proj.weight.dtype

        if backbone is not None:
            out = torch.zeros(n_seq, self.input_proj.out_features, device=token_ids.device, dtype=head_dtype)
            active_idx = torch.nonzero(has_any, as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                return out
            act_ids = token_ids.index_select(0, active_idx)
            act_mask = token_mask.index_select(0, active_idx)
            kwargs: dict[str, Any] = {"input_ids": act_ids, "attention_mask": act_mask}
            if getattr(backbone.config, "model_type", "") != "modernbert":
                kwargs["use_cache"] = False
            if use_amp_bf16 and act_ids.is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(**kwargs).last_hidden_state
            else:
                h = backbone(**kwargs).last_hidden_state
            x = self.input_norm(self.input_proj(h.to(head_dtype)))
            act_valid = act_mask.bool()
            for layer in self.layers:
                x = layer(x, act_valid)
            scores = self.pool_gate(x).squeeze(-1).masked_fill(~act_valid, -1e4)
            weights = torch.softmax(scores, dim=-1) * act_valid.to(head_dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            pooled = self.out_norm(torch.sum(x * weights.unsqueeze(-1), dim=1))
            out.index_copy_(0, active_idx, pooled)
            return out

        with torch.no_grad():
            raw_emb = embedding_layer(token_ids)
        # Cast lexical embeddings cleanly to head dtype (FP32) without mutating frozen backbone table
        x = self.input_norm(self.input_proj(raw_emb.to(head_dtype)))
        pos = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        x = x + self.pos_emb(pos)

        for layer in self.layers:
            x = layer(x, valid)

        # Masked attention pooling (independent per sequence)
        scores = self.pool_gate(x).squeeze(-1)  # [N, S]
        has_any_col = has_any.unsqueeze(-1)
        scores = scores.masked_fill(~valid, -1e4)
        weights = torch.softmax(scores, dim=-1) * valid.to(x.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # [N, d_model]
        pooled = pooled * has_any_col.to(x.dtype)
        return self.out_norm(pooled)


class System1ExtractorModel(nn.Module):
    """Architecture A: Clean single-pass native structured-extraction model."""

    def __init__(self, backbone: nn.Module, config: System1Config) -> None:
        super().__init__()
        self.config = config
        self.backbone = backbone
        d = config.d_model

        # Document memory projection (backbone_hidden_size -> d_model)
        self.memory_proj = nn.Sequential(
            nn.Linear(config.backbone_hidden_size, d),
            nn.LayerNorm(d),
        )
        if config.use_multilayer_memory:
            # Learned softmax mixture over 4 evenly spaced backbone depths (mid-layer boundary/presence + top semantics)
            self.layer_mix_logits = nn.Parameter(torch.zeros(4))
        if config.use_table_pos_features:
            self.table_pos_proj = nn.Sequential(
                nn.Linear(4, d),
                nn.LayerNorm(d),
            )

        # Independent schema & enum-option encoder
        self.schema_encoder = SchemaQueryEncoder(config)

        # Type conditioning embedding (5 supported native types, NEVER field index!)
        self.type_emb = nn.Embedding(len(TYPE_TO_ID), d)

        # Per-field cross-attention blocks over shared document memory (ZERO field-to-field attention)
        self.field_cross_blocks = nn.ModuleList(
            [_PreNormCrossAttnBlock(d, config.n_heads, config.d_ff, config.dropout) for _ in range(config.n_cross_layers)]
        )
        self.field_out_norm = nn.LayerNorm(d)

        # 1. Observability head (0=observed, 1=absent, 2=ambiguous)
        obs_extra_dim = 8 if config.use_rich_obs_features else 2
        self.obs_head = nn.Sequential(
            nn.Linear(d + obs_extra_dim, d // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d // 2, 3),
        )

        # 2. Bounded joint text span head (start, end, edge compat, field-conditioned width bias)
        self.span_q_start = nn.Linear(d, d)
        self.span_q_end = nn.Linear(d, d)
        self.span_m_start = nn.Linear(d, d)
        self.span_m_end = nn.Linear(d, d)
        self.span_edge_s = nn.Linear(d, config.span_edge_dim)
        self.span_edge_e = nn.Linear(d, config.span_edge_dim)
        self.span_width_head = nn.Linear(d, config.max_span_width)
        if config.use_schema_conditioned_span:
            # Per-field FiLM + query-token anchor + multi-scale masked depthwise Conv1d (d=1,4,12 -> row-span reach)
            self.span_film = nn.Linear(d, d * 2)
            self.span_anchor_q = nn.Linear(d, d)
            self.span_anchor_gate = nn.Linear(1, d)
            self.span_local_dw = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
            self.span_local_dw4 = nn.Conv1d(d, d, kernel_size=3, padding=4, dilation=4, groups=d)
            self.span_local_dw12 = nn.Conv1d(d, d, kernel_size=3, padding=12, dilation=12, groups=d)
            self.span_local_pw = nn.Linear(d, d)
            self.span_local_norm = nn.LayerNorm(d)
            self.span_cond_start = nn.Linear(d, 1)
            self.span_cond_end = nn.Linear(d, 1)

        # 3. Number & date candidate pooling + independent scorers
        self.cand_transform_emb = nn.Embedding(config.n_transform_types, 32)
        self.cand_proj = nn.Sequential(
            nn.Linear(d * 3 + 32, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.num_cand_scorer = nn.Sequential(
            nn.Linear(d * 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.date_cand_scorer = nn.Sequential(
            nn.Linear(d * 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # 4. Conditional boolean classifier (0=False, 1=True)
        self.bool_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d // 2, 2),
        )

        # 5. Dynamic enum option ranker (Clef-inspired, independent per option)
        self.enum_doc_cross = _PreNormCrossAttnBlock(d, config.n_heads, config.d_ff, config.dropout)
        enum_in_dim = d * 3 + (32 if config.use_enum_lexical_features else 0)
        if config.use_enum_lexical_features:
            self.enum_lex_proj = nn.Sequential(
                nn.Linear(6, 32),
                nn.LayerNorm(32),
                nn.GELU(),
            )
            self.enum_lex_gate = nn.Linear(6, 1)
        self.enum_scorer = nn.Sequential(
            nn.Linear(enum_in_dim, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

    def _get_input_embeddings(self) -> nn.Embedding:
        if hasattr(self.backbone, "get_input_embeddings"):
            emb = self.backbone.get_input_embeddings()
            if emb is not None:
                return emb
        raise RuntimeError("Backbone does not expose get_input_embeddings()")

    def head_parameters(self) -> list[nn.Parameter]:
        """Return all newly initialized Architecture A head/query/routing parameters (excluding backbone)."""
        backbone_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in backbone_ids]

    def parameter_summary(self) -> dict[str, int]:
        backbone_all = sum(p.numel() for p in self.backbone.parameters())
        backbone_train = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        head_all = sum(p.numel() for p in self.head_parameters())
        head_train = sum(p.numel() for p in self.head_parameters() if p.requires_grad)
        return {
            "total_params": backbone_all + head_all,
            "backbone_params": backbone_all,
            "backbone_trainable_params": backbone_train,
            "head_params": head_all,
            "head_trainable_params": head_train,
            "total_trainable_params": backbone_train + head_train,
        }

    def encode_document(
        self,
        doc_ids: torch.Tensor,
        doc_mask: torch.Tensor,
        doc_content_mask: torch.Tensor | None = None,
        doc_table_pos: torch.Tensor | None = None,
        *,
        use_amp_bf16: bool = False,
    ) -> DocumentMemory:
        """Encode document ONCE with the shared backbone and project to shared memory M [B, T, d_model]."""
        kwargs: dict[str, Any] = {"input_ids": doc_ids, "attention_mask": doc_mask}
        if getattr(self.backbone.config, "model_type", "") != "modernbert":
            kwargs["use_cache"] = False
        if self.config.use_multilayer_memory:
            kwargs["output_hidden_states"] = True

        if use_amp_bf16 and doc_ids.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = self.backbone(**kwargs)
        else:
            out = self.backbone(**kwargs)

        head_dtype = self.memory_proj[0].weight.dtype
        if self.config.use_multilayer_memory and getattr(out, "hidden_states", None):
            hs = out.hidden_states
            n_h = len(hs) - 1  # excluding embedding layer 0
            taps = [max(1, int(round(n_h * frac))) for frac in (0.27, 0.55, 0.82, 1.0)]
            stacked = torch.stack([hs[idx].to(head_dtype) for idx in taps], dim=0)  # [4, B, T, D]
            mix_w = torch.softmax(self.layer_mix_logits, dim=0).view(4, 1, 1, 1)
            hidden = (stacked * mix_w).sum(dim=0)
        else:
            hidden = out.last_hidden_state

        mask_bool = doc_mask.bool()
        content_mask = doc_content_mask.bool() if doc_content_mask is not None else mask_bool
        memory = self.memory_proj(hidden.to(head_dtype))
        if self.config.use_table_pos_features and doc_table_pos is not None:
            pos_feat = self.table_pos_proj(doc_table_pos.to(head_dtype))
            memory = memory + pos_feat * content_mask.unsqueeze(-1).to(head_dtype)
        memory = memory * mask_bool.unsqueeze(-1).to(head_dtype)
        return DocumentMemory(
            hidden=hidden,
            memory=memory,
            doc_mask=mask_bool,
            doc_content_mask=content_mask,
            encoder_passes=1,
            doc_windows=1,
        )

    def encode_queries(
        self,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        option_ids: torch.Tensor,
        option_mask: torch.Tensor,
        option_valid: torch.Tensor,
        *,
        use_amp_bf16: bool = False,
    ) -> QueryMemory:
        """Encode field queries and enum options completely independently."""
        bsz, n_fields, q_len = query_ids.shape
        _, _, n_opts, opt_len = option_ids.shape
        emb_layer = self._get_input_embeddings()
        q_backbone = self.backbone if self.config.use_backbone_query_encoder else None

        q_flat = self.schema_encoder.encode_sequences(
            query_ids.reshape(bsz * n_fields, q_len),
            query_mask.reshape(bsz * n_fields, q_len),
            emb_layer,
            backbone=q_backbone,
            use_amp_bf16=use_amp_bf16,
        )
        field_queries = q_flat.reshape(bsz, n_fields, self.config.d_model)

        o_flat = self.schema_encoder.encode_sequences(
            option_ids.reshape(bsz * n_fields * n_opts, opt_len),
            option_mask.reshape(bsz * n_fields * n_opts, opt_len),
            emb_layer,
            backbone=q_backbone,
            use_amp_bf16=use_amp_bf16,
        )
        option_queries = o_flat.reshape(bsz, n_fields, n_opts, self.config.d_model)
        option_queries = option_queries * option_valid.unsqueeze(-1).to(option_queries.dtype)
        return QueryMemory(
            field_queries=field_queries,
            option_queries=option_queries,
            option_valid=option_valid.bool(),
        )

    def _pool_candidates(
        self,
        memory: torch.Tensor,
        candidate_spans: torch.Tensor,
        candidate_mask: torch.Tensor,
        candidate_transform_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Pool [M_start, M_end, M_mean, transform_emb] for every candidate [B, F, K] in vectorized form."""
        bsz, seq_len, d = memory.shape
        _, n_fields, n_cands, _ = candidate_spans.shape
        s_idx = candidate_spans[..., 0].clamp(0, seq_len - 1)  # [B, F, K]
        e_idx = candidate_spans[..., 1].clamp(0, seq_len - 1)  # [B, F, K]

        flat_s = s_idx.reshape(bsz, n_fields * n_cands)
        flat_e = e_idx.reshape(bsz, n_fields * n_cands)

        m_start = torch.gather(memory, 1, flat_s.unsqueeze(-1).expand(-1, -1, d)).reshape(bsz, n_fields, n_cands, d)
        m_end = torch.gather(memory, 1, flat_e.unsqueeze(-1).expand(-1, -1, d)).reshape(bsz, n_fields, n_cands, d)

        # Inclusive mean pooling via prefix sums: O(B*T*d + B*F*K*d)
        zero_pad = torch.zeros(bsz, 1, d, device=memory.device, dtype=memory.dtype)
        cumsum = torch.cat([zero_pad, memory.cumsum(dim=1)], dim=1)  # [B, T+1, d]
        sum_end = torch.gather(cumsum, 1, (flat_e + 1).unsqueeze(-1).expand(-1, -1, d))
        sum_start = torch.gather(cumsum, 1, flat_s.unsqueeze(-1).expand(-1, -1, d))
        lengths = (flat_e - flat_s + 1).clamp(min=1).unsqueeze(-1).to(memory.dtype)
        m_mean = ((sum_end - sum_start) / lengths).reshape(bsz, n_fields, n_cands, d)

        tf_emb = self.cand_transform_emb(candidate_transform_ids.clamp(0, self.config.n_transform_types - 1))
        feat = torch.cat([m_start, m_end, m_mean, tf_emb], dim=-1)
        pooled = self.cand_proj(feat)
        return pooled * candidate_mask.unsqueeze(-1).to(pooled.dtype)

    def _score_bounded_spans(
        self,
        field_states: torch.Tensor,
        memory: torch.Tensor,
        doc_content_mask: torch.Tensor,
        raw_field_queries: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute joint bounded span logits [B, F, T, W] with strict validity masking."""
        bsz, n_fields, d = field_states.shape
        seq_len = memory.shape[1]
        max_w = min(self.config.max_span_width, seq_len)
        scale = math.sqrt(d)

        q_s = self.span_q_start(field_states)  # [B, F, d]
        q_e = self.span_q_end(field_states)  # [B, F, d]
        m_s = self.span_m_start(memory)  # [B, T, d]
        m_e = self.span_m_end(memory)  # [B, T, d]

        start_logits = torch.einsum("bfd,btd->bft", q_s, m_s) / scale  # [B, F, T]
        end_logits = torch.einsum("bfd,btd->bft", q_e, m_e) / scale  # [B, F, T]

        if self.config.use_schema_conditioned_span:
            # Per-field FiLM + direct query-to-token anchor + multi-scale strictly masked Conv1d (d=1,4,12)
            gamma, beta = self.span_film(field_states).chunk(2, dim=-1)  # [B, F, d]
            m_cond = memory.unsqueeze(1) * (1.0 + 0.5 * torch.tanh(gamma).unsqueeze(2)) + beta.unsqueeze(2)  # [B, F, T, d]
            q_anc = self.span_anchor_q(raw_field_queries if raw_field_queries is not None else field_states)
            anc_sim = torch.einsum("bfd,btd->bft", q_anc, memory) / scale  # [B, F, T]
            m_cond = m_cond + self.span_anchor_gate(torch.tanh(anc_sim).unsqueeze(-1))
            cm = doc_content_mask.unsqueeze(1).unsqueeze(-1).to(m_cond.dtype)
            m_cond = m_cond * cm
            # Multi-scale depthwise Conv1d along T axis independently for every (b, f) pair
            m_conv_in = m_cond.reshape(bsz * n_fields, seq_len, d).transpose(1, 2)  # [B*F, d, T]
            m_conv_sum = (
                self.span_local_dw(m_conv_in)
                + self.span_local_dw4(m_conv_in)
                + self.span_local_dw12(m_conv_in)
            )
            m_conv_out = m_conv_sum.transpose(1, 2).reshape(bsz, n_fields, seq_len, d)
            m_ref = self.span_local_norm(m_cond + F.gelu(self.span_local_pw(m_conv_out))) * cm
            start_logits = start_logits + self.span_cond_start(m_ref).squeeze(-1)
            end_logits = end_logits + self.span_cond_end(m_ref).squeeze(-1)

        width_bias = self.span_width_head(field_states)[..., :max_w]  # [B, F, W]

        # Build shifted end_logits and edge compatibility across offsets 0..max_w-1
        edge_s = self.span_edge_s(memory)  # [B, T, de]
        edge_e = self.span_edge_e(memory)  # [B, T, de]
        edge_scale = math.sqrt(self.config.span_edge_dim)

        t_arange = torch.arange(seq_len, device=memory.device)
        w_arange = torch.arange(max_w, device=memory.device)
        end_pos = t_arange.unsqueeze(1) + w_arange.unsqueeze(0)  # [T, W]
        in_bounds = end_pos < seq_len  # [T, W]
        end_pos_clamped = end_pos.clamp(max=seq_len - 1)  # [T, W]

        # Gather end_logits at end_pos: [B, F, T, W]
        end_band = end_logits[:, :, end_pos_clamped]  # [B, F, T, W]
        # Edge compatibility: [B, T, W]
        edge_e_band = edge_e[:, end_pos_clamped, :]  # [B, T, W, de]
        edge_compat = torch.einsum("btd,btwd->btw", edge_s, edge_e_band) / edge_scale

        band_logits = (
            start_logits.unsqueeze(-1)
            + end_band
            + edge_compat.unsqueeze(1)
            + width_bias.unsqueeze(2)
        )

        # Validity mask: both start and end must be valid document content tokens and in bounds
        start_ok = doc_content_mask.unsqueeze(-1)  # [B, T, 1]
        end_ok = doc_content_mask[:, end_pos_clamped]  # [B, T, W]
        valid = (start_ok & end_ok & in_bounds.unsqueeze(0)).unsqueeze(1).expand(bsz, n_fields, seq_len, max_w)
        band_logits = band_logits.masked_fill(~valid, -1e4)
        return band_logits, valid

    def forward_fields(
        self,
        doc: DocumentMemory,
        queries: QueryMemory,
        field_type_ids: torch.Tensor,
        candidate_spans: torch.Tensor,
        candidate_mask: torch.Tensor,
        candidate_transform_ids: torch.Tensor,
        option_lex_feats: torch.Tensor | None = None,
    ) -> TypedScores:
        """Run independent per-field cross-attention and all five native typed prediction heads."""
        bsz, n_fields, d = queries.field_queries.shape
        safe_type_ids = field_type_ids.clamp(min=0, max=len(TYPE_TO_ID) - 1)
        x = queries.field_queries + self.type_emb(safe_type_ids)

        for block in self.field_cross_blocks:
            x = block(x, doc.memory, doc.doc_mask)
        field_states = self.field_out_norm(x)  # [B, F, d]

        # Bounded joint text spans
        span_band_logits, span_band_valid = self._score_bounded_spans(
            field_states, doc.memory, doc.doc_content_mask, raw_field_queries=queries.field_queries
        )

        # Candidate pooling & number/date scoring
        cand_vecs = self._pool_candidates(
            doc.memory, candidate_spans, candidate_mask, candidate_transform_ids
        )  # [B, F, K, d]
        u_exp = field_states.unsqueeze(2).expand_as(cand_vecs)
        cand_pair = torch.cat([u_exp, cand_vecs, u_exp * cand_vecs], dim=-1)
        cand_valid = candidate_mask.bool()
        num_logits = self.num_cand_scorer(cand_pair).squeeze(-1).masked_fill(~cand_valid, -1e4)
        date_logits = self.date_cand_scorer(cand_pair).squeeze(-1).masked_fill(~cand_valid, -1e4)

        # Boolean head
        bool_logits = self.bool_head(field_states)  # [B, F, 2]

        # Dynamic enum head (independent per option via single cross-attention to shared doc memory)
        n_opts = queries.option_queries.shape[2]
        opt_flat = queries.option_queries.reshape(bsz, n_fields * n_opts, d)
        opt_ev = self.enum_doc_cross(opt_flat, doc.memory, doc.doc_mask).reshape(bsz, n_fields, n_opts, d)
        u_opt = field_states.unsqueeze(2).expand_as(opt_ev)
        lex_prior = (
            torch.einsum("bfd,bfod->bfo", queries.field_queries, queries.option_queries) / math.sqrt(d)
        )
        if self.config.use_enum_lexical_features:
            if option_lex_feats is None:
                lex_f = torch.zeros(bsz, n_fields, n_opts, 6, device=field_states.device, dtype=field_states.dtype)
            else:
                lex_f = option_lex_feats.to(field_states.dtype)
            lex_emb = self.enum_lex_proj(lex_f)
            opt_pair = torch.cat([u_opt, opt_ev, u_opt * opt_ev, lex_emb], dim=-1)
            raw_enum = self.enum_scorer(opt_pair).squeeze(-1) + self.enum_lex_gate(lex_f).squeeze(-1) + 0.25 * lex_prior
        else:
            opt_pair = torch.cat([u_opt, opt_ev, u_opt * opt_ev], dim=-1)
            raw_enum = self.enum_scorer(opt_pair).squeeze(-1) + 0.25 * lex_prior
        enum_logits = raw_enum.masked_fill(~queries.option_valid, -1e4)

        # Observability head gets per-field evidence summary (strictly independent per field)
        has_cands = cand_valid.any(dim=-1, keepdim=True).to(field_states.dtype)
        cand_count_feat = torch.log1p(cand_valid.sum(dim=-1, keepdim=True).to(field_states.dtype))
        if self.config.use_rich_obs_features:
            # Summarize span/candidate/enum peak confidence per field without breaking field independence
            flat_span = span_band_logits.reshape(bsz, n_fields, -1)
            has_span = span_band_valid.reshape(bsz, n_fields, -1).any(dim=-1, keepdim=True)
            span_max = flat_span.max(dim=-1, keepdim=True).values.clamp(-20.0, 20.0) / 10.0
            span_max = torch.where(has_span, span_max, torch.zeros_like(span_max))
            span_top_p = torch.softmax(flat_span, dim=-1).max(dim=-1, keepdim=True).values
            span_top_p = torch.where(has_span, span_top_p, torch.zeros_like(span_top_p))

            is_date = (safe_type_ids == TYPE_TO_ID[FieldType.DATE]).unsqueeze(-1)
            active_cand = torch.where(is_date, date_logits, num_logits)
            cand_max = active_cand.max(dim=-1, keepdim=True).values.clamp(-20.0, 20.0) / 10.0
            cand_max = torch.where(cand_valid.any(dim=-1, keepdim=True), cand_max, torch.zeros_like(cand_max))
            cand_top_p = torch.softmax(active_cand, dim=-1).max(dim=-1, keepdim=True).values
            cand_top_p = torch.where(cand_valid.any(dim=-1, keepdim=True), cand_top_p, torch.zeros_like(cand_top_p))

            has_opt = queries.option_valid.any(dim=-1, keepdim=True)
            enum_max = enum_logits.max(dim=-1, keepdim=True).values.clamp(-20.0, 20.0) / 10.0
            enum_max = torch.where(has_opt, enum_max, torch.zeros_like(enum_max))
            if option_lex_feats is not None:
                enum_lex_max = (
                    option_lex_feats[..., 1].to(field_states.dtype) * queries.option_valid.to(field_states.dtype)
                ).max(dim=-1, keepdim=True).values
            else:
                enum_lex_max = torch.zeros_like(enum_max)

            obs_in = torch.cat(
                [
                    field_states,
                    has_cands,
                    cand_count_feat,
                    span_max.detach(),
                    span_top_p.detach(),
                    cand_max.detach(),
                    cand_top_p.detach(),
                    enum_max.detach(),
                    enum_lex_max,
                ],
                dim=-1,
            )
        else:
            obs_in = torch.cat([field_states, has_cands, cand_count_feat], dim=-1)
        obs_logits = self.obs_head(obs_in)  # [B, F, 3]

        return TypedScores(
            field_states=field_states,
            obs_logits=obs_logits,
            span_band_logits=span_band_logits,
            span_band_valid=span_band_valid,
            number_cand_logits=num_logits,
            date_cand_logits=date_logits,
            cand_valid=cand_valid,
            bool_logits=bool_logits,
            enum_logits=enum_logits,
            option_valid=queries.option_valid,
        )

    def forward(self, batch: TypedBatch, *, device: Any = None, use_amp_bf16: bool = False) -> tuple[DocumentMemory, TypedScores]:
        dev = device or self.head_parameters()[0].device
        t = batch.to_torch(dev)
        doc_mem = self.encode_document(
            t["doc_ids"],
            t["doc_mask"],
            t["doc_content_mask"],
            t["doc_table_pos"],
            use_amp_bf16=use_amp_bf16,
        )
        q_mem = self.encode_queries(
            t["query_ids"],
            t["query_mask"],
            t["option_ids"],
            t["option_mask"],
            t["option_valid"],
            use_amp_bf16=use_amp_bf16,
        )
        scores = self.forward_fields(
            doc_mem,
            q_mem,
            t["field_type_ids"],
            t["candidate_spans"],
            t["candidate_mask"],
            t["candidate_transform_ids"],
            option_lex_feats=t["option_lex_feats"],
        )
        return doc_mem, scores


def _marginalized_logsumexp_nll(logits_1d: torch.Tensor, valid_1d: torch.Tensor, gold_indices: list[int]) -> torch.Tensor | None:
    """Compute -log(sum_{g in gold} softmax(logits)[g]) = logsumexp(all_valid) - logsumexp(gold)."""
    valid_gold = [g for g in gold_indices if 0 <= g < logits_1d.shape[0] and bool(valid_1d[g].item())]
    if not valid_gold or not bool(valid_1d.any().item()):
        return None
    masked_all = logits_1d.masked_fill(~valid_1d, -1e9)
    log_z = torch.logsumexp(masked_all, dim=0)
    gold_t = torch.tensor(valid_gold, dtype=torch.long, device=logits_1d.device)
    log_pos = torch.logsumexp(logits_1d.index_select(0, gold_t), dim=0)
    return (log_z - log_pos).clamp(min=0.0)


def typed_loss(
    scores: TypedScores,
    batch: TypedBatch,
    *,
    weights: dict[str, float] | None = None,
    obs_class_weights: list[float] | None = None,
) -> LossBreakdown:
    """Compute ground-truth multi-task typed losses over active supervised targets (no JSON LM loss)."""
    w = {
        "obs": 1.0,
        "text": 1.0,
        "number": 1.0,
        "date": 1.0,
        "bool": 1.0,
        "enum": 1.0,
        **(weights or {}),
    }
    device = scores.obs_logits.device
    t_obs = torch.tensor(batch.obs_targets, dtype=torch.long, device=device)
    t_bool = torch.tensor(batch.bool_targets, dtype=torch.long, device=device)
    f_mask = torch.tensor(batch.field_mask, dtype=torch.bool, device=device)
    f_types = torch.tensor(batch.field_type_ids, dtype=torch.long, device=device)

    zero = scores.obs_logits.sum() * 0.0
    active: dict[str, int] = {"obs": 0, "text": 0, "number": 0, "date": 0, "bool": 0, "enum": 0}

    # 1. Observability CE (supports optional modest class-balanced weights for absent/ambiguous)
    obs_valid = f_mask & (t_obs >= 0)
    active["obs"] = int(obs_valid.sum().item())
    if active["obs"] > 0:
        cw = (
            torch.tensor(obs_class_weights, dtype=scores.obs_logits.dtype, device=device)
            if obs_class_weights is not None
            else None
        )
        obs_loss_t = F.cross_entropy(scores.obs_logits[obs_valid], t_obs[obs_valid], weight=cw)
    else:
        obs_loss_t = zero

    # 2. Conditional Boolean CE
    bool_valid = f_mask & (f_types == TYPE_TO_ID[FieldType.BOOLEAN]) & (t_bool >= 0)
    active["bool"] = int(bool_valid.sum().item())
    if active["bool"] > 0:
        bool_loss_t = F.cross_entropy(scores.bool_logits[bool_valid], t_bool[bool_valid])
    else:
        bool_loss_t = zero

    # 3. Marginalized Text Span NLL, Number/Date Candidate NLL, Dynamic Enum NLL
    text_losses: list[torch.Tensor] = []
    num_losses: list[torch.Tensor] = []
    date_losses: list[torch.Tensor] = []
    enum_losses: list[torch.Tensor] = []

    max_w = scores.span_band_logits.shape[-1]
    seq_len = scores.span_band_logits.shape[2]

    for b in range(batch.batch_size):
        for f in range(batch.max_fields):
            if not batch.field_mask[b][f]:
                continue
            ftype = batch.field_type_ids[b][f]
            if ftype == TYPE_TO_ID[FieldType.TEXT]:
                pairs = batch.gold_span_pairs[b][f]
                if pairs:
                    flat_logits = scores.span_band_logits[b, f].reshape(seq_len * max_w)
                    flat_valid = scores.span_band_valid[b, f].reshape(seq_len * max_w)
                    gold_flat = [s * max_w + (e - s) for s, e in pairs if 0 <= s <= e < seq_len and (e - s) < max_w]
                    loss_i = _marginalized_logsumexp_nll(flat_logits, flat_valid, gold_flat)
                    if loss_i is not None:
                        text_losses.append(loss_i)
            elif ftype == TYPE_TO_ID[FieldType.NUMBER]:
                g_cands = batch.gold_candidate_indices[b][f]
                if g_cands:
                    loss_i = _marginalized_logsumexp_nll(
                        scores.number_cand_logits[b, f], scores.cand_valid[b, f], g_cands
                    )
                    if loss_i is not None:
                        num_losses.append(loss_i)
            elif ftype == TYPE_TO_ID[FieldType.DATE]:
                g_cands = batch.gold_candidate_indices[b][f]
                if g_cands:
                    loss_i = _marginalized_logsumexp_nll(
                        scores.date_cand_logits[b, f], scores.cand_valid[b, f], g_cands
                    )
                    if loss_i is not None:
                        date_losses.append(loss_i)
            elif ftype == TYPE_TO_ID[FieldType.ENUM]:
                g_opts = batch.gold_option_indices[b][f]
                if g_opts:
                    loss_i = _marginalized_logsumexp_nll(
                        scores.enum_logits[b, f], scores.option_valid[b, f], g_opts
                    )
                    if loss_i is not None:
                        enum_losses.append(loss_i)

    active["text"] = len(text_losses)
    active["number"] = len(num_losses)
    active["date"] = len(date_losses)
    active["enum"] = len(enum_losses)

    text_loss_t = torch.stack(text_losses).mean() if text_losses else zero
    num_loss_t = torch.stack(num_losses).mean() if num_losses else zero
    date_loss_t = torch.stack(date_losses).mean() if date_losses else zero
    enum_loss_t = torch.stack(enum_losses).mean() if enum_losses else zero

    total = (
        w["obs"] * obs_loss_t
        + w["text"] * text_loss_t
        + w["number"] * num_loss_t
        + w["date"] * date_loss_t
        + w["bool"] * bool_loss_t
        + w["enum"] * enum_loss_t
    )
    return LossBreakdown(
        total=total,
        obs_loss=float(obs_loss_t.detach().item()),
        text_loss=float(text_loss_t.detach().item()),
        number_loss=float(num_loss_t.detach().item()),
        date_loss=float(date_loss_t.detach().item()),
        bool_loss=float(bool_loss_t.detach().item()),
        enum_loss=float(enum_loss_t.detach().item()),
        active_counts=active,
    )


def build_mmbert_system1_model(
    *,
    model_id: str = MMBERT_SMALL_ID,
    revision: str = MMBERT_SMALL_REV,
    local_files_only: bool = True,
    attn_implementation: str = "sdpa",
    lora_rank: int = 0,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    freeze_backbone: bool = True,
    unfreeze_trunk: bool = False,
    config_overrides: dict[str, Any] | None = None,
) -> System1ExtractorModel:
    """Instantiate clean pinned mmBERT-small + Architecture A native heads (frozen, LoRA, or trunk-adapted)."""
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.float32,
        attn_implementation=attn_implementation,
        local_files_only=local_files_only,
    )
    if unfreeze_trunk:
        # Unfreeze 42.2M transformer trunk while keeping 98.3M embedding table frozen (compute plan budget)
        for name, p in backbone.named_parameters():
            p.requires_grad = "embeddings" not in name
    elif freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False

    if lora_rank > 0 and not unfreeze_trunk:
        from peft import LoraConfig, get_peft_model

        lcfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(MMBERT_LORA_TARGETS),
        )
        backbone = get_peft_model(backbone, lcfg)
        matched = [n for n, m in backbone.named_modules() if hasattr(m, "lora_A")]
        if len(matched) != 88:
            raise RuntimeError(f"Expected 88 mmBERT-small LoRA modules (22 layers x 4), matched {len(matched)}")

    cfg_dict = {
        "backbone_model_id": model_id,
        "backbone_revision": revision,
        "backbone_hidden_size": int(backbone.config.hidden_size),
        **(config_overrides or {}),
    }
    return System1ExtractorModel(backbone=backbone, config=System1Config.from_dict(cfg_dict))


def build_qwen08b_system1_model(
    *,
    model_id: str = QWEN08B_MODEL_ID,
    revision: str = QWEN08B_REV,
    local_files_only: bool = True,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    freeze_backbone: bool = True,
    config_overrides: dict[str, Any] | None = None,
) -> System1ExtractorModel:
    """Instantiate clean pinned Qwen3.5-0.8B text trunk + Architecture A native heads (Milestone E causal control)."""
    from transformers import Qwen3_5TextModel

    backbone = Qwen3_5TextModel.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        local_files_only=local_files_only,
    )
    if freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False

    if lora_rank > 0:
        from peft import LoraConfig, get_peft_model

        lcfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(QWEN_NATIVE_LORA_TARGETS),
        )
        backbone = get_peft_model(backbone, lcfg)

    cfg_dict = {
        "backbone_model_id": model_id,
        "backbone_revision": revision,
        "backbone_hidden_size": int(backbone.config.hidden_size),
        **(config_overrides or {}),
    }
    return System1ExtractorModel(backbone=backbone, config=System1Config.from_dict(cfg_dict))


def save_system1_checkpoint(
    model: System1ExtractorModel,
    output_dir: Any,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save compact System 1 checkpoint (head weights + optional LoRA adapter + config/metadata)."""
    import json
    from pathlib import Path

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Save head weights only (non-backbone parameters)
    backbone_param_names = {f"backbone.{n}" for n, _ in model.backbone.named_parameters()}
    head_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if k not in backbone_param_names
    }
    torch.save(head_state, out / "system1_heads.pt")

    has_lora = hasattr(model.backbone, "save_pretrained") and hasattr(model.backbone, "peft_config")
    has_trunk_weights = False
    if has_lora:
        model.backbone.save_pretrained(out / "backbone_lora")
    elif any(p.requires_grad for p in model.backbone.parameters()):
        # Save only trained non-embedding trunk weights in BF16 (~80 MiB)
        trunk_state = {
            n: p.detach().to(torch.bfloat16).cpu()
            for n, p in model.backbone.named_parameters()
            if p.requires_grad
        }
        torch.save(trunk_state, out / "backbone_trunk_bf16.pt")
        has_trunk_weights = True

    manifest = {
        "architecture": "system1_arch_a",
        "config": model.config.to_dict(),
        "has_backbone_lora": bool(has_lora),
        "has_backbone_trunk": bool(has_trunk_weights),
        "parameter_summary": model.parameter_summary(),
        "metadata": metadata or {},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_system1_checkpoint(
    checkpoint_dir: Any,
    *,
    device: Any = "cpu",
    local_files_only: bool = True,
    attn_implementation: str = "sdpa",
) -> tuple[System1ExtractorModel, dict[str, Any]]:
    """Load a saved System 1 Architecture A checkpoint cleanly onto device."""
    import json
    from pathlib import Path

    from transformers import AutoModel, Qwen3_5TextModel

    ckpt = Path(checkpoint_dir)
    manifest = json.loads((ckpt / "manifest.json").read_text(encoding="utf-8"))
    cfg = System1Config.from_dict(manifest["config"])

    if "Qwen3.5" in cfg.backbone_model_id:
        backbone = Qwen3_5TextModel.from_pretrained(
            cfg.backbone_model_id,
            revision=cfg.backbone_revision,
            dtype=torch.bfloat16,
            local_files_only=local_files_only,
        )
    else:
        backbone = AutoModel.from_pretrained(
            cfg.backbone_model_id,
            revision=cfg.backbone_revision,
            dtype=torch.float32,
            attn_implementation=attn_implementation,
            local_files_only=local_files_only,
        )
    if manifest.get("has_backbone_lora") and (ckpt / "backbone_lora").exists():
        from peft import PeftModel

        backbone = PeftModel.from_pretrained(backbone, ckpt / "backbone_lora")
    elif manifest.get("has_backbone_trunk") and (ckpt / "backbone_trunk_bf16.pt").exists():
        trunk_state = torch.load(ckpt / "backbone_trunk_bf16.pt", map_location="cpu", weights_only=True)
        trunk_fp32 = {k: v.to(backbone.dtype if hasattr(backbone, "dtype") else torch.float32) for k, v in trunk_state.items()}
        backbone.load_state_dict(trunk_fp32, strict=False)

    model = System1ExtractorModel(backbone=backbone, config=cfg)
    head_state = torch.load(ckpt / "system1_heads.pt", map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(head_state, strict=False)
    head_missing = [k for k in missing if not k.startswith("backbone.")]
    if head_missing or unexpected:
        raise RuntimeError(f"Head state mismatch: missing={head_missing}, unexpected={unexpected}")

    model.to(device).eval()
    return model, manifest
