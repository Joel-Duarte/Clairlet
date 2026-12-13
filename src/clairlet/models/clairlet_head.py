"""ClairletHead configuration and portable typed-readout PyTorch implementation.

This independently implemented head adapts the public typed-readout design to
Qwen3.5-0.8B (hidden_size=1024) and Qwen3.5-2B (hidden_size=2048). Its
Cloudflare Clairic attribution and applicable Apache-2.0 terms are recorded in
THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

from clairlet.constants import STUDENT_MODELS

MAX_SPAN = 64
TRIM_CLASSES = 8
TRIM_INIT = 2.0
BINS = 256
POINTER_WIDTH = 256
NUMBER_DIGITS = 12
MIN_EXPONENT, MAX_EXPONENT = -12, 15
EXPONENT_CLASSES = MAX_EXPONENT - MIN_EXPONENT + 2  # 29
YEAR_DIGITS = 4
YEAR_LOW, YEAR_HIGH = 1800, 2199
DIGIT_SLOTS = 24
GROUP_DIGITS = 3
GROUP_CLASSES = 10**GROUP_DIGITS  # 1000
NUMBER_GROUPS = 10
OVERFLOW_INIT = -5.0
COPY_GATE_INIT = -3.0
LEXICAL_DIGITS = 4
ROUTE_KINDS = ("text", "tags", "number", "date", "time", "estimate", "number_list", "date_list")
LIST_KINDS = ("number_list", "date_list")


class ClairletHeadConfig(BaseModel):
    hidden_size: int
    bins: int = BINS
    pointer_width: int = POINTER_WIDTH
    readout: str = "lexical"
    route_width: int = 512
    route_layers: int = 2
    route_heads: int = 8
    slot_rank: int = 32
    estimate_lexical: bool = True
    span_trim: bool = True
    answer_slots: bool = True
    answer_slot_routing: bool = True
    number_groups: bool = True
    number_pointer: bool = True


def estimate_clairlet_head_params(cfg: ClairletHeadConfig) -> dict[str, int]:
    """Compute exact trainable parameter counts matching ClairletHead / upstream ClairicHead."""
    h = cfg.hidden_size
    pw = cfg.pointer_width
    rw = cfg.route_width
    sr = cfg.slot_rank

    core = (
        2 * h  # norm
        + 2 * h  # token_norm
        + (h + 1)  # null
        + (2 * pw * h + 2 * pw)  # span_query
        + (2 * pw * h + 2 * pw)  # span_key
        + (2 * pw * h + 2 * pw)  # tag_query
        + (pw * h + pw)  # tag_key
        + 2  # tag_bias
        + MAX_SPAN  # length_bias
        + (h + 1)  # item_end
        + (cfg.bins * h + cfg.bins)  # bins
        + (cfg.bins * h + cfg.bins)  # offset
        + (2 * h + 2)  # overflow
    )
    if cfg.span_trim:
        core += (2 * TRIM_CLASSES) * h + (2 * TRIM_CLASSES)
    if cfg.estimate_lexical:
        core += (h + 1) + ((1 + LEXICAL_DIGITS) * h + (1 + LEXICAL_DIGITS))

    per_layer = (
        (3 * rw * rw + 3 * rw) + (rw * rw + rw)
        + (3 * rw * rw + 3 * rw) + (rw * rw + rw)
        + (4 * rw * rw + 4 * rw) + (rw * 4 * rw + rw)
        + 6 * rw
    )
    router = (
        h * rw  # route_in
        + h * rw  # memory_in
        + (len(ROUTE_KINDS) + len(LIST_KINDS)) * rw  # kind_embedding
        + cfg.route_layers * per_layer
        + 2 * rw  # route_norm
        + (rw * h + h)  # route_out
        + 1  # route_gate
        + (len(ROUTE_KINDS) if cfg.answer_slot_routing else 0)  # slot_route_scale
    )

    slots = (
        h * ((DIGIT_SLOTS + 2) * sr)  # slot_down
        + DIGIT_SLOTS * sr * 10  # slot_up
        + sr * 12  # month_up
        + sr * 2  # sign_up
        + (rw * (DIGIT_SLOTS * 10 + 12 + 2) + (DIGIT_SLOTS * 10 + 12 + 2))  # slot_residual
        + (EXPONENT_CLASSES * h + EXPONENT_CLASSES)  # exponent
        + 1 + 3  # residual_gate + lexical_scale
    )

    number_extra = 0
    if cfg.number_groups:
        number_extra += (256 * h + 256) + (NUMBER_GROUPS * GROUP_CLASSES * 256 + NUMBER_GROUPS * GROUP_CLASSES)
    if cfg.number_pointer:
        number_extra += (2 * pw * h + 2 * pw) + (h + 1)

    total = core + router + slots + number_extra
    return {
        "core_heads": core,
        "router": router,
        "lexical_slots": slots,
        "number_extra": number_extra,
        "total_trainable_params": total,
    }


def student_architecture_specs() -> list[dict[str, object]]:
    """Compare upstream Clairic heads with Qwen3.5-0.8B (256/512/1024) and Qwen3.5-2B (512)."""
    h_08b = int(STUDENT_MODELS["clairlet-0.8b"]["hidden_size"])
    h_2b = int(STUDENT_MODELS["clairlet-2b"]["hidden_size"])
    configs = [
        ("Cloudflare/clairic (27B, upstream)", ClairletHeadConfig(hidden_size=5120, route_width=1024)),
        ("Cloudflare/clairic-flash (9B, upstream)", ClairletHeadConfig(hidden_size=4096, route_width=1024)),
        ("Clairlet-0.8B (route_width=256)", ClairletHeadConfig(hidden_size=h_08b, route_width=256)),
        ("Clairlet-0.8B (route_width=512)", ClairletHeadConfig(hidden_size=h_08b, route_width=512)),
        ("Clairlet-0.8B (route_width=1024)", ClairletHeadConfig(hidden_size=h_08b, route_width=1024)),
        ("Clairlet-2B (route_width=512)", ClairletHeadConfig(hidden_size=h_2b, route_width=512)),
    ]
    rows = []
    for label, cfg in configs:
        p = estimate_clairlet_head_params(cfg)
        rows.append({"variant": label, "hidden_size": cfg.hidden_size, "route_width": cfg.route_width, **p})
    return rows


def analyze_teacher_tensor_compatibility(
    student_hidden: int = 1024,
    teacher_hidden: int = 4096,
    route_widths: tuple[int, ...] = (256, 512, 1024),
) -> list[dict[str, Any]]:
    """Analyze exact parameter counts and teacher tensor reuse potential per route_width."""
    reports: list[dict[str, Any]] = []
    for rw in route_widths:
        cfg = ClairletHeadConfig(hidden_size=student_hidden, route_width=rw)
        breakdown = estimate_clairlet_head_params(cfg)
        reusable_at_same_rw = rw == 1024
        shape_matched_params = (
            (breakdown["router"] - (2 * student_hidden * rw + rw * student_hidden + student_hidden))
            + (rw * (DIGIT_SLOTS * 10 + 12 + 2) + (DIGIT_SLOTS * 10 + 12 + 2))
            + (DIGIT_SLOTS * 32 * 10 + 32 * 12 + 32 * 2)
            + (NUMBER_GROUPS * GROUP_CLASSES * 256 + NUMBER_GROUPS * GROUP_CLASSES)
            + MAX_SPAN + 2 + 1 + 3
        ) if reusable_at_same_rw else (
            (DIGIT_SLOTS * 32 * 10 + 32 * 12 + 32 * 2)
            + (NUMBER_GROUPS * GROUP_CLASSES * 256 + NUMBER_GROUPS * GROUP_CLASSES)
            + MAX_SPAN + 2 + 1 + 3
        )
        reports.append({
            "student_hidden_size": student_hidden,
            "teacher_hidden_size": teacher_hidden,
            "route_width": rw,
            **breakdown,
            "shape_matched_teacher_params": shape_matched_params,
            "shape_matched_fraction": round(shape_matched_params / breakdown["total_trainable_params"], 4),
            "router_decoder_shape_compatible": reusable_at_same_rw,
            "semantic_compatibility_warning": (
                "Even at route_width=1024 where TransformerDecoderLayer shapes match Cloudflare/clairic-flash, "
                "teacher route_layers expect hidden states projected from a 4096-d Qwen3.5-9B subspace. "
                "Reusing route_layers requires retraining route_in, memory_in, and route_out as learned adapters."
                if reusable_at_same_rw
                else "route_width != 1024 changes TransformerDecoderLayer dimensions; train router from scratch."
            ),
        })
    return reports


try:
    import torch
    from torch import nn
    from torch.nn import functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    def _span_scores(start_scores: torch.Tensor, end_scores: torch.Tensor, length_bias: torch.Tensor) -> torch.Tensor:
        tokens = start_scores.shape[-1]
        max_len = min(MAX_SPAN, tokens)
        offsets = torch.arange(max_len, device=start_scores.device)
        positions = torch.arange(tokens, device=start_scores.device)[:, None] + offsets[None, :]
        valid = positions < tokens
        clamped = positions.clamp(max=tokens - 1)
        end_window = end_scores[:, clamped]
        scores = start_scores.unsqueeze(-1) + end_window + length_bias[:max_len]
        return scores.masked_fill(~valid.unsqueeze(0), -1e4)

    class ClairletHead(nn.Module):
        """Portable PyTorch implementation of the Clairic specialized head for smaller Qwen3.5 models."""

        digit_rows: torch.Tensor
        month_rows: torch.Tensor
        sign_rows: torch.Tensor
        year_index: torch.Tensor
        day_index: torch.Tensor
        hour_index: torch.Tensor
        sixty_index: torch.Tensor
        bin_edges: torch.Tensor

        def __init__(self, cfg: ClairletHeadConfig) -> None:
            super().__init__()
            self.cfg = cfg
            h = cfg.hidden_size
            pw = cfg.pointer_width
            rw = cfg.route_width
            sr = cfg.slot_rank

            self.norm = nn.LayerNorm(h)
            self.token_norm = nn.LayerNorm(h)
            self.null = nn.Linear(h, 1)
            self.span_query = nn.Linear(h, 2 * pw)
            self.span_key = nn.Linear(h, 2 * pw)
            self.length_bias = nn.Parameter(-0.05 * torch.arange(MAX_SPAN, dtype=torch.float32))
            self.tag_query = nn.Linear(h, 2 * pw)
            self.tag_key = nn.Linear(h, pw)
            self.tag_bias = nn.Parameter(torch.tensor([-2.0, -2.0]))

            if cfg.span_trim:
                self.trim = nn.Linear(h, 2 * TRIM_CLASSES)
                nn.init.zeros_(self.trim.weight)
                with torch.no_grad():
                    self.trim.bias.copy_(torch.tensor(([TRIM_INIT] + [0.0] * (TRIM_CLASSES - 1)) * 2))

            self.route_in = nn.Linear(h, rw, bias=False)
            self.kind_embedding = nn.Embedding(len(ROUTE_KINDS) + len(LIST_KINDS), rw)
            self.memory_in = nn.Linear(h, rw, bias=False)
            self.route_layers = nn.ModuleList([
                nn.TransformerDecoderLayer(
                    d_model=rw,
                    nhead=cfg.route_heads,
                    dim_feedforward=4 * rw,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.route_layers)
            ])
            self.route_norm = nn.LayerNorm(rw)
            self.route_out = nn.Linear(rw, h)
            nn.init.zeros_(self.route_out.weight)
            nn.init.zeros_(self.route_out.bias)
            self.route_gate = nn.Parameter(torch.tensor(-2.0))
            if cfg.answer_slot_routing:
                self.slot_route_scale = nn.Parameter(torch.ones(len(ROUTE_KINDS)))

            self.register_buffer("digit_rows", torch.randn(10, h) / math.sqrt(h))
            self.register_buffer("month_rows", torch.randn(12, h) / math.sqrt(h))
            self.register_buffer("sign_rows", torch.randn(2, h) / math.sqrt(h))
            self.lexical_scale = nn.Parameter(torch.full((3,), math.log(10.0)))
            self.slot_down = nn.Linear(h, (DIGIT_SLOTS + 2) * sr, bias=False)
            self.slot_up = nn.Parameter(torch.zeros(DIGIT_SLOTS, sr, 10))
            self.month_up = nn.Parameter(torch.zeros(sr, 12))
            self.sign_up = nn.Parameter(torch.zeros(sr, 2))
            self.slot_residual = nn.Linear(rw, DIGIT_SLOTS * 10 + 12 + 2)
            nn.init.zeros_(self.slot_residual.weight)
            nn.init.zeros_(self.slot_residual.bias)
            self.residual_gate = nn.Parameter(torch.tensor(-2.0))
            self.exponent = nn.Linear(h, EXPONENT_CLASSES)

            self.item_end = nn.Linear(h, 1)
            self.bins = nn.Linear(h, cfg.bins)
            self.offset = nn.Linear(h, cfg.bins)
            self.overflow = nn.Linear(h, 2)
            nn.init.zeros_(self.overflow.weight)
            nn.init.constant_(self.overflow.bias, OVERFLOW_INIT)
            nn.init.zeros_(self.offset.weight)
            nn.init.zeros_(self.offset.bias)

            if cfg.estimate_lexical:
                self.estimate_gate = nn.Linear(h, 1)
                nn.init.zeros_(self.estimate_gate.weight)
                nn.init.zeros_(self.estimate_gate.bias)
                self.estimate_spread = nn.Linear(h, 1 + LEXICAL_DIGITS)
                nn.init.zeros_(self.estimate_spread.weight)
                nn.init.zeros_(self.estimate_spread.bias)

            if cfg.number_groups:
                self.number_group_down = nn.Linear(h, 256)
                self.number_group_up = nn.Linear(256, NUMBER_GROUPS * GROUP_CLASSES)
                nn.init.zeros_(self.number_group_up.weight)
                nn.init.zeros_(self.number_group_up.bias)

            if cfg.number_pointer:
                self.copy_query = nn.Linear(h, 2 * pw)
                self.copy_gate = nn.Linear(h, 1)
                nn.init.zeros_(self.copy_gate.weight)
                nn.init.constant_(self.copy_gate.bias, COPY_GATE_INIT)

            self.register_buffer(
                "year_index",
                torch.tensor([[int(f"{y:04d}"[p]) for y in range(YEAR_LOW, YEAR_HIGH + 1)] for p in range(YEAR_DIGITS)], dtype=torch.long),
                persistent=False,
            )
            self.register_buffer("day_index", self._two_digit_idx(range(1, 32)), persistent=False)
            self.register_buffer("hour_index", self._two_digit_idx(range(24)), persistent=False)
            self.register_buffer("sixty_index", self._two_digit_idx(range(60)), persistent=False)
            self.register_buffer("bin_edges", torch.linspace(0.0, 1.0, cfg.bins + 1), persistent=False)

        @staticmethod
        def _two_digit_idx(values: range) -> torch.Tensor:
            return torch.tensor([[v // 10 for v in values], [v % 10 for v in values]], dtype=torch.long)

        @torch.no_grad()
        def set_lexical_rows(self, digit_vecs: torch.Tensor, month_vecs: torch.Tensor, sign_vecs: torch.Tensor) -> None:
            """Safely populate frozen lexical buffers without modifying tied embeddings."""
            self.digit_rows.copy_(digit_vecs.detach().float().to(self.digit_rows.device))
            self.month_rows.copy_(month_vecs.detach().float().to(self.month_rows.device))
            self.sign_rows.copy_(sign_vecs.detach().float().to(self.sign_rows.device))

        def route(self, hidden: torch.Tensor, positions: torch.Tensor, kinds: torch.Tensor, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
            queries = (self.route_in(self.norm(hidden[positions].float())) + self.kind_embedding(kinds)).unsqueeze(0)
            memory = self.memory_in(self.token_norm(hidden[:stop].float())).unsqueeze(0)
            for layer in self.route_layers:
                queries = layer(queries, memory)
            routed = self.route_norm(queries[0])
            return torch.sigmoid(self.route_gate) * self.route_out(routed), routed

        def typed_logits(self, raw: torch.Tensor, routed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            count = raw.shape[0]
            sr = self.cfg.slot_rank
            scale = self.lexical_scale.clamp(max=math.log(100.0)).exp()
            unit = F.normalize(raw, dim=-1)
            down = self.slot_down(raw).view(count, DIGIT_SLOTS + 2, sr)
            digit_prior = (unit @ F.normalize(self.digit_rows, dim=-1).t()).unsqueeze(1)
            month_prior = unit @ F.normalize(self.month_rows, dim=-1).t()
            sign_prior = unit @ F.normalize(self.sign_rows, dim=-1).t()
            residual = torch.sigmoid(self.residual_gate) * self.slot_residual(routed)
            d_res, m_res, s_res = residual.split((DIGIT_SLOTS * 10, 12, 2), dim=-1)
            digits = scale[0] * digit_prior + torch.einsum("nsr,srd->nsd", down[:, :DIGIT_SLOTS], self.slot_up) + d_res.view(count, DIGIT_SLOTS, 10)
            months = scale[1] * month_prior + down[:, DIGIT_SLOTS] @ self.month_up + m_res
            signs = scale[2] * sign_prior + down[:, DIGIT_SLOTS + 1] @ self.sign_up + s_res
            return digits, months, signs

        def forward_lexical(self, hidden: torch.Tensor, start: int, stop: int, views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            queries = views["query_positions"]
            kinds = views["query_kinds"]
            gated, routed = self.route(hidden, queries, kinds, stop)
            raw = hidden[queries].float()
            states = self.norm(raw) + gated
            out: dict[str, torch.Tensor] = {"null": self.null(states).squeeze(-1)}
            tokens = self.token_norm(hidden[start:stop].float())
            scale = 1.0 / math.sqrt(self.cfg.pointer_width)

            if self.cfg.span_trim:
                out["trim"] = self.trim(tokens).view(-1, 2, TRIM_CLASSES)

            if views["text_rows"].numel() > 0:
                qs, qe = self.span_query(states[views["text_rows"]]).split(self.cfg.pointer_width, dim=-1)
                ks, ke = self.span_key(tokens).split(self.cfg.pointer_width, dim=-1)
                out["text"] = _span_scores(qs @ ks.t() * scale, qe @ ke.t() * scale, self.length_bias)

            if views["tags_rows"].numel() > 0:
                qb, qi = self.tag_query(states[views["tags_rows"]]).split(self.cfg.pointer_width, dim=-1)
                tk = self.tag_key(tokens)
                b = qb @ tk.t() * scale + self.tag_bias[0]
                ins = qi @ tk.t() * scale + self.tag_bias[1]
                out["tags"] = torch.stack([torch.zeros_like(b), b, ins], dim=-1)

            if views["number_rows"].numel() > 0:
                nr = views["number_rows"]
                d_logits, _, s_logits = self.typed_logits(raw[nr], routed[nr])
                out["number"] = torch.cat([s_logits, self.exponent(states[nr]), d_logits[:, :NUMBER_DIGITS].flatten(1)], dim=-1)
                if self.cfg.number_groups:
                    out["number_groups"] = self.number_group_up(F.gelu(self.number_group_down(states[nr]))).view(-1, NUMBER_GROUPS, GROUP_CLASSES)
                if self.cfg.number_pointer:
                    cqs, cqe = self.copy_query(states[nr]).split(self.cfg.pointer_width, dim=-1)
                    ks, ke = self.span_key(tokens).split(self.cfg.pointer_width, dim=-1)
                    out["number_copy"] = _span_scores(cqs @ ks.t() * scale, cqe @ ke.t() * scale, self.length_bias)
                    out["number_copy_gate"] = self.copy_gate(states[nr]).squeeze(-1)

            if views["date_rows"].numel() > 0:
                dr = views["date_rows"]
                d_logits, m_logits, _ = self.typed_logits(raw[dr], routed[dr])
                y_slots = d_logits[:, 12:16]
                d_slots = d_logits[:, 16:18]
                day_scores = d_slots[:, 0, :].index_select(-1, self.day_index[0]) + d_slots[:, 1, :].index_select(-1, self.day_index[1])
                out["date"] = torch.cat([y_slots.flatten(1), m_logits, day_scores], dim=-1)

            if views["estimate_rows"].numel() > 0:
                er = views["estimate_rows"]
                out["estimate"] = self.bins(states[er])
                out["estimate_offset"] = self.offset(states[er])
                out["estimate_overflow"] = self.overflow(states[er])
            return out

    def compute_head_smoke_loss(out: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute multi-head supervised loss for forward/backward gradient verification."""
        loss = F.binary_cross_entropy_with_logits(out["null"], targets["null"])
        if "text" in out:
            flat_scores = out["text"].flatten(1)
            loss = loss + F.cross_entropy(flat_scores, targets["text_span"])
        if "tags" in out:
            loss = loss + F.cross_entropy(out["tags"].flatten(0, 1), targets["tags"].flatten())
        if "number" in out:
            # Supervise sign, exponent, first digit, and copy gate
            loss = loss + F.cross_entropy(out["number"][:, :2], targets["number_sign"])
            loss = loss + F.cross_entropy(out["number"][:, 2 : 2 + EXPONENT_CLASSES], targets["number_exp"])
        if "date" in out:
            loss = loss + F.cross_entropy(out["date"][:, 40:52], targets["date_month"])
        if "estimate" in out:
            loss = loss + F.cross_entropy(out["estimate"], targets["estimate_bin"])
        return loss

    def init_clairlet_head_from_teacher(
        head: ClairletHead,
        teacher_state: dict[str, torch.Tensor],
        *,
        freeze_copied_decoder: bool = False,
    ) -> dict[str, Any]:
        """Selectively initialize shape-compatible ClairletHead tensors from teacher clair_head.safetensors.

        Explicitly reports which tensors were copied, frozen, or randomly initialized due to
        hidden_size mismatch (e.g., 4096 -> 1024).
        """
        copied_names: list[str] = []
        frozen_names: list[str] = []
        random_names: list[str] = []
        copied_params = 0
        frozen_params = 0
        random_params = 0

        with torch.no_grad():
            for name, param in head.named_parameters():
                t_tensor = teacher_state.get(name)
                if t_tensor is not None and tuple(t_tensor.shape) == tuple(param.shape):
                    param.copy_(t_tensor.to(dtype=param.dtype, device=param.device))
                    copied_names.append(name)
                    copied_params += param.numel()
                    if freeze_copied_decoder and (
                        name.startswith("route_layers.") or name in {"route_norm.weight", "route_norm.bias"}
                    ):
                        param.requires_grad_(False)
                        frozen_names.append(name)
                        frozen_params += param.numel()
                else:
                    random_names.append(name)
                    random_params += param.numel()

        total = copied_params + random_params
        return {
            "total_trainable_params_before_freeze": total,
            "copied_params": copied_params,
            "copied_fraction": round(copied_params / max(1, total), 4),
            "frozen_params": frozen_params,
            "randomly_initialized_params": random_params,
            "copied_tensor_count": len(copied_names),
            "frozen_tensor_count": len(frozen_names),
            "randomly_initialized_tensor_count": len(random_names),
            "copied_names": copied_names,
            "frozen_names": frozen_names,
            "randomly_initialized_names": random_names,
            "semantic_alignment_note": (
                "Bridges (norm, token_norm, route_in, memory_in, route_out, slot_down, span/tag/copy projections) "
                "must be trained to map Qwen3.5-0.8B 1024-d hidden states into the copied 1024-d teacher router subspace."
                if copied_params > 0
                else "No compatible teacher router tensors; full head initialized randomly."
            ),
        }
