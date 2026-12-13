"""Representation-stitching solvers, streaming sufficient statistics, depth hooks, and PyTorch bridges.

Selectively integrated from Clairlet-Surgery (`research/surgery/stitching/bridge.py`,
`research/surgery/phase2/fit.py`, `research/surgery/phase2/transplant.py`, commit `0a44005`),
extended with lightweight task-supervised PyTorch bridge modules for Phase 7.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np


class StreamingLinearStats:
    """Exact streaming accumulator for first and second moments (float64) across activation shards."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.groups: dict[str, dict[str, np.ndarray]] = {}

    def update(self, route: str, x: np.ndarray, y: np.ndarray) -> None:
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        if x64.shape != y64.shape or x64.ndim != 2 or x64.shape[1] != self.dim:
            raise ValueError(f"Expected (*, {self.dim}) arrays, got x={x64.shape}, y={y64.shape}")
        if x64.shape[0] == 0:
            return
        g = self.groups.get(route)
        if g is None:
            g = {
                "n": np.array(0, dtype=np.int64),
                "sx": np.zeros(self.dim, dtype=np.float64),
                "sy": np.zeros(self.dim, dtype=np.float64),
                "xx": np.zeros((self.dim, self.dim), dtype=np.float64),
                "xy": np.zeros((self.dim, self.dim), dtype=np.float64),
            }
            self.groups[route] = g
        g["n"] = g["n"] + np.int64(x64.shape[0])
        g["sx"] += x64.sum(axis=0)
        g["sy"] += y64.sum(axis=0)
        g["xx"] += x64.T @ x64
        g["xy"] += x64.T @ y64

    def merge(self, other: StreamingLinearStats) -> None:
        if other.dim != self.dim:
            raise ValueError(f"Dimension mismatch: {other.dim} != {self.dim}")
        for route, og in other.groups.items():
            g = self.groups.get(route)
            if g is None:
                self.groups[route] = {k: v.copy() for k, v in og.items()}
            else:
                for k, v in og.items():
                    g[k] = g[k] + v

    def stats_for(self, route: str) -> dict[str, np.ndarray]:
        return self.groups[route]


def fit_ridge_bridge(stats: dict[str, np.ndarray], lam: float = 32.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit identity-centred affine ridge transformation y ~ x @ W + b (Surgery bridge.py)."""
    n = float(stats["n"])
    if n <= 0:
        raise ValueError("Cannot fit bridge with n <= 0 samples")
    sx = np.asarray(stats["sx"], dtype=np.float64)
    sy = np.asarray(stats["sy"], dtype=np.float64)
    xx = np.asarray(stats["xx"], dtype=np.float64) - np.outer(sx, sx) / n
    xy = np.asarray(stats["xy"], dtype=np.float64) - np.outer(sx, sy) / n
    eye = np.eye(len(sx), dtype=np.float64)
    weight = np.linalg.solve(xx + lam * eye, xy + lam * eye)
    bias = (sy - sx @ weight) / n
    return weight.astype(np.float32), bias.astype(np.float32)


def fit_procrustes_bridge(stats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Fit orthogonal Procrustes affine transformation y ~ x @ W + b (Surgery bridge.py)."""
    n = float(stats["n"])
    if n <= 0:
        raise ValueError("Cannot fit Procrustes bridge with n <= 0 samples")
    sx = np.asarray(stats["sx"], dtype=np.float64)
    sy = np.asarray(stats["sy"], dtype=np.float64)
    xy = np.asarray(stats["xy"], dtype=np.float64) - np.outer(sx, sy) / n
    u, _, vt = np.linalg.svd(xy)
    weight = u @ vt
    bias = (sy - sx @ weight) / n
    return weight.astype(np.float32), bias.astype(np.float32)


def compress_residual_svd(weight: np.ndarray, rank: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Compress (W - I) into rank-k U, V factors such that I + U @ V approx W (Surgery fit.py)."""
    w64 = np.asarray(weight, dtype=np.float64)
    u, s, vt = np.linalg.svd(w64 - np.eye(len(w64), dtype=np.float64), full_matrices=False)
    r = min(rank, len(s))
    return (u[:, :r] * s[:r]).astype(np.float32), vt[:r].astype(np.float32)


def fit_all_linear_bridges(
    stats: StreamingLinearStats,
    *,
    lam: float = 32.0,
    rank: int = 32,
) -> dict[str, np.ndarray]:
    """Fit shared ridge, low-rank residual, Procrustes, and per-route ridge bridges."""
    arrays: dict[str, np.ndarray] = {}
    for route, parts in sorted(stats.groups.items()):
        w, b = fit_ridge_bridge(parts, lam=lam)
        arrays[f"ridge_{route}_w"] = w
        arrays[f"ridge_{route}_b"] = b
        if route == "all":
            u, v = compress_residual_svd(w, rank=rank)
            n = float(parts["n"])
            sx = np.asarray(parts["sx"], dtype=np.float64)
            sy = np.asarray(parts["sy"], dtype=np.float64)
            low_b = (sy - sx - (sx @ u.astype(np.float64)) @ v.astype(np.float64)) / n
            arrays["lowrank_all_u"] = u
            arrays["lowrank_all_v"] = v
            arrays["lowrank_all_b"] = low_b.astype(np.float32)
            ow, ob = fit_procrustes_bridge(parts)
            arrays["orthogonal_all_w"] = ow
            arrays["orthogonal_all_b"] = ob
    return arrays


def save_bridge_bundle(path: Path, arrays: dict[str, np.ndarray]) -> Path:
    """Persist bridge bundle arrays atomically as compressed/float32 .npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})
    tmp.replace(path)
    return path


def load_bridge_bundle(path: Path) -> dict[str, np.ndarray]:
    """Load saved .npz bridge bundle into memory."""
    with np.load(path) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def apply_numpy_linear_bridge(
    x: np.ndarray,
    arrays: dict[str, np.ndarray],
    *,
    variant: str,
    route: str = "all",
) -> np.ndarray:
    """Apply saved linear bridge (direct, ridge, lowrank, orthogonal, route) in NumPy."""
    if variant == "direct":
        return x
    if variant == "lowrank":
        u = arrays["lowrank_all_u"]
        v = arrays["lowrank_all_v"]
        b = arrays["lowrank_all_b"]
        return x + (x @ u) @ v + b
    key_prefix = f"ridge_{route}_" if variant == "route" else f"{variant}_all_"
    return x @ arrays[f"{key_prefix}w"] + arrays[f"{key_prefix}b"]


def sample_alignment_positions(input_start: int, input_stop: int, query_positions: list[int], max_samples: int = 24) -> list[int]:
    """Sample balanced schema-prefix, document-body, and query positions (Surgery transplant.py)."""
    positions: list[int] = []
    for lo, hi in [(0, input_start), (input_start, input_stop)]:
        if hi > lo:
            positions.extend(np.linspace(lo, hi - 1, min(max_samples, hi - lo), dtype=int).tolist())
    return positions + list(query_positions)


try:
    import torch
    from torch import nn

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    def capture_layer_hidden_states(
        model: Any,
        input_ids: torch.Tensor,
        depth: str | int = "final",
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Extract normalized final or intermediate post-block hidden states from ClairletModel backbone."""
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if str(depth) == "final":
            return model.extract_hidden_states(input_ids, attention_mask)[0].float()

        layer_idx = int(depth) - 1
        base = model.backbone.get_base_model() if hasattr(model.backbone, "get_base_model") else model.backbone
        core = getattr(base, "model", base)
        lm = getattr(core, "language_model", core)
        captured: list[torch.Tensor] = []

        def _hook(_module: nn.Module, _args: Any, out: Any) -> None:
            tensor = out[0] if isinstance(out, tuple) else out
            captured.append(tensor[0].float())

        with ExitStack() as stack:
            handle = lm.layers[layer_idx].register_forward_hook(_hook)
            stack.callback(handle.remove)
            model.extract_hidden_states(input_ids, attention_mask)
        if not captured:
            raise RuntimeError(f"Layer hook at depth={depth} did not capture any hidden states")
        return captured[0]

    class AffineBridge(nn.Module):
        """Full affine hidden-state bridge: y = x @ W + b."""

        def __init__(self, hidden_size: int = 1024, init_weight: torch.Tensor | None = None, init_bias: torch.Tensor | None = None) -> None:
            super().__init__()
            self.linear = nn.Linear(hidden_size, hidden_size, bias=True)
            with torch.no_grad():
                if init_weight is not None:
                    # init_weight follows row-vector convention (x @ W)
                    self.linear.weight.copy_(init_weight.float().t())
                else:
                    nn.init.eye_(self.linear.weight)
                if init_bias is not None:
                    self.linear.bias.copy_(init_bias.float())
                else:
                    nn.init.zeros_(self.linear.bias)

        def forward(self, x: torch.Tensor, route: str | None = None) -> torch.Tensor:
            return self.linear(x.float())

    class LowRankResidualBridge(nn.Module):
        """Low-rank residual bridge: y = x + (x @ U) @ V + b."""

        def __init__(self, hidden_size: int = 1024, rank: int = 32, init_u: torch.Tensor | None = None, init_v: torch.Tensor | None = None, init_b: torch.Tensor | None = None) -> None:
            super().__init__()
            self.u = nn.Parameter(torch.empty(hidden_size, rank))
            self.v = nn.Parameter(torch.empty(rank, hidden_size))
            self.bias = nn.Parameter(torch.zeros(hidden_size))
            with torch.no_grad():
                if init_u is not None and init_v is not None:
                    self.u.copy_(init_u.float())
                    self.v.copy_(init_v.float())
                else:
                    nn.init.normal_(self.u, std=0.02)
                    nn.init.zeros_(self.v)
                if init_b is not None:
                    self.bias.copy_(init_b.float())

        def forward(self, x: torch.Tensor, route: str | None = None) -> torch.Tensor:
            xf = x.float()
            return xf + (xf @ self.u) @ self.v + self.bias

    class RouteSpecificBridge(nn.Module):
        """Collection of independent per-route bridges (text, number, date) with shared fallback."""

        def __init__(
            self,
            routes: tuple[str, ...] = ("text", "number", "date"),
            hidden_size: int = 1024,
            rank: int | None = None,
            init_arrays: dict[str, np.ndarray] | None = None,
        ) -> None:
            super().__init__()
            self.routes = routes
            mods: dict[str, nn.Module] = {}
            for r in routes:
                if rank is not None:
                    if init_arrays is not None and f"ridge_{r}_w" in init_arrays:
                        u_np, v_np = compress_residual_svd(init_arrays[f"ridge_{r}_w"], rank=rank)
                        b_np = init_arrays[f"ridge_{r}_b"]
                        mods[r] = LowRankResidualBridge(
                            hidden_size,
                            rank=rank,
                            init_u=torch.from_numpy(u_np),
                            init_v=torch.from_numpy(v_np),
                            init_b=torch.from_numpy(b_np),
                        )
                    else:
                        mods[r] = LowRankResidualBridge(hidden_size, rank=rank)
                else:
                    if init_arrays is not None and f"ridge_{r}_w" in init_arrays:
                        mods[r] = AffineBridge(
                            hidden_size,
                            init_weight=torch.from_numpy(init_arrays[f"ridge_{r}_w"]),
                            init_bias=torch.from_numpy(init_arrays[f"ridge_{r}_b"]),
                        )
                    else:
                        mods[r] = AffineBridge(hidden_size)
            self.bridges = nn.ModuleDict(mods)

        def forward(self, x: torch.Tensor, route: str = "text") -> torch.Tensor:
            key = route if route in self.bridges else self.routes[0]
            return self.bridges[key](x)

    class ResidualMLPBridge(nn.Module):
        """Lightweight nonlinear residual bridge: y = base_map(x) + down_up_mlp(LN(x))."""

        def __init__(
            self,
            hidden_size: int = 1024,
            bottleneck: int = 256,
            init_weight: torch.Tensor | None = None,
            init_bias: torch.Tensor | None = None,
        ) -> None:
            super().__init__()
            self.base = AffineBridge(hidden_size, init_weight=init_weight, init_bias=init_bias)
            self.ln = nn.LayerNorm(hidden_size)
            self.fc1 = nn.Linear(hidden_size, bottleneck)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(bottleneck, hidden_size)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor, route: str | None = None) -> torch.Tensor:
            xf = x.float()
            return self.base(xf) + self.fc2(self.act(self.fc1(self.ln(xf))))
