r"""graph/nodes/modulation.py

Multiplicative dynamics modulation primitives for Dynamic Predictive Coding (DPC)
fusions in `GraphModel` (Jiang & Rao, 2024; Stroud et al., 2018).

Two composable Equinox modules shared by:
  * Feature 1 (in-node $K$-basis modulation on `TpchHiddenNode` / `TpchControlNode`,
    driven by `parents_curr`, `parents_prev`, `own_prev`, or `control_input`).
  * Feature 2 (orthogonal DPC modulators connected through `modulator_parents`).

Modules:
  * `HyperNet`: maps a 1-D modulation source vector $m \in \mathbb{R}^{d_{\text{in}}}$
    to modulation weights $\mathbf{w} \in \mathbb{R}^{d_{\text{out}}}$, either via
    a single linear projection or a 2-layer LayerNorm+ELU MLP (DPC SI p. 2),
    followed by a configurable normalisation (`"softmax"`, `"none"`, `"tanh"`,
    `"gain_tanh"`, `"gain_linear"`).
  * `ModulatedLinear`: replaces a static matrix $W x$ with a modulated linear
    operator in one of three modes:
      - `"basis"`    : $\sum_{k=1}^K w_k (V_k x)$  (exact DPC Eq. 2, $K$ full matrices)
      - `"low_rank"` : $V_0 x + \sum_{k=1}^K w_k A_k (B_k x)$  (scalable rank-$r$ bases)
      - `"gain"`     : $V_0 (\mathbf{g} \odot x)$  (per-unit multiplicative gain, DPC SI Eq. 43)

Each basis/factor matrix is stored as an individual 2-D array leaf inside a tuple
so `penalties.orthogonal_reg`, `weight_norm.normalise_weights`, and
`GraphModel.param_grad_traced` (tPC-E eligibility traces) operate on every basis
cleanly and exact at $\alpha = 1$.
"""

import math
from typing import List, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .base import TraceEntry, WeightEntry

MOD_MODES = ("basis", "low_rank", "gain")
MOD_NORMS_BASIS = ("softmax", "none", "tanh")
MOD_NORMS_GAIN = ("gain_tanh", "gain_linear")
MOD_NORMS = MOD_NORMS_BASIS + MOD_NORMS_GAIN

# Option keys accepted on modulated temporal nodes (shared with builders.py).
MOD_OPTION_KEYS = frozenset({
    "num_bases",
    "mod_mode",
    "mod_rank",
    "mod_channels",
    "mod_source",
    "mod_norm",
    "mod_hidden",
    "mod_temperature",
})


def _uniform_matrix(key: PRNGKeyArray, out_size: int, in_size: int, scale: Optional[float] = None) -> Array:
    """He/LeCun-style uniform matrix matching `eqx.nn.Linear`'s default init."""
    lim = (1.0 / math.sqrt(in_size)) if scale is None else float(scale)
    return jr.uniform(key, (out_size, in_size), minval=-lim, maxval=lim)


def default_mod_norm(mode: str) -> str:
    """Return the default modulation normalisation for `mode`."""
    if mode == "gain":
        return "gain_tanh"
    return "softmax"


def validate_mod_norm(mode: str, norm: str) -> None:
    """Ensure `norm` is valid for `mode`."""
    allowed = MOD_NORMS_GAIN if mode == "gain" else MOD_NORMS_BASIS
    if norm not in allowed:
        raise ValueError(
            f"mod_norm={norm!r} is not valid for mod_mode={mode!r}; expected one of {allowed}"
        )


class HyperNet(eqx.Module):
    r"""Lightweight hypernetwork mapping a modulation vector $m$ to weights $\mathbf{w}$.

    Supports:
      * Single linear layer (`hidden_dim=None`): $\mathbf{w} = g(W m + b)$.
      * 2-layer MLP (`hidden_dim > 0`, DPC SI p. 2 style):
        $h = \mathrm{ELU}(\mathrm{LayerNorm}(W_1 m + b_1))$,
        $\mathbf{w} = g(W_2 h + b_2)$.

    Output weights are initialised small ($\sigma \approx 0.05 / \sqrt{d_{\text{in}}}$)
    and output biases are set so that at $m = 0$:
      * `"softmax"`, `"none"`, `"tanh"` start at uniform mixing $\mathbf{w} \approx \mathbf{1}/K$,
      * `"gain_tanh"`, `"gain_linear"` start at identity gain $\mathbf{g} \approx \mathbf{1}$.
    """

    op_in: eqx.nn.Linear
    layer_norm: Optional[eqx.nn.LayerNorm]
    op_out: Optional[eqx.nn.Linear]

    in_dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    hidden_dim: Optional[int] = eqx.field(static=True)
    norm: str = eqx.field(static=True)
    temperature: float = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        hidden_dim: Optional[int] = None,
        norm: str = "softmax",
        temperature: float = 1.0,
        key: PRNGKeyArray,
    ):
        if in_dim <= 0:
            raise ValueError(f"HyperNet in_dim must be positive, got {in_dim}")
        if out_dim <= 0:
            raise ValueError(f"HyperNet out_dim must be positive, got {out_dim}")
        if hidden_dim is not None and (isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0):
            raise ValueError(f"HyperNet hidden_dim must be None or a positive int, got {hidden_dim!r}")
        if norm not in MOD_NORMS:
            raise ValueError(f"HyperNet norm must be one of {MOD_NORMS}, got {norm!r}")
        if not (math.isfinite(temperature) and temperature > 0.0):
            raise ValueError(f"HyperNet temperature must be finite and > 0, got {temperature!r}")

        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = hidden_dim
        self.norm = norm
        self.temperature = float(temperature)

        init_bias = self._initial_bias(self.out_dim, self.norm)
        k1, k2 = jr.split(key, 2)
        if hidden_dim is None:
            op = eqx.nn.Linear(self.in_dim, self.out_dim, use_bias=True, key=k1)
            small_w = _uniform_matrix(k2, self.out_dim, self.in_dim, scale=0.05 / math.sqrt(self.in_dim))
            self.op_in = eqx.tree_at(lambda l: (l.weight, l.bias), op, (small_w, init_bias))
            self.layer_norm = None
            self.op_out = None
        else:
            op1 = eqx.nn.Linear(self.in_dim, hidden_dim, use_bias=True, key=k1)
            self.op_in = eqx.tree_at(lambda l: l.bias, op1, jnp.zeros((hidden_dim,)))
            self.layer_norm = eqx.nn.LayerNorm(hidden_dim)
            op2 = eqx.nn.Linear(hidden_dim, self.out_dim, use_bias=True, key=k2)
            small_w = _uniform_matrix(jr.fold_in(k2, 1), self.out_dim, hidden_dim, scale=0.05 / math.sqrt(hidden_dim))
            self.op_out = eqx.tree_at(lambda l: (l.weight, l.bias), op2, (small_w, init_bias))

    @staticmethod
    def _initial_bias(out_dim: int, norm: str) -> Array:
        """Bias that starts modulation at uniform mixing (1/K) or identity gain (1)."""
        if norm == "none":
            return jnp.full((out_dim,), 1.0 / out_dim)
        if norm == "tanh":
            target = min(0.95, 1.0 / out_dim)
            return jnp.full((out_dim,), float(math.atanh(target)))
        return jnp.zeros((out_dim,))

    def __call__(self, m: Array) -> Array:
        """Compute modulation weights from 1-D source vector `m`."""
        if self.hidden_dim is None:
            raw = self.op_in(m)
        else:
            h = jax.nn.elu(self.layer_norm(self.op_in(m)))
            raw = self.op_out(h)

        if self.norm == "softmax":
            return jax.nn.softmax(raw / self.temperature)
        if self.norm == "none":
            return raw
        if self.norm == "tanh":
            return jnp.tanh(raw)
        if self.norm == "gain_tanh":
            return 1.0 + jnp.tanh(raw)
        if self.norm == "gain_linear":
            return 1.0 + raw
        raise ValueError(f"unknown norm {self.norm!r}")

    def weight_entries(self, prefix: str) -> List[WeightEntry]:
        """Return feedforward `WeightEntry`s for regularisation and variance weight norm."""
        entries = [WeightEntry(f"{prefix}.op_in.weight", "ff", self.op_in.weight)]
        if self.op_out is not None:
            entries.append(WeightEntry(f"{prefix}.op_out.weight", "ff", self.op_out.weight))
        return entries


class ModulatedLinear(eqx.Module):
    r"""Linear channel whose effective weight matrix is modulated by $\mathbf{w}$.

    Modes:
      * `"basis"`    : $\sum_{k=1}^K w_k (V_k x) [+ b]$, where each $V_k$ is an
        independent `(out_size, in_size)` matrix.
      * `"low_rank"` : $V_0 x + \sum_{k=1}^K w_k A_k (B_k x) [+ b]$, where $V_0$
        is `(out_size, in_size)` and each $(A_k, B_k)$ is rank $r$.
      * `"gain"`     : $V_0 (\mathbf{g} \odot x) [+ b]$, where $\mathbf{g} \in \mathbb{R}^{d_{\text{in}}}$
        is a per-unit multiplicative input gain vector (DPC SI Eq. 43).
    """

    bases: Optional[Tuple[Array, ...]]
    base: Optional[Array]
    factors_a: Optional[Tuple[Array, ...]]
    factors_b: Optional[Tuple[Array, ...]]
    bias: Optional[Array]

    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)
    num_bases: int = eqx.field(static=True)
    mode: str = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)

    def __init__(
        self,
        in_size: int,
        out_size: int,
        num_bases: int = 1,
        *,
        mode: str = "basis",
        rank: int = 4,
        use_bias: bool = False,
        key: PRNGKeyArray,
    ):
        if in_size <= 0 or out_size <= 0:
            raise ValueError(f"in_size and out_size must be positive, got ({in_size}, {out_size})")
        if mode not in MOD_MODES:
            raise ValueError(f"mod_mode must be one of {MOD_MODES}, got {mode!r}")
        if isinstance(num_bases, bool) or not isinstance(num_bases, int) or num_bases < 1:
            raise ValueError(f"num_bases must be an int >= 1, got {num_bases!r}")
        if mode == "low_rank" and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 1):
            raise ValueError(f"mod_rank must be an int >= 1 for mod_mode='low_rank', got {rank!r}")

        self.in_size = int(in_size)
        self.out_size = int(out_size)
        self.num_bases = int(num_bases)
        self.mode = mode
        self.rank = int(rank)
        self.use_bias = bool(use_bias)

        k_main, k_extra, k_bias = jr.split(key, 3)

        if mode == "basis":
            keys = jr.split(k_main, self.num_bases)
            self.bases = tuple(_uniform_matrix(k, self.out_size, self.in_size) for k in keys)
            self.base = None
            self.factors_a = None
            self.factors_b = None
        elif mode == "low_rank":
            self.bases = None
            self.base = _uniform_matrix(k_main, self.out_size, self.in_size)
            ka_all, kb_all = jr.split(k_extra, 2)
            ka = jr.split(ka_all, self.num_bases)
            kb = jr.split(kb_all, self.num_bases)
            # Small low-rank perturbation init so base matrix starts smoothly
            scale_a = 0.25 / math.sqrt(self.rank)
            scale_b = 0.25 / math.sqrt(self.in_size)
            self.factors_a = tuple(_uniform_matrix(k, self.out_size, self.rank, scale=scale_a) for k in ka)
            self.factors_b = tuple(_uniform_matrix(k, self.rank, self.in_size, scale=scale_b) for k in kb)
        else:  # "gain"
            self.bases = None
            self.base = _uniform_matrix(k_main, self.out_size, self.in_size)
            self.factors_a = None
            self.factors_b = None

        if self.use_bias:
            lim = 1.0 / math.sqrt(self.in_size)
            self.bias = jr.uniform(k_bias, (self.out_size,), minval=-lim, maxval=lim)
        else:
            self.bias = None

    @property
    def mod_dim(self) -> int:
        """Expected length of the modulation vector `w` passed to `__call__`."""
        return self.in_size if self.mode == "gain" else self.num_bases

    def __call__(self, x: Array, w: Array) -> Array:
        """Apply modulated linear map to 1-D input `x` with modulation `w`."""
        if self.mode == "basis":
            stacked = jnp.stack(self.bases, axis=0)
            # Never materialises per-example (out, in) matrix under vmap:
            # first contracts (K, out, in) with (in,) -> (K, out), then mixes with (K,).
            branch_outs = jnp.einsum("koi,i->ko", stacked, x)
            y = jnp.einsum("k,ko->o", w, branch_outs)
        elif self.mode == "low_rank":
            y = self.base @ x
            a_stack = jnp.stack(self.factors_a, axis=0)  # (K, out, r)
            b_stack = jnp.stack(self.factors_b, axis=0)  # (K, r, in)
            proj = jnp.einsum("kri,i->kr", b_stack, x)
            delta = jnp.einsum("k,kor,kr->o", w, a_stack, proj)
            y = y + delta
        else:  # "gain"
            y = self.base @ (w * x)

        if self.bias is not None:
            y = y + self.bias
        return y

    def weight_entries(self, prefix: str, tag: str) -> List[WeightEntry]:
        """Return 2-D `WeightEntry`s for every matrix leaf in this operator."""
        if self.mode == "basis":
            return [WeightEntry(f"{prefix}.bases.{k}", tag, b) for k, b in enumerate(self.bases)]
        if self.mode == "low_rank":
            entries = [WeightEntry(f"{prefix}.base", tag, self.base)]
            for k, a in enumerate(self.factors_a):
                entries.append(WeightEntry(f"{prefix}.factors_a.{k}", "ff", a))
            for k, b in enumerate(self.factors_b):
                entries.append(WeightEntry(f"{prefix}.factors_b.{k}", "ff", b))
            return entries
        return [WeightEntry(f"{prefix}.base", tag, self.base)]

    def trace_param_shapes(self, prefix: str) -> List[Tuple[str, Tuple[int, ...], bool]]:
        """Return `(param_path, shape, is_bias)` for eligibility-traced parameters.

        Every returned matrix enters `pre_activation` linearly in `out_size`, so
        tPC-E eligibility traces match exact `param_grad` identically at `alpha = 1`.
        In `"low_rank"` mode, `factors_b` is omitted so it retains exact
        instantaneous `correlation_grad`.
        """
        specs: List[Tuple[str, Tuple[int, ...], bool]] = []
        if self.mode == "basis":
            for k, b in enumerate(self.bases):
                specs.append((f"{prefix}.bases.{k}", b.shape, False))
        elif self.mode == "low_rank":
            specs.append((f"{prefix}.base", self.base.shape, False))
            for k, a in enumerate(self.factors_a):
                specs.append((f"{prefix}.factors_a.{k}", a.shape, False))
        else:  # "gain"
            specs.append((f"{prefix}.base", self.base.shape, False))
        if self.bias is not None:
            specs.append((f"{prefix}.bias", self.bias.shape, True))
        return specs

    def trace_inputs(self, prefix: str, x: Array, w: Array) -> List[TraceEntry]:
        """Return effective per-matrix `TraceEntry` inputs matching `trace_param_shapes`."""
        entries: List[TraceEntry] = []
        if self.mode == "basis":
            for k in range(self.num_bases):
                entries.append(TraceEntry(f"{prefix}.bases.{k}", w[k] * x, is_bias=False))
        elif self.mode == "low_rank":
            entries.append(TraceEntry(f"{prefix}.base", x, is_bias=False))
            for k, b in enumerate(self.factors_b):
                entries.append(TraceEntry(f"{prefix}.factors_a.{k}", w[k] * (b @ x), is_bias=False))
        else:  # "gain"
            entries.append(TraceEntry(f"{prefix}.base", w * x, is_bias=False))
        if self.bias is not None:
            entries.append(TraceEntry(f"{prefix}.bias", None, is_bias=True))
        return entries
