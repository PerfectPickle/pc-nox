"""pbn/config.py

Frozen, hashable, JSON-serialisable configuration dataclasses for Predictive
Brain Networks (PBNs; Gütlin, Auksztulewicz, & Doerig, 2026).

Design mirrors `pc_nox.models.graph.config`:
  * `PbnLevelSpec` describes ONE hierarchical autoencoder level mapping
    `in_shape` ($z_l$) <-> `out_shape` ($z_{l+1}$).
  * `PbnConfig` describes the full stacked hierarchy (`level_specs`, ordered
    bottom-to-top from sensory level 0 to highest abstract level $L-1$) plus
    model-wide defaults inherited by any level field left as `None`.
  * No arrays, callables, or module instances live in the config -- only
    JSON-compatible scalars and tuples -- so `PbnConfig` is hashable (static
    field for `jit`) and round-trips seamlessly through
    `ModelBase.save_checkpoint` / `ModelBase.load_checkpoint` via `__post_init__`
    coercion (`dict -> PbnLevelSpec`, `list -> tuple`).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

_TOP_TD_SOURCES = ("encoder", "zeros")


def _freeze(v: Any) -> Any:
    """Recursively convert mappings/lists into hashable tuples."""
    if isinstance(v, Mapping):
        return tuple(sorted((str(k), _freeze(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    return v


def _is_json_value(v: Any) -> bool:
    """Return True iff `v` is a JSON-compatible scalar or nested tuple of them."""
    if isinstance(v, (int, float, str, bool)) or v is None:
        return True
    return isinstance(v, tuple) and all(_is_json_value(x) for x in v)


def _canonicalise_options(opts: Any, owner: str, field_name: str) -> Tuple[Tuple[str, Any], ...]:
    """Coerce a dict or pair sequence into a sorted tuple of `(key, value)` pairs."""
    items = opts.items() if isinstance(opts, Mapping) else [tuple(p) for p in opts]
    bad = [p for p in items if len(p) != 2]
    if bad:
        raise ValueError(f"level {owner!r}: {field_name} must be (key, value) pairs, got {bad}")
    frozen = tuple(sorted((str(k), _freeze(v)) for k, v in items))
    for k, v in frozen:
        if not _is_json_value(v):
            raise ValueError(
                f"level {owner!r}: {field_name}[{k!r}]={v!r} is not a JSON-compatible scalar/tuple"
            )
    return frozen


def _canonicalise_shape(shape: Any) -> Tuple[int, ...]:
    """Coerce an int or sequence of ints into a tuple of ints."""
    if isinstance(shape, int) and not isinstance(shape, bool):
        return (shape,)
    return tuple(shape)


@dataclass(frozen=True)
class PbnLevelSpec:
    """Static specification of one PBN hierarchical autoencoder level.

    Level $l$ sits between representation $z_l$ (`in_shape`) at the bottom and
    representation $z_{l+1}$ (`out_shape`) at the top.

    Attributes:
        name: Unique Python identifier for the level (e.g. ``"level_0"``).
        in_shape: Bottom representation shape $z_l$, e.g. ``(3, 128, 128)`` or
            ``(768,)``. An int is accepted as shorthand for ``(d,)``.
        out_shape: Top representation shape $z_{l+1}$, e.g. ``(96, 32, 32)`` or
            ``(256,)``. Must match the next level's ``in_shape``.
        encoder_kind: Key in ``ENCODER_REGISTRY`` (e.g. ``"mlp"``,
            ``"conv_res"``, ``"conv_simple"``, ``"linear"``).
        decoder_kind: Key in ``DECODER_REGISTRY`` (e.g. ``"mlp"``,
            ``"conv_transpose"``, ``"conv_upsample"``, ``"linear"``).
        memory_kind: Key in ``MEMORY_REGISTRY`` (``"cgc"``, ``"gru"``,
            ``"none"``), or ``None`` to inherit ``PbnConfig.memory_kind``.
        prior_merge: Key in ``MERGE_REGISTRY`` combining bottom-up input with
            previous top-down prior (``"pass_through"``, ``"subtract"``,
            ``"add"``, ``"gated"``, ``"precision_weighted"``, ...). ``None``
            inherits from ``PbnConfig``.
        posterior_merge: Key in ``MERGE_REGISTRY`` combining memory/encoder
            skip with top-down decoder signal from the level above (default
            ``"add"``). ``None`` inherits from ``PbnConfig``.
        prior_loss: Key in ``LOSS_REGISTRY`` evaluated between previous
            top-down prediction $\\hat{z}_l^{(t-1)}$ and bottom-up input
            $z_l^{(t)}$ (e.g. ``"cpc"``, ``"mse"``, ``"mae"``, ``"none"``).
            ``None`` inherits from ``PbnConfig``.
        prior_loss_weight: Non-negative scalar multiplier on ``prior_loss``.
        posterior_loss: Optional key in ``LOSS_REGISTRY`` evaluated at the
            posterior fill-in between top-down signal $\\hat{z}_{l+1}^{(t)}$
            and memory output $c_l^{(t)}$. ``None`` inherits from ``PbnConfig``.
        posterior_loss_weight: Non-negative scalar multiplier on
            ``posterior_loss``.
        encoder_reg: Optional key in ``ENC_REG_REGISTRY`` applied to the
            encoder output $e_l^{(t)}$ (e.g. ``"l1"``, ``"l2"``,
            ``"covariance"``, ``"variance"``, ``"none"``). ``None`` inherits.
        encoder_reg_weight: Non-negative scalar multiplier on ``encoder_reg``.
        act_fn: Activation name in ``ACT_FN_REGISTRY``, or ``None`` to inherit.
        norm: Normalisation name in ``NORM_REGISTRY`` (``"batch"``, ``"layer"``,
            ``"group"``, ``"rms"``, ``"none"``), or ``None`` to inherit.
        dropout_rate: Monte Carlo dropout probability in ``[0, 1)``, or
            ``None`` to inherit.
        stop_grad_bu_in: Block gradients flowing down from this level's
            encoder/prior-merge into level $l-1$'s encoder. ``None`` inherits.
        stop_grad_td_in: Block gradients flowing up from this level's
            posterior-merge/decoder into level $l+1$'s decoder. ``None`` inherits.
        stop_grad_loss_target: Block gradients from this level's ``prior_loss``
            flowing into the bottom-up target $z_l^{(t)}$. ``None`` inherits.
        stop_grad_prior_time: Block gradients flowing backwards through time
            through the recurrent prior connection $\\hat{z}_l^{(t-1)}$ into
            ``prior_merge``. ``None`` inherits.
        stop_grad_memory_time: Block gradients flowing backwards through time
            through the memory cell state $h_l^{(t-1)}$. ``None`` inherits.
        stop_grad_posterior_skip: Block gradients flowing from this level's
            decoder through the forward U-Net posterior skip into the memory
            cell and encoder. ``None`` inherits.
        encoder_options, decoder_options, memory_options, prior_merge_options,
        posterior_merge_options, prior_loss_options, posterior_loss_options,
        encoder_reg_options:
            Component-specific options stored as sorted tuples of
            ``(key, value)`` pairs (dicts are accepted and canonicalised).
    """

    name: str
    in_shape: Tuple[int, ...]
    out_shape: Tuple[int, ...]
    encoder_kind: str = "mlp"
    decoder_kind: str = "mlp"
    memory_kind: Optional[str] = None
    prior_merge: Optional[str] = None
    posterior_merge: Optional[str] = None
    prior_loss: Optional[str] = None
    prior_loss_weight: float = 1.0
    posterior_loss: Optional[str] = None
    posterior_loss_weight: float = 0.0
    encoder_reg: Optional[str] = None
    encoder_reg_weight: Optional[float] = None
    act_fn: Optional[str] = None
    norm: Optional[str] = None
    dropout_rate: Optional[float] = None
    enable_precision: Optional[bool] = None
    precision_granularity: Optional[str] = None
    stop_grad_bu_in: Optional[bool] = None
    stop_grad_td_in: Optional[bool] = None
    stop_grad_loss_target: Optional[bool] = None
    stop_grad_prior_time: Optional[bool] = None
    stop_grad_memory_time: Optional[bool] = None
    stop_grad_posterior_skip: Optional[bool] = None
    encoder_options: Tuple[Tuple[str, Any], ...] = ()
    decoder_options: Tuple[Tuple[str, Any], ...] = ()
    memory_options: Tuple[Tuple[str, Any], ...] = ()
    prior_merge_options: Tuple[Tuple[str, Any], ...] = ()
    posterior_merge_options: Tuple[Tuple[str, Any], ...] = ()
    prior_loss_options: Tuple[Tuple[str, Any], ...] = ()
    posterior_loss_options: Tuple[Tuple[str, Any], ...] = ()
    encoder_reg_options: Tuple[Tuple[str, Any], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "in_shape", _canonicalise_shape(self.in_shape))
        object.__setattr__(self, "out_shape", _canonicalise_shape(self.out_shape))

        opt_fields = (
            "encoder_options",
            "decoder_options",
            "memory_options",
            "prior_merge_options",
            "posterior_merge_options",
            "prior_loss_options",
            "posterior_loss_options",
            "encoder_reg_options",
        )
        for field_name in opt_fields:
            object.__setattr__(
                self,
                field_name,
                _canonicalise_options(getattr(self, field_name), self.name, field_name),
            )

        errs: List[str] = []
        if not (isinstance(self.name, str) and self.name.isidentifier()):
            errs.append(f"name {self.name!r} must be a valid Python identifier")
        for sname in ("in_shape", "out_shape"):
            shp = getattr(self, sname)
            if not shp or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in shp):
                errs.append(f"{sname} {shp} must be a non-empty tuple of positive ints")
        for kname in ("encoder_kind", "decoder_kind"):
            val = getattr(self, kname)
            if not isinstance(val, str) or not val:
                errs.append(f"{kname} must be a non-empty string, got {val!r}")
        for wname in ("prior_loss_weight", "posterior_loss_weight"):
            val = getattr(self, wname)
            if not math.isfinite(val) or val < 0.0:
                errs.append(f"{wname} must be finite and >= 0, got {val!r}")
        if self.encoder_reg_weight is not None:
            if not math.isfinite(self.encoder_reg_weight) or self.encoder_reg_weight < 0.0:
                errs.append(f"encoder_reg_weight must be finite and >= 0, got {self.encoder_reg_weight!r}")
        if self.dropout_rate is not None:
            if not math.isfinite(self.dropout_rate) or not (0.0 <= self.dropout_rate < 1.0):
                errs.append(f"dropout_rate must be in [0, 1), got {self.dropout_rate!r}")
        if self.precision_granularity is not None and self.precision_granularity not in (
            "unit", "channel", "scalar", "spatial", "spatial_channel"
        ):
            errs.append(
                f"precision_granularity must be one of 'unit', 'channel', 'scalar', 'spatial', 'spatial_channel', "
                f"got {self.precision_granularity!r}"
            )
        if errs:
            raise ValueError(f"invalid PbnLevelSpec {self.name!r}:\n  - " + "\n  - ".join(errs))

    def opts_dict(self, field_name: str) -> Dict[str, Any]:
        """Return an options tuple field as a plain dict."""
        return dict(getattr(self, field_name))


@dataclass(frozen=True)
class PbnConfig:
    """Complete static, hashable configuration for a ``PredictiveBrainNetwork``.

    Attributes:
        level_specs: Ordered tuple of ``PbnLevelSpec`` from lowest (sensory)
            level ``0`` to highest (most abstract) level ``L - 1``.
        memory_kind: Default memory cell kind (``"cgc"`` per Gütlin et al.).
        prior_merge: Default prior fill-in merge kind (``"pass_through"`` for
            ``PBN local gradients``, ``"subtract"`` for classic/subtractive PC).
        posterior_merge: Default posterior fill-in merge kind (``"add"``).
        prior_loss: Default prior prediction loss (``"cpc"``).
        posterior_loss: Default posterior fill-in loss (``"none"``).
        encoder_reg: Default encoder output regulariser (``"none"``).
        act_fn: Default activation function (``"gelu"``).
        norm: Default normalisation layer (``"batch"`` per Vision PBN).
        dropout_rate: Default Monte Carlo dropout rate (``0.1`` per paper).
        stop_grad_bu_in: Default bottom-up cross-level stop-gradient flag.
        stop_grad_td_in: Default top-down cross-level stop-gradient flag.
        stop_grad_loss_target: Default stop-gradient flag on bottom-up target
            entering each level's prior loss.
        stop_grad_prior_time: Default stop-gradient flag across time on the
            recurrent prior input to ``prior_merge``.
        stop_grad_memory_time: Default stop-gradient flag across time on the
            memory cell hidden state.
        stop_grad_posterior_skip: Default stop-gradient flag on the forward
            encoder-to-decoder skip inside a level.
        top_td_source: What enters the top-down slot of the topmost level's
            ``posterior_merge``: ``"encoder"`` (matches Figures 1 & 6, where
            the top encoder output loops into the top ``Add`` box alongside
            the memory cell) or ``"zeros"``.
        weight_decay: Optional explicit L2 weight penalty added to the loss
            (default ``0.0``; prefer optimiser weight decay such as
            ``optax.add_decayed_weights(1e-6)`` to match the paper).
    """

    level_specs: Tuple[PbnLevelSpec, ...]
    memory_kind: str = "cgc"
    prior_merge: str = "pass_through"
    posterior_merge: str = "add"
    prior_loss: str = "mse"
    posterior_loss: str = "none"
    encoder_reg: str = "online_sigreg_ema"
    encoder_reg_weight: float = 0.1
    act_fn: str = "gelu"
    norm: str = "rms"
    dropout_rate: float = 0.1
    stop_grad_bu_in: bool = True
    stop_grad_td_in: bool = True
    stop_grad_loss_target: bool = True
    stop_grad_prior_time: bool = True
    stop_grad_memory_time: bool = True
    stop_grad_posterior_skip: bool = False
    top_td_source: str = "encoder"
    weight_decay: float = 0.0
    action_dim: int = 0
    intero_dim: int = 0
    intero_precision: Optional[float] = None
    intero_source: str = "top"
    enable_precision: bool = False
    precision_granularity: str = "channel"
    precision_min: float = 0.05
    precision_max: float = 20.0
    precision_init: float = 1.0
    precision_hidden: Optional[int] = None
    highway_alpha: float = 0.0
    highway_seed: int = 0
    highway_grid_size: int = 1
    enable_eligibility_traces: bool = False

    def __post_init__(self):
        specs = tuple(
            s if isinstance(s, PbnLevelSpec) else PbnLevelSpec(**s)
            for s in self.level_specs
        )
        object.__setattr__(self, "level_specs", specs)

        errs: List[str] = []
        if not specs:
            errs.append("at least one PbnLevelSpec is required")
        names = [s.name for s in specs]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            errs.append(f"duplicate level names: {dupes}")
        for i in range(len(specs) - 1):
            if specs[i].out_shape != specs[i + 1].in_shape:
                errs.append(
                    f"shape mismatch between level {i} ({specs[i].name!r}, out_shape={specs[i].out_shape}) "
                    f"and level {i + 1} ({specs[i + 1].name!r}, in_shape={specs[i + 1].in_shape})"
                )
        if not math.isfinite(self.dropout_rate) or not (0.0 <= self.dropout_rate < 1.0):
            errs.append(f"dropout_rate must be in [0, 1), got {self.dropout_rate!r}")
        if self.top_td_source not in _TOP_TD_SOURCES:
            errs.append(f"top_td_source={self.top_td_source!r} not in {_TOP_TD_SOURCES}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            errs.append(f"weight_decay must be finite and >= 0, got {self.weight_decay!r}")
        if not math.isfinite(self.encoder_reg_weight) or self.encoder_reg_weight < 0.0:
            errs.append(f"encoder_reg_weight must be finite and >= 0, got {self.encoder_reg_weight!r}")
        if isinstance(self.action_dim, bool) or not isinstance(self.action_dim, int) or self.action_dim < 0:
            errs.append(f"action_dim must be a non-negative int, got {self.action_dim!r}")
        if isinstance(self.intero_dim, bool) or not isinstance(self.intero_dim, int) or self.intero_dim < 0:
            errs.append(f"intero_dim must be a non-negative int, got {self.intero_dim!r}")
        if self.intero_precision is not None and (not math.isfinite(self.intero_precision) or self.intero_precision <= 0.0):
            errs.append(f"intero_precision must be None or finite > 0, got {self.intero_precision!r}")
        if self.intero_source not in ("top", "multi_scale"):
            errs.append(f"intero_source must be 'top' or 'multi_scale', got {self.intero_source!r}")
        if self.precision_granularity not in ("unit", "channel", "scalar", "spatial", "spatial_channel"):
            errs.append(
                f"precision_granularity must be one of 'unit', 'channel', 'scalar', 'spatial', 'spatial_channel', "
                f"got {self.precision_granularity!r}"
            )
        if not (math.isfinite(self.precision_min) and math.isfinite(self.precision_max) and 0.0 < self.precision_min < self.precision_max):
            errs.append(f"precision bounds must satisfy 0 < precision_min < precision_max, got ({self.precision_min}, {self.precision_max})")
        if not (math.isfinite(self.precision_init) and self.precision_min < self.precision_init < self.precision_max):
            errs.append(f"precision_init ({self.precision_init}) must lie strictly in ({self.precision_min}, {self.precision_max})")
        if not math.isfinite(self.highway_alpha) or self.highway_alpha < 0.0:
            errs.append(f"highway_alpha must be finite and >= 0, got {self.highway_alpha!r}")
        if isinstance(self.highway_seed, bool) or not isinstance(self.highway_seed, int) or self.highway_seed < 0:
            errs.append(f"highway_seed must be a non-negative int, got {self.highway_seed!r}")
        if isinstance(self.highway_grid_size, bool) or not isinstance(self.highway_grid_size, int) or self.highway_grid_size < 1:
            errs.append(f"highway_grid_size must be a positive int, got {self.highway_grid_size!r}")

        if errs:
            raise ValueError("invalid PbnConfig:\n  - " + "\n  - ".join(errs))

        try:
            hash(self)
        except TypeError as e:
            raise TypeError(f"PbnConfig must be hashable (static jit field): {e}") from None

    @property
    def n_levels(self) -> int:
        """Number of hierarchical autoencoder levels."""
        return len(self.level_specs)

    @property
    def names(self) -> Tuple[str, ...]:
        """Level names in bottom-to-top order."""
        return tuple(s.name for s in self.level_specs)

    @property
    def input_shape(self) -> Tuple[int, ...]:
        """Shape of the sensory input $z_0$."""
        return self.level_specs[0].in_shape

    @property
    def top_shape(self) -> Tuple[int, ...]:
        """Shape of the highest latent representation $z_L$."""
        return self.level_specs[-1].out_shape

    def spec(self, name: str) -> PbnLevelSpec:
        """Look up a ``PbnLevelSpec`` by name."""
        for s in self.level_specs:
            if s.name == name:
                return s
        raise KeyError(f"no level named {name!r}; levels: {self.names}")

    def get(self, spec: PbnLevelSpec, field: str) -> Any:
        """Resolve a per-level setting with fallback to the model-wide default."""
        val = getattr(spec, field)
        return getattr(self, field) if val is None else val
