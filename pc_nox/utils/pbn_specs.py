"""utils/pbn_specs.py

Composable spec builders, online-first defaults, and optional batched / paper
presets for ``PredictiveBrainNetwork`` (mirroring ``pc_nox.utils.node_specs``).

Design philosophy:
  * **Online-first defaults** (``variant="online_local"``): true $B=1, T=1$
    continual learning with strictly local spatial & temporal gradients,
    ``prior_loss="mse"``, ``norm="rms"`` (zero batch-axis dependency),
    unconstrained linear encoder heads, and novelty-gated Online SIGReg
    (``sigreg_mode="ema"`` by default; also supports ``"reservoir"`` and
    ``"hybrid"``).
  * **Optional batched & paper modes**:
      - ``variant="batched_sigreg"``: LeWorldModel-style batched ``mse + sigreg``
        with local gradients.
      - ``make_batched_mlp_pbn_config`` / ``make_batched_conv_pbn_config``:
        convenience wrappers for offline minibatch sequence training.
      - All six canonical Vision PBN paper variants from Table 1 & Figure 6
        (``"untrained"``, ``"backprop"``, ``"backprop_local_loss"``,
        ``"local_gradients"``, ``"local_gradients_subtract"``, ``"classic_pc"``),
        plus ``make_vision_pbn_config(..., mode="paper_batched")``.
"""

from dataclasses import replace
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from pc_nox.models.pbn.calibration import (
    auto_mem_dim,
    auto_mod_rank,
    auto_pbn_intero_precision,
    auto_pbn_level_widths,
    auto_pbn_obs_precision,
    auto_sigreg_eta,
    auto_sigreg_slices,
    auto_sigreg_tail_radius,
)
from pc_nox.models.pbn.config import PbnConfig, PbnLevelSpec

Shape = Union[int, Tuple[int, ...]]
LevelSelector = Union[str, Iterable[str], Callable[[PbnLevelSpec], bool]]

SIGREG_MODE_MAP: Dict[str, str] = {
    "ema": "online_sigreg_ema",
    "reservoir": "online_sigreg_reservoir",
    "hybrid": "online_sigreg_hybrid",
    "batched": "sigreg",
    "none": "none",
}

PAPER_PBN_VARIANTS = (
    "untrained",
    "backprop",
    "backprop_local_loss",
    "local_gradients",
    "local_gradients_subtract",
    "classic_pc",
)

PBN_VARIANTS = (
    "online_local",
    "batched_sigreg",
    *PAPER_PBN_VARIANTS,
)


def resolve_sigreg_mode(sigreg_mode: str) -> str:
    """Resolve shorthand ``'ema' | 'reservoir' | 'hybrid' | 'batched' | 'none'``
    (or a full registered name) to its ``ENC_REG_REGISTRY`` key."""
    if sigreg_mode in SIGREG_MODE_MAP:
        return SIGREG_MODE_MAP[sigreg_mode]
    return sigreg_mode


def _select_levels(specs: Sequence[PbnLevelSpec], where: LevelSelector) -> frozenset:
    if callable(where):
        return frozenset(s.name for s in specs if where(s))
    wanted = frozenset([where] if isinstance(where, str) else where)
    unknown = wanted - {s.name for s in specs}
    if unknown:
        raise KeyError(f"no level(s) named {sorted(unknown)}; have {[s.name for s in specs]}")
    return wanted


def replace_level_specs(
    specs: Sequence[PbnLevelSpec],
    where: LevelSelector,
    **changes,
) -> Tuple[PbnLevelSpec, ...]:
    """Return a new tuple of ``PbnLevelSpec`` with ``changes`` applied to selected levels."""
    targets = _select_levels(specs, where)
    return tuple(replace(s, **changes) if s.name in targets else s for s in specs)


def apply_pbn_variant(
    specs: Sequence[PbnLevelSpec],
    variant: str = "online_local",
    *,
    sigreg_mode: str = "ema",
    sigreg_weight: float = 0.1,
    sigreg_options: Optional[Mapping[str, Any]] = None,
    sensory_loss: str = "mse",
    latent_loss: str = "cpc",
    memory_kind: str = "cgc",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build a ``PbnConfig`` for an online-first or batched/paper PBN variant.

    Variants:
      * ``"online_local"`` *(default)*: Online $B=1$ continual-learning mode —
        ``prior_loss="mse"`` at every level, ``encoder_reg=resolve_sigreg_mode(sigreg_mode)``
        (default ``"online_sigreg_ema"``), ``norm="rms"``, ``memory_kind="cgc"``,
        and strictly local spatial + 1-tick temporal stop-gradients.
      * ``"batched_sigreg"``: Offline minibatch LeWorldModel-style PBN —
        ``prior_loss="mse"`` + batched ``encoder_reg="sigreg"``, local spatial
        gradients, multi-step temporal gradients enabled within sequence chunks.
      * ``"untrained"``, ``"backprop"``, ``"backprop_local_loss"``,
        ``"local_gradients"``, ``"local_gradients_subtract"``, ``"classic_pc"``:
        The six canonical variants from Table 1 & Figure 6 of Gütlin et al. (2026)
        (defaulting to ``encoder_reg="none"`` and ``norm="batch"`` unless
        overridden via ``config_kwargs``).
    """
    if variant not in PBN_VARIANTS:
        raise ValueError(f"variant must be one of {PBN_VARIANTS}, got {variant!r}")
    specs_tuple = tuple(specs)
    if not specs_tuple:
        raise ValueError("specs must not be empty")
    n = len(specs_tuple)

    if variant == "online_local":
        enc_reg_name = resolve_sigreg_mode(sigreg_mode)
        sr_opts = dict(sigreg_options or {})
        new_specs = tuple(
            replace(
                s,
                prior_loss=sensory_loss,
                encoder_reg_options=(sr_opts if sr_opts else s.encoder_reg_options),
            )
            for s in specs_tuple
        )
        defaults: Dict[str, Any] = dict(
            memory_kind=memory_kind,
            prior_merge="pass_through",
            posterior_merge="add",
            prior_loss=sensory_loss,
            encoder_reg=enc_reg_name,
            encoder_reg_weight=float(sigreg_weight),
            norm="rms",
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
            stop_grad_prior_time=True,
            stop_grad_memory_time=True,
        )
    elif variant == "batched_sigreg":
        sr_opts = dict(sigreg_options or {})
        new_specs = tuple(
            replace(
                s,
                prior_loss=sensory_loss,
                encoder_reg_options=(sr_opts if sr_opts else s.encoder_reg_options),
            )
            for s in specs_tuple
        )
        defaults = dict(
            memory_kind=memory_kind,
            prior_merge="pass_through",
            posterior_merge="add",
            prior_loss=sensory_loss,
            encoder_reg="sigreg",
            encoder_reg_weight=float(sigreg_weight),
            norm="rms",
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
            stop_grad_prior_time=False,
            stop_grad_memory_time=False,
        )
    elif variant == "untrained":
        new_specs = tuple(replace(s, prior_loss="none") for s in specs_tuple)
        defaults = dict(
            memory_kind=memory_kind,
            prior_merge="pass_through",
            posterior_merge="add",
            prior_loss="none",
            encoder_reg="none",
            encoder_reg_weight=0.0,
            norm="batch",
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
            stop_grad_prior_time=False,
            stop_grad_memory_time=False,
        )
    elif variant == "backprop":
        updated: List[PbnLevelSpec] = []
        for i, s in enumerate(specs_tuple):
            if n == 1:
                pl = sensory_loss
            elif i == 0:
                pl = sensory_loss
            elif i == n - 1:
                pl = latent_loss
            else:
                pl = "none"
            updated.append(replace(s, prior_loss=pl))
        new_specs = tuple(updated)
        defaults = dict(
            memory_kind=memory_kind,
            prior_merge="pass_through",
            posterior_merge="add",
            prior_loss="none",
            encoder_reg="none",
            encoder_reg_weight=0.0,
            norm="batch",
            stop_grad_bu_in=False,
            stop_grad_td_in=False,
            stop_grad_loss_target=False,
            stop_grad_prior_time=False,
            stop_grad_memory_time=False,
        )
    elif variant == "backprop_local_loss":
        new_specs = tuple(
            replace(s, prior_loss=(sensory_loss if i == 0 else latent_loss))
            for i, s in enumerate(specs_tuple)
        )
        defaults = dict(
            memory_kind=memory_kind,
            prior_merge="pass_through",
            posterior_merge="add",
            prior_loss=latent_loss,
            encoder_reg="none",
            encoder_reg_weight=0.0,
            norm="batch",
            stop_grad_bu_in=False,
            stop_grad_td_in=False,
            stop_grad_loss_target=False,
            stop_grad_prior_time=False,
            stop_grad_memory_time=False,
        )
    elif variant == "local_gradients":
        new_specs = tuple(
            replace(s, prior_loss=(sensory_loss if i == 0 else latent_loss))
            for i, s in enumerate(specs_tuple)
        )
        defaults = dict(
            memory_kind=memory_kind,
            prior_merge="pass_through",
            posterior_merge="add",
            prior_loss=latent_loss,
            encoder_reg="none",
            encoder_reg_weight=0.0,
            norm="batch",
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
            stop_grad_prior_time=False,
            stop_grad_memory_time=False,
        )
    elif variant == "local_gradients_subtract":
        new_specs = tuple(
            replace(s, prior_loss=(sensory_loss if i == 0 else latent_loss))
            for i, s in enumerate(specs_tuple)
        )
        defaults = dict(
            memory_kind=memory_kind,
            prior_merge="subtract",
            posterior_merge="add",
            prior_loss=latent_loss,
            encoder_reg="none",
            encoder_reg_weight=0.0,
            norm="batch",
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
            stop_grad_prior_time=False,
            stop_grad_memory_time=False,
        )
    else:  # "classic_pc"
        new_specs = tuple(replace(s, prior_loss="mse") for s in specs_tuple)
        defaults = dict(
            memory_kind="none",
            prior_merge="subtract",
            posterior_merge="add",
            prior_loss="mse",
            encoder_reg="none",
            encoder_reg_weight=0.0,
            norm="batch",
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
            stop_grad_prior_time=False,
            stop_grad_memory_time=False,
        )

    defaults.update(dict(config_kwargs or {}))
    return PbnConfig(level_specs=new_specs, **defaults)


def make_mlp_pbn_config(
    dims: Sequence[int],
    *,
    variant: str = "online_local",
    sigreg_mode: str = "ema",
    sigreg_weight: float = 0.1,
    sigreg_options: Optional[Mapping[str, Any]] = None,
    hidden_dims: Optional[Sequence[int]] = None,
    mem_dim: int = 32,
    memory_kind: str = "cgc",
    memory_options: Optional[Mapping[str, Any]] = None,
    encoder_kind: str = "mlp",
    decoder_kind: str = "mlp",
    sensory_loss: str = "mse",
    latent_loss: str = "cpc",
    prefix: str = "level",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build a dense MLP Predictive Brain Network (defaults to online-first ``variant="online_local"``).

    When ``hidden_dims is None`` and ``encoder_kind in ("mlp", "fc")``, each
    level automatically receives one hidden layer of width ``max(d_in, d_out)``
    followed by an unconstrained linear output projection so encoders remain
    nonlinear while freely matching $\\mathcal{N}(0, I)$ under SIGReg. Pass
    ``hidden_dims=()`` for single-layer projections.
    """
    dims = [int(d) for d in dims]
    if len(dims) < 2:
        raise ValueError(f"dims must contain at least 2 widths [in_dim, out_dim, ...], got {dims}")

    specs: List[PbnLevelSpec] = []
    for i in range(len(dims) - 1):
        d_in, d_out = dims[i], dims[i + 1]
        if hidden_dims is None:
            auto_h = (max(d_in, d_out),) if encoder_kind in ("mlp", "fc") else ()
            enc_opts = {"hidden_dims": auto_h} if auto_h else {}
            dec_opts = {"hidden_dims": auto_h} if (auto_h and decoder_kind in ("mlp", "fc")) else {}
        else:
            h_tuple = tuple(int(h) for h in hidden_dims)
            enc_opts = {"hidden_dims": h_tuple} if h_tuple else {}
            dec_opts = {"hidden_dims": tuple(reversed(h_tuple))} if h_tuple else {}

        mem_opts = {"mem_dim": int(mem_dim), **dict(memory_options or {})}
        specs.append(
            PbnLevelSpec(
                name=f"{prefix}_{i}",
                in_shape=(d_in,),
                out_shape=(d_out,),
                encoder_kind=encoder_kind,
                decoder_kind=decoder_kind,
                encoder_options=enc_opts,
                decoder_options=dec_opts,
                memory_options=mem_opts,
            )
        )
    return apply_pbn_variant(
        specs,
        variant=variant,
        sigreg_mode=sigreg_mode,
        sigreg_weight=sigreg_weight,
        sigreg_options=sigreg_options,
        sensory_loss=sensory_loss,
        latent_loss=latent_loss,
        memory_kind=memory_kind,
        config_kwargs=config_kwargs,
    )


def make_batched_mlp_pbn_config(
    dims: Sequence[int],
    *,
    variant: str = "batched_sigreg",
    sigreg_weight: float = 0.05,
    sigreg_options: Optional[Mapping[str, Any]] = None,
    hidden_dims: Optional[Sequence[int]] = None,
    mem_dim: int = 32,
    sensory_loss: str = "mse",
    latent_loss: str = "cpc",
    prefix: str = "level",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Optional batched-mode MLP PBN builder (defaults to ``variant="batched_sigreg"``;
    pass ``variant="local_gradients"`` for the paper's batched CPC setup)."""
    return make_mlp_pbn_config(
        dims,
        variant=variant,
        sigreg_mode="batched",
        sigreg_weight=sigreg_weight,
        sigreg_options=sigreg_options,
        hidden_dims=hidden_dims,
        mem_dim=mem_dim,
        sensory_loss=sensory_loss,
        latent_loss=latent_loss,
        prefix=prefix,
        config_kwargs=config_kwargs,
    )


def make_conv_pbn_config(
    in_shape: Tuple[int, int, int],
    stage_shapes: Sequence[Shape],
    *,
    variant: str = "online_local",
    sigreg_mode: str = "ema",
    sigreg_weight: float = 0.1,
    sigreg_options: Optional[Mapping[str, Any]] = None,
    blocks_per_stage: Optional[Sequence[int]] = None,
    mem_dim: int = 32,
    memory_kind: str = "cgc",
    memory_options: Optional[Mapping[str, Any]] = None,
    conv_encoder_kind: str = "conv_res",
    conv_decoder_kind: str = "conv_transpose",
    fc_encoder_kind: str = "mlp",
    fc_decoder_kind: str = "mlp",
    sensory_loss: str = "mse",
    latent_loss: str = "cpc",
    prefix: str = "level",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build a convolutional (+ optional dense top) PBN (defaults to online-first ``variant="online_local"``)."""
    if len(in_shape) != 3:
        raise ValueError(f"in_shape must be 3-D (C, H, W), got {in_shape}")
    if not stage_shapes:
        raise ValueError("stage_shapes must not be empty")

    norm_shapes: List[Tuple[int, ...]] = [tuple(in_shape)]
    for shp in stage_shapes:
        norm_shapes.append((shp,) if isinstance(shp, int) else tuple(shp))

    n_levels = len(stage_shapes)
    if blocks_per_stage is not None and len(blocks_per_stage) != n_levels:
        raise ValueError(
            f"blocks_per_stage length ({len(blocks_per_stage)}) != number of stages ({n_levels})"
        )

    specs: List[PbnLevelSpec] = []
    for i in range(n_levels):
        s_in = norm_shapes[i]
        s_out = norm_shapes[i + 1]
        is_conv_in = len(s_in) == 3
        enc_kind = conv_encoder_kind if is_conv_in else fc_encoder_kind
        dec_kind = conv_decoder_kind if is_conv_in else fc_decoder_kind

        enc_opts: Dict[str, Any] = {}
        dec_opts: Dict[str, Any] = {}
        if enc_kind == "conv_res":
            enc_opts["num_blocks"] = int(blocks_per_stage[i]) if blocks_per_stage is not None else 3
        elif enc_kind in ("mlp", "fc"):
            h_dim = max(s_in[0], s_out[0])
            enc_opts["hidden_dims"] = (h_dim,)
            if dec_kind in ("mlp", "fc"):
                dec_opts["hidden_dims"] = (h_dim,)

        mem_opts = {"mem_dim": int(mem_dim), **dict(memory_options or {})}
        specs.append(
            PbnLevelSpec(
                name=f"{prefix}_{i}",
                in_shape=s_in,
                out_shape=s_out,
                encoder_kind=enc_kind,
                decoder_kind=dec_kind,
                encoder_options=enc_opts,
                decoder_options=dec_opts,
                memory_options=mem_opts,
            )
        )
    return apply_pbn_variant(
        specs,
        variant=variant,
        sigreg_mode=sigreg_mode,
        sigreg_weight=sigreg_weight,
        sigreg_options=sigreg_options,
        sensory_loss=sensory_loss,
        latent_loss=latent_loss,
        memory_kind=memory_kind,
        config_kwargs=config_kwargs,
    )


def make_batched_conv_pbn_config(
    in_shape: Tuple[int, int, int],
    stage_shapes: Sequence[Shape],
    *,
    variant: str = "batched_sigreg",
    sigreg_weight: float = 0.05,
    sigreg_options: Optional[Mapping[str, Any]] = None,
    blocks_per_stage: Optional[Sequence[int]] = None,
    mem_dim: int = 32,
    sensory_loss: str = "mse",
    latent_loss: str = "cpc",
    prefix: str = "level",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Optional batched-mode convolutional PBN builder."""
    return make_conv_pbn_config(
        in_shape=in_shape,
        stage_shapes=stage_shapes,
        variant=variant,
        sigreg_mode="batched",
        sigreg_weight=sigreg_weight,
        sigreg_options=sigreg_options,
        blocks_per_stage=blocks_per_stage,
        mem_dim=mem_dim,
        sensory_loss=sensory_loss,
        latent_loss=latent_loss,
        prefix=prefix,
        config_kwargs=config_kwargs,
    )


def make_vision_pbn_config(
    variant: str = "online_local",
    *,
    scale: str = "paper",
    mode: Optional[str] = None,
    sigreg_mode: str = "ema",
    sigreg_weight: float = 0.1,
    sigreg_options: Optional[Mapping[str, Any]] = None,
    in_channels: int = 3,
    dropout_rate: float = 0.1,
    norm: Optional[str] = None,
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build the 5-level Vision PBN architecture from Figure 6 & Methods p. 16.

    Defaults to **online-first** (``variant="online_local"``, ``norm="rms"``,
    ``prior_loss="mse"``, ``encoder_reg="online_sigreg_ema"``). Pass
    ``mode="paper_batched"`` (or explicitly pass any paper variant such as
    ``variant="local_gradients"``) to get the offline batched Vision PBN setup
    (``norm="batch"``, ``prior_loss="cpc"`` on levels 1..4).

    Scales:
      * ``"paper"``: ``(C, 128, 128) -> (96, 32, 32) -> (192, 16, 16) -> (384, 16, 16) -> (768,) -> (256,)``
      * ``"small"``: ``(C, 32, 32) -> (24, 8, 8) -> (48, 4, 4) -> (96, 4, 4) -> (128,) -> (64,)``
      * ``"tiny"`` : ``(C, 16, 16) -> (8, 4, 4) -> (16, 2, 2) -> (24, 2, 2) -> (32,) -> (16,)``
    """
    if mode is not None:
        if mode == "paper_batched":
            if variant == "online_local":
                variant = "local_gradients"
            if norm is None:
                norm = "batch"
        elif mode == "batched_sigreg":
            variant = "batched_sigreg"
            if norm is None:
                norm = "rms"
        elif mode == "online":
            if norm is None:
                norm = "rms"
        else:
            raise ValueError(f"mode must be None, 'online', 'batched_sigreg', or 'paper_batched', got {mode!r}")

    c = int(in_channels)
    if scale == "paper":
        in_shape = (c, 128, 128)
        stages: Sequence[Shape] = ((96, 32, 32), (192, 16, 16), (384, 16, 16), (768,), (256,))
        blocks = (3, 3, 3, 9, 0)
        mem_dim = 32
    elif scale == "small":
        in_shape = (c, 32, 32)
        stages = ((24, 8, 8), (48, 4, 4), (96, 4, 4), (128,), (64,))
        blocks = (2, 2, 2, 3, 0)
        mem_dim = 16
    elif scale == "tiny":
        in_shape = (c, 16, 16)
        stages = ((8, 4, 4), (16, 2, 2), (24, 2, 2), (32,), (16,))
        blocks = (1, 1, 1, 1, 0)
        mem_dim = 8
    else:
        raise ValueError(f"scale must be 'paper', 'small', or 'tiny', got {scale!r}")

    merged_kwargs: Dict[str, Any] = dict(dropout_rate=dropout_rate)
    if norm is not None:
        merged_kwargs["norm"] = norm
    merged_kwargs.update(dict(config_kwargs or {}))
    return make_conv_pbn_config(
        in_shape=in_shape,
        stage_shapes=stages,
        variant=variant,
        sigreg_mode=sigreg_mode,
        sigreg_weight=sigreg_weight,
        sigreg_options=sigreg_options,
        blocks_per_stage=blocks,
        mem_dim=mem_dim,
        config_kwargs=merged_kwargs,
    )


def make_agentic_pbn_config(
    in_dim_or_shape: Shape,
    *,
    widths: Optional[Sequence[int]] = None,
    stage_shapes: Optional[Sequence[Shape]] = None,
    n_levels: int = 3,
    variant: str = "online_local",
    sigreg_mode: str = "ema",
    sigreg_weight: float = 0.1,
    memory_kind: str = "dpc_cgc",
    mem_dim: Optional[int] = None,
    memory_options: Optional[Mapping[str, Any]] = None,
    action_dim: int = 0,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
    intero_source: str = "multi_scale",
    enable_precision: bool = False,
    precision_granularity: str = "auto",
    prior_merge: Optional[str] = None,
    posterior_merge: Optional[str] = None,
    conv_decoder_kind: str = "conv_upsample",
    coord_conv: bool = False,
    pool_mode: str = "gap",
    enable_eligibility_traces: bool = True,
    highway_alpha: Optional[float] = None,
    highway_grid_size: Optional[int] = None,
    max_horizon: float = 32.0,
    dropout_rate: float = 0.05,
    prefix: str = "level",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build an analytically calibrated online & agentic ``PredictiveBrainNetwork`` config.

    Supports both dense vector inputs (``int`` or ``(D,)``) and 3-D visual
    inputs (``(C, H, W)``). Automatically derives:
      * Hierarchical width ladder (``auto_pbn_level_widths``) when omitted,
      * Per-level memory dimension (``auto_mem_dim``), DPC rank (``auto_mod_rank``),
        and log-spaced multi-timescale gate horizon (``max_horizon``),
      * Online SIGReg directional slices, EMA decay, and simultaneous Gaussian
        tail radius (``auto_sigreg_slices``, ``auto_sigreg_eta``, ``auto_sigreg_tail_radius``),
      * Interoceptive readout stiffness balance (``auto_pbn_intero_precision``).
    """
    is_spatial = isinstance(in_dim_or_shape, tuple) and len(in_dim_or_shape) == 3
    if is_spatial:
        c, h, w = (int(in_dim_or_shape[0]), int(in_dim_or_shape[1]), int(in_dim_or_shape[2]))
        in_shape: Tuple[int, ...] = (c, h, w)
        if stage_shapes is None:
            # Auto compact spatial pyramid ending in a dense bottleneck
            h1, w1 = max(1, h // 2), max(1, w // 2)
            h2, w2 = max(1, h1 // 2), max(1, w1 // 2)
            c1 = max(8, min(32, c * 4))
            c2 = max(12, min(48, c1 * 2))
            auto_stages: List[Shape] = [(c1, h1, w1), (c2, h2, w2), (max(16, c2),)]
            stages = tuple(auto_stages[: max(1, int(n_levels))])
        else:
            stages = tuple(stage_shapes)
        norm_shapes: List[Tuple[int, ...]] = [in_shape] + [
            (s,) if isinstance(s, int) else tuple(s) for s in stages
        ]
    else:
        d_in = int(in_dim_or_shape[0]) if isinstance(in_dim_or_shape, tuple) else int(in_dim_or_shape)
        in_shape = (d_in,)
        if widths is None:
            w_ladder = auto_pbn_level_widths(d_in, n_levels=n_levels)
        else:
            w_ladder = tuple(int(x) for x in widths)
            if len(w_ladder) < 2:
                raise ValueError(f"widths must have >= 2 entries, got {w_ladder}")
        norm_shapes = [(w,) for w in w_ladder]

    specs: List[PbnLevelSpec] = []
    eta_auto = auto_sigreg_eta(max_horizon)
    for i in range(len(norm_shapes) - 1):
        s_in = norm_shapes[i]
        s_out = norm_shapes[i + 1]
        out_ch = int(s_out[0])
        lvl_mem_dim = auto_mem_dim(out_ch) if mem_dim is None else int(mem_dim)

        lvl_mem_opts: Dict[str, Any] = {"mem_dim": lvl_mem_dim}
        if memory_kind == "dpc_cgc":
            lvl_mem_opts["max_horizon"] = float(max_horizon)
            lvl_mem_opts["mod_rank"] = auto_mod_rank(lvl_mem_dim)
        elif memory_kind == "mamba3":
            lvl_mem_opts["max_horizon"] = float(max_horizon)
        elif memory_kind == "cgc":
            lvl_mem_opts["log_spaced_init"] = True
            lvl_mem_opts["max_horizon"] = float(max_horizon)
        elif memory_kind == "tpch_memory":
            lvl_mem_opts["max_delay"] = float(max_horizon)
        lvl_mem_opts.update(dict(memory_options or {}))

        n_slices = auto_sigreg_slices(out_ch)
        sr_opts = {
            "num_slices": n_slices,
            "eta": eta_auto,
            "tail_radius": auto_sigreg_tail_radius(n_slices),
        }

        is_conv_in = len(s_in) == 3
        if is_conv_in:
            enc_kind = "conv_res"
            dec_kind = str(conv_decoder_kind)
            enc_opts: Dict[str, Any] = {
                "num_blocks": 1,
                "coord_conv": bool(coord_conv),
                "pool_mode": str(pool_mode),
            }
            dec_opts: Dict[str, Any] = {}
        else:
            enc_kind = "mlp"
            dec_kind = "mlp"
            h_dim = max(s_in[0], s_out[0])
            enc_opts = {"hidden_dims": (h_dim,)}
            dec_opts = {"hidden_dims": (h_dim,)}

        specs.append(
            PbnLevelSpec(
                name=f"{prefix}_{i}",
                in_shape=s_in,
                out_shape=s_out,
                encoder_kind=enc_kind,
                decoder_kind=dec_kind,
                encoder_options=enc_opts,
                decoder_options=dec_opts,
                memory_options=lvl_mem_opts,
                encoder_reg_options=sr_opts,
            )
        )

    obs_dim = int(math.prod(in_shape))
    lvl0_lat = int(math.prod(norm_shapes[1]))
    top_lat = int(math.prod(norm_shapes[-1]))
    obs_prec = auto_pbn_obs_precision(obs_dim, lvl0_lat)
    res_intero_prec = (
        auto_pbn_intero_precision(intero_dim, obs_dim, obs_prec, top_lat)
        if (intero_dim > 0 and intero_precision is None)
        else float(1.0 if intero_precision is None else intero_precision)
    )

    eff_prec_gran = (
        ("channel" if is_spatial else "unit")
        if str(precision_granularity) == "auto"
        else str(precision_granularity)
    )
    eff_highway_alpha = (
        (0.1 if len(specs) >= 4 else 0.0) if highway_alpha is None else float(highway_alpha)
    )
    eff_highway_grid = (
        (4 if (is_spatial and eff_highway_alpha > 0.0) else 1)
        if highway_grid_size is None
        else int(highway_grid_size)
    )
    merged_kwargs: Dict[str, Any] = dict(
        dropout_rate=float(dropout_rate),
        action_dim=int(action_dim),
        intero_dim=int(intero_dim),
        intero_precision=float(res_intero_prec),
        intero_source=str(intero_source),
        enable_precision=bool(enable_precision),
        precision_granularity=eff_prec_gran,
        highway_alpha=eff_highway_alpha,
        highway_grid_size=eff_highway_grid,
        enable_eligibility_traces=bool(enable_eligibility_traces),
    )
    if prior_merge is not None:
        merged_kwargs["prior_merge"] = str(prior_merge)
    if posterior_merge is not None:
        merged_kwargs["posterior_merge"] = str(posterior_merge)
    merged_kwargs.update(dict(config_kwargs or {}))
    return apply_pbn_variant(
        specs,
        variant=variant,
        sigreg_mode=sigreg_mode,
        sigreg_weight=sigreg_weight,
        memory_kind=memory_kind,
        config_kwargs=merged_kwargs,
    )
