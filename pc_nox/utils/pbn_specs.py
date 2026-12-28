"""utils/pbn_specs.py

Composable spec builders and paper presets for ``PredictiveBrainNetwork``
(mirroring ``pc_nox.utils.node_specs``).

Provides:
  * ``replace_level_specs``: immutable updates to selected ``PbnLevelSpec``s.
  * ``apply_pbn_variant``  : applies any of the six canonical PC-compliance
                             conditions from Table 1 & Figure 6 of Gütlin,
                             Auksztulewicz, & Doerig (2026):
                               - ``"untrained"``
                               - ``"backprop"``
                               - ``"backprop_local_loss"``
                               - ``"local_gradients"`` (principal PC-compliant)
                               - ``"local_gradients_subtract"``
                               - ``"classic_pc"``
  * ``make_mlp_pbn_config``   : vector-sequence PBN hierarchy.
  * ``make_conv_pbn_config``  : custom spatial + dense PBN hierarchy.
  * ``make_vision_pbn_config``: the 5-level Vision PBN from Figure 6 & Methods
                                p. 16 in ``"paper"``, ``"small"``, or ``"tiny"``
                                scales.
"""

from dataclasses import replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from pc_nox.models.pbn.config import PbnConfig, PbnLevelSpec

Shape = Union[int, Tuple[int, ...]]
LevelSelector = Union[str, Iterable[str], Callable[[PbnLevelSpec], bool]]

PBN_VARIANTS = (
    "untrained",
    "backprop",
    "backprop_local_loss",
    "local_gradients",
    "local_gradients_subtract",
    "classic_pc",
)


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
    variant: str = "local_gradients",
    *,
    sensory_loss: str = "mse",
    latent_loss: str = "cpc",
    memory_kind: str = "cgc",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build a ``PbnConfig`` configured for one of the paper's six PBN variants (Table 1, Fig. 6).

    Variants:
      * ``"untrained"``: No training losses (all ``prior_loss="none"``),
        architecture baseline.
      * ``"backprop"``: End-to-end backpropagation with ``sensory_loss`` (MSE)
        at level 0, ``"none"`` at intermediate levels, and ``latent_loss`` (CPC)
        at the topmost level; all stop-gradients disabled.
      * ``"backprop_local_loss"``: ``sensory_loss`` at level 0 and ``latent_loss``
        at every higher level, with cross-level gradients still enabled.
      * ``"local_gradients"``: Principal fully PC-compliant variant — local
        losses at every level + cross-level stop-gradients enabled
        (``stop_grad_bu_in=True``, ``stop_grad_td_in=True``,
        ``stop_grad_loss_target=True``).
      * ``"local_gradients_subtract"``: Same as ``"local_gradients"`` with
        explicit top-down prior subtraction (``prior_merge="subtract"``).
      * ``"classic_pc"``: Classic Rao & Ballard approximation — local ``"mse"``
        at every level, strictly local gradients, explicit prior subtraction
        (``prior_merge="subtract"``), and no posterior memory cell
        (``memory_kind="none"``).

    Args:
        specs: Base sequence of ``PbnLevelSpec`` (ordered bottom-to-top).
        variant: One of ``PBN_VARIANTS``.
        sensory_loss: Loss at level 0 for non-untrained, non-classic-PC variants
            (default ``"mse"`` for pixel/sensory reconstruction).
        latent_loss: Loss at levels ``1..L-1`` (default ``"cpc"``).
        memory_kind: Memory cell used for non-classic-PC variants (default ``"cgc"``).
        config_kwargs: Extra ``PbnConfig`` keyword overrides.
    """
    if variant not in PBN_VARIANTS:
        raise ValueError(f"variant must be one of {PBN_VARIANTS}, got {variant!r}")
    specs_tuple = tuple(specs)
    if not specs_tuple:
        raise ValueError("specs must not be empty")
    n = len(specs_tuple)

    if variant == "untrained":
        new_specs = tuple(replace(s, prior_loss="none") for s in specs_tuple)
        defaults: Dict[str, Any] = dict(
            memory_kind=memory_kind,
            prior_merge="pass_through",
            posterior_merge="add",
            prior_loss="none",
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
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
            stop_grad_bu_in=False,
            stop_grad_td_in=False,
            stop_grad_loss_target=False,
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
            stop_grad_bu_in=False,
            stop_grad_td_in=False,
            stop_grad_loss_target=False,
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
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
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
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
        )
    else:  # "classic_pc"
        new_specs = tuple(replace(s, prior_loss="mse") for s in specs_tuple)
        defaults = dict(
            memory_kind="none",
            prior_merge="subtract",
            posterior_merge="add",
            prior_loss="mse",
            stop_grad_bu_in=True,
            stop_grad_td_in=True,
            stop_grad_loss_target=True,
        )

    defaults.update(dict(config_kwargs or {}))
    return PbnConfig(level_specs=new_specs, **defaults)


def make_mlp_pbn_config(
    dims: Sequence[int],
    *,
    variant: str = "local_gradients",
    hidden_dims: Sequence[int] = (),
    mem_dim: int = 32,
    encoder_kind: str = "mlp",
    decoder_kind: str = "mlp",
    sensory_loss: str = "mse",
    latent_loss: str = "cpc",
    prefix: str = "level",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build a dense MLP Predictive Brain Network from a sequence of representation widths.

    ``dims = [d_0, d_1, ..., d_L]`` defines ``L`` stacked levels:
    ``level_0: d_0 -> d_1``, ..., ``level_{L-1}: d_{L-1} -> d_L``.

    Args:
        dims: Sequence of at least 2 positive ints ``[z_0, z_1, ..., z_L]``.
        variant: Paper variant name from ``PBN_VARIANTS``.
        hidden_dims: Optional hidden widths inside each level's encoder & decoder MLP.
        mem_dim: Memory cell latent dimension (default 32).
        encoder_kind: Registered encoder kind (default ``"mlp"``).
        decoder_kind: Registered decoder kind (default ``"mlp"``).
        sensory_loss: Level-0 loss (default ``"mse"``).
        latent_loss: Higher-level loss (default ``"cpc"``).
        prefix: Level name prefix (default ``"level"`` -> ``level_0``, ``level_1``, ...).
        config_kwargs: Extra ``PbnConfig`` keyword overrides.
    """
    dims = [int(d) for d in dims]
    if len(dims) < 2:
        raise ValueError(f"dims must contain at least 2 widths [in_dim, out_dim, ...], got {dims}")

    enc_opts = {"hidden_dims": tuple(int(h) for h in hidden_dims)} if hidden_dims else {}
    dec_opts = {"hidden_dims": tuple(int(h) for h in reversed(hidden_dims))} if hidden_dims else {}
    mem_opts = {"mem_dim": int(mem_dim)}

    specs = tuple(
        PbnLevelSpec(
            name=f"{prefix}_{i}",
            in_shape=(dims[i],),
            out_shape=(dims[i + 1],),
            encoder_kind=encoder_kind,
            decoder_kind=decoder_kind,
            encoder_options=enc_opts,
            decoder_options=dec_opts,
            memory_options=mem_opts,
        )
        for i in range(len(dims) - 1)
    )
    return apply_pbn_variant(
        specs,
        variant=variant,
        sensory_loss=sensory_loss,
        latent_loss=latent_loss,
        config_kwargs=config_kwargs,
    )


def make_conv_pbn_config(
    in_shape: Tuple[int, int, int],
    stage_shapes: Sequence[Shape],
    *,
    variant: str = "local_gradients",
    blocks_per_stage: Optional[Sequence[int]] = None,
    mem_dim: int = 32,
    conv_encoder_kind: str = "conv_res",
    conv_decoder_kind: str = "conv_transpose",
    fc_encoder_kind: str = "mlp",
    fc_decoder_kind: str = "mlp",
    sensory_loss: str = "mse",
    latent_loss: str = "cpc",
    prefix: str = "level",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build a convolutional (+ optional dense top) PBN from explicit stage shapes.

    Args:
        in_shape: Sensory input ``(C, H, W)``.
        stage_shapes: Sequence of output shapes ``[z_1, z_2, ..., z_L]`` where
            spatial stages are ``(C, H, W)`` tuples and top dense stages are
            ints or ``(D,)`` tuples.
        variant: Paper variant name from ``PBN_VARIANTS``.
        blocks_per_stage: Optional per-stage residual block counts for
            ``conv_res`` stages (defaults to 3 per conv stage).
        mem_dim: Memory cell latent dimension (default 32).
        conv_encoder_kind: Encoder kind when ``in_shape`` is 3-D (default ``"conv_res"``).
        conv_decoder_kind: Decoder kind when ``in_shape`` is 3-D (default ``"conv_transpose"``).
        fc_encoder_kind: Encoder kind when ``in_shape`` is 1-D (default ``"mlp"``).
        fc_decoder_kind: Decoder kind when ``in_shape`` is 1-D (default ``"mlp"``).
        sensory_loss: Level-0 loss (default ``"mse"``).
        latent_loss: Higher-level loss (default ``"cpc"``).
        prefix: Level name prefix.
        config_kwargs: Extra ``PbnConfig`` keyword overrides.
    """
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

        enc_opts: dict = {}
        if enc_kind == "conv_res":
            enc_opts["num_blocks"] = int(blocks_per_stage[i]) if blocks_per_stage is not None else 3

        specs.append(
            PbnLevelSpec(
                name=f"{prefix}_{i}",
                in_shape=s_in,
                out_shape=s_out,
                encoder_kind=enc_kind,
                decoder_kind=dec_kind,
                encoder_options=enc_opts,
                memory_options={"mem_dim": int(mem_dim)},
            )
        )
    return apply_pbn_variant(
        specs,
        variant=variant,
        sensory_loss=sensory_loss,
        latent_loss=latent_loss,
        config_kwargs=config_kwargs,
    )


def make_vision_pbn_config(
    variant: str = "local_gradients",
    *,
    scale: str = "paper",
    in_channels: int = 3,
    dropout_rate: float = 0.1,
    norm: str = "batch",
    config_kwargs: Optional[Mapping[str, Any]] = None,
) -> PbnConfig:
    """Build the 5-level Vision PBN architecture from Figure 6 & Methods p. 16.

    Scales:
      * ``"paper"``: Exact channel & spatial hierarchy from Figure 6:
          ``z_0=(C, 128, 128) -> z_1=(96, 32, 32) -> z_2=(192, 16, 16)
            -> z_3=(384, 16, 16) -> z_4=(768,) -> z_5=(256,)``
          with ``blocks_per_stage=(3, 3, 3, 9, 0)``, CGC ``mem_dim=32``,
          ``norm="batch"``, and ``dropout_rate=0.1``.
      * ``"small"``: Scaled-down 5-level hierarchy for ``(C, 32, 32)`` videos
          (channels 24, 48, 96, 128, 64; blocks ``(2, 2, 2, 3, 0)``).
      * ``"tiny"`` : Lightweight 5-level hierarchy for ``(C, 16, 16)`` fast
          prototyping and unit tests (channels 8, 16, 24, 32, 16; blocks
          ``(1, 1, 1, 1, 0)``, ``mem_dim=8``).

    Args:
        variant: Paper variant name from ``PBN_VARIANTS``.
        scale: ``"paper"``, ``"small"``, or ``"tiny"``.
        in_channels: Number of input image channels (default 3).
        dropout_rate: Monte Carlo dropout probability (default 0.1).
        norm: Normalisation layer (default ``"batch"`` per paper).
        config_kwargs: Extra ``PbnConfig`` keyword overrides.
    """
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

    merged_kwargs: Dict[str, Any] = dict(dropout_rate=dropout_rate, norm=norm)
    merged_kwargs.update(dict(config_kwargs or {}))
    return make_conv_pbn_config(
        in_shape=in_shape,
        stage_shapes=stages,
        variant=variant,
        blocks_per_stage=blocks,
        mem_dim=mem_dim,
        config_kwargs=merged_kwargs,
    )
