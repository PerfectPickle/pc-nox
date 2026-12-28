"""pbn/optim_utils.py

Optimiser helpers for Predictive Brain Networks, mirroring
`pc_nox.models.graph.optim_utils`:
  * `make_pbn_paper_optimiser`: SGD + momentum + cosine decay + weight decay +
    global gradient norm clipping matching Gütlin et al. (2026, Methods p. 18).
  * `grouped_pbn_optimiser`: Per-level and/or per-component (`"level:<name>"`,
    `"component:<encoder|decoder|memory|prior_merge|posterior_merge>"`) learning
    rate scaling via `optax.multi_transform`.
"""

from typing import Callable, Dict, Mapping, Optional, Tuple

import jax
import optax

from .config import PbnConfig

_VALID_COMPONENTS = frozenset(
    {"encoder", "decoder", "memory", "prior_merge", "posterior_merge", "precision_head"}
)


def make_pbn_paper_optimiser(
    *,
    learning_rate: float = 0.075,
    decay_steps: int = 2_600_000,
    momentum: float = 0.9,
    weight_decay: float = 1e-6,
    grad_clip_norm: float = 1.0,
) -> optax.GradientTransformation:
    """Build the optimiser configuration reported in Gütlin et al. (2026, p. 18).

    Combines global gradient clipping (norm 1.0), L2 weight decay (1e-6,
    required alongside dropout for Gal & Ghahramani 2016 approximate Bayesian
    inference), and SGD with momentum (0.9) under a cosine learning-rate decay
    schedule from ``learning_rate`` to zero over ``decay_steps``.
    """
    schedule = optax.cosine_decay_schedule(
        init_value=float(learning_rate),
        decay_steps=max(1, int(decay_steps)),
        alpha=0.0,
    )
    transforms = []
    if grad_clip_norm is not None and grad_clip_norm > 0.0:
        transforms.append(optax.clip_by_global_norm(float(grad_clip_norm)))
    if weight_decay > 0.0:
        transforms.append(optax.add_decayed_weights(float(weight_decay)))
    transforms.append(optax.sgd(learning_rate=schedule, momentum=float(momentum)))
    return optax.chain(*transforms)


def resolve_pbn_groups(
    config: PbnConfig,
    lr_scales: Optional[Mapping[str, float]],
) -> Tuple[Dict[Tuple[int, str], str], Dict[str, float]]:
    """Resolve ``(level_idx, component) -> group_label`` and ``group_label -> scale``.

    Rule precedence (most specific wins):
      1. ``"level:<name>:<component>"``
      2. ``"level:<name>"``
      3. ``"component:<component>"``
      4. ``"default"`` (scale 1.0)
    """
    lr_scales = dict(lr_scales or {})
    level_names = set(config.names)
    for rule, scale in lr_scales.items():
        if not scale > 0:
            raise ValueError(f"rule {rule!r}: scale must be > 0, got {scale}")
        parts = rule.split(":")
        if len(parts) == 2 and parts[0] == "level":
            if parts[1] not in level_names:
                raise ValueError(f"rule {rule!r} matches no level; available: {sorted(level_names)}")
        elif len(parts) == 2 and parts[0] == "component":
            if parts[1] not in _VALID_COMPONENTS:
                raise ValueError(
                    f"rule {rule!r} matches no component; available: {sorted(_VALID_COMPONENTS)}"
                )
        elif len(parts) == 3 and parts[0] == "level":
            if parts[1] not in level_names:
                raise ValueError(f"rule {rule!r} matches no level; available: {sorted(level_names)}")
            if parts[2] not in _VALID_COMPONENTS:
                raise ValueError(
                    f"rule {rule!r} matches no component; available: {sorted(_VALID_COMPONENTS)}"
                )
        else:
            raise ValueError(
                f"rule {rule!r} must be 'level:<name>', 'component:<comp>', or 'level:<name>:<comp>'"
            )

    group_of: Dict[Tuple[int, str], str] = {}
    scale_of: Dict[str, float] = {"default": 1.0}
    for idx, spec in enumerate(config.level_specs):
        for comp in _VALID_COMPONENTS:
            candidates = (
                f"level:{spec.name}:{comp}",
                f"level:{spec.name}",
                f"component:{comp}",
            )
            label = next((c for c in candidates if c in lr_scales), "default")
            group_of[(idx, comp)] = label
            if label != "default":
                scale_of[label] = float(lr_scales[label])
    return group_of, scale_of


def grouped_pbn_optimiser(
    config: PbnConfig,
    make_optimiser: Callable[[float], optax.GradientTransformation],
    base_lr: float,
    lr_scales: Optional[Mapping[str, float]] = None,
) -> optax.GradientTransformation:
    """Per-level and/or per-component learning-rate scaling via ``optax.multi_transform``.

    Example:
        >>> optim = grouped_pbn_optimiser(
        ...     cfg, optax.adamw, 1e-3,
        ...     {"level:level_0": 0.5, "component:memory": 0.25},
        ... )
    """
    group_of, scale_of = resolve_pbn_groups(config, lr_scales)
    transforms = {label: make_optimiser(base_lr * scale) for label, scale in scale_of.items()}

    def label_for_path(path) -> str:
        level_idx = None
        comp_name = None
        for i, key in enumerate(path):
            if isinstance(key, jax.tree_util.GetAttrKey) and key.name == "levels":
                if i + 1 < len(path) and isinstance(path[i + 1], jax.tree_util.SequenceKey):
                    level_idx = path[i + 1].idx
                if i + 2 < len(path) and isinstance(path[i + 2], jax.tree_util.GetAttrKey):
                    comp_name = path[i + 2].name
                break
        if level_idx is not None and comp_name in _VALID_COMPONENTS:
            return group_of[(level_idx, comp_name)]
        return "default"

    labels = lambda params: jax.tree_util.tree_map_with_path(
        lambda path, _: label_for_path(path), params
    )
    return optax.multi_transform(transforms, labels)
