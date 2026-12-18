"""graph/validation.py

Stage-2 validation for a `GraphModel`: checks that run AFTER the node
modules are built (so their static capability properties exist) but BEFORE
anything is traced or jitted. Stage 1 (topology, levels, names, shapes)
needs only the specs and lives in `GraphConfig.__post_init__`.

`EnergyStrategy` and the registry live in `energies.py`; this module only
imports the type.
"""

from typing import List, Mapping

from pc_nox.core.eligibility import is_vector_alpha
from .energies import EnergyStrategy
from .precision import resolve_precision_shape, resolved_precision_paths


def validate_pairings(
    config,                                       # GraphModelConfig
    nodes: Mapping[str, object],                  # name -> built NodeBase
    energy_registry: Mapping[str, EnergyStrategy],
) -> None:
    """Check every node spec in `config` against its built node and the
    energy strategy it resolves to (the spec's own `energy`, or the
    config-wide default when the spec leaves it None).

    Collects ALL problems and raises one `ValueError` listing them, each
    naming the node, so a bad config is fixed in one pass rather than one
    error at a time. Pure Python on static values; nothing here is traced.
    """
    errors: List[str] = []
    children = config.children()

    for spec in config.node_specs:
        node = nodes[spec.name]
        energy_name = config.get(spec, "energy")
        where = f"node {spec.name!r} ({type(node).__name__}, energy={energy_name!r})"
        keys = frozenset(node.prediction_keys)

        # --- spec setting vs node capability -------------------------------
        if spec.bidirectional and not node.supports_bottom_up:
            errors.append(f"{where}: bidirectional=True but this node type has no bottom-up path")
        if ("bu" in keys) != spec.bidirectional:
            errors.append(
                f"{where}: spec.bidirectional={spec.bidirectional} disagrees with "
                f"the node's prediction paths {sorted(keys)}"
            )
        if spec.alpha is not None and not node.supports_trace:
            errors.append(
                f"{where}: alpha is set but this node type does not support leaky integration / eligibility traces"
            )
        if is_vector_alpha(spec.alpha) and config.trace_mode != "accumulate":
            errors.append(
                f"{where}: per-unit vector alpha requires config.trace_mode='accumulate', "
                f"got {config.trace_mode!r}"
            )

         # --- activity normalisation ---------------------------------
        if spec.activity_norm not in (None, "none") and not node.normed_inputs:
            errors.append(f"{where}: activity_norm={spec.activity_norm!r} requested but this node has no "
                  f"normalisable inputs in scope {config.activity_norm_inputs}")

        # --- node needs vs graph structure ---------------------------------
        if node.needs_children and not children[spec.name]:
            errors.append(f"{where}: needs children (bottom-up path) but no node lists it as a parent")
        if node.state_shape != tuple(spec.shape):
            errors.append(f"{where}: node state_shape {node.state_shape} != spec shape {tuple(spec.shape)}")

        # --- node needs vs the spec's wiring -------------------------------
        if node.needs_parents_curr and not spec.parents:
            errors.append(f"{where}: needs parents but the spec lists none")
        if spec.parents and not node.needs_parents_curr:
            errors.append(f"{where}: spec lists parents {spec.parents} but this node type ignores them")
        # skip wiring: the spec's lists and the node's declared needs must agree
        if spec.skip_parents and not node.needs_skip_parents_curr:
            errors.append(f"{where}: spec lists skip_parents {spec.skip_parents} but this node has no top-down skip path")
        if node.needs_skip_parents_curr and not spec.skip_parents:
            errors.append(f"{where}: has a top-down skip path but the spec lists no skip_parents")
        if spec.skip_children and not node.needs_skip_children_curr:
            errors.append(f"{where}: spec lists skip_children {spec.skip_children} but this node has no bottom-up skip path")
        if node.needs_skip_children_curr and not spec.skip_children:
            errors.append(f"{where}: has a bottom-up skip path but the spec lists no skip_children")
        if spec.modulator_parents and not node.needs_modulator_curr:
            errors.append(f"{where}: spec lists modulator_parents {spec.modulator_parents} but this node ignores modulator inputs")
        if node.needs_modulator_curr and not spec.modulator_parents:
            errors.append(f"{where}: needs modulator inputs but the spec lists no modulator_parents")
        if node.needs_parents_prev:
            for p in spec.parents:
                if config.spec(p).clamped:
                    errors.append(
                        f"{where}: needs its parents' previous states but parent {p!r} is clamped "
                        "(clamped nodes keep no previous state)"
                    )
        if spec.clamped and node.needs_own_prev:
            errors.append(f"{where}: is clamped but needs its own previous state (recurrent)")
        if node.needs_control_input and config.input_size == 0:
            errors.append(f"{where}: needs the control input but config.input_size is 0")

        if not spec.clamped and not keys:
            errors.append(
                f"{where}: an inferred (unclamped) node must return at least one prediction ('td' or 'bu'), "
                "but this node returns none; a node that only carries data should be clamped=True"
            )

        if spec.release and not keys:
            errors.append(f"{where}: is released (free when unobserved) but predicts nothing in either direction, so it cannot be initialised")

        # --- HEP: every highway source must be able to supply the requested error ---
        for src_name, path in spec.highway_sources:
            src_spec = config.spec(src_name)
            src_node = nodes[src_name]
            src_where = f"{where}: highway source {src_name!r} (path {path!r})"

            if not src_spec.clamped:
                errors.append(f"{src_where} is not a clamped node, so it can never be observed and supply an error")

            if path not in src_node.prediction_keys:          # the SOURCE's paths, not the receiver's
                errors.append(f"{src_where}: the source returns paths {sorted(src_node.prediction_keys)}, not {path!r}")

            src_energy = config.get(src_spec, "energy")       # the energy lives in the spec/config, not on the node
            src_strategy = energy_registry.get(src_energy)
            if src_strategy is None:                          # reported when the source node itself is checked
                continue
            if src_strategy.init_frozen is not None:          # meta, meta_ce, ...: they need a frozen context we don't supply
                errors.append(f"{src_where}: source energy {src_energy!r} needs a frozen context, which "
                              "highway errors cannot use; use a plain energy such as 'pc' or 'ce'")
            if src_strategy.allowed_paths is not None and path not in src_strategy.allowed_paths:
                errors.append(f"{src_where}: source energy {src_energy!r} cannot score path {path!r} "
                              f"(it handles {sorted(src_strategy.allowed_paths)})")

        # --- node outputs vs energy requirements ---------------------------
        strategy = energy_registry.get(energy_name)
        if strategy is None:
            errors.append(f"{where}: unknown energy; registered: {sorted(energy_registry)}")
            continue

        missing = strategy.required_paths - keys
        if missing:
            errors.append(f"{where}: energy requires paths {sorted(missing)} that the node does not return")
        if strategy.allowed_paths is not None:
            unsupported = keys - strategy.allowed_paths
            if unsupported:
                errors.append(
                    f"{where}: node returns paths {sorted(unsupported)} that this energy "
                    f"cannot score (it handles {sorted(strategy.allowed_paths)})"
                )
        if spec.release and not strategy.valid_for_free_state:
            errors.append(
                f"{where}: is released (free when unobserved) but its energy {energy_name!r} is a loss against data, "
                "not a prediction error on a free state; use a squared-error energy such as 'pc'"
            )
        # (a pure-data node with no prediction paths, e.g. InputNode, has nothing to score, so cannot "need" them)
        if strategy.needs_pre_activations and keys and not node.provides_pre_activations:
            errors.append(f"{where}: energy needs pre-activations but the node does not provide them")

        # --- heteroscedastic / attentional precision heads -----------------
        prec_paths = resolved_precision_paths(spec)
        if prec_paths:
            if energy_name != "heteroscedastic_pc":
                errors.append(
                    f"{where}: learned/heteroscedastic precision (precision_parents={spec.precision_parents}, "
                    f"precision_paths={prec_paths}) requires energy='heteroscedastic_pc' (to include the "
                    f"-0.5*log(precision) regulariser and prevent precision collapse), got energy={energy_name!r}"
                )
            missing_prec_paths = [p for p in prec_paths if p not in keys]
            if missing_prec_paths:
                errors.append(
                    f"{where}: precision requested for path(s) {missing_prec_paths}, "
                    f"but node returns only {sorted(keys)}"
                )
            try:
                resolve_precision_shape(spec.shape, config.get(spec, "precision_granularity"))
            except ValueError as e:
                errors.append(f"{where}: {e}")

    if config.input_size > 0 and not any(n.needs_control_input for n in nodes.values()):
        errors.append(f"config.input_size={config.input_size} but no node consumes the control input")

    if errors:
        raise ValueError("invalid graph:\n  - " + "\n  - ".join(errors))


# GraphModel.__init__ calls this once, right after building the nodes:
#
#     validate_pairings(config, self.nodes, ENERGY_REGISTRY)
