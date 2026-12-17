r"""graph/adaptive_dpc.py

Online normalized prediction-error surprise tracking and adaptive-leak runners
for orthogonal `DpcModulatorNode`s in `GraphModel`.

Replaces 3-level DPC's brittle offline binary threshold $b_t = (\|\epsilon_t\|^2 > \rho)$
(Jiang & Rao, 2024, Eq. 37) with a smooth, strictly online, scale-invariant
surprise gate per adaptive modulator $m$:

1. Before settling at step $t$, form the prior prediction $\hat{y}_{\text{before}}$
   using the previous regime $\mathbf{r}^h_{t-1}$ and measure the mean squared
   prior error $\epsilon_{m,t}$ over the clamped observation node(s) reachable
   downstream of $m$'s modulated targets.
2. Normalise against $m$'s running EWMA mean and variance:
   $$z_{m,t} = \frac{\epsilon_{m,t} - \mu_{m,t-1}}{\sqrt{v_{m,t-1} + \epsilon_0}}, \qquad
     g_{m,t} = \sigma\!\left(\frac{z_{m,t} - \theta}{\tau}\right) \in (0, 1).$$
3. Pass `modulator_gates = {m: g_{m,t}}` into settling so each adaptive
   `DpcModulatorNode` smoothly relaxes its temporal persistence prior
   ($\alpha_t = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min}) g_t$,
   precision scaled by $1 - (1 - \gamma_{\min}) g_t$) on surprise spikes while
   staying sticky and noise-resistant during steady regimes.
4. Update $(\mu_{m,t}, v_{m,t})$ using Winsorised errors so extreme switch spikes
   do not inflate variance and blind subsequent regime switches.
"""

from collections import deque
from typing import Dict, Mapping, NamedTuple, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, PyTree

from .config import GraphModelConfig
from .model import EligibilityTraces, GraphModel
from .runners import _leading_size, zero_eligibility, zero_states


class SurpriseState(NamedTuple):
    """Per-modulator online running statistics for surprise-gated DPC.

    Each field maps adaptive modulator node name -> scalar array (or `(B,)`
    when batched).
    """
    mean: Dict[str, Array]
    var: Dict[str, Array]
    count: Dict[str, Array]
    last_gate: Dict[str, Array]


def adaptive_modulator_names(model: GraphModel) -> Tuple[str, ...]:
    """Return canonical names of all nodes with `supports_adaptive_gate == True`."""
    return tuple(
        s.name for s in model.config.node_specs if model.nodes[s.name].supports_adaptive_gate
    )


def _reachable_clamped_obs(config: GraphModelConfig, mod_name: str) -> Tuple[str, ...]:
    """Find clamped observation nodes reachable downstream of `mod_name`."""
    children = config.children()
    mod_targets = config.modulated_targets()
    visited = set()
    q = deque(mod_targets.get(mod_name, ()))
    q.extend(children.get(mod_name, ()))
    clamped_found = []
    while q:
        n = q.popleft()
        if n in visited:
            continue
        visited.add(n)
        spec = config.spec(n)
        if spec.clamped:
            clamped_found.append(n)
        for nxt in children.get(n, ()):
            if nxt not in visited:
                q.append(nxt)
        for nxt in mod_targets.get(n, ()):
            if nxt not in visited:
                q.append(nxt)
    if clamped_found:
        return tuple(clamped_found)
    return tuple(s.name for s in config.clamped)


def init_surprise_state(
    model: GraphModel,
    batch_size: Optional[int] = None,
    *,
    init_mean: float = 0.0,
    init_var: float = 1e-2,
) -> SurpriseState:
    """Create an initial `SurpriseState` for every adaptive modulator in `model`."""
    shape = () if batch_size is None else (batch_size,)
    names = adaptive_modulator_names(model)
    return SurpriseState(
        mean={n: jnp.full(shape, init_mean, dtype=jnp.float32) for n in names},
        var={n: jnp.full(shape, init_var, dtype=jnp.float32) for n in names},
        count={n: jnp.zeros(shape, dtype=jnp.float32) for n in names},
        last_gate={n: jnp.zeros(shape, dtype=jnp.float32) for n in names},
    )


def compute_surprise_gates(
    model: GraphModel,
    surprise_state: SurpriseState,
    observation: Mapping[str, Array],
    y_hat_before: Mapping[str, Array],
    *,
    z_threshold: float = 1.5,
    z_temp: float = 0.5,
    warmup_steps: int = 5,
    eps_std: float = 1e-4,
) -> Tuple[Dict[str, Array], Dict[str, Array]]:
    """Compute per-modulator soft surprise gates $g_{m,t} \\in [0, 1]$ and raw
    mean-squared prior errors for ONE example (unbatched)."""
    gates: Dict[str, Array] = {}
    raw_errors: Dict[str, Array] = {}

    for m_name in adaptive_modulator_names(model):
        obs_names = [o for o in _reachable_clamped_obs(model.config, m_name) if o in observation and o in y_hat_before]
        if not obs_names:
            err = jnp.asarray(0.0)
        else:
            err = sum(jnp.mean((observation[o] - y_hat_before[o]) ** 2) for o in obs_names) / len(obs_names)
        raw_errors[m_name] = err

        mu = surprise_state.mean[m_name]
        var = surprise_state.var[m_name]
        cnt = surprise_state.count[m_name]
        std = jnp.sqrt(jnp.maximum(var, 0.0) + eps_std)
        z = (err - mu) / std
        raw_gate = jax.nn.sigmoid((z - z_threshold) / z_temp)
        # During warmup, keep gate mildly open (0.5) on the first frame or closed (0.0)
        # while statistics initialise; here 0.0 prevents premature spikes.
        gates[m_name] = jnp.where(cnt >= warmup_steps, raw_gate, jnp.asarray(0.0, dtype=err.dtype))

    return gates, raw_errors


def update_surprise_state(
    surprise_state: SurpriseState,
    raw_errors: Mapping[str, Array],
    gates: Mapping[str, Array],
    *,
    ewma_decay: float = 0.05,
    clip_z: float = 3.0,
    eps_std: float = 1e-4,
) -> SurpriseState:
    """Update running EWMA mean and Winsorised variance for ONE example."""
    new_mean, new_var, new_count, new_gate = {}, {}, {}, {}
    for m_name, err in raw_errors.items():
        mu_prev = surprise_state.mean[m_name]
        var_prev = surprise_state.var[m_name]
        cnt_prev = surprise_state.count[m_name]

        # On step 0 initialise mean directly to err; thereafter EWMA with Winsorised outlier clip
        is_first = cnt_prev < 0.5
        std_prev = jnp.sqrt(jnp.maximum(var_prev, 0.0) + eps_std)
        clipped_err = mu_prev + jnp.clip(err - mu_prev, -clip_z * std_prev, clip_z * std_prev)
        val = jnp.where(cnt_prev < 3.0, err, clipped_err)

        mu_next = jnp.where(is_first, err, (1.0 - ewma_decay) * mu_prev + ewma_decay * val)
        diff = val - mu_prev
        var_next = jnp.where(
            is_first,
            var_prev,
            (1.0 - ewma_decay) * var_prev + ewma_decay * (diff ** 2),
        )
        new_mean[m_name] = mu_next
        new_var[m_name] = jnp.maximum(var_next, 1e-6)
        new_count[m_name] = cnt_prev + 1.0
        new_gate[m_name] = gates[m_name]

    return SurpriseState(mean=new_mean, var=new_var, count=new_count, last_gate=new_gate)


# --------------------------------------------------------------------------- #
# Adaptive per-frame and scan runners
# --------------------------------------------------------------------------- #

def _frame_adaptive(
    model: GraphModel,
    activity_optim: optax.GradientTransformation,
    n_infer_steps: int,
    return_layerwise: bool,
    with_grads: bool,
    *,
    traced: bool = False,
    init_direction: Optional[str] = None,
    before_init_dir: Optional[str] = None,
    z_threshold: float = 1.5,
    z_temp: float = 0.5,
    warmup_steps: int = 5,
    ewma_decay: float = 0.05,
):
    if before_init_dir is None:
        before_init_dir = init_direction

    def per_example(states_prev, surprise_state, eligibility_state, observation, control_input):
        # 1. Prior prediction using previous regime (no gate relaxation yet)
        states_curr_init = model.init_activities(states_prev, control_input, observation, before_init_dir)
        _, y_hat_before = model.predict(states_prev, states_curr_init, control_input, observation)

        # 2. Online normalised surprise -> soft gate g_t in [0, 1]
        gates, raw_errors = compute_surprise_gates(
            model, surprise_state, observation, y_hat_before,
            z_threshold=z_threshold, z_temp=z_temp, warmup_steps=warmup_steps,
        )
        surprise_next = update_surprise_state(
            surprise_state, raw_errors, gates, ewma_decay=ewma_decay,
        )

        # 3. Settle with surprise-modulated persistence & leak rate
        states_settle_init = model.init_activities(
            states_prev, control_input, observation, init_direction, modulator_gates=gates,
        )
        frozen = None if traced else model.frozen_context(states_prev, states_settle_init, observation, control_input)
        energy_before = model.energy_fn(
            states_prev, states_curr_init, observation, control_input, frozen=frozen, modulator_gates=gates,
        )
        settle_result = model.settle_scan(
            activity_optim, states_prev, observation, control_input,
            n_steps=n_infer_steps, return_layerwise=return_layerwise,
            init_direction=init_direction, states_init=states_settle_init,
            modulator_gates=gates,
        )
        states_curr, energy_trace = settle_result if return_layerwise else (settle_result, None)

        _, y_hat_after = model.predict(states_prev, states_curr, control_input, observation, modulator_gates=gates)
        energy_after = model.energy_fn(
            states_prev, states_curr, observation, control_input, frozen=frozen, modulator_gates=gates,
        )

        elig_next = eligibility_state
        if with_grads:
            if traced:
                elig_next = model.update_eligibility_state(
                    eligibility_state, states_prev, states_curr, control_input, observation
                )
                grads = model.param_grad_traced(
                    elig_next, states_prev, states_curr, observation, control_input,
                    modulator_gates=gates,
                )
            else:
                grads = model.param_grad(
                    states_prev, states_curr, observation, control_input,
                    states_init=states_settle_init, modulator_gates=gates,
                )
        else:
            grads = None

        return grads, surprise_next, elig_next, states_curr, y_hat_before, y_hat_after, energy_before, energy_after, energy_trace, gates

    return per_example


def make_eval_run_adaptive(
    activity_optim: optax.GradientTransformation,
    n_infer_steps: int,
    run_length: int,
    *,
    z_threshold: float = 1.5,
    z_temp: float = 0.5,
    warmup_steps: int = 5,
    ewma_decay: float = 0.05,
):
    """Adaptive surprise-gated analogue of `runners.make_eval_run`.

    Returns `eval_run(model, observations, *, states_prev=None,
    surprise_state=None, control_inputs=None, return_layerwise=False,
    init_direction=None, before_init_dir=None)` ->
    `(states_curr, surprise_final, y_hat_before, y_hat_after, energy_before,
    energy_after, energy_trace, gates_hist)`.
    """
    @eqx.filter_jit
    def eval_run(
        model: GraphModel,
        observations: Mapping[str, Array],
        *,
        states_prev=None,
        surprise_state: Optional[SurpriseState] = None,
        control_inputs=None,
        return_layerwise: bool = False,
        init_direction: Optional[str] = None,
        before_init_dir: Optional[str] = None,
    ):
        B = _leading_size(observations, axis=1)
        if states_prev is None:
            states_prev = zero_states(model, B)
        if surprise_state is None:
            surprise_state = init_surprise_state(model, B)

        frame = _frame_adaptive(
            model, activity_optim, n_infer_steps, return_layerwise, with_grads=False,
            traced=False, init_direction=init_direction, before_init_dir=before_init_dir,
            z_threshold=z_threshold, z_temp=z_temp, warmup_steps=warmup_steps, ewma_decay=ewma_decay,
        )

        def step(carry, xs_t):
            st_prev, surp_prev = carry
            obs_t, ci_t = xs_t
            _, surp_next, _, st_curr, *logs = jax.vmap(frame, in_axes=(0, 0, None, 0, 0 if ci_t is not None else None))(
                st_prev, surp_prev, None, obs_t, ci_t
            )
            return (st_curr, surp_next), tuple(logs)

        (states_curr, surp_final), logs = jax.lax.scan(
            step, (states_prev, surprise_state), xs=(observations, control_inputs), length=run_length,
        )
        return (states_curr, surp_final, *logs)

    return eval_run


def make_train_run_adaptive(
    param_optim: optax.GradientTransformation,
    activity_optim: optax.GradientTransformation,
    n_infer_steps: int,
    run_length: int,
    *,
    z_threshold: float = 1.5,
    z_temp: float = 0.5,
    warmup_steps: int = 5,
    ewma_decay: float = 0.05,
):
    """Adaptive surprise-gated analogue of `runners.make_train_run`.

    Returns `train_run(model, param_opt_state, observations, *,
    states_prev=None, surprise_state=None, control_inputs=None, ...)` ->
    `(model, param_opt_state, surprise_final, states_curr, y_hat_before,
    y_hat_after, energy_before, energy_after, energy_trace, gates_hist)`.
    """
    @eqx.filter_jit
    def train_run(
        model: GraphModel,
        param_opt_state,
        observations: Mapping[str, Array],
        *,
        states_prev=None,
        surprise_state: Optional[SurpriseState] = None,
        control_inputs=None,
        return_layerwise: bool = False,
        init_direction: Optional[str] = None,
        before_init_dir: Optional[str] = None,
    ):
        B = _leading_size(observations, axis=1)
        if states_prev is None:
            states_prev = zero_states(model, B)
        if surprise_state is None:
            surprise_state = init_surprise_state(model, B)

        def step(carry, xs_t):
            m, p_state, surp_prev, st_prev = carry
            obs_t, ci_t = xs_t
            frame = _frame_adaptive(
                m, activity_optim, n_infer_steps, return_layerwise, with_grads=True,
                traced=False, init_direction=init_direction, before_init_dir=before_init_dir,
                z_threshold=z_threshold, z_temp=z_temp, warmup_steps=warmup_steps, ewma_decay=ewma_decay,
            )
            grads_b, surp_next, _, st_curr, *logs = jax.vmap(
                frame, in_axes=(0, 0, None, 0, 0 if ci_t is not None else None)
            )(st_prev, surp_prev, None, obs_t, ci_t)
            grads = jax.tree_util.tree_map(lambda g: jnp.mean(g, axis=0), grads_b)
            updates, p_state = param_optim.update(grads, p_state, m)
            m = eqx.apply_updates(m, updates).postprocess_params()
            return (m, p_state, surp_next, st_curr), tuple(logs)

        (model, param_opt_state, surp_final, states_curr), logs = jax.lax.scan(
            step, (model, param_opt_state, surprise_state, states_prev),
            xs=(observations, control_inputs), length=run_length,
        )
        return (model, param_opt_state, surp_final, states_curr, *logs)

    return train_run


def make_train_run_traced_adaptive(
    param_optim: optax.GradientTransformation,
    activity_optim: optax.GradientTransformation,
    n_infer_steps: int,
    run_length: int,
    *,
    z_threshold: float = 1.5,
    z_temp: float = 0.5,
    warmup_steps: int = 5,
    ewma_decay: float = 0.05,
):
    """Fused tPC-E eligibility-traced + adaptive surprise-gated DPC runner.

    Returns `train_run(model, param_opt_state, observations, *,
    states_prev=None, eligibility_state=None, surprise_state=None,
    control_inputs=None, ...)` ->
    `(model, param_opt_state, elig_final, surprise_final, states_curr,
    y_hat_before, y_hat_after, energy_before, energy_after, energy_trace, gates_hist)`.
    """
    @eqx.filter_jit
    def train_run(
        model: GraphModel,
        param_opt_state,
        observations: Mapping[str, Array],
        *,
        states_prev=None,
        eligibility_state: Optional[EligibilityTraces] = None,
        surprise_state: Optional[SurpriseState] = None,
        control_inputs=None,
        return_layerwise: bool = False,
        init_direction: Optional[str] = None,
        before_init_dir: Optional[str] = None,
    ):
        B = _leading_size(observations, axis=1)
        if states_prev is None:
            states_prev = zero_states(model, B)
        if eligibility_state is None:
            eligibility_state = zero_eligibility(model, B)
        if surprise_state is None:
            surprise_state = init_surprise_state(model, B)

        def step(carry, xs_t):
            m, p_state, elig_prev, surp_prev, st_prev = carry
            obs_t, ci_t = xs_t
            frame = _frame_adaptive(
                m, activity_optim, n_infer_steps, return_layerwise, with_grads=True,
                traced=True, init_direction=init_direction, before_init_dir=before_init_dir,
                z_threshold=z_threshold, z_temp=z_temp, warmup_steps=warmup_steps, ewma_decay=ewma_decay,
            )
            grads_b, surp_next, elig_next, st_curr, *logs = jax.vmap(
                frame, in_axes=(0, 0, 0, 0, 0 if ci_t is not None else None)
            )(st_prev, surp_prev, elig_prev, obs_t, ci_t)
            grads = jax.tree_util.tree_map(lambda g: jnp.mean(g, axis=0), grads_b)
            updates, p_state = param_optim.update(grads, p_state, m)
            m = eqx.apply_updates(m, updates).postprocess_params()
            return (m, p_state, elig_next, surp_next, st_curr), tuple(logs)

        (model, param_opt_state, elig_final, surp_final, states_curr), logs = jax.lax.scan(
            step, (model, param_opt_state, eligibility_state, surprise_state, states_prev),
            xs=(observations, control_inputs), length=run_length,
        )
        return (model, param_opt_state, elig_final, surp_final, states_curr, *logs)

    return train_run
