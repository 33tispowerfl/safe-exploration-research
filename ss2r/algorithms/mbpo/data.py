from typing import Sequence, Tuple

import jax
import jax.numpy as jnp
from brax import envs
from brax.training.types import Policy, PRNGKey, Transition


_POLICY_DIAGNOSTIC_KEYS = (
    "policy_distance",
    "safety_gap",
    "expected_total_cost",
    "cumulative_cost",
    "q_c",
    "scaled_q_c",
    "remaining_budget",
    "safety_margin",
    "abs_safety_margin",
    "behavior_action_mean",
    "executed_action_mean",
    "behavior_action_l2",
    "executed_action_l2",
    "action_delta_l2",
    "behavior_action_sq_mean",
    "executed_action_sq_mean",
)


def _copy_policy_diagnostics(state, policy_extras, intervention):
    if "intervention" not in state.info:
        return
    state.info["intervention"] = intervention
    for diagnostic_key in _POLICY_DIAGNOSTIC_KEYS:
        state.info[diagnostic_key] = policy_extras.get(
            diagnostic_key, jnp.zeros_like(state.reward)
        )


def safe_actor_step(
    env: envs.Env,
    env_state: envs.State,
    policy: Policy,
    key: PRNGKey,
    extra_fields: Sequence[str] = (),
) -> Tuple[envs.State, Transition]:
    """Collect data."""
    actions, policy_extras = policy(env_state.obs, key)
    intervention = policy_extras.get("intervention", jnp.zeros_like(env_state.reward))
    # Evaluation wrappers aggregate nstate.info inside env.step.  Put current
    # action diagnostics on the input state first, then retain them on nstate.
    _copy_policy_diagnostics(env_state, policy_extras, intervention)
    nstate = env.step(env_state, actions)
    state_extras = {x: nstate.info[x] for x in extra_fields}
    _copy_policy_diagnostics(nstate, policy_extras, intervention)
    return nstate, Transition(  # pytype: disable=wrong-arg-types  # jax-ndarray
        observation=env_state.obs,
        action=actions,
        reward=nstate.reward,
        discount=1 - nstate.done,
        next_observation=nstate.obs,
        extras={"policy_extras": policy_extras, "state_extras": state_extras},
    )


def generate_safe_unroll(
    env: envs.Env,
    env_state: envs.State,
    policy: Policy,
    key: PRNGKey,
    unroll_length: int,
    extra_fields: Sequence[str] = (),
) -> Tuple[envs.State, Transition]:
    """Collect trajectories of given unroll_length."""

    def f(carry, unused_t):
        state, current_key = carry
        current_key, next_key = jax.random.split(current_key)

        nstate, transition = safe_actor_step(
            env, state, policy, current_key, extra_fields=extra_fields
        )
        return (nstate, next_key), transition

    (final_state, _), data = jax.lax.scan(f, (env_state, key), (), length=unroll_length)
    return final_state, data
