import jax
import jax.numpy as jnp
from brax.envs.base import Env, State

from ss2r.algorithms.mbpo.data import safe_actor_step
from ss2r.rl.evaluation import InterventionConstraintEvalWrapper


class _DiagnosticEnv(Env):
    def reset(self, rng):
        del rng
        return State(
            pipeline_state=None,
            obs=jnp.zeros((1,)),
            reward=jnp.array(0.0),
            done=jnp.array(0.0),
            metrics={},
            info={"cost": jnp.array(0.0), "steps": jnp.array(0.0)},
        )

    def step(self, state, action):
        del action
        info = dict(state.info)
        info["cost"] = jnp.array(0.0)
        info["steps"] += 1
        return State(
            pipeline_state=None,
            obs=state.obs,
            reward=jnp.array(1.0),
            done=jnp.array(0.0),
            metrics={},
            info=info,
        )

    @property
    def observation_size(self):
        return 1

    @property
    def action_size(self):
        return 1

    @property
    def backend(self):
        return "diagnostic"


def _policy(observation, key):
    del observation, key
    zero = jnp.array(0.0)
    return jnp.zeros((1,)), {
        "intervention": zero,
        "policy_distance": zero,
        "safety_gap": zero,
        "expected_total_cost": zero,
        "cumulative_cost": zero,
        "q_c": zero,
        "scaled_q_c": zero,
        "remaining_budget": jnp.array(10.0),
        "safety_margin": jnp.array(5.0),
        "abs_safety_margin": jnp.array(5.0),
        "behavior_action_mean": zero,
        "executed_action_mean": zero,
        "behavior_action_l2": zero,
        "executed_action_l2": zero,
        "action_delta_l2": zero,
        "behavior_action_sq_mean": zero,
        "executed_action_sq_mean": zero,
    }


def test_current_action_diagnostics_are_aggregated_without_one_step_lag():
    env = InterventionConstraintEvalWrapper(_DiagnosticEnv())
    state = env.reset(jax.random.PRNGKey(0))
    state, _ = safe_actor_step(env, state, _policy, jax.random.PRNGKey(1))
    metrics = state.info["eval_metrics"].episode_metrics

    assert metrics["safety_margin"] == 5.0
    assert metrics["min_safety_margin"] == 5.0
    assert metrics["min_abs_safety_margin"] == 5.0
    assert metrics["min_remaining_budget"] == 10.0
