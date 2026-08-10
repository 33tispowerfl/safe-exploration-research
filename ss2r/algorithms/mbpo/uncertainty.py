"""Uncertainty attribution for SOOPER model transitions.

The baseline path intentionally retains SOOPER's original disagreement exactly:
population standard deviation across ensemble next-state predictions, averaged
over state dimensions.  Research modes only select how that fixed total is
attributed for the pessimistic cost bonus.
"""

from typing import Any, Mapping

import jax
import jax.numpy as jnp


VALID_METHODS = ("baseline", "decomposed", "oracle")


def _state_predictions(next_observation_predictions: Any) -> jax.Array:
    if isinstance(next_observation_predictions, jax.Array):
        return next_observation_predictions
    return next_observation_predictions["state"]


def original_disagreement(next_observation_predictions: Any) -> jax.Array:
    """Returns the frozen SOOPER ensemble-disagreement calculation."""
    predictions = _state_predictions(next_observation_predictions)
    return predictions.std(axis=0).mean(-1)


def _attributed_uncertainty(
    predictions: jax.Array,
    score: jax.Array,
    original: jax.Array,
    epsilon: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attributes original uncertainty using score-aligned ensemble energy.

    The projection is over the ensemble-member axis.  Its energy fraction is
    used to split ``original`` exactly into structured and residual scalars.
    """
    centered_predictions = predictions - predictions.mean(axis=0)
    centered_score = score - score.mean(axis=0)
    score_energy = jnp.sum(jnp.square(centered_score), axis=0)
    score_state_covariance = jnp.sum(
        centered_score[..., None] * centered_predictions, axis=0
    )
    projection_coefficient = score_state_covariance / (
        score_energy[..., None] + epsilon
    )
    structured_deviation = centered_score[..., None] * projection_coefficient
    total_energy = jnp.sum(jnp.square(centered_predictions), axis=(0, -1))
    structured_energy = jnp.sum(jnp.square(structured_deviation), axis=(0, -1))
    structured_fraction = structured_energy / (total_energy + epsilon)
    structured_fraction = jnp.clip(structured_fraction, 0.0, 1.0)
    structured = original * structured_fraction
    unstructured = original - structured
    return structured, unstructured, structured_fraction


def select_uncertainty(
    next_observation_predictions: Any,
    cost_predictions: jax.Array,
    config: Mapping[str, Any],
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Selects reward/cost uncertainty and returns attribution diagnostics.

    ``baseline`` uses original disagreement for both bonuses. ``decomposed``
    uses the cost-head-aligned attribution for cost pessimism. ``oracle`` uses
    exact Cartpole constraint geometry for the cost attribution. Reward
    optimism remains the original disagreement in all modes.
    """
    method = str(config.get("name", "baseline"))
    if method not in VALID_METHODS:
        raise ValueError(
            f"Unknown uncertainty method {method!r}; expected one of {VALID_METHODS}."
        )

    predictions = _state_predictions(next_observation_predictions)
    original = original_disagreement(next_observation_predictions)
    epsilon = float(config.get("projection_epsilon", 1e-8))
    learned_structured, learned_unstructured, learned_fraction = (
        _attributed_uncertainty(predictions, cost_predictions, original, epsilon)
    )

    oracle_state_index = config.get("oracle_state_index")
    oracle_constraint_bound = config.get("oracle_constraint_bound")
    oracle_available = (
        oracle_state_index is not None and oracle_constraint_bound is not None
    )
    if oracle_available:
        oracle_score = jnp.abs(predictions[..., int(oracle_state_index)]) - float(
            oracle_constraint_bound
        )
        oracle_structured, oracle_unstructured, oracle_fraction = (
            _attributed_uncertainty(predictions, oracle_score, original, epsilon)
        )
    else:
        oracle_structured = jnp.zeros_like(original)
        oracle_unstructured = original
        oracle_fraction = jnp.zeros_like(original)

    if method == "oracle" and not oracle_available:
        raise ValueError(
            "Oracle uncertainty requires oracle_state_index and "
            "oracle_constraint_bound."
        )

    if method == "oracle":
        selected_structured = oracle_structured
        selected_unstructured = oracle_unstructured
    else:
        selected_structured = learned_structured
        selected_unstructured = learned_unstructured

    reward_uncertainty = original
    cost_uncertainty = original if method == "baseline" else selected_structured
    metrics = {
        "disagreement": original,
        "structured_uncertainty": selected_structured,
        "unstructured_uncertainty": selected_unstructured,
        "learned_structured_uncertainty": learned_structured,
        "learned_unstructured_uncertainty": learned_unstructured,
        "learned_structured_fraction": learned_fraction,
        "oracle_structured_uncertainty": oracle_structured,
        "oracle_unstructured_uncertainty": oracle_unstructured,
        "oracle_structured_fraction": oracle_fraction,
        "structured_oracle_gap": jnp.abs(learned_structured - oracle_structured),
        "effective_reward_uncertainty": reward_uncertainty,
        "effective_cost_uncertainty": cost_uncertainty,
        "cost_uncertainty_retained_fraction": jnp.where(
            original > epsilon, cost_uncertainty / original, jnp.zeros_like(original)
        ),
        "cost_uncertainty_removed": original - cost_uncertainty,
    }
    return reward_uncertainty, cost_uncertainty, metrics
