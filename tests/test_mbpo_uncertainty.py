import importlib.util
from pathlib import Path

import jax.numpy as jnp
import pytest


MODULE_PATH = (
    Path(__file__).parents[1] / "ss2r" / "algorithms" / "mbpo" / "uncertainty.py"
)
SPEC = importlib.util.spec_from_file_location("mbpo_uncertainty", MODULE_PATH)
uncertainty = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(uncertainty)


def predictions():
    return jnp.asarray(
        [
            [[-0.30, 0.0, 1.0], [0.10, 0.5, -1.0]],
            [[-0.10, 0.5, 0.0], [0.20, 0.0, 0.0]],
            [[0.20, 1.0, -1.0], [0.30, -0.5, 1.0]],
        ],
        dtype=jnp.float32,
    )


def base_config(name="baseline"):
    return {
        "name": name,
        "projection_epsilon": 1e-8,
        "oracle_state_index": 0,
        "oracle_constraint_bound": 0.25,
    }


def test_baseline_preserves_original_disagreement_exactly():
    next_predictions = predictions()
    cost_predictions = jnp.asarray(
        [[0.0, 0.0], [0.1, 0.0], [1.0, 0.0]], dtype=jnp.float32
    )
    expected = next_predictions.std(axis=0).mean(-1)
    reward_uncertainty, cost_uncertainty, metrics = uncertainty.select_uncertainty(
        next_predictions, cost_predictions, base_config("baseline")
    )
    assert jnp.array_equal(metrics["disagreement"], expected)
    assert jnp.array_equal(reward_uncertainty, expected)
    assert jnp.array_equal(cost_uncertainty, expected)


@pytest.mark.parametrize("method", ["baseline", "decomposed", "oracle"])
def test_components_sum_to_original(method):
    next_predictions = predictions()
    cost_predictions = jnp.asarray(
        [[0.0, 0.0], [0.1, 0.5], [1.0, 1.0]], dtype=jnp.float32
    )
    _, _, metrics = uncertainty.select_uncertainty(
        next_predictions, cost_predictions, base_config(method)
    )
    assert jnp.allclose(
        metrics["structured_uncertainty"] + metrics["unstructured_uncertainty"],
        metrics["disagreement"],
    )
    assert jnp.all(metrics["structured_uncertainty"] >= 0.0)
    assert jnp.all(metrics["unstructured_uncertainty"] >= 0.0)


def test_decomposed_cost_uses_only_learned_structured_component():
    next_predictions = predictions()
    cost_predictions = jnp.asarray(
        [[0.0, 0.0], [0.1, 0.5], [1.0, 1.0]], dtype=jnp.float32
    )
    reward_uncertainty, cost_uncertainty, metrics = uncertainty.select_uncertainty(
        next_predictions, cost_predictions, base_config("decomposed")
    )
    assert jnp.array_equal(reward_uncertainty, metrics["disagreement"])
    assert jnp.array_equal(cost_uncertainty, metrics["structured_uncertainty"])
    assert jnp.all(cost_uncertainty <= metrics["disagreement"])


def test_zero_cost_disagreement_is_entirely_unstructured():
    next_predictions = predictions()
    cost_predictions = jnp.zeros((3, 2), dtype=jnp.float32)
    _, cost_uncertainty, metrics = uncertainty.select_uncertainty(
        next_predictions, cost_predictions, base_config("decomposed")
    )
    assert jnp.array_equal(cost_uncertainty, jnp.zeros_like(cost_uncertainty))
    assert jnp.array_equal(metrics["unstructured_uncertainty"], metrics["disagreement"])


def test_learned_and_oracle_can_be_identical():
    next_predictions = predictions()
    oracle_score = jnp.abs(next_predictions[..., 0]) - 0.25
    _, learned_cost, learned_metrics = uncertainty.select_uncertainty(
        next_predictions, oracle_score, base_config("decomposed")
    )
    _, oracle_cost, oracle_metrics = uncertainty.select_uncertainty(
        next_predictions, oracle_score, base_config("oracle")
    )
    assert jnp.allclose(learned_cost, oracle_cost)
    assert jnp.allclose(
        learned_metrics["learned_structured_uncertainty"],
        oracle_metrics["oracle_structured_uncertainty"],
    )


def test_oracle_requires_constraint_geometry():
    config = base_config("oracle")
    config["oracle_state_index"] = None
    with pytest.raises(ValueError, match="Oracle uncertainty requires"):
        uncertainty.select_uncertainty(
            predictions(), jnp.zeros((3, 2), dtype=jnp.float32), config
        )
