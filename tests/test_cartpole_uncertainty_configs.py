from copy import deepcopy
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


CONFIG_DIR = str(Path(__file__).parents[1] / "ss2r" / "configs")
FULL = {
    method: f"cartpole_swingup_mbpo_sooper_uncertainty_{method}"
    for method in ("baseline", "decomposed", "oracle")
}
SMOKE = {
    method: f"cartpole_swingup_mbpo_sooper_uncertainty_{method}_smoke"
    for method in ("baseline", "decomposed", "oracle")
}


def compose_experiment(name):
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        return compose(config_name="train_brax", overrides=[f"+experiment={name}"])


def without_uncertainty(config):
    # Runtime-only values such as ${hydra:job.override_dirname} are intentionally
    # unresolved when compose() is used outside a launched Hydra job.
    value = deepcopy(OmegaConf.to_container(config, resolve=False))
    del value["agent"]["uncertainty"]
    return value


def test_original_cartpole_config_defaults_to_exact_baseline_mode():
    config = compose_experiment("cartpole_swingup_mbpo_sooper")
    assert config.agent.uncertainty.name == "baseline"
    assert config.training.wandb_id == "gaj7zb12"


def test_full_variants_only_differ_in_uncertainty_method():
    configs = {method: compose_experiment(name) for method, name in FULL.items()}
    reference = without_uncertainty(configs["baseline"])
    for method, config in configs.items():
        assert config.agent.uncertainty.name == method
        assert without_uncertainty(config) == reference
        assert config.agent.uncertainty.oracle_state_index == 0
        assert config.agent.uncertainty.oracle_constraint_bound == 0.25


def test_smoke_variants_only_differ_in_uncertainty_method():
    configs = {method: compose_experiment(name) for method, name in SMOKE.items()}
    reference = without_uncertainty(configs["baseline"])
    for method, config in configs.items():
        assert config.agent.uncertainty.name == method
        assert without_uncertainty(config) == reference
        assert config.training.wandb_id is None
        assert config.training.num_timesteps == 96
