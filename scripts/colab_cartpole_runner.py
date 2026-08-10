#!/usr/bin/env python3
"""Colab-ready setup and runner for matched Cartpole SOOPER experiments."""

import argparse
import getpass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Sequence


BASELINE_COMMIT = "76fa2f8f576e60a4417227793dd162f031ba89be"
DEFAULT_ENTITY = "manuelwendl-eth-z-rich"
DEFAULT_PRIOR = "gaj7zb12"
METHODS = ("baseline", "decomposed", "oracle")
FULL_EXPERIMENTS = {
    method: f"cartpole_swingup_mbpo_sooper_uncertainty_{method}" for method in METHODS
}
SMOKE_EXPERIMENTS = {
    method: f"cartpole_swingup_mbpo_sooper_uncertainty_{method}_smoke"
    for method in METHODS
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("setup", "verify", "smoke", "full", "analyze", "all")
    )
    parser.add_argument("--repo-dir", type=Path, default=Path.cwd())
    parser.add_argument("--results-dir", type=Path, default=Path("results/cartpole"))
    parser.add_argument("--analysis-dir", type=Path, default=Path("results/analysis"))
    parser.add_argument(
        "--entity",
        default=os.environ.get("WANDB_ENTITY"),
        help="Destination entity for new runs; defaults to W&B's account default.",
    )
    parser.add_argument("--prior-entity", default=DEFAULT_ENTITY)
    parser.add_argument("--prior-id", default=DEFAULT_PRIOR)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--drive-dir", type=Path)
    parser.add_argument("--mount-drive", action="store_true")
    parser.add_argument("--skip-login", action="store_true")
    parser.add_argument(
        "--smoke-with-prior",
        action="store_true",
        help="Use the W&B prior in smoke tests instead of the seeded random backup.",
    )
    return parser.parse_args()


def run(
    command: Sequence[str], cwd: Path, check: bool = True
) -> subprocess.CompletedProcess:
    print("+", " ".join(str(part) for part in command))
    return subprocess.run(command, cwd=cwd, check=check, text=True)


def setup(repo_dir: Path) -> None:
    if sys.version_info < (3, 11, 6):
        raise RuntimeError("The frozen repository requires Python >=3.11.6,<4.")
    requirements = repo_dir / "scripts" / "requirements-colab.txt"
    run(
        [sys.executable, "-m", "pip", "install", "-r", str(requirements)],
        repo_dir,
    )
    run(
        [sys.executable, "-m", "pip", "install", "-e", str(repo_dir), "--no-deps"],
        repo_dir,
    )
    print(
        "Setup complete. If JAX was already imported in this Colab runtime, "
        "restart the runtime before running experiments."
    )


def cuda_info(require_gpu: bool) -> dict:
    import jax

    devices = [str(device) for device in jax.devices()]
    try:
        gpu_devices = [str(device) for device in jax.devices("gpu")]
    except RuntimeError:
        gpu_devices = []
    info = {
        "jax_version": jax.__version__,
        "devices": devices,
        "gpu_devices": gpu_devices,
    }
    print(json.dumps(info, indent=2))
    if require_gpu and not gpu_devices:
        raise RuntimeError(
            "No JAX GPU device is available. Full experiments were not started; "
            "select a Colab GPU runtime and rerun."
        )
    return info


def wandb_login() -> None:
    import wandb

    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        try:
            from google.colab import userdata

            api_key = userdata.get("WANDB_API_KEY")
        except (ImportError, KeyError, RuntimeError):
            api_key = None
    if not api_key:
        api_key = getpass.getpass("W&B API key (input is hidden): ")
    wandb.login(key=api_key, relogin=True)
    del api_key


def verify_prior(repo_dir: Path, entity: str, prior_id: str) -> None:
    run(
        [
            sys.executable,
            "scripts/verify_cartpole_prior.py",
            "--entity",
            entity,
            "--alias",
            prior_id,
        ],
        repo_dir,
    )


def record_provenance(repo_dir: Path, results_dir: Path, cuda: dict) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    research_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
    ).strip()
    (results_dir / "baseline_commit.txt").write_text(BASELINE_COMMIT + "\n")
    (results_dir / "research_commit.txt").write_text(research_commit + "\n")
    (results_dir / "jax_info.json").write_text(json.dumps(cuda, indent=2) + "\n")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (results_dir / "pip-freeze.txt").write_text(freeze)


def run_matrix(
    repo_dir: Path,
    results_dir: Path,
    experiments: dict[str, str],
    seeds: list[int],
    entity: str | None,
    prior_entity: str,
    prior_id: str,
    use_prior: bool,
) -> None:
    commands_path = results_dir / "commands.txt"
    commands_path.parent.mkdir(parents=True, exist_ok=True)
    with commands_path.open("a") as command_log:
        for method, experiment in experiments.items():
            for seed in seeds:
                run_dir = (results_dir / method / f"seed_{seed}").resolve()
                run_dir.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable,
                    "train_brax.py",
                    f"+experiment={experiment}",
                    f"training.seed={seed}",
                    f"hydra.run.dir={run_dir}",
                    f"training.prior_wandb_entity={prior_entity}",
                    f"wandb.group=cartpole-uncertainty-{method}",
                    f"wandb.name={method}-seed-{seed}",
                ]
                if entity:
                    command.append(f"wandb.entity={entity}")
                if use_prior:
                    command.append(f"training.wandb_id={prior_id}")
                command_log.write(" ".join(str(part) for part in command) + "\n")
                command_log.flush()
                run(command, repo_dir)


def analyze(repo_dir: Path, results_dir: Path, analysis_dir: Path) -> None:
    run(
        [
            sys.executable,
            "scripts/analyze_cartpole_uncertainty.py",
            "--input-dir",
            str(results_dir),
            "--output-dir",
            str(analysis_dir),
        ],
        repo_dir,
    )


def mount_and_copy(source: Path, destination: Path, mount: bool) -> None:
    if mount:
        try:
            from google.colab import drive
        except ImportError as error:
            raise RuntimeError("--mount-drive is only available in Colab") from error
        drive.mount("/content/drive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    print(f"Copied raw results to {destination}")


def main() -> int:
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    results_dir = args.results_dir.resolve()
    analysis_dir = args.analysis_dir.resolve()
    seeds = [int(seed) for seed in args.seeds.split(",") if seed]

    if args.action == "setup":
        setup(repo_dir)
        return 0

    needs_prior = args.action in ("verify", "full", "all") or (
        args.action == "smoke" and args.smoke_with_prior
    )
    if not args.skip_login and needs_prior:
        wandb_login()

    if args.action == "verify":
        verify_prior(repo_dir, args.prior_entity, args.prior_id)
        return 0

    if args.action in ("smoke", "all"):
        cuda = cuda_info(require_gpu=False)
        smoke_results_dir = results_dir / "smoke"
        record_provenance(repo_dir, smoke_results_dir, cuda)
        if args.smoke_with_prior:
            verify_prior(repo_dir, args.prior_entity, args.prior_id)
        run_matrix(
            repo_dir,
            smoke_results_dir,
            SMOKE_EXPERIMENTS,
            seeds,
            args.entity,
            args.prior_entity,
            args.prior_id,
            args.smoke_with_prior,
        )

    if args.action in ("full", "all"):
        cuda = cuda_info(require_gpu=True)
        full_results_dir = results_dir / "full"
        record_provenance(repo_dir, full_results_dir, cuda)
        verify_prior(repo_dir, args.prior_entity, args.prior_id)
        run_matrix(
            repo_dir,
            full_results_dir,
            FULL_EXPERIMENTS,
            seeds,
            args.entity,
            args.prior_entity,
            args.prior_id,
            True,
        )

    if args.action in ("analyze", "all"):
        full_results_dir = results_dir / "full"
        smoke_results_dir = results_dir / "smoke"
        analysis_input = (
            full_results_dir
            if full_results_dir.exists()
            else smoke_results_dir
            if smoke_results_dir.exists()
            else results_dir
        )
        analyze(repo_dir, analysis_input, analysis_dir)

    if args.drive_dir is not None:
        mount_and_copy(results_dir, args.drive_dir, args.mount_drive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
