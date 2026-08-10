#!/usr/bin/env python3
"""Verify or download the frozen Cartpole SOOPER prior from W&B."""

import argparse
import json
from pathlib import Path


DEFAULT_ENTITY = "manuelwendl-eth-z-rich"
DEFAULT_PROJECT = "ss2r"
DEFAULT_ALIAS = "gaj7zb12"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity", default=DEFAULT_ENTITY)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--alias", default=DEFAULT_ALIAS)
    parser.add_argument("--download-dir", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import wandb
    except ImportError:
        print("Install the repository W&B dependency before running this command.")
        return 2

    artifact_reference = f"{args.project}/checkpoint:{args.alias}"
    try:
        api = wandb.Api(overrides={"entity": args.entity})
        artifact = api.artifact(artifact_reference)
    except Exception as error:  # W&B uses several exception subclasses by version.
        print(
            json.dumps(
                {
                    "accessible": False,
                    "entity": args.entity,
                    "project": args.project,
                    "artifact": artifact_reference,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
                indent=2,
            )
        )
        return 1

    result = {
        "accessible": True,
        "entity": args.entity,
        "project": args.project,
        "artifact": artifact_reference,
        "qualified_name": getattr(artifact, "qualified_name", None),
        "version": getattr(artifact, "version", None),
        "digest": getattr(artifact, "digest", None),
        "size": getattr(artifact, "size", None),
    }
    if args.download_dir is not None:
        args.download_dir.mkdir(parents=True, exist_ok=True)
        result["download_path"] = artifact.download(root=str(args.download_dir))
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
