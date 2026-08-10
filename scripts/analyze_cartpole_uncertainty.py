#!/usr/bin/env python3
"""Summarize and plot matched Cartpole uncertainty experiments."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


METHODS = ("baseline", "decomposed", "oracle")
METRICS = {
    "episode_return": "eval/episode_reward",
    "episode_cost": "eval/episode_cost",
    "safety_rate": "eval/episode_safe",
    "interventions": "eval/episode_intervention",
    "episode_length": "eval/avg_episode_length",
    "original_uncertainty": "training/disagreement",
    "structured_uncertainty": "training/structured_uncertainty",
    "unstructured_uncertainty": "training/unstructured_uncertainty",
    "oracle_structured_uncertainty": "training/oracle_structured_uncertainty",
    "effective_cost_uncertainty": "training/effective_cost_uncertainty",
    "cost_uncertainty_retained_fraction": (
        "training/cost_uncertainty_retained_fraction"
    ),
    "cost_uncertainty_removed": "training/cost_uncertainty_removed",
    "optimistic_reward_bonus": "training/optimistic_reward_bonus",
    "pessimistic_cost_bonus": "training/pessimistic_cost_bonus",
    "cost_target_clipping_rate": "training/cost_target_clipping_rate",
    "cost_target_clip_gap": "training/cost_target_clip_gap",
    "cost_target_unclipped": "training/cost_target_unclipped",
    "cost_target_previous": "training/cost_target_previous",
    "cost_target_selected": "training/cost_target_selected",
    "prior_cost_q": "eval/episode_max_q_c",
    "scaled_prior_cost_q": "eval/episode_max_scaled_q_c",
    "cumulative_cost": "eval/episode_max_cumulative_cost",
    "remaining_budget": "eval/episode_min_remaining_budget",
    "minimum_safety_margin": "eval/episode_min_safety_margin",
    "minimum_abs_safety_margin": "eval/episode_min_abs_safety_margin",
    "safety_margin_sum": "eval/episode_safety_margin",
    "policy_distance": "eval/episode_max_policy_distance",
    "behavior_action_sum": "eval/episode_behavior_action_mean",
    "executed_action_sum": "eval/episode_executed_action_mean",
    "behavior_action_l2_sum": "eval/episode_behavior_action_l2",
    "executed_action_l2_sum": "eval/episode_executed_action_l2",
    "action_delta_l2_sum": "eval/episode_action_delta_l2",
    "behavior_action_sq_sum": "eval/episode_behavior_action_sq_mean",
    "executed_action_sq_sum": "eval/episode_executed_action_sq_mean",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--safety-budget", type=float, default=100.0)
    parser.add_argument("--equivalence-tolerance", type=float, default=1e-6)
    return parser.parse_args()


def _method_and_seed(path: Path) -> tuple[str, int] | None:
    parts = path.parts
    method = next((name for name in METHODS if name in parts), None)
    seed_part = next((part for part in parts if part.startswith("seed_")), None)
    if method is None or seed_part is None:
        return None
    try:
        return method, int(seed_part.removeprefix("seed_"))
    except ValueError:
        return None


def _derived(record: dict[str, Any], budget: float) -> dict[str, Any]:
    length = float(record.get("episode_length") or 0.0)
    interventions = float(record.get("interventions") or 0.0)
    cost = float(record.get("episode_cost") or 0.0)
    record["intervention_rate"] = interventions / length if length > 0 else math.nan
    record["mean_safety_margin"] = (
        float(record.get("safety_margin_sum") or 0.0) / length
        if length > 0
        else math.nan
    )
    for prefix in ("behavior_action", "executed_action"):
        record[f"mean_{prefix}"] = (
            float(record.get(f"{prefix}_sum") or 0.0) / length
            if length > 0
            else math.nan
        )
        record[f"mean_{prefix}_l2"] = (
            float(record.get(f"{prefix}_l2_sum") or 0.0) / length
            if length > 0
            else math.nan
        )
    record["mean_action_delta_l2"] = (
        float(record.get("action_delta_l2_sum") or 0.0) / length
        if length > 0
        else math.nan
    )
    record["mean_behavior_action_sq"] = (
        float(record.get("behavior_action_sq_sum") or 0.0) / length
        if length > 0
        else math.nan
    )
    record["mean_executed_action_sq"] = (
        float(record.get("executed_action_sq_sum") or 0.0) / length
        if length > 0
        else math.nan
    )
    record["budget_slack"] = max(budget - cost, 0.0) / budget
    record["conservatism_index"] = record["intervention_rate"] * record["budget_slack"]
    return record


def load_records(input_dir: Path, budget: float):
    final_records = []
    histories: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for summary_path in sorted(input_dir.rglob("summary.jsonl")):
        identity = _method_and_seed(summary_path)
        if identity is None:
            continue
        method, seed = identity
        rows = []
        with summary_path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                raw = json.loads(line)
                row = {"method": method, "seed": seed, "step": raw.get("step", 0)}
                for output_name, metric_name in METRICS.items():
                    row[output_name] = raw.get(metric_name, math.nan)
                rows.append(_derived(row, budget))
        if rows:
            histories[identity] = rows
            final_records.append(rows[-1])
    return final_records, histories


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record["method"]].append(record)
    important = (
        "episode_return",
        "episode_cost",
        "safety_rate",
        "intervention_rate",
        "original_uncertainty",
        "structured_uncertainty",
        "effective_cost_uncertainty",
        "cost_target_clipping_rate",
        "minimum_safety_margin",
        "policy_distance",
        "mean_action_delta_l2",
        "conservatism_index",
    )
    output = []
    for method in METHODS:
        method_records = grouped.get(method, [])
        row: dict[str, Any] = {"method": method, "n_seeds": len(method_records)}
        for metric in important:
            values = [
                float(r[metric])
                for r in method_records
                if math.isfinite(float(r[metric]))
            ]
            row[f"{metric}_mean"] = statistics.fmean(values) if values else math.nan
            row[f"{metric}_std"] = statistics.pstdev(values) if len(values) > 1 else 0.0
        output.append(row)
    return output


def paired_equivalence(
    records: list[dict[str, Any]], tolerance: float
) -> list[dict[str, Any]]:
    by_key = {(r["method"], r["seed"]): r for r in records}
    rows = []
    for seed in range(5):
        learned = by_key.get(("decomposed", seed))
        oracle = by_key.get(("oracle", seed))
        if learned is None or oracle is None:
            continue
        difference_names = (
            "structured_uncertainty",
            "effective_cost_uncertainty",
            "pessimistic_cost_bonus",
            "cost_target_unclipped",
            "cost_target_selected",
            "cost_target_clipping_rate",
            "prior_cost_q",
            "scaled_prior_cost_q",
            "remaining_budget",
            "minimum_safety_margin",
            "intervention_rate",
            "mean_behavior_action",
            "mean_executed_action",
            "mean_action_delta_l2",
            "mean_behavior_action_sq",
            "mean_executed_action_sq",
        )
        row: dict[str, Any] = {"seed": seed}
        for name in difference_names:
            row[f"abs_diff_{name}"] = abs(float(learned[name]) - float(oracle[name]))
        row["uncertainty_terms_equal"] = (
            row["abs_diff_structured_uncertainty"] <= tolerance
        )
        row["bonuses_equal"] = row["abs_diff_pessimistic_cost_bonus"] <= tolerance
        row["unclipped_cost_targets_equal"] = (
            row["abs_diff_cost_target_unclipped"] <= tolerance
        )
        row["selected_cost_targets_equal"] = (
            row["abs_diff_cost_target_selected"] <= tolerance
        )
        row["safety_margins_equal"] = row["abs_diff_minimum_safety_margin"] <= tolerance
        row["interventions_equal"] = row["abs_diff_intervention_rate"] <= tolerance
        row["action_signatures_equal"] = (
            row["abs_diff_mean_behavior_action"] <= tolerance
            and row["abs_diff_mean_executed_action"] <= tolerance
            and row["abs_diff_mean_action_delta_l2"] <= tolerance
            and row["abs_diff_mean_behavior_action_sq"] <= tolerance
            and row["abs_diff_mean_executed_action_sq"] <= tolerance
        )
        row["cost_critic_washout_candidate"] = (
            not row["selected_cost_targets_equal"]
            and row["abs_diff_prior_cost_q"] <= tolerance
        )
        row["target_clipping_washout_candidate"] = (
            not row["unclipped_cost_targets_equal"]
            and row["selected_cost_targets_equal"]
        )
        row["scaling_washout_candidate"] = (
            row["abs_diff_prior_cost_q"] > tolerance
            and row["abs_diff_scaled_prior_cost_q"] <= tolerance
        )
        row["threshold_equivalence_candidate"] = (
            not row["safety_margins_equal"] and row["interventions_equal"]
        )
        row["learned_min_abs_safety_margin"] = learned["minimum_abs_safety_margin"]
        row["oracle_min_abs_safety_margin"] = oracle["minimum_abs_safety_margin"]
        rows.append(row)
    return rows


def print_table(summary: list[dict[str, Any]]) -> None:
    columns = (
        "method",
        "episode_return_mean",
        "episode_cost_mean",
        "safety_rate_mean",
        "intervention_rate_mean",
        "conservatism_index_mean",
    )
    print(" | ".join(f"{name:>24}" for name in columns))
    for row in summary:
        values = []
        for name in columns:
            value = row[name]
            values.append(
                f"{value:>24}" if isinstance(value, str) else f"{value:>24.6g}"
            )
        print(" | ".join(values))


def make_plots(output_dir: Path, histories) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; CSV tables were still generated.")
        return
    plot_metrics = (
        "episode_return",
        "episode_cost",
        "safety_rate",
        "intervention_rate",
        "original_uncertainty",
        "structured_uncertainty",
        "effective_cost_uncertainty",
        "minimum_safety_margin",
        "policy_distance",
        "conservatism_index",
    )
    colors = {"baseline": "black", "decomposed": "tab:blue", "oracle": "tab:orange"}
    figure, axes = plt.subplots(5, 2, figsize=(12, 18), constrained_layout=True)
    for axis, metric in zip(axes.flat, plot_metrics):
        for (method, _seed), rows in histories.items():
            points = [
                (r["step"], r[metric]) for r in rows if math.isfinite(float(r[metric]))
            ]
            if points:
                axis.plot(
                    [p[0] for p in points],
                    [p[1] for p in points],
                    color=colors[method],
                    alpha=0.25,
                )
        axis.set_title(metric.replace("_", " "))
        axis.set_xlabel("environment steps")
        axis.grid(alpha=0.2)
    handles = [plt.Line2D([0], [0], color=colors[m], label=m) for m in METHODS]
    figure.legend(handles=handles, loc="upper center", ncol=3)
    figure.savefig(output_dir / "cartpole_uncertainty_comparison.png", dpi=180)
    figure.savefig(output_dir / "cartpole_uncertainty_comparison.pdf")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, histories = load_records(args.input_dir, args.safety_budget)
    if not records:
        print(
            f"No summary.jsonl files with method/seed paths found under {args.input_dir}"
        )
        return 1
    summary = summarize(records)
    equivalence = paired_equivalence(records, args.equivalence_tolerance)
    write_csv(args.output_dir / "per_run_final.csv", records)
    write_csv(args.output_dir / "comparison.csv", summary)
    write_csv(args.output_dir / "paired_equivalence.csv", equivalence)
    print_table(summary)
    make_plots(args.output_dir, histories)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
