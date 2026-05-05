from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_experiment(exp_dir: Path) -> dict:
    metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
    eval_df = pd.read_csv(exp_dir / "eval_history.csv")
    summary_df = pd.read_csv(exp_dir / "policy_episode_summary.csv")
    return {
        "name": exp_dir.name,
        "dir": exp_dir,
        "metrics": metrics,
        "eval_df": eval_df,
        "summary_df": summary_df,
    }


def build_summary_rows(experiments: list[dict]) -> pd.DataFrame:
    rows = []
    for exp in experiments:
        metrics = exp["metrics"]
        rows.append(
            {
                "experiment": exp["name"],
                "episodes": metrics["episodes"],
                "total_timesteps": metrics["total_timesteps"],
                "best_val_return": metrics["best_val_return"],
                "test_mean_return": metrics["test_mean_return"],
                "test_mean_cost_proxy": metrics["test_mean_cost_proxy"],
                "test_zero_mean_return": metrics["test_zero_mean_return"],
                "improvement_vs_zero": metrics["test_mean_return"] - metrics["test_zero_mean_return"],
            }
        )
    return pd.DataFrame(rows)


def plot_eval_curves(experiments: list[dict], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for exp in experiments:
        eval_df = exp["eval_df"]
        ppo_df = eval_df[eval_df["policy"].str.startswith("ppo")].copy()
        if ppo_df.empty:
            continue
        ax.plot(ppo_df["timesteps"], ppo_df["mean_return"], marker="o", label=exp["name"])
    ax.set_title("Validation Return Comparison")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Mean return")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "benchmark_eval_curves.png", dpi=160)
    plt.close(fig)


def plot_test_comparison(summary_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    axes[0].bar(summary_df["experiment"], summary_df["test_mean_return"], color="#0a7ea4")
    axes[0].bar(summary_df["experiment"], summary_df["test_zero_mean_return"], color="#c84c09", alpha=0.35)
    axes[0].set_title("Test Return vs Zero Baseline")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(summary_df["experiment"], summary_df["improvement_vs_zero"], color="#0b6e4f")
    axes[1].set_title("Improvement Over Zero")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(output_dir / "benchmark_test_comparison.png", dpi=160)
    plt.close(fig)


def plot_cost_comparison(summary_df: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(summary_df["experiment"], summary_df["test_mean_cost_proxy"], color="#5c2e91")
    ax.set_title("Test Cost Proxy Comparison")
    ax.set_ylabel("Cost proxy")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(output_dir / "benchmark_cost_comparison.png", dpi=160)
    plt.close(fig)


def collect_green_summary(experiments: list[dict]) -> pd.DataFrame:
    rows = []
    for exp in experiments:
        green_summary_path = exp["dir"] / "green_diagnostics" / "green_policy_summary.csv"
        if not green_summary_path.exists():
            continue
        green_df = pd.read_csv(green_summary_path)
        green_df["experiment"] = exp["name"]
        rows.append(green_df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_green_summary(green_df: pd.DataFrame, output_dir: Path) -> None:
    if green_df.empty:
        return
    pivot = green_df.pivot(index="experiment", columns="policy", values="mean_green_share")
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    pivot.plot(kind="bar", ax=ax, color=["#0a7ea4", "#c84c09"])
    ax.set_title("Mean Green Share Comparison")
    ax.set_ylabel("Green share")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "benchmark_green_share.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a benchmark report across PPO experiment outputs.")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["mode/ppo_outputs_green_longrun", "mode/ppo_outputs_green_300k"],
    )
    parser.add_argument("--output_dir", default="mode/benchmark_reports")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    experiments = [load_experiment(Path(exp_dir)) for exp_dir in args.experiments]
    summary_df = build_summary_rows(experiments)
    plot_eval_curves(experiments, output_dir)
    plot_test_comparison(summary_df, output_dir)
    plot_cost_comparison(summary_df, output_dir)
    summary_df.to_csv(output_dir / "benchmark_summary.csv", index=False)

    green_df = collect_green_summary(experiments)
    if not green_df.empty:
        plot_green_summary(green_df, output_dir)
        green_df.to_csv(output_dir / "benchmark_green_summary.csv", index=False)

    payload = {
        "experiments": args.experiments,
        "summary": summary_df.to_dict(orient="records"),
        "green_summary_available": not green_df.empty,
    }
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved_to={output_dir}")


if __name__ == "__main__":
    main()
