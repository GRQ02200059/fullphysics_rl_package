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


def save_summary(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_policy_episode(trace_df: pd.DataFrame, output_dir: Path, episode_id: int) -> None:
    frame = trace_df[trace_df["episode_id"] == episode_id].copy()
    if frame.empty:
        return
    fig, axes = plt.subplots(4, 1, figsize=(11.5, 10), sharex=True)
    for policy_name, policy_frame in frame.groupby("policy"):
        axes[0].plot(policy_frame["t"], policy_frame["green_share"], label=policy_name)
        axes[1].plot(policy_frame["t"], policy_frame["co2_grid_import"], label=policy_name)
        axes[2].plot(policy_frame["t"], policy_frame["P_buy"], label=policy_name)
        axes[3].plot(policy_frame["t"], policy_frame["elec_cost"], label=policy_name)

    axes[0].set_title(f"Green Diagnostics | Episode {episode_id}")
    axes[0].set_ylabel("Green share")
    axes[1].set_ylabel("Grid CO2")
    axes[2].set_ylabel("P_buy")
    axes[3].set_ylabel("Elec cost")
    axes[3].set_xlabel("Hour")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "green_diagnostic_episode.png", dpi=160)
    plt.close(fig)


def plot_policy_summary(trace_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    summary = (
        trace_df.groupby("policy", as_index=False)
        .agg(
            mean_green_share=("green_share", "mean"),
            total_grid_co2=("co2_grid_import", "sum"),
            total_p_buy=("P_buy", "sum"),
            total_elec_cost=("elec_cost", "sum"),
            total_green_penalty=("green_penalty", "sum"),
        )
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    metrics = [
        ("mean_green_share", "Mean Green Share", "#0a7ea4"),
        ("total_grid_co2", "Total Grid CO2", "#c84c09"),
        ("total_p_buy", "Total P_buy", "#5c2e91"),
        ("total_elec_cost", "Total Elec Cost", "#0b6e4f"),
    ]
    for ax, (column, title, color) in zip(axes.flat, metrics):
        ax.bar(summary["policy"], summary[column], color=color)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "green_policy_summary.png", dpi=160)
    plt.close(fig)
    return summary


def plot_eval_curve(eval_df: pd.DataFrame, output_dir: Path) -> None:
    ppo_df = eval_df[eval_df["policy"].str.startswith("ppo")].copy()
    if ppo_df.empty:
        return
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    ax.plot(ppo_df["timesteps"], ppo_df["mean_return"], marker="o", color="#0a7ea4", label="ppo_val")
    ax.set_title("Validation Return Under Green Constraint")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Mean return")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "green_eval_curve.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate green-energy diagnostics from PPO training outputs.")
    parser.add_argument("--input_dir", default="mode/ppo_outputs_green_longrun")
    parser.add_argument("--output_dir", default="")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / "green_diagnostics"
    ensure_dir(output_dir)

    trace_df = pd.read_csv(input_dir / "policy_rollout_traces.csv")
    eval_df = pd.read_csv(input_dir / "eval_history.csv")
    metrics = json.loads((input_dir / "metrics.json").read_text(encoding="utf-8"))

    episode_id = int(trace_df["episode_id"].min())
    plot_policy_episode(trace_df, output_dir, episode_id)
    summary_df = plot_policy_summary(trace_df, output_dir)
    plot_eval_curve(eval_df, output_dir)
    summary_df.to_csv(output_dir / "green_policy_summary.csv", index=False)

    payload = {
        "input_dir": str(input_dir),
        "episode_id": episode_id,
        "metrics": metrics,
        "policy_summary": summary_df.to_dict(orient="records"),
    }
    save_summary(output_dir / "green_diagnostic_summary.json", payload)
    print(f"saved_to={output_dir}")


if __name__ == "__main__":
    main()
