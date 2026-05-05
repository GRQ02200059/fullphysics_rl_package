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


def episode_comparison(summary_df: pd.DataFrame) -> pd.DataFrame:
    ppo = summary_df[summary_df["policy"] == "ppo_test"].copy()
    zero = summary_df[summary_df["policy"] == "zero"].copy()
    merged = ppo.merge(
        zero,
        on=["episode_id", "split", "steps"],
        suffixes=("_ppo", "_zero"),
    )
    merged["return_improvement"] = merged["return_ppo"] - merged["return_zero"]
    merged["cost_improvement"] = merged["cost_proxy_zero"] - merged["cost_proxy_ppo"]
    return merged.sort_values("return_improvement", ascending=False).reset_index(drop=True)


def choose_representative_episodes(compare_df: pd.DataFrame) -> list[int]:
    if compare_df.empty:
        return []
    best_episode = int(compare_df.iloc[0]["episode_id"])
    worst_episode = int(compare_df.iloc[-1]["episode_id"])
    median_episode = int(compare_df.iloc[len(compare_df) // 2]["episode_id"])
    episode_ids = []
    for episode_id in [best_episode, median_episode, worst_episode]:
        if episode_id not in episode_ids:
            episode_ids.append(episode_id)
    return episode_ids


def aggregate_trace_metrics(trace_df: pd.DataFrame) -> pd.DataFrame:
    return (
        trace_df.groupby(["policy", "episode_id"], as_index=False)
        .agg(
            mean_green_share=("green_share", "mean"),
            total_grid_co2=("co2_grid_import", "sum"),
            total_p_buy=("P_buy", "sum"),
            total_green_penalty=("green_penalty", "sum"),
            total_elec_cost=("elec_cost", "sum"),
        )
    )


def plot_episode_detail(
    scenario_df: pd.DataFrame,
    trace_df: pd.DataFrame,
    episode_id: int,
    output_dir: Path,
) -> None:
    scenario = scenario_df[scenario_df["episode_id"] == episode_id].copy().sort_values("hour")
    trace = trace_df[trace_df["episode_id"] == episode_id].copy().sort_values(["policy", "t"])
    if scenario.empty or trace.empty:
        return

    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    axes[0].plot(scenario["hour"], scenario["price_buy"], label="price_buy", color="#0a7ea4")
    if "price_green" in scenario.columns:
        axes[0].plot(scenario["hour"], scenario["price_green"], label="price_green", color="#0b6e4f")
    axes[0].plot(scenario["hour"], scenario["P_re"], label="P_re", color="#c84c09")
    axes[0].set_ylabel("Price / RE")
    axes[0].set_title(f"Episode {episode_id} Scenario and Policy Response")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, ncol=3)

    for policy_name, frame in trace.groupby("policy"):
        axes[1].plot(frame["t"], frame["P_buy"], label=f"{policy_name}:P_buy")
        axes[1].plot(frame["t"], frame["P_green_use"], linestyle="--", label=f"{policy_name}:P_green_use")
        axes[2].plot(frame["t"], frame["green_share"], label=f"{policy_name}:green_share")
        axes[2].plot(frame["t"], frame["co2_grid_import"], linestyle="--", label=f"{policy_name}:grid_co2")
        axes[3].plot(frame["t"], frame["action_load_flex"], label=f"{policy_name}:load_flex")
        axes[3].plot(frame["t"], frame["action_green_buy_ratio"], linestyle="--", label=f"{policy_name}:green_buy_ratio")

    axes[1].set_ylabel("Power")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, ncol=2)
    axes[2].set_ylabel("Green / CO2")
    axes[2].grid(alpha=0.25)
    axes[2].legend(frameon=False, ncol=2)
    axes[3].set_ylabel("Action")
    axes[3].set_xlabel("Hour")
    axes[3].grid(alpha=0.25)
    axes[3].legend(frameon=False, ncol=2)

    fig.tight_layout()
    fig.savefig(output_dir / f"episode_{episode_id}_detail.png", dpi=160)
    plt.close(fig)


def plot_episode_improvements(compare_df: pd.DataFrame, output_dir: Path) -> None:
    if compare_df.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].bar(compare_df["episode_id"].astype(str), compare_df["return_improvement"], color="#0a7ea4")
    axes[0].set_title("Per-Episode Return Improvement vs Zero")
    axes[0].set_ylabel("Return improvement")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(compare_df["episode_id"].astype(str), compare_df["cost_improvement"], color="#0b6e4f")
    axes[1].set_title("Per-Episode Cost Improvement vs Zero")
    axes[1].set_ylabel("Cost improvement")
    axes[1].set_xlabel("Episode ID")
    axes[1].grid(axis="y", alpha=0.25)
    plt.xticks(rotation=60)

    fig.tight_layout()
    fig.savefig(output_dir / "episode_improvement_comparison.png", dpi=160)
    plt.close(fig)


def write_markdown_report(
    output_dir: Path,
    compare_df: pd.DataFrame,
    aggregate_df: pd.DataFrame,
    selected_episodes: list[int],
) -> None:
    lines = ["# PPO Policy Behavior Report", ""]
    if compare_df.empty:
        lines.append("No comparison data available.")
    else:
        best = compare_df.iloc[0]
        worst = compare_df.iloc[-1]
        median = compare_df.iloc[len(compare_df) // 2]
        lines.extend(
            [
                "## Summary",
                "",
                f"- Best improvement episode: `{int(best['episode_id'])}` with return gain `{best['return_improvement']:.2f}`.",
                f"- Median improvement episode: `{int(median['episode_id'])}` with return gain `{median['return_improvement']:.2f}`.",
                f"- Weakest improvement episode: `{int(worst['episode_id'])}` with return gain `{worst['return_improvement']:.2f}`.",
                "",
                "## Representative Episodes",
                "",
            ]
        )
        for episode_id in selected_episodes:
            frame = aggregate_df[aggregate_df["episode_id"] == episode_id].copy()
            ppo_row = frame[frame["policy"] == "ppo_test"].iloc[0]
            zero_row = frame[frame["policy"] == "zero"].iloc[0]
            lines.extend(
                [
                    f"### Episode {episode_id}",
                    "",
                    f"- PPO mean green share: `{ppo_row['mean_green_share']:.3f}`; zero: `{zero_row['mean_green_share']:.3f}`.",
                    f"- PPO total grid CO2: `{ppo_row['total_grid_co2']:.2f}`; zero: `{zero_row['total_grid_co2']:.2f}`.",
                    f"- PPO total P_buy: `{ppo_row['total_p_buy']:.2f}`; zero: `{zero_row['total_p_buy']:.2f}`.",
                    "",
                ]
            )
    (output_dir / "policy_behavior_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an episode-level PPO behavior report.")
    parser.add_argument("--input_dir", default="mode/ppo_outputs_green_300k")
    parser.add_argument("--output_dir", default="")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / "policy_behavior_report"
    ensure_dir(output_dir)

    summary_df = pd.read_csv(input_dir / "policy_episode_summary.csv")
    trace_df = pd.read_csv(input_dir / "policy_rollout_traces.csv")
    scenario_df = pd.read_csv(input_dir / "datasets" / "rl_scenarios.csv")

    compare_df = episode_comparison(summary_df)
    aggregate_df = aggregate_trace_metrics(trace_df)
    selected_episodes = choose_representative_episodes(compare_df)

    compare_df.to_csv(output_dir / "episode_comparison.csv", index=False)
    aggregate_df.to_csv(output_dir / "episode_trace_summary.csv", index=False)
    plot_episode_improvements(compare_df, output_dir)
    for episode_id in selected_episodes:
        plot_episode_detail(scenario_df, trace_df, episode_id, output_dir)
    write_markdown_report(output_dir, compare_df, aggregate_df, selected_episodes)

    payload = {
        "input_dir": str(input_dir),
        "selected_episodes": selected_episodes,
        "best_episode": int(compare_df.iloc[0]["episode_id"]) if not compare_df.empty else None,
        "worst_episode": int(compare_df.iloc[-1]["episode_id"]) if not compare_df.empty else None,
    }
    (output_dir / "policy_behavior_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved_to={output_dir}")


if __name__ == "__main__":
    main()
