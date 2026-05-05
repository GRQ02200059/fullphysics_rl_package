from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "analysis_outputs"


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_metrics(path: Path) -> dict[str, float]:
    return pd.read_csv(path).iloc[0].to_dict()


def save_summary(summary: dict) -> None:
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def plot_forecast_case(artifact_case: pd.DataFrame, retrain_case: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(artifact_case["step"], artifact_case["truth"], label="truth", linewidth=2.0, color="#222222")
    ax.plot(artifact_case["step"], artifact_case["pred"], label="artifact", linewidth=1.8, color="#0b6e4f")
    ax.plot(retrain_case["step"], retrain_case["pred"], label="retrain-1epoch", linewidth=1.4, color="#c84c09")
    ax.set_title("One-hour EV Forecast Case")
    ax.set_xlabel("Forecast step")
    ax.set_ylabel("EV")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "forecast_case_comparison.png", dpi=160)
    plt.close(fig)


def plot_forecast_scatter(pred_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.scatter(pred_df["truth"], pred_df["pred"], s=22, alpha=0.8, color="#0a7ea4")
    lo = min(pred_df["truth"].min(), pred_df["pred"].min())
    hi = max(pred_df["truth"].max(), pred_df["pred"].max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#444444", linewidth=1.0)
    ax.set_title("Final-step Forecast Scatter")
    ax.set_xlabel("Truth")
    ax.set_ylabel("Prediction")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "forecast_scatter.png", dpi=160)
    plt.close(fig)


def plot_metric_comparison(artifact_metrics: dict[str, float], retrain_metrics: dict[str, float]) -> None:
    labels = ["RMSE", "MAE", "Step360_RMSE", "R2"]
    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.bar(x - width / 2, [artifact_metrics[label] for label in labels], width, label="artifact", color="#0b6e4f")
    ax.bar(x + width / 2, [retrain_metrics[label] for label in labels], width, label="retrain-1epoch", color="#c84c09")
    ax.set_xticks(x, labels)
    ax.set_title("Forecast Metric Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "forecast_metric_comparison.png", dpi=160)
    plt.close(fig)


def plot_optimization_schedule(schedule_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    t = schedule_df["t"]

    axes[0].plot(t, schedule_df["P_buy"], label="P_buy", color="#0a7ea4")
    axes[0].plot(t, schedule_df["P_it"], label="P_it", color="#5c2e91")
    axes[0].plot(t, schedule_df["P_cool"], label="P_cool", color="#d1495b")
    axes[0].set_ylabel("Power")
    axes[0].set_title("Optimization Schedule")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, ncol=3)

    axes[1].plot(t, schedule_df["H_sup"], label="H_sup", color="#c84c09")
    axes[1].plot(t, schedule_df["Q_cool_load"], label="Q_cool_load", color="#0b6e4f")
    axes[1].plot(t, schedule_df["Q"], label="Queue", color="#444444")
    axes[1].set_ylabel("Heat / Cooling / Queue")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, ncol=3)

    axes[2].plot(t, schedule_df["E_hot"], label="E_hot", color="#f4a261")
    axes[2].plot(t, schedule_df["E_cold"], label="E_cold", color="#457b9d")
    axes[2].plot(t, schedule_df["S_src"], label="S_src", color="#2a9d8f")
    axes[2].plot(t, schedule_df["S_loc"], label="S_loc", color="#6d597a")
    axes[2].set_xlabel("Hour")
    axes[2].set_ylabel("Inventory")
    axes[2].grid(alpha=0.25)
    axes[2].legend(frameon=False, ncol=4)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "optimization_schedule.png", dpi=160)
    plt.close(fig)


def plot_rl_overview(scenario_df: pd.DataFrame, expert_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=False)

    scenario_ep0 = scenario_df[scenario_df["episode_id"] == scenario_df["episode_id"].min()].copy()
    expert_ep0 = expert_df[expert_df["episode_id"] == expert_df["episode_id"].min()].copy()

    axes[0].plot(scenario_ep0["hour"], scenario_ep0["price_buy"], label="price_buy", color="#0a7ea4")
    axes[0].plot(scenario_ep0["hour"], scenario_ep0["P_re"], label="P_re", color="#0b6e4f")
    axes[0].plot(scenario_ep0["hour"], scenario_ep0["H_dem"], label="H_dem", color="#c84c09")
    axes[0].set_title("RL Scenario Episode 0")
    axes[0].set_ylabel("Scenario signal")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, ncol=3)

    axes[1].plot(expert_ep0["t"], expert_ep0["action_L_exec_flex"], label="L_exec_flex", color="#5c2e91")
    axes[1].plot(expert_ep0["t"], expert_ep0["action_P_hp"], label="P_hp", color="#d1495b")
    axes[1].plot(expert_ep0["t"], expert_ep0["reward"], label="reward", color="#444444")
    axes[1].set_xlabel("Hour")
    axes[1].set_ylabel("Expert action / reward")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, ncol=3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "rl_data_overview.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ensure_output_dir()

    artifact_dir = BASE_DIR / "package" / "outputs_artifact_recheck"
    retrain_dir = BASE_DIR / "package" / "outputs_retrain_recheck"
    schedule_path = BASE_DIR / "dc_h2_schedule.csv"
    scenario_path = BASE_DIR / "datasets" / "rl_scenarios_smoke.csv"
    expert_path = BASE_DIR / "datasets" / "expert_trajectories_recheck.csv"

    artifact_metrics = read_metrics(artifact_dir / "metrics.csv")
    retrain_metrics = read_metrics(retrain_dir / "metrics.csv")
    artifact_case = pd.read_csv(artifact_dir / "case_forecast.csv")
    retrain_case = pd.read_csv(retrain_dir / "case_forecast.csv")
    artifact_pred = pd.read_csv(artifact_dir / "predictions.csv")
    schedule_df = pd.read_csv(schedule_path)
    scenario_df = pd.read_csv(scenario_path)
    expert_df = pd.read_csv(expert_path)

    plot_forecast_case(artifact_case, retrain_case)
    plot_forecast_scatter(artifact_pred)
    plot_metric_comparison(artifact_metrics, retrain_metrics)
    plot_optimization_schedule(schedule_df)
    plot_rl_overview(scenario_df, expert_df)

    summary = {
        "forecast_artifact_metrics": artifact_metrics,
        "forecast_retrain_metrics": retrain_metrics,
        "optimization_summary": {
            "hours": int(len(schedule_df)),
            "total_P_buy": float(schedule_df["P_buy"].sum()),
            "total_P_fc": float(schedule_df["P_fc"].sum()),
            "total_H_sup": float(schedule_df["H_sup"].sum()),
            "final_S_src": float(schedule_df["S_src"].iloc[-1]),
            "final_S_loc": float(schedule_df["S_loc"].iloc[-1]),
            "thermal_forecast_cache_used": True,
        },
        "rl_dataset_summary": {
            "scenario_rows": int(len(scenario_df)),
            "scenario_episodes": int(scenario_df["episode_id"].nunique()),
            "expert_rows": int(len(expert_df)),
            "expert_episodes": int(expert_df["episode_id"].nunique()),
        },
    }
    save_summary(summary)
    print(f"saved_to={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
