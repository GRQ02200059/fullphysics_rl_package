from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from model_dc_h2 import BASE_DIR, Params, load_params_from_csv
except ModuleNotFoundError:
    from .model_dc_h2 import BASE_DIR, Params, load_params_from_csv


def clone_params(p: Params) -> Params:
    return Params(**asdict(p))


def perturb_series(series: list[float], scale_low: float, scale_high: float, noise_std: float, rng: np.random.Generator) -> list[float]:
    arr = np.asarray(series, dtype=float)
    scale = rng.uniform(scale_low, scale_high)
    noise = rng.normal(0.0, noise_std, size=arr.shape)
    return np.maximum(0.0, arr * scale + noise).tolist()


def build_episode_params(base: Params, rng: np.random.Generator) -> tuple[Params, dict]:
    p = clone_params(base)

    price_scale = rng.uniform(0.85, 1.25)
    renewable_scale = rng.uniform(0.6, 1.35)
    heat_scale = rng.uniform(0.75, 1.3)
    rigid_scale = rng.uniform(0.9, 1.2)
    flex_scale = rng.uniform(0.7, 1.35)
    amb_shift = rng.uniform(-4.0, 6.0)
    thermal_bias = rng.uniform(-1.5, 1.5)
    h2_scale = rng.uniform(0.6, 1.3)

    original_price_buy = np.asarray(p.price_buy, dtype=float)
    original_price_green = np.asarray(p.price_green, dtype=float)
    green_premium = np.maximum(0.0, original_price_green - original_price_buy)
    p.price_buy = (original_price_buy * price_scale).tolist()
    p.price_green = (original_price_buy * price_scale + green_premium).tolist()
    p.price_sell = (np.asarray(p.price_sell, dtype=float) * rng.uniform(0.85, 1.05)).tolist()
    p.price_h2_week = (np.asarray(p.price_h2_week, dtype=float) * rng.uniform(0.9, 1.2)).tolist()
    p.P_re = perturb_series(p.P_re, renewable_scale, renewable_scale, 10.0, rng)
    p.H_dem = perturb_series(p.H_dem, heat_scale, heat_scale, 15.0, rng)
    p.L_rigid = np.clip(np.asarray(p.L_rigid, dtype=float) * rigid_scale, 0.35, 1.0).tolist()
    p.L_flex = np.clip(np.asarray(p.L_flex, dtype=float) * flex_scale, 0.02, 0.35).tolist()
    p.T_amb = (np.asarray(p.T_amb, dtype=float) + amb_shift).tolist()
    p.T_agg_pred = (np.asarray(p.T_agg_pred, dtype=float) + thermal_bias).tolist()
    p.T_ra_base = (np.asarray(p.T_agg_pred, dtype=float) + p.ra_from_ev_offset).tolist()
    p.h2_supply_cap = np.clip(np.asarray(p.h2_supply_cap, dtype=float) * h2_scale, 0.0, None).tolist()
    p.S_src_0 = float(np.clip(p.S_src_0 * rng.uniform(0.5, 1.2), 500.0, p.S_src_max))
    p.S_loc_0 = float(np.clip(p.S_loc_0 * rng.uniform(0.4, 1.1), 300.0, p.S_loc_max))
    p.E_hot_0 = float(np.clip(p.E_hot_0 * rng.uniform(0.5, 1.1), 200.0, p.E_hot_max))
    p.E_cold_0 = float(np.clip(p.E_cold_0 * rng.uniform(0.5, 1.1), 200.0, p.E_cold_max))
    p.cost_trip = float(p.cost_trip * rng.uniform(0.8, 1.25))
    p.P_fc_max = float(p.P_fc_max * rng.uniform(0.85, 1.1))
    p.P_hp_max = float(p.P_hp_max * rng.uniform(0.85, 1.15))
    p.COP_ch = np.clip(np.asarray(p.COP_ch, dtype=float) * rng.uniform(0.92, 1.05), 2.5, None).tolist()
    p.COP_hp = np.clip(np.asarray(p.COP_hp, dtype=float) * rng.uniform(0.92, 1.05), 1.8, None).tolist()

    meta = {
        "price_scale": price_scale,
        "renewable_scale": renewable_scale,
        "heat_scale": heat_scale,
        "rigid_scale": rigid_scale,
        "flex_scale": flex_scale,
        "amb_shift": amb_shift,
        "thermal_bias": thermal_bias,
        "h2_scale": h2_scale,
    }
    return p, meta


def params_to_rows(episode_id: int, p: Params, meta: dict) -> list[dict]:
    rows = []
    for t in range(p.T):
        rows.append(
            {
                "episode_id": episode_id,
                "hour": t,
                "price_buy": p.price_buy[t],
                "price_green": p.price_green[t],
                "price_sell": p.price_sell[t],
                "grid_carbon_factor": p.grid_carbon_factor[t],
                "P_re": p.P_re[t],
                "H_dem": p.H_dem[t],
                "L_rigid": p.L_rigid[t],
                "L_flex": p.L_flex[t],
                "T_amb": p.T_amb[t],
                "T_sa": p.T_sa[t],
                "T_agg_pred": p.T_agg_pred[t],
                "T_ra_base": p.T_ra_base[t],
                "COP_ch": p.COP_ch[t],
                "COP_hp": p.COP_hp[t],
                "h2_supply_cap": p.h2_supply_cap[t],
                "price_h2_week": p.price_h2_week[min(t // 168, len(p.price_h2_week) - 1)],
                "thermal_forecast_source": p.thermal_forecast_source,
                "grid_price_source": p.grid_price_source,
                "green_price_source": p.green_price_source,
                "carbon_factor_source": p.carbon_factor_source,
                **meta,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate RL scenario episodes for the DC-H2 system.")
    parser.add_argument("--dataset", default=str(BASE_DIR / "package" / "dataset_B302_1 2026.01.15.csv"))
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(BASE_DIR / "datasets" / "rl_scenarios.csv"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    base = load_params_from_csv(args.dataset)
    rows = []
    for episode_id in range(args.episodes):
        episode_params, meta = build_episode_params(base, rng)
        rows.extend(params_to_rows(episode_id, episode_params, meta))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"saved_to={output_path}")


if __name__ == "__main__":
    main()
