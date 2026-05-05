from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pyomo.environ as pyo

try:
    from model_dc_h2 import BASE_DIR, Params, build_model, load_params_from_csv, solve_model
except ModuleNotFoundError:
    from .model_dc_h2 import BASE_DIR, Params, build_model, load_params_from_csv, solve_model


def params_from_episode_frame(base: Params, frame: pd.DataFrame) -> Params:
    payload = asdict(base)
    p = Params(**payload)
    frame = frame.sort_values("hour").reset_index(drop=True)
    p.T = int(len(frame))
    p.W = int((p.T + 167) // 168)
    p.price_buy = frame["price_buy"].astype(float).tolist()
    if "price_green" in frame.columns:
        p.price_green = frame["price_green"].astype(float).tolist()
    p.price_sell = frame["price_sell"].astype(float).tolist()
    if "grid_carbon_factor" in frame.columns:
        p.grid_carbon_factor = frame["grid_carbon_factor"].astype(float).tolist()
    p.P_re = frame["P_re"].astype(float).tolist()
    p.H_dem = frame["H_dem"].astype(float).tolist()
    p.L_rigid = frame["L_rigid"].astype(float).tolist()
    p.L_flex = frame["L_flex"].astype(float).tolist()
    p.T_amb = frame["T_amb"].astype(float).tolist()
    p.T_sa = frame["T_sa"].astype(float).tolist()
    p.T_agg_pred = frame["T_agg_pred"].astype(float).tolist()
    p.T_ra_base = frame["T_ra_base"].astype(float).tolist()
    p.COP_ch = frame["COP_ch"].astype(float).tolist()
    p.COP_hp = frame["COP_hp"].astype(float).tolist()
    p.h2_supply_cap = frame["h2_supply_cap"].astype(float).tolist()
    p.price_h2_week = [float(frame["price_h2_week"].iloc[0])] * p.W
    p.thermal_forecast_source = str(frame["thermal_forecast_source"].iloc[0])
    if "grid_price_source" in frame.columns:
        p.grid_price_source = str(frame["grid_price_source"].iloc[0])
    if "green_price_source" in frame.columns:
        p.green_price_source = str(frame["green_price_source"].iloc[0])
    if "carbon_factor_source" in frame.columns:
        p.carbon_factor_source = str(frame["carbon_factor_source"].iloc[0])
    return p


def build_transition_rows(episode_id: int, model: pyo.ConcreteModel, params: Params) -> list[dict]:
    rows = []
    for t in model.T:
        hour = int(t)
        done = 1 if hour == params.T - 1 else 0
        elec_cost = (
            params.price_buy[hour] * pyo.value(model.P_buy[t])
            + params.price_green[hour] * pyo.value(model.P_green_buy[t])
        ) * params.dt - params.price_sell[hour] * pyo.value(model.P_sell[t]) * params.dt
        queue_penalty = params.lambda_queue * pyo.value(model.Q[t])
        heat_revenue = params.price_heat * pyo.value(model.H_sup[t])
        curtail_cost = params.price_curtail * pyo.value(model.P_cur[t]) * params.dt
        trip_cost = params.cost_trip if pyo.value(model.h_load[t]) > 1e-6 else 0.0
        green_shortfall_cost = params.green_power_penalty * pyo.value(model.green_share_shortfall) / max(1, params.T)
        reward = -(elec_cost + queue_penalty + curtail_cost + trip_cost + green_shortfall_cost) + heat_revenue

        row = {
            "episode_id": episode_id,
            "t": hour,
            "done": done,
            "state_price_buy": params.price_buy[hour],
            "state_price_green": params.price_green[hour],
            "state_P_re": params.P_re[hour],
            "state_H_dem": params.H_dem[hour],
            "state_L_rigid": params.L_rigid[hour],
            "state_L_flex": params.L_flex[hour],
            "state_T_amb": params.T_amb[hour],
            "state_T_sa": params.T_sa[hour],
            "state_T_agg_pred": params.T_agg_pred[hour],
            "state_Q": pyo.value(model.Q[t]),
            "state_S_src": pyo.value(model.S_src[t]),
            "state_S_trk": pyo.value(model.S_trk[t]),
            "state_S_loc": pyo.value(model.S_loc[t]),
            "state_E_hot": pyo.value(model.E_hot[t]),
            "state_E_cold": pyo.value(model.E_cold[t]),
            "action_L_exec_flex": pyo.value(model.L_exec_flex[t]),
            "action_P_green_buy": pyo.value(model.P_green_buy[t]),
            "action_P_fc": pyo.value(model.P_fc[t]),
            "action_P_hp": pyo.value(model.P_hp[t]),
            "action_P_el": pyo.value(model.P_el[t]),
            "action_E_hot_ch": pyo.value(model.E_hot_ch[t]),
            "action_E_hot_dis": pyo.value(model.E_hot_dis[t]),
            "action_E_cold_ch": pyo.value(model.E_cold_ch[t]),
            "action_E_cold_dis": pyo.value(model.E_cold_dis[t]),
            "action_h_ch_loc": pyo.value(model.h_ch_loc[t]),
            "action_h_dis_loc": pyo.value(model.h_dis_loc[t]),
            "action_h_load": pyo.value(model.h_load[t]),
            "reward": reward,
            "cost_elec": elec_cost,
            "cost_queue": queue_penalty,
            "revenue_heat": heat_revenue,
            "cost_curtail": curtail_cost,
            "cost_trip": trip_cost,
            "cost_green_shortfall": green_shortfall_cost,
            "next_state_Q": pyo.value(model.Q[t]) if done else pyo.value(model.Q[t + 1]),
            "next_state_S_src": pyo.value(model.S_src[t]) if done else pyo.value(model.S_src[t + 1]),
            "next_state_S_trk": pyo.value(model.S_trk[t]) if done else pyo.value(model.S_trk[t + 1]),
            "next_state_S_loc": pyo.value(model.S_loc[t]) if done else pyo.value(model.S_loc[t + 1]),
            "next_state_E_hot": pyo.value(model.E_hot[t]) if done else pyo.value(model.E_hot[t + 1]),
            "next_state_E_cold": pyo.value(model.E_cold[t]) if done else pyo.value(model.E_cold[t + 1]),
        }
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Export expert trajectories from optimization scenarios.")
    parser.add_argument("--dataset", default=str(BASE_DIR / "package" / "dataset_B302_1 2026.01.15.csv"))
    parser.add_argument("--scenario_csv", default=str(BASE_DIR / "datasets" / "rl_scenarios.csv"))
    parser.add_argument("--output", default=str(BASE_DIR / "datasets" / "expert_trajectories.csv"))
    parser.add_argument("--solver", default=None)
    parser.add_argument("--max_episodes", type=int, default=0)
    args = parser.parse_args()

    scenario_df = pd.read_csv(args.scenario_csv)
    base = load_params_from_csv(args.dataset)
    rows = []
    episode_ids = sorted(scenario_df["episode_id"].unique().tolist())
    if args.max_episodes > 0:
        episode_ids = episode_ids[:args.max_episodes]

    for episode_id in episode_ids:
        frame = scenario_df[scenario_df["episode_id"] == episode_id].copy()
        params = params_from_episode_frame(base, frame)
        model = build_model(params)
        result = solve_model(model, solver_name=args.solver, tee=False)
        status = str(result.solver.status).lower()
        termination = str(result.solver.termination_condition).lower()
        if status != "ok" or termination != "optimal":
            print(f"skip_episode={episode_id} status={status} termination={termination}")
            continue
        rows.extend(build_transition_rows(episode_id, model, params))
        print(f"exported_episode={episode_id}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"saved_to={output_path}")


if __name__ == "__main__":
    main()
