from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

try:
    from model_dc_h2 import BASE_DIR, Params, load_params_from_csv
except ModuleNotFoundError:
    from .model_dc_h2 import BASE_DIR, Params, load_params_from_csv


@dataclass
class EnvState:
    t: int
    queue: float
    s_src: float
    s_trk: float
    s_loc: float
    e_hot: float
    e_cold: float
    p_fc_prev: float
    last_load: float
    cumulative_green: float
    cumulative_elec_demand: float
    green_h2_pool: float
    transit_h2_hist: np.ndarray


class DCH2RLEnv:
    """A lightweight RL environment aligned with the optimization model."""

    def __init__(
        self,
        csv_path: str = str(BASE_DIR / "package" / "dataset_B302_1 2026.01.15.csv"),
        horizon_hours: int = 23,
        params: Params | None = None,
    ):
        self.csv_path = csv_path
        self.horizon_hours = horizon_hours
        self.params = self._clone_params(params) if params is not None else load_params_from_csv(csv_path, horizon_hours=horizon_hours)
        self.state: EnvState | None = None
        self.done = False
        self.last_info: Dict | None = None

    @staticmethod
    def _clone_params(params: Params) -> Params:
        return Params(**asdict(params))

    def set_params(self, params: Params) -> None:
        self.params = self._clone_params(params)
        self.state = None
        self.done = False
        self.last_info = None

    def clone(self) -> "DCH2RLEnv":
        cloned = DCH2RLEnv(params=self.params)
        if self.state is not None:
            cloned.state = EnvState(
                t=self.state.t,
                queue=float(self.state.queue),
                s_src=float(self.state.s_src),
                s_trk=float(self.state.s_trk),
                s_loc=float(self.state.s_loc),
                e_hot=float(self.state.e_hot),
                e_cold=float(self.state.e_cold),
                p_fc_prev=float(self.state.p_fc_prev),
                last_load=float(self.state.last_load),
                cumulative_green=float(self.state.cumulative_green),
                cumulative_elec_demand=float(self.state.cumulative_elec_demand),
                green_h2_pool=float(self.state.green_h2_pool),
                transit_h2_hist=self.state.transit_h2_hist.copy(),
            )
        cloned.done = bool(self.done)
        cloned.last_info = dict(self.last_info) if self.last_info is not None else None
        return cloned

    @property
    def obs_dim(self) -> int:
        return 22

    @property
    def action_dim(self) -> int:
        return 9

    def reset(self, seed: int | None = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            np.random.seed(seed)
        p = self.params
        self.state = EnvState(
            t=0,
            queue=p.Q0,
            s_src=p.S_src_0,
            s_trk=p.S_trk_0,
            s_loc=p.S_loc_0,
            e_hot=p.E_hot_0,
            e_cold=p.E_cold_0,
            p_fc_prev=0.0,
            last_load=0.0,
            cumulative_green=0.0,
            cumulative_elec_demand=0.0,
            green_h2_pool=0.0,
            transit_h2_hist=np.zeros(p.tau_go + p.tau_back, dtype=np.float64),
        )
        self.done = False
        self.last_info = self._get_info()
        return self._get_obs(), self.last_info

    def _get_obs(self) -> np.ndarray:
        assert self.state is not None
        p = self.params
        t = self.state.t
        green_share_so_far = self.state.cumulative_green / max(1e-6, self.state.cumulative_elec_demand)
        green_deficit_norm = max(
            0.0,
            p.green_power_share_min * self.state.cumulative_elec_demand - self.state.cumulative_green,
        ) / max(1e-6, self.state.cumulative_elec_demand)
        transit_fill_ratio = self.state.transit_h2_hist.sum() / max(1e-6, p.truck_cap)
        return np.asarray(
            [
                t / max(1, p.T - 1),
                p.price_buy[t],
                p.price_green[t],
                p.price_sell[t],
                p.P_re[t],
                p.H_dem[t],
                p.L_rigid[t],
                p.L_flex[t],
                p.T_amb[t],
                p.T_sa[t],
                p.T_agg_pred[t],
                self.state.queue,
                self.state.s_src,
                self.state.s_trk,
                self.state.s_loc,
                self.state.e_hot,
                self.state.e_cold,
                self.state.p_fc_prev,
                transit_fill_ratio,
                green_share_so_far,
                green_deficit_norm,
                self.state.green_h2_pool,
            ],
            dtype=np.float64,
        )

    def _get_info(self) -> Dict:
        assert self.state is not None
        return {
            "t": self.state.t,
            "thermal_forecast_source": self.params.thermal_forecast_source,
            "grid_price_source": self.params.grid_price_source,
            "green_price_source": self.params.green_price_source,
            "carbon_factor_source": self.params.carbon_factor_source,
            "green_power_share_min": self.params.green_power_share_min,
        }

    def _clip_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.size != 9:
            raise ValueError("Action must have length 9.")
        return np.clip(action, -1.0, 1.0)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if self.done:
            raise RuntimeError("Episode is done. Call reset() first.")
        assert self.state is not None
        p = self.params
        t = self.state.t
        a = self._clip_action(action)

        flex_ratio = max(0.0, a[0])
        green_buy_ratio = max(0.0, a[1])
        fc_ratio = max(0.0, a[2])
        hp_ratio = max(0.0, a[3])
        el_ratio = max(0.0, a[4])
        cold_signal = a[5]
        hot_signal = a[6]
        loc_h2_signal = a[7]
        transport_request = max(0.0, a[8])

        thermal_headroom = np.clip((p.T_agg_safe - p.T_agg_pred[t]) / max(1e-6, p.thermal_headroom_band), 0.0, 1.0)
        available_flex = p.L_flex[t] + self.state.queue
        load_flex = min(available_flex, flex_ratio * p.L_exec_max, p.L_exec_max * thermal_headroom)
        load_total = p.L_rigid[t] + load_flex
        queue_next = np.clip(self.state.queue + (p.L_rigid[t] + p.L_flex[t]) - load_total, 0.0, p.Q_max)

        p_it = p.P_it_idle + p.P_it_slope * load_total
        t_agg = p.T_agg_pred[t] + p.delta_t_agg_per_load * (load_total - (p.L_rigid[t] + p.L_flex[t]))
        t_ra = t_agg + p.ra_from_ev_offset
        air_flow = p.air_mass_flow_profile[t] if p.air_mass_flow_profile is not None else p.air_mass_flow
        q_cool_load = air_flow * p.cp_air_kwh * 3600.0 * max(0.0, t_ra - p.T_sa[t]) * p.dt

        cold_dis = max(0.0, -cold_signal) * min(p.cold_io_max, self.state.e_cold)
        cold_ch = max(0.0, cold_signal) * p.cold_io_max
        q_ch = max(0.0, q_cool_load + cold_ch - cold_dis)
        p_cool = q_ch / max(1e-6, p.COP_ch[t] * p.dt)
        e_cold_next = np.clip((1 - p.loss_cold) * self.state.e_cold + cold_ch - cold_dis, 0.0, p.E_cold_max)

        p_el = el_ratio * p.P_el_max
        m_h2_green = p.eta_el_kg_per_kwh * p_el * p.dt

        source_supply = min(p.h2_supply_cap[t], p.h_src_io_max, max(0.0, p.S_src_max - self.state.s_src))
        available_src = self.state.s_src + source_supply
        truck_available = 1.0 if self.state.transit_h2_hist.sum() < 1e-6 else 0.0
        h_load = transport_request * truck_available * min(p.truck_cap, p.h_src_io_max, available_src)

        arrival_mass = float(self.state.transit_h2_hist[0])
        available_local_for_discharge = min(p.h_loc_io_max, self.state.s_loc + arrival_mass)
        local_discharge_cap = max(0.0, -loc_h2_signal) * available_local_for_discharge

        p_fc_target = fc_ratio * p.P_fc_max
        p_fc_ramp = np.clip(p_fc_target, max(0.0, self.state.p_fc_prev - p.ramp_fc), self.state.p_fc_prev + p.ramp_fc)
        m_fc_request = p_fc_ramp * p.dt / max(1e-6, p.eta_e_fc)
        m_fc = min(m_fc_request, m_h2_green + local_discharge_cap)
        p_fc = m_fc * p.eta_e_fc / max(1e-6, p.dt)
        h_fc = p.eta_h_fc * m_fc

        q_dc_wh = p.waste_heat_recovery_ratio * p_it * p.dt
        hp_source_den = max(1e-6, (p.COP_hp[t] - 1.0) * p.dt)
        p_hp_source_cap = (q_dc_wh + h_fc) / hp_source_den if p.COP_hp[t] > 1.0 else 0.0
        p_hp = min(hp_ratio * p.P_hp_max, p.P_hp_max, max(0.0, p_hp_source_cap))
        h_hp = p.COP_hp[t] * p_hp * p.dt
        h_src = max(0.0, h_hp - p_hp * p.dt)
        source_violation = max(0.0, h_src - (q_dc_wh + h_fc))

        hot_dis = max(0.0, -hot_signal) * min(p.hot_io_max, self.state.e_hot)
        h_heat_available = h_hp + hot_dis
        heat_served = min(p.H_dem[t], h_heat_available)
        hot_surplus = max(0.0, h_heat_available - heat_served)
        hot_ch = min(max(0.0, hot_signal) * p.hot_io_max + hot_surplus, p.hot_io_max)
        e_hot_next = np.clip((1 - p.loss_hot) * self.state.e_hot + hot_ch - hot_dis, 0.0, p.E_hot_max)
        h_sup = heat_served
        heat_shortfall = max(0.0, p.H_dem[t] - h_sup)

        s_src_next = np.clip(available_src - h_load, 0.0, p.S_src_max)
        s_trk_next = np.clip(self.state.s_trk + h_load - arrival_mass, 0.0, p.truck_cap)
        s_loc_unclipped = self.state.s_loc + arrival_mass + m_h2_green - m_fc
        s_loc_next = np.clip(s_loc_unclipped, 0.0, p.S_loc_max)
        local_h2_spill = max(0.0, s_loc_unclipped - p.S_loc_max)

        p_sell = 0.0
        p_green_buy = green_buy_ratio * p.P_green_buy_max
        elec_demand = p_it + p_cool + p_hp
        local_green_available = max(0.0, p.P_re[t])
        total_green_available = local_green_available + p_green_buy
        green_direct = min(elec_demand, max(0.0, total_green_available - p_el))
        total_green_used = min(total_green_available, green_direct + p_el)
        local_green_used = min(local_green_available, total_green_used)
        purchased_green_used = max(0.0, total_green_used - local_green_used)
        net_load = elec_demand + p_el - local_green_used - purchased_green_used - p_fc
        p_buy = min(p.P_grid_max, max(0.0, net_load))
        grid_shortfall = max(0.0, net_load - p.P_grid_max)
        p_cur = max(0.0, local_green_available - local_green_used)

        m_fc_green = min(m_fc, self.state.green_h2_pool + m_h2_green)
        p_fc_green = p.eta_e_fc * m_fc_green / max(1e-6, p.dt)
        green_use = green_direct + p_fc_green
        cumulative_green_next = self.state.cumulative_green + green_use * p.dt
        cumulative_elec_demand_next = self.state.cumulative_elec_demand + elec_demand * p.dt
        green_share_next = cumulative_green_next / max(1e-6, cumulative_elec_demand_next)
        green_deficit = max(0.0, p.green_power_share_min * cumulative_elec_demand_next - cumulative_green_next)
        green_h2_pool_next = max(0.0, self.state.green_h2_pool + m_h2_green - m_fc_green)

        elec_cost = (p.price_buy[t] * p_buy + p.price_green[t] * p_green_buy) * p.dt - p.price_sell[t] * p_sell * p.dt
        grid_co2 = p_buy * p.grid_carbon_factor[t] * p.dt
        queue_penalty = p.lambda_queue * queue_next
        heat_revenue = p.price_heat * h_sup
        curtail_cost = p.price_curtail * p_cur * p.dt
        trip_cost = p.cost_trip * (1.0 if h_load > 1e-6 else 0.0)
        heat_shortfall_penalty = 8.0 * heat_shortfall
        constraint_penalty = 50.0 * grid_shortfall + 10.0 * local_h2_spill + 100.0 * source_violation
        smooth_penalty = 0.05 * abs(p_fc - self.state.p_fc_prev) + 0.05 * abs(load_flex - self.state.last_load)
        green_penalty = p.green_power_penalty * green_deficit / max(1, p.T)
        objective_cost = (
            elec_cost
            + queue_penalty
            + curtail_cost
            + trip_cost
            + heat_shortfall_penalty
            + constraint_penalty
            + smooth_penalty
            + green_penalty
            - heat_revenue
        )
        reward = -objective_cost

        next_hist = np.roll(self.state.transit_h2_hist, -1)
        next_hist[-1] = h_load

        next_state = EnvState(
            t=t + 1,
            queue=queue_next,
            s_src=s_src_next,
            s_trk=s_trk_next,
            s_loc=s_loc_next,
            e_hot=e_hot_next,
            e_cold=e_cold_next,
            p_fc_prev=p_fc,
            last_load=load_flex,
            cumulative_green=cumulative_green_next,
            cumulative_elec_demand=cumulative_elec_demand_next,
            green_h2_pool=green_h2_pool_next,
            transit_h2_hist=next_hist,
        )
        terminated = next_state.t >= p.T
        truncated = False
        obs_template = self._get_obs()
        self.state = next_state
        self.done = terminated or truncated
        obs = self._get_obs() if not terminated else np.zeros_like(obs_template)
        info = {
            "episode_step": t,
            "P_buy": p_buy,
            "P_green_buy": p_green_buy,
            "P_sell": p_sell,
            "P_cur": p_cur,
            "P_green_direct": green_direct,
            "P_green_use": green_use,
            "grid_carbon_factor": p.grid_carbon_factor[t],
            "co2_grid_import": grid_co2,
            "P_it": p_it,
            "P_cool": p_cool,
            "P_fc": p_fc,
            "P_fc_green": p_fc_green,
            "P_hp": p_hp,
            "P_el": p_el,
            "Q_cool_load": q_cool_load,
            "Q": queue_next,
            "T_agg": t_agg,
            "thermal_headroom": thermal_headroom,
            "green_share": green_share_next,
            "green_deficit": green_deficit,
            "H_sup": h_sup,
            "heat_shortfall": heat_shortfall,
            "S_src": s_src_next,
            "S_trk": s_trk_next,
            "S_loc": s_loc_next,
            "S_green_h2": green_h2_pool_next,
            "E_hot": e_hot_next,
            "E_cold": e_cold_next,
            "h_load": h_load,
            "h_arrival": arrival_mass,
            "elec_cost": elec_cost,
            "queue_penalty": queue_penalty,
            "heat_revenue": heat_revenue,
            "curtail_cost": curtail_cost,
            "trip_cost": trip_cost,
            "heat_shortfall_penalty": heat_shortfall_penalty,
            "constraint_penalty": constraint_penalty,
            "smooth_penalty": smooth_penalty,
            "green_penalty": green_penalty,
            "objective_cost": objective_cost,
            "reward": float(reward),
            "source_violation": source_violation,
            "grid_shortfall": grid_shortfall,
            "local_h2_spill": local_h2_spill,
            "h2_balance_gap": 0.0,
        }
        self.last_info = info
        return obs, float(reward), terminated, truncated, info
