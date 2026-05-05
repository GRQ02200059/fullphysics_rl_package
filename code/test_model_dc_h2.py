from __future__ import annotations

import math
from pathlib import Path

import pyomo.environ as pyo

from model_dc_h2 import BASE_DIR, build_model, load_params_from_csv, solve_model


def assert_close(value: float, target: float, tol: float = 1e-3) -> None:
    if math.isnan(value) or abs(value - target) > tol:
        raise AssertionError(f"Expected {target}, got {value} (tol={tol})")


def main():
    params = load_params_from_csv(Path(BASE_DIR) / "package" / "dataset_B302_1 2026.01.15.csv")
    model = build_model(params)
    result = solve_model(model, solver_name=None, tee=False)

    status = str(result.solver.status).lower()
    termination = str(result.solver.termination_condition).lower()
    if status != "ok" or termination != "optimal":
        raise AssertionError(f"Unexpected solver result: status={status}, termination={termination}")

    for t in model.T:
        lhs_power = pyo.value(model.P_buy[t] + model.P_green_buy[t] + model.P_re[t] + model.P_fc[t])
        rhs_power = pyo.value(model.P_it[t] + model.P_cool[t] + model.P_hp[t] + model.P_el[t] + model.P_sell[t] + model.P_cur[t])
        assert_close(lhs_power, rhs_power)

        lhs_h2 = pyo.value(model.h_unload[t] + model.h_dis_loc[t])
        rhs_h2 = pyo.value(model.h_ch_loc[t] + model.m_fc[t])
        assert_close(lhs_h2, rhs_h2)

        lhs_heat = pyo.value(model.H_sup[t])
        rhs_heat = pyo.value(model.H_hp[t] + model.E_hot_dis[t] - model.E_hot_ch[t])
        assert_close(lhs_heat, rhs_heat)

        lhs_cool = pyo.value(model.Q_ch[t] + model.E_cold_dis[t])
        rhs_cool = pyo.value(model.Q_cool_load[t] + model.E_cold_ch[t])
        assert_close(lhs_cool, rhs_cool)

        lhs_hp_source = pyo.value(model.H_src[t])
        rhs_hp_source = pyo.value(model.H_hp[t] - model.P_hp[t] * params.dt)
        assert_close(lhs_hp_source, rhs_hp_source)

        lhs_qcool = pyo.value(model.Q_cool_load[t])
        rhs_qcool = pyo.value(model.m_air[t] * params.cp_air_kwh * 3600.0 * (model.T_ra[t] - model.T_sa[t]) * params.dt)
        assert_close(lhs_qcool, rhs_qcool)

        if pyo.value(model.T_agg[t]) > params.T_agg_safe + 1e-4:
            raise AssertionError("Thermal safety limit violated.")
        if pyo.value(model.thermal_headroom[t]) > 1.0 + 1e-6:
            raise AssertionError("Thermal headroom exceeds upper bound.")

        if pyo.value(model.P_green_direct[t]) + pyo.value(model.P_el[t]) - pyo.value(model.P_re[t] - model.P_cur[t] + model.P_green_buy[t]) > 1e-4:
            raise AssertionError("Green direct use plus electrolysis exceeds green supply availability.")

        elec_demand = pyo.value(model.P_it[t] + model.P_cool[t] + model.P_hp[t])
        if pyo.value(model.P_green_direct[t]) - elec_demand > 1e-4:
            raise AssertionError("Green direct power exceeds electric demand.")
        if pyo.value(model.P_fc_green[t]) - pyo.value(model.P_fc[t]) > 1e-4:
            raise AssertionError("Green hydrogen power exceeds FC output.")
        if pyo.value(model.m_fc_green[t]) - pyo.value(model.m_fc[t]) > 1e-4:
            raise AssertionError("Green hydrogen consumption exceeds FC hydrogen consumption.")

    total_green = sum((pyo.value(model.P_green_direct[t]) + pyo.value(model.P_fc_green[t])) * params.dt for t in model.T)
    total_elec_demand = sum(
        pyo.value(model.P_it[t] + model.P_cool[t] + model.P_hp[t]) * params.dt
        for t in model.T
    )
    if total_green + pyo.value(model.green_share_shortfall) + 1e-4 < params.green_power_share_min * total_elec_demand:
        raise AssertionError("Minimum green power share accounting violated.")
    if pyo.value(model.green_share_shortfall) < -1e-6:
        raise AssertionError("Green share shortfall should be non-negative.")

    t_end = params.T - 1
    if params.enforce_terminal_inventory:
        if pyo.value(model.S_src[t_end]) + 1e-4 < params.S_src_0:
            raise AssertionError("Source-side terminal inventory violated.")
        if pyo.value(model.S_loc[t_end]) + 1e-4 < params.S_loc_0:
            raise AssertionError("Local hydrogen terminal inventory violated.")
        assert_close(pyo.value(model.S_trk[t_end]), params.S_trk_0)
        assert_close(pyo.value(model.z_tran[t_end]), 0.0)

    print("model_dc_h2 test passed")


if __name__ == "__main__":
    main()
