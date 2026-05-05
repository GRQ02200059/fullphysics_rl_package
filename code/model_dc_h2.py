import json
import re

import pyomo.environ as pyo
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
import sys

BASE_DIR = Path(__file__).resolve().parent


def resolve_local_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return (BASE_DIR / path).resolve()


def pick_solver(preferred: Optional[str] = None) -> str:
    candidates = []
    if preferred:
        candidates.append(preferred)
    candidates.extend(["highs", "appsi_highs", "cbc", "glpk"])
    seen = set()
    for name in candidates:
        if not name or name in seen:
            continue
        seen.add(name)
        try:
            if pyo.SolverFactory(name).available(False):
                return name
        except Exception:
            continue
    raise RuntimeError("No supported MILP solver is available. Install highspy, CBC, or GLPK.")


@dataclass
class Params:
    # 时间
    T: int = 24 * 7      # 小时
    W: int = 1           # 周数（示例先做1周）
    dt: float = 1.0      # 小时

    # 电价与成本
    price_buy: List[float] = None
    price_sell: List[float] = None
    price_green: List[float] = None
    lambda_queue: float = 2.0
    price_heat: float = 0.25
    price_h2_week: List[float] = None
    cost_trip: float = 300.0

    # 负荷参数
    L_rigid: List[float] = None
    L_flex: List[float] = None
    L_exec_max: float = 1.2
    Q_max: float = 10.0

    # IT功耗（线性化简）
    P_it_idle: float = 1800.0
    P_it_slope: float = 2200.0  # 每单位执行负荷增量

    # 冷却功耗（线性化简）: P_cool = a + b * L_exec
    T_amb: List[float] = None
    T_sa: List[float] = None
    COP_ch: List[float] = None
    air_mass_flow: float = 210.0            # kg/s
    air_mass_flow_profile: List[float] = None
    cp_air_kwh: float = 2.79e-4             # kWh/(kg·°C)
    delta_t_room_base: float = 4.5          # °C
    delta_t_room_per_load: float = 5.0      # °C / normalized load
    delta_t_agg_per_load: float = 2.5       # °C / normalized load
    T_ra_base: List[float] = None
    T_agg_pred: List[float] = None
    thermal_forecast_source: str = "assumed_profile"
    ra_from_ev_offset: float = 1.5
    T_agg_safe: float = 28.0
    thermal_headroom_band: float = 4.0
    T_agg_physical_min: float = 22.0
    T_agg_physical_max: float = 32.0
    T_sa_physical_min: float = 16.0
    T_sa_physical_max: float = 22.0
    mfr_physical_min: float = 160.0
    mfr_physical_max: float = 260.0

    # 热泵
    COP_hp: List[float] = None
    P_hp_max: float = 1200.0
    T_heat_supply: float = 55.0             # °C
    waste_heat_recovery_ratio: float = 1.0

    # 燃料电池
    eta_e_fc: float = 9.09      # kWh/kg
    eta_h_fc: float = 19.91     # kWh/kg
    P_fc_max: float = 1500.0
    ramp_fc: float = 500.0

    # 供热需求
    H_dem: List[float] = None
    enforce_heat_balance: bool = False

    # 可再生出力
    P_re: List[float] = None
    P_grid_max: float = 4000.0
    price_curtail: float = 0.02
    grid_carbon_factor: List[float] = None
    grid_price_source: str = "typical_shanghai_tariff"
    green_price_source: str = "typical_shanghai_green_tariff"
    carbon_factor_source: str = "mee_2023_shanghai"
    green_power_share_min: float = 0.60
    green_power_penalty: float = 0.80
    P_green_buy_max: float = 4000.0
    P_el_max: float = 1200.0
    eta_el_kg_per_kwh: float = 1.0 / 55.0

    # 远端供氢与运输
    h2_supply_cap: List[float] = None        # 每小时远端最大可购氢
    S_src_max: float = 50000.0               # 供给侧储氢上限
    h_src_io_max: float = 8000.0             # 供给侧单时段充/放上限

    truck_cap: float = 1500.0                # 单次等效运输容量
    tau_go: int = 6                          # 去程时滞
    tau_back: int = 6                        # 回程时滞（框架中暂未显式用到）

    # 本地储氢
    S_loc_max: float = 15000.0
    h_loc_io_max: float = 3000.0

    # 储热/蓄冷
    E_hot_max: float = 20000.0
    E_cold_max: float = 15000.0
    hot_io_max: float = 3000.0
    cold_io_max: float = 3000.0
    loss_hot: float = 0.01
    loss_cold: float = 0.01

    # 初始状态
    Q0: float = 0.0
    S_src_0: float = 5000.0
    S_trk_0: float = 0.0
    S_loc_0: float = 4000.0
    E_hot_0: float = 3000.0
    E_cold_0: float = 3000.0
    enforce_terminal_inventory: bool = True


def infer_sampling_interval_seconds(csv_path: str) -> int:
    csv_path = resolve_local_path(csv_path)
    time_df = pd.read_csv(csv_path, usecols=["time"])
    time_values = time_df["time"].to_numpy()
    diffs = np.diff(time_values.astype(np.float64))
    positive_diffs = diffs[diffs > 0]
    if len(positive_diffs) == 0:
        raise ValueError("Failed to infer positive sampling interval from time column.")
    return int(round(float(np.median(positive_diffs))))


def load_typical_shanghai_grid_reference() -> dict:
    ref_path = BASE_DIR / "typical_shanghai_grid_reference.json"
    return json.loads(ref_path.read_text(encoding="utf-8"))


def infer_month_from_path(path_like: str | Path) -> int | None:
    match = re.search(r"(20\d{2})[.\-_](\d{2})[.\-_](\d{2})", Path(path_like).name)
    if not match:
        return None
    month = int(match.group(2))
    return month if 1 <= month <= 12 else None


def build_typical_grid_inputs(month: int | None, horizon_hours: int) -> dict:
    ref = load_typical_shanghai_grid_reference()
    month = 1 if month is None else int(month)
    if month in {12, 1, 2}:
        season_key = "winter"
    elif month in {7, 8, 9}:
        season_key = "summer"
    else:
        season_key = "shoulder"

    season = ref["seasonal_profiles"][season_key]
    carbon = ref["carbon_factors"]["province_2023"]
    price_buy = []
    price_green = []
    for hour in range(horizon_hours):
        hour_of_day = hour % 24
        if 6 <= hour_of_day < 22:
            base_price = float(season["peak_price"])
        else:
            base_price = float(season["valley_price"])
        price_buy.append(base_price)
        price_green.append(base_price + float(season["green_premium_per_kwh"]))
    return {
        "season_key": season_key,
        "price_buy": price_buy,
        "price_green": price_green,
        "grid_carbon_factor": [float(carbon["value"])] * horizon_hours,
        "grid_price_source": f"{season_key}_{season['effective_period']}",
        "green_price_source": f"{season_key}_{season['green_premium_source']}",
        "carbon_factor_source": f"shanghai_{carbon['year']}",
    }


def default_params() -> Params:
    p = Params()
    T = p.T

    # 简单示例数据
    hours = np.arange(T)
    typical_grid = build_typical_grid_inputs(month=1, horizon_hours=T)
    p.price_buy = typical_grid["price_buy"]
    p.price_green = typical_grid["price_green"]
    p.price_sell = [0.35] * T
    p.grid_carbon_factor = typical_grid["grid_carbon_factor"]
    p.grid_price_source = typical_grid["grid_price_source"]
    p.green_price_source = typical_grid["green_price_source"]
    p.carbon_factor_source = typical_grid["carbon_factor_source"]

    base_rigid = 0.7 + 0.1 * np.sin(2 * np.pi * (hours % 24) / 24.0)
    base_flex = 0.25 + 0.08 * np.cos(2 * np.pi * (hours % 24) / 24.0)
    p.L_rigid = np.clip(base_rigid, 0.5, 0.9).tolist()
    p.L_flex = np.clip(base_flex, 0.1, 0.35).tolist()

    # 供热需求（冬季样例）
    p.H_dem = (400 + 200 * ((hours % 24 >= 18) | (hours % 24 <= 7))).astype(float).tolist()

    # 本地绿电
    pv = 600 * np.maximum(0, np.sin((hours % 24 - 6) / 12 * np.pi))
    wind = 300 + 120 * np.sin(2 * np.pi * hours / 24 + 1.2)
    p.P_re = np.clip(pv + wind, 100, None).tolist()

    # 远端每小时可购氢上限
    p.h2_supply_cap = [1200.0] * T

    # 周购氢单价
    p.price_h2_week = [22.0] * p.W

    # 假设环境温度与送风温度曲线，用于预计算 COP
    p.T_amb = (6 + 5 * np.sin(2 * np.pi * (hours % 24) / 24.0 - 0.8)).astype(float).tolist()
    p.T_sa = (18 + 1.5 * np.sin(2 * np.pi * (hours % 24) / 24.0 + 0.2)).astype(float).tolist()
    p.T_agg_pred = (24 + 1.8 * np.sin(2 * np.pi * (hours % 24) / 24.0 + 0.6)).astype(float).tolist()
    p.air_mass_flow_profile = (210 + 18 * np.sin(2 * np.pi * (hours % 24) / 24.0 - 0.1)).astype(float).tolist()
    p.air_mass_flow = float(np.mean(p.air_mass_flow_profile))
    p.T_agg_safe = 28.5
    p.T_ra_base = (np.array(p.T_agg_pred) + p.ra_from_ev_offset).astype(float).tolist()
    p.COP_ch, p.COP_hp = derive_cop_profiles(p)

    return p


def derive_cop_profiles(p: Params) -> tuple[List[float], List[float]]:
    cop_ch = []
    cop_hp = []
    for t in range(p.T):
        t_amb = p.T_amb[t]
        t_sa = p.T_sa[t]

        # 假设冷站 COP 与环境-送风提升温差线性相关，并设置下界保证可解性
        delta_lift = max(0.0, t_amb - t_sa)
        cop_ch_t = max(3.5, 7.08 - 0.12 * delta_lift)

        # 假设热泵 COP 与供热目标温度和环境温度差线性相关
        hp_lift = max(0.0, p.T_heat_supply - t_amb)
        cop_hp_t = max(2.2, 4.2 - 0.045 * hp_lift)

        cop_ch.append(float(cop_ch_t))
        cop_hp.append(float(cop_hp_t))
    return cop_ch, cop_hp


def affine_map_series(
    values: List[float],
    source_min: float,
    source_max: float,
    target_min: float,
    target_max: float,
) -> List[float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return []
    if float(np.nanmax(arr)) > 5.0:
        return arr.astype(float).tolist()
    src_span = max(float(source_max) - float(source_min), 1e-6)
    dst_span = float(target_max) - float(target_min)
    mapped = target_min + (arr - float(source_min)) * dst_span / src_span
    return mapped.astype(float).tolist()


def build_fast_thermal_forecast(
    csv_path: str,
    horizon_hours: int,
    artifact_path: Optional[str] = None,
) -> dict:
    csv_path = resolve_local_path(csv_path)
    package_root = Path(csv_path).resolve().parent
    module_root = package_root / "dc_tem" / "dc_tem"
    ev_exp_dir = module_root / "ev_bi_experiment"
    artifact_path = artifact_path or str(
        package_root / "dc_tem" / "dc_tem" / "onehour_roll_forcast" / "results" / "bilstm_attention" / "model_artifact.pt"
    )
    cache_csv = BASE_DIR / "fast_thermal_forecast_cache.csv"
    cache_meta = BASE_DIR / "fast_thermal_forecast_cache_meta.json"

    if cache_csv.exists() and cache_meta.exists():
        meta = pd.read_json(cache_meta, typ="series")
        same_csv = (
            meta.get("csv_path") == str(Path(csv_path).resolve())
            or Path(str(meta.get("csv_path", ""))).name == Path(csv_path).name
        )
        same_artifact = (
            meta.get("artifact_path") == str(Path(artifact_path).resolve())
            or Path(str(meta.get("artifact_path", ""))).name == Path(artifact_path).name
        )
        if (
            same_csv
            and int(meta.get("horizon_hours", -1)) == int(horizon_hours)
            and same_artifact
        ):
            cached = pd.read_csv(cache_csv)
            return {
                "sampling_interval_seconds": int(meta["sampling_interval_seconds"]),
                "steps_per_hour": int(meta["steps_per_hour"]),
                "ev_hourly": cached["ev_hourly"].tolist(),
                "t_sa_hourly": cached["t_sa_hourly"].tolist(),
                "mfr_hourly": cached["mfr_hourly"].tolist(),
                "ev_hist_min": float(meta.get("ev_hist_min", cached["ev_hourly"].min())),
                "ev_hist_max": float(meta.get("ev_hist_max", cached["ev_hourly"].max())),
                "t_sa_hist_min": float(meta.get("t_sa_hist_min", cached["t_sa_hourly"].min())),
                "t_sa_hist_max": float(meta.get("t_sa_hist_max", cached["t_sa_hourly"].max())),
                "mfr_hist_min": float(meta.get("mfr_hist_min", cached["mfr_hourly"].min())),
                "mfr_hist_max": float(meta.get("mfr_hist_max", cached["mfr_hourly"].max())),
                "source": "bilstm_attention_artifact_cache",
            }

    if str(module_root) not in sys.path:
        sys.path.append(str(module_root))
    if str(ev_exp_dir) not in sys.path:
        sys.path.append(str(ev_exp_dir))
    if str(package_root) not in sys.path:
        sys.path.append(str(package_root))

    from experiment_utils import build_ev_dataframe, known_future_feature_columns  # noqa: WPS433
    from run_bilstm_attention_only import load_artifact, recursive_rollout_torch  # noqa: WPS433

    sampling_interval_seconds = infer_sampling_interval_seconds(csv_path)
    steps_per_hour = 3600 // sampling_interval_seconds
    total_future_steps = horizon_hours * steps_per_hour
    window_steps = max(360, steps_per_hour)

    ev_df = build_ev_dataframe(Path(csv_path))
    future_feature_cols = known_future_feature_columns(ev_df)
    total_required = window_steps + total_future_steps
    if len(ev_df) < total_required:
        raise ValueError(
            f"Not enough rows for fast forecast: need {total_required}, got {len(ev_df)}"
        )

    values = ev_df.to_numpy(dtype=np.float32)
    future_values = ev_df[future_feature_cols].to_numpy(dtype=np.float32)
    x_init = values[:window_steps][None, :, :]
    x_future_seq = future_values[window_steps:window_steps + total_future_steps][None, :, :]

    model, scalers, _ = load_artifact(Path(artifact_path))
    ev_pred = recursive_rollout_torch(model, scalers, x_init, x_future_seq)[0]

    future_df = ev_df.iloc[window_steps:window_steps + total_future_steps].reset_index(drop=True)
    st_cols = [c for c in future_df.columns if c.startswith("st_")]
    mfr_cols = [c for c in future_df.columns if c.startswith("mfr_")]

    def _hourly_mean(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(horizon_hours, steps_per_hour).mean(axis=1)

    ev_hourly = _hourly_mean(ev_pred.astype(np.float64))
    t_sa_hourly = _hourly_mean(future_df[st_cols].mean(axis=1).to_numpy(dtype=np.float64))
    mfr_hourly = _hourly_mean(future_df[mfr_cols].mean(axis=1).to_numpy(dtype=np.float64))
    ev_hist = ev_df["ev"].to_numpy(dtype=np.float64)
    t_sa_hist = ev_df[st_cols].mean(axis=1).to_numpy(dtype=np.float64)
    mfr_hist = ev_df[mfr_cols].mean(axis=1).to_numpy(dtype=np.float64)

    result = {
        "sampling_interval_seconds": sampling_interval_seconds,
        "steps_per_hour": steps_per_hour,
        "ev_hourly": ev_hourly.tolist(),
        "t_sa_hourly": t_sa_hourly.tolist(),
        "mfr_hourly": mfr_hourly.tolist(),
        "ev_hist_min": float(ev_hist.min()),
        "ev_hist_max": float(ev_hist.max()),
        "t_sa_hist_min": float(t_sa_hist.min()),
        "t_sa_hist_max": float(t_sa_hist.max()),
        "mfr_hist_min": float(mfr_hist.min()),
        "mfr_hist_max": float(mfr_hist.max()),
        "source": "bilstm_attention_artifact",
    }
    pd.DataFrame(
        {
            "hour": np.arange(horizon_hours, dtype=int),
            "ev_hourly": result["ev_hourly"],
            "t_sa_hourly": result["t_sa_hourly"],
            "mfr_hourly": result["mfr_hourly"],
        }
    ).to_csv(cache_csv, index=False)
    pd.Series(
        {
            "csv_path": str(Path(csv_path).resolve()),
            "artifact_path": str(Path(artifact_path).resolve()),
            "horizon_hours": int(horizon_hours),
            "sampling_interval_seconds": int(sampling_interval_seconds),
            "steps_per_hour": int(steps_per_hour),
            "ev_hist_min": result["ev_hist_min"],
            "ev_hist_max": result["ev_hist_max"],
            "t_sa_hist_min": result["t_sa_hist_min"],
            "t_sa_hist_max": result["t_sa_hist_max"],
            "mfr_hist_min": result["mfr_hist_min"],
            "mfr_hist_max": result["mfr_hist_max"],
        }
    ).to_json(cache_meta)
    return result


def load_params_from_csv(csv_path: str, horizon_hours: int = 24 * 7) -> Params:
    p = default_params()
    csv_path = resolve_local_path(csv_path)

    df = pd.read_csv(csv_path)
    sampling_interval_seconds = infer_sampling_interval_seconds(csv_path)
    steps_per_hour = max(1, 3600 // sampling_interval_seconds)
    history_steps = max(360, steps_per_hour)

    # 识别 IT 负荷列（数据集中的 IT_Load_*）
    it_cols = [c for c in df.columns if c.startswith("IT_Load_")]
    if not it_cols:
        return p

    n_hours = min((len(df) - history_steps) // steps_per_hour, horizon_hours)
    if n_hours <= 0:
        return p

    df = df.iloc[history_steps: history_steps + n_hours * steps_per_hour].reset_index(drop=True)
    it_total_raw = df[it_cols].sum(axis=1).to_numpy(dtype=float)
    it_total = it_total_raw.reshape(n_hours, steps_per_hour).mean(axis=1)

    # 归一化到 [0.55, 1.15] 区间，作为 L_exec 目标水平
    x_min = float(np.min(it_total))
    x_max = float(np.max(it_total))
    if x_max - x_min < 1e-9:
        l_exec_target = np.full(n_hours, 0.8)
    else:
        l_exec_target = 0.55 + 0.60 * (it_total - x_min) / (x_max - x_min)

    # 构造刚性/柔性负荷，满足 L_rigid + L_flex = l_exec_target
    l_rigid = np.clip(0.78 * l_exec_target, 0.45, 0.92)
    l_flex = np.clip(l_exec_target - l_rigid, 0.05, 0.30)

    # 覆盖时域长度
    p.T = int(n_hours)
    p.W = int((p.T + 167) // 168)

    p.L_rigid = l_rigid.tolist()
    p.L_flex = l_flex.tolist()
    inferred_month = infer_month_from_path(csv_path)
    typical_grid = build_typical_grid_inputs(inferred_month, p.T)
    p.price_buy = typical_grid["price_buy"]
    p.price_green = typical_grid["price_green"]
    p.grid_carbon_factor = typical_grid["grid_carbon_factor"]
    p.grid_price_source = typical_grid["grid_price_source"]
    p.green_price_source = typical_grid["green_price_source"]
    p.carbon_factor_source = typical_grid["carbon_factor_source"]

    # 其他参数按新 T 截断/补齐（默认曲线回退）
    def _fit_len(arr: Optional[List[float]], target_len: int) -> List[float]:
        if arr is None:
            return [0.0] * target_len
        if len(arr) >= target_len:
            return arr[:target_len]
        if len(arr) == 0:
            return [0.0] * target_len
        return arr + [arr[-1]] * (target_len - len(arr))

    p.price_buy = _fit_len(p.price_buy, p.T)
    p.price_green = _fit_len(p.price_green, p.T)
    p.price_sell = _fit_len(p.price_sell, p.T)
    p.grid_carbon_factor = _fit_len(p.grid_carbon_factor, p.T)
    p.H_dem = _fit_len(p.H_dem, p.T)
    p.P_re = _fit_len(p.P_re, p.T)
    p.h2_supply_cap = _fit_len(p.h2_supply_cap, p.T)
    p.price_h2_week = _fit_len(p.price_h2_week, p.W)
    p.T_amb = _fit_len(p.T_amb, p.T)
    p.T_sa = _fit_len(p.T_sa, p.T)
    p.air_mass_flow_profile = [p.air_mass_flow] * p.T

    try:
        forecast = build_fast_thermal_forecast(csv_path, p.T)
        p.T_agg_pred = _fit_len(
            affine_map_series(
                forecast["ev_hourly"],
                forecast["ev_hist_min"],
                forecast["ev_hist_max"],
                p.T_agg_physical_min,
                p.T_agg_physical_max,
            ),
            p.T,
        )
        p.T_sa = _fit_len(
            affine_map_series(
                forecast["t_sa_hourly"],
                forecast["t_sa_hist_min"],
                forecast["t_sa_hist_max"],
                p.T_sa_physical_min,
                p.T_sa_physical_max,
            ),
            p.T,
        )
        p.air_mass_flow_profile = _fit_len(
            affine_map_series(
                forecast["mfr_hourly"],
                forecast["mfr_hist_min"],
                forecast["mfr_hist_max"],
                p.mfr_physical_min,
                p.mfr_physical_max,
            ),
            p.T,
        )
        dynamic_air = np.asarray(p.air_mass_flow_profile, dtype=float)
        if len(dynamic_air) > 0:
            p.air_mass_flow = float(np.mean(dynamic_air))
        p.thermal_forecast_source = forecast["source"]
    except Exception:
        p.T_agg_pred = _fit_len(p.T_agg_pred, p.T)

    if p.T_agg_pred is None:
        p.T_agg_pred = (24 + 1.8 * np.sin(2 * np.pi * np.arange(p.T) / 24.0 + 0.6)).astype(float).tolist()
    if p.air_mass_flow_profile is None:
        p.air_mass_flow_profile = [p.air_mass_flow] * p.T
    p.T_ra_base = (np.asarray(p.T_agg_pred, dtype=float) + p.ra_from_ev_offset).tolist()
    p.T_agg_safe = float(np.clip(np.max(p.T_agg_pred) + 1.0, 28.0, 35.0))
    p.COP_ch, p.COP_hp = derive_cop_profiles(p)

    return p


def build_model(p: Params) -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()
    m.dt = p.dt
    m.thermal_forecast_source = p.thermal_forecast_source
    m.grid_price_source = p.grid_price_source
    m.green_price_source = p.green_price_source
    m.carbon_factor_source = p.carbon_factor_source
    m.green_power_share_min = p.green_power_share_min
    m.green_power_penalty = p.green_power_penalty

    # 索引
    m.T = pyo.RangeSet(0, p.T - 1)
    m.W = pyo.RangeSet(0, p.W - 1)

    # ---------- 参数 ----------
    m.price_buy = pyo.Param(m.T, initialize=lambda _, t: p.price_buy[t])
    m.price_green = pyo.Param(m.T, initialize=lambda _, t: p.price_green[t])
    m.price_sell = pyo.Param(m.T, initialize=lambda _, t: p.price_sell[t])
    m.grid_carbon_factor = pyo.Param(m.T, initialize=lambda _, t: p.grid_carbon_factor[t])
    m.L_rigid = pyo.Param(m.T, initialize=lambda _, t: p.L_rigid[t])
    m.L_flex = pyo.Param(m.T, initialize=lambda _, t: p.L_flex[t])
    m.H_dem = pyo.Param(m.T, initialize=lambda _, t: p.H_dem[t])
    m.P_re = pyo.Param(m.T, initialize=lambda _, t: p.P_re[t])
    m.h2_supply_cap = pyo.Param(m.T, initialize=lambda _, t: p.h2_supply_cap[t])
    m.price_h2_week = pyo.Param(m.W, initialize=lambda _, w: p.price_h2_week[w])
    m.T_amb = pyo.Param(m.T, initialize=lambda _, t: p.T_amb[t])
    m.T_sa = pyo.Param(m.T, initialize=lambda _, t: p.T_sa[t])
    m.T_agg_base = pyo.Param(m.T, initialize=lambda _, t: p.T_agg_pred[t])
    m.T_ra_base = pyo.Param(m.T, initialize=lambda _, t: p.T_ra_base[t])
    m.m_air = pyo.Param(
        m.T,
        initialize=lambda _, t: (p.air_mass_flow_profile[t] if p.air_mass_flow_profile is not None else p.air_mass_flow),
    )
    m.COP_ch = pyo.Param(m.T, initialize=lambda _, t: p.COP_ch[t])
    m.COP_hp = pyo.Param(m.T, initialize=lambda _, t: p.COP_hp[t])

    # ---------- 变量 ----------
    # 电网
    m.P_buy = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.P_green_buy = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.P_green_buy_max))
    m.P_sell = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.P_cur = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.P_green_direct = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.green_share_shortfall = pyo.Var(within=pyo.NonNegativeReals)
    m.z_buy = pyo.Var(m.T, within=pyo.Binary)
    m.z_sell = pyo.Var(m.T, within=pyo.Binary)

    # 任务
    m.L_exec_flex = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.L_exec = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.Q = pyo.Var(m.T, within=pyo.NonNegativeReals)

    # 设备
    m.P_it = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.P_cool = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.P_hp = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.P_hp_max))
    m.P_el = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.P_el_max))
    m.P_fc = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.P_fc_max))
    m.m_fc = pyo.Var(m.T, within=pyo.NonNegativeReals)          # kg/h
    m.m_h2_green = pyo.Var(m.T, within=pyo.NonNegativeReals)    # kg/h
    m.m_fc_green = pyo.Var(m.T, within=pyo.NonNegativeReals)    # kg/h
    m.P_fc_green = pyo.Var(m.T, within=pyo.NonNegativeReals)    # kW
    m.S_green_h2 = pyo.Var(m.T, within=pyo.NonNegativeReals)    # kg
    m.H_fc = pyo.Var(m.T, within=pyo.NonNegativeReals)          # kWh
    m.H_hp = pyo.Var(m.T, within=pyo.NonNegativeReals)          # kWh
    m.H_src = pyo.Var(m.T, within=pyo.NonNegativeReals)         # kWh，热泵热源侧吸热
    m.H_sup = pyo.Var(m.T, within=pyo.NonNegativeReals)         # kWh
    m.T_agg = pyo.Var(m.T, within=pyo.NonNegativeReals)         # °C，机房特征温度
    m.T_ra = pyo.Var(m.T, within=pyo.NonNegativeReals)          # °C，假设回风温度
    m.Q_cool_load = pyo.Var(m.T, within=pyo.NonNegativeReals)   # kWh
    m.Q_ch = pyo.Var(m.T, within=pyo.NonNegativeReals)          # kWh
    m.Q_dc_wh = pyo.Var(m.T, within=pyo.NonNegativeReals)       # kWh，可回收余热
    m.thermal_headroom = pyo.Var(m.T, bounds=(0.0, 1.0))        # 热安全裕度

    # 储热/蓄冷
    m.E_hot = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.E_hot_max))
    m.E_cold = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.E_cold_max))
    m.E_hot_ch = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.hot_io_max))
    m.E_hot_dis = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.hot_io_max))
    m.E_cold_ch = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.cold_io_max))
    m.E_cold_dis = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.cold_io_max))

    # 远端供给侧储氢
    m.h_in_src = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.h_out_src = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.S_src = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.S_src_max))
    m.z_in_src = pyo.Var(m.T, within=pyo.Binary)
    m.z_out_src = pyo.Var(m.T, within=pyo.Binary)

    # 运输（等效单车流）
    m.h_load = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.h_unload = pyo.Var(m.T, within=pyo.NonNegativeReals)
    m.h_arr = pyo.Var(m.T, within=pyo.NonNegativeReals)         # 到站氢（由时滞定义）
    m.S_trk = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.truck_cap))
    m.z_load = pyo.Var(m.T, within=pyo.Binary)
    m.z_unload = pyo.Var(m.T, within=pyo.Binary)
    m.z_tran = pyo.Var(m.T, within=pyo.Binary)

    # 本地储氢
    m.h_ch_loc = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.h_loc_io_max))
    m.h_dis_loc = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.h_loc_io_max))
    m.S_loc = pyo.Var(m.T, within=pyo.NonNegativeReals, bounds=(0, p.S_loc_max))
    m.z_ch_loc = pyo.Var(m.T, within=pyo.Binary)
    m.z_dis_loc = pyo.Var(m.T, within=pyo.Binary)

    # 周变量
    m.H_buy_week = pyo.Var(m.W, within=pyo.NonNegativeReals)
    m.N_trip_week = pyo.Var(m.W, within=pyo.NonNegativeIntegers)

    # ---------- 约束 ----------
    m.cons = pyo.ConstraintList()

    for t in m.T:
        # 电网互斥
        m.cons.add(m.P_buy[t] <= p.P_grid_max * m.z_buy[t])
        m.cons.add(m.P_sell[t] <= p.P_grid_max * m.z_sell[t])
        m.cons.add(m.z_buy[t] + m.z_sell[t] <= 1)
        m.cons.add(m.P_cur[t] <= m.P_re[t])
        m.cons.add(m.P_green_direct[t] + m.P_el[t] <= m.P_re[t] - m.P_cur[t] + m.P_green_buy[t])

        # 任务执行与队列
        m.cons.add(m.L_exec_flex[t] <= p.L_exec_max)
        m.cons.add(m.L_exec_flex[t] <= p.L_exec_max)
        m.cons.add(m.L_exec[t] == m.L_rigid[t] + m.L_exec_flex[t])
        m.cons.add(m.Q[t] <= p.Q_max)

        if t == 0:
            m.cons.add(m.Q[t] == p.Q0 + (m.L_rigid[t] + m.L_flex[t]) - m.L_exec[t])
        else:
            m.cons.add(m.Q[t] == m.Q[t - 1] + (m.L_rigid[t] + m.L_flex[t]) - m.L_exec[t])

        # IT功耗线性化
        m.cons.add(m.P_it[t] == p.P_it_idle + p.P_it_slope * m.L_exec[t])

        # 快速预测模型给出热状态基线，优化只在该基线附近调节负荷引起的热偏移
        m.cons.add(
            m.T_agg[t]
            == m.T_agg_base[t] + p.delta_t_agg_per_load * (m.L_exec[t] - (m.L_rigid[t] + m.L_flex[t]))
        )
        m.cons.add(m.T_agg[t] <= p.T_agg_safe)
        m.cons.add(m.thermal_headroom[t] <= (p.T_agg_safe - m.T_agg[t]) / max(1e-6, p.thermal_headroom_band))
        m.cons.add(m.L_exec_flex[t] <= p.L_exec_max * m.thermal_headroom[t])
        m.cons.add(m.T_ra[t] == m.T_agg[t] + p.ra_from_ev_offset)
        m.cons.add(m.T_ra[t] >= m.T_sa[t])
        m.cons.add(
            m.Q_cool_load[t]
            == m.m_air[t] * p.cp_air_kwh * 3600.0 * (m.T_ra[t] - m.T_sa[t]) * p.dt
        )
        m.cons.add(m.Q_ch[t] + m.E_cold_dis[t] == m.Q_cool_load[t] + m.E_cold_ch[t])
        m.cons.add(m.Q_ch[t] == m.COP_ch[t] * m.P_cool[t] * p.dt)
        m.cons.add(m.P_green_direct[t] <= m.P_it[t] + m.P_cool[t] + m.P_hp[t])
        m.cons.add(m.m_h2_green[t] == p.eta_el_kg_per_kwh * m.P_el[t] * p.dt)

        # 燃料电池热电
        m.cons.add(m.P_fc[t] == p.eta_e_fc * m.m_fc[t] / p.dt)
        m.cons.add(m.P_fc_green[t] == p.eta_e_fc * m.m_fc_green[t] / p.dt)
        m.cons.add(m.m_fc_green[t] <= m.m_fc[t])
        m.cons.add(m.H_fc[t] == p.eta_h_fc * m.m_fc[t])
        m.cons.add(m.Q_dc_wh[t] == p.waste_heat_recovery_ratio * m.P_it[t] * p.dt)

        if t > 0:
            m.cons.add(m.P_fc[t] - m.P_fc[t - 1] <= p.ramp_fc)
            m.cons.add(m.P_fc[t - 1] - m.P_fc[t] <= p.ramp_fc)

        # 热泵
        m.cons.add(m.H_hp[t] == m.COP_hp[t] * m.P_hp[t] * p.dt)
        m.cons.add(m.H_src[t] == m.H_hp[t] - m.P_hp[t] * p.dt)
        m.cons.add(m.H_src[t] <= m.Q_dc_wh[t] + m.H_fc[t])

        # 供热平衡
        m.cons.add(m.H_sup[t] == m.H_hp[t] + m.E_hot_dis[t] - m.E_hot_ch[t])
        m.cons.add(m.H_sup[t] <= m.H_dem[t])
        if p.enforce_heat_balance:
            m.cons.add(m.H_sup[t] == m.H_dem[t])

        # 储热递推
        if t == 0:
            m.cons.add(m.E_hot[t] == (1 - p.loss_hot) * p.E_hot_0 + m.E_hot_ch[t] - m.E_hot_dis[t])
        else:
            m.cons.add(m.E_hot[t] == (1 - p.loss_hot) * m.E_hot[t - 1] + m.E_hot_ch[t] - m.E_hot_dis[t])

        # 蓄冷递推
        if t == 0:
            m.cons.add(m.E_cold[t] == (1 - p.loss_cold) * p.E_cold_0 + m.E_cold_ch[t] - m.E_cold_dis[t])
        else:
            m.cons.add(m.E_cold[t] == (1 - p.loss_cold) * m.E_cold[t - 1] + m.E_cold_ch[t] - m.E_cold_dis[t])

        # 供给侧储氢
        m.cons.add(m.h_in_src[t] <= m.h2_supply_cap[t])
        m.cons.add(m.h_in_src[t] <= p.h_src_io_max * m.z_in_src[t])
        m.cons.add(m.h_out_src[t] <= p.h_src_io_max * m.z_out_src[t])
        m.cons.add(m.z_in_src[t] + m.z_out_src[t] <= 1)

        if t == 0:
            m.cons.add(m.S_src[t] == p.S_src_0 + m.h_in_src[t] - m.h_out_src[t])
        else:
            m.cons.add(m.S_src[t] == m.S_src[t - 1] + m.h_in_src[t] - m.h_out_src[t])

        # 装车受供给侧放氢与单车容量限制
        m.cons.add(m.h_load[t] == m.h_out_src[t])
        m.cons.add(m.h_load[t] <= p.truck_cap * m.z_load[t])

        # 运输车库存
        if t == 0:
            m.cons.add(m.S_trk[t] == p.S_trk_0 + m.h_load[t] - m.h_unload[t])
        else:
            m.cons.add(m.S_trk[t] == m.S_trk[t - 1] + m.h_load[t] - m.h_unload[t])

        # 单车运输：装车后 tau_go 时段到站并立即卸氢
        if t - p.tau_go >= 0:
            m.cons.add(m.h_arr[t] == m.h_load[t - p.tau_go])
            m.cons.add(m.z_unload[t] == m.z_load[t - p.tau_go])
        else:
            m.cons.add(m.h_arr[t] == 0.0)
            m.cons.add(m.z_unload[t] == 0.0)

        m.cons.add(m.h_unload[t] == m.h_arr[t])
        m.cons.add(m.h_unload[t] <= p.truck_cap * m.z_unload[t])

        # 单车在途状态：一次发车后，在 tau_go + tau_back 周期内不可再次装车
        round_trip_window = range(max(0, t - (p.tau_go + p.tau_back) + 1), t + 1)
        m.cons.add(m.z_tran[t] == sum(m.z_load[k] for k in round_trip_window))
        m.cons.add(sum(m.z_load[k] for k in round_trip_window) <= 1)

        # 本地储氢充放互斥
        m.cons.add(m.h_ch_loc[t] <= p.h_loc_io_max * m.z_ch_loc[t])
        m.cons.add(m.h_dis_loc[t] <= p.h_loc_io_max * m.z_dis_loc[t])
        m.cons.add(m.z_ch_loc[t] + m.z_dis_loc[t] <= 1)

        # 本地氢平衡：到站+放氢=充氢+FC耗氢
        m.cons.add(m.h_unload[t] + m.h_dis_loc[t] == m.h_ch_loc[t] + m.m_fc[t])
        if t == 0:
            m.cons.add(m.S_green_h2[t] == m.m_h2_green[t] - m.m_fc_green[t])
        else:
            m.cons.add(m.S_green_h2[t] == m.S_green_h2[t - 1] + m.m_h2_green[t] - m.m_fc_green[t])
        m.cons.add(m.S_green_h2[t] <= m.S_src[t] + m.S_trk[t] + m.S_loc[t])

        # 本地储氢递推
        if t == 0:
            m.cons.add(m.S_loc[t] == p.S_loc_0 + m.h_ch_loc[t] - m.h_dis_loc[t])
        else:
            m.cons.add(m.S_loc[t] == m.S_loc[t - 1] + m.h_ch_loc[t] - m.h_dis_loc[t])

        # 电功率平衡
        m.cons.add(
            m.P_buy[t] + m.P_green_buy[t] + m.P_re[t] + m.P_fc[t]
            == m.P_it[t] + m.P_cool[t] + m.P_hp[t] + m.P_el[t] + m.P_sell[t] + m.P_cur[t]
        )

    # 柔性任务末端完成
    m.cons.add(sum(m.L_exec_flex[t] for t in m.T) == sum(m.L_flex[t] for t in m.T))
    m.cons.add(
        sum((m.P_green_direct[t] + m.P_fc_green[t]) * p.dt for t in m.T) + m.green_share_shortfall
        >= p.green_power_share_min * sum((m.P_it[t] + m.P_cool[t] + m.P_hp[t]) * p.dt for t in m.T)
    )

    # 周耦合：周购氢 = 周内购氢累计；周车次 = 周装载氢/单车容量
    hours_per_week = 168
    for w in m.W:
        t_start = w * hours_per_week
        t_end = min((w + 1) * hours_per_week, p.T)
        idx = list(range(t_start, t_end))
        if len(idx) == 0:
            m.cons.add(m.H_buy_week[w] == 0)
            m.cons.add(m.N_trip_week[w] == 0)
        else:
            m.cons.add(m.H_buy_week[w] == sum(m.h_in_src[t] for t in idx))
            m.cons.add(m.N_trip_week[w] == sum(m.z_load[t] for t in idx))

    # 期末库存不低于初始值，避免“吃库存”造成周成本失真
    if p.enforce_terminal_inventory and p.T > 0:
        t_end = p.T - 1
        m.cons.add(m.S_src[t_end] >= p.S_src_0)
        m.cons.add(m.S_trk[t_end] == p.S_trk_0)
        m.cons.add(m.S_loc[t_end] >= p.S_loc_0)
        m.cons.add(m.E_hot[t_end] >= p.E_hot_0)
        m.cons.add(m.E_cold[t_end] >= p.E_cold_0)
        m.cons.add(m.z_tran[t_end] == 0)

    # ---------- 目标函数 ----------
    elec_cost = sum(
        (m.price_buy[t] * m.P_buy[t] + m.price_green[t] * m.P_green_buy[t]) * p.dt
        - m.price_sell[t] * m.P_sell[t] * p.dt
        for t in m.T
    )
    queue_penalty = sum(p.lambda_queue * m.Q[t] for t in m.T)
    heat_revenue = sum(p.price_heat * m.H_sup[t] for t in m.T)
    h2_cost = sum(m.price_h2_week[w] * m.H_buy_week[w] + p.cost_trip * m.N_trip_week[w] for w in m.W)
    curtail_cost = sum(p.price_curtail * m.P_cur[t] * p.dt for t in m.T)
    green_shortfall_penalty = p.green_power_penalty * m.green_share_shortfall

    m.obj = pyo.Objective(
        expr=elec_cost + queue_penalty + h2_cost + curtail_cost + green_shortfall_penalty - heat_revenue,
        sense=pyo.minimize,
    )

    return m


def solve_model(model: pyo.ConcreteModel, solver_name: Optional[str] = None, tee: bool = True):
    solver_name = pick_solver(solver_name)
    solver = pyo.SolverFactory(solver_name)
    result = solver.solve(model, tee=tee)
    return result


def summarize(model: pyo.ConcreteModel):
    T = list(model.T)
    total_buy = sum(pyo.value(model.P_buy[t]) for t in T)
    total_sell = sum(pyo.value(model.P_sell[t]) for t in T)
    total_cur = sum(pyo.value(model.P_cur[t]) for t in T)
    total_fc = sum(pyo.value(model.P_fc[t]) for t in T)
    total_q_cool = sum(pyo.value(model.Q_cool_load[t]) for t in T)
    total_q_ch = sum(pyo.value(model.Q_ch[t]) for t in T)
    total_heat = sum(pyo.value(model.H_sup[t]) for t in T)
    total_h2 = sum(pyo.value(model.h_in_src[t]) for t in T)
    total_h_src = sum(pyo.value(model.H_src[t]) for t in T)
    total_green_direct = sum(pyo.value(model.P_green_direct[t]) * model.dt for t in T)
    total_green_buy = sum(pyo.value(model.P_green_buy[t]) * model.dt for t in T)
    total_p_el = sum(pyo.value(model.P_el[t]) * model.dt for t in T)
    total_fc_green = sum(pyo.value(model.P_fc_green[t]) * model.dt for t in T)
    total_green = total_green_direct + total_fc_green
    total_grid_co2 = sum(
        pyo.value(model.P_buy[t]) * pyo.value(model.grid_carbon_factor[t]) * model.dt
        for t in T
    )
    total_elec_demand = sum(
        (pyo.value(model.P_it[t]) + pyo.value(model.P_cool[t]) + pyo.value(model.P_hp[t])) * model.dt
        for t in T
    )
    green_share = total_green / max(1e-6, total_elec_demand)
    obj = pyo.value(model.obj)

    print("\n========== 优化结果汇总 ==========")
    print(f"目标函数值(总成本): {obj:.2f}")
    print(f"总购电量(功率和): {total_buy:.2f}")
    print(f"总售电量(功率和): {total_sell:.2f}")
    print(f"总弃电量(功率和): {total_cur:.2f}")
    print(f"燃料电池总发电(功率和): {total_fc:.2f}")
    print(f"总冷负荷: {total_q_cool:.2f}")
    print(f"机械制冷总供冷量: {total_q_ch:.2f}")
    print(f"热泵总热源侧吸热量: {total_h_src:.2f}")
    print(f"总供热量: {total_heat:.2f}")
    print(f"周内总购氢量: {total_h2:.2f}")
    print(f"电网购电碳排: {total_grid_co2:.2f} kgCO2")
    print(f"绿电直接供电量: {total_green_direct:.2f}")
    print(f"绿电购电量: {total_green_buy:.2f}")
    print(f"电解制氢耗电量: {total_p_el:.2f}")
    print(f"绿氢发电量: {total_fc_green:.2f}")
    print(f"绿电本地消纳量: {total_green:.2f}")
    print(f"绿电占比: {green_share:.2%} (min={model.green_power_share_min:.0%})")
    print(f"绿电缺口松弛: {pyo.value(model.green_share_shortfall):.2f}")
    print(f"热状态预测来源: {getattr(model, 'thermal_forecast_source', 'unknown')}")
    print(f"电价来源: {getattr(model, 'grid_price_source', 'unknown')}")
    print(f"绿电价格来源: {getattr(model, 'green_price_source', 'unknown')}")
    print(f"碳因子来源: {getattr(model, 'carbon_factor_source', 'unknown')}")

    for w in model.W:
        print(f"周 {w}: H_buy_week={pyo.value(model.H_buy_week[w]):.2f}, N_trip_week={pyo.value(model.N_trip_week[w]):.2f}")

    if T:
        t_end = T[-1]
        print(
            "期末库存: "
            f"S_src={pyo.value(model.S_src[t_end]):.2f}, "
            f"S_trk={pyo.value(model.S_trk[t_end]):.2f}, "
            f"S_loc={pyo.value(model.S_loc[t_end]):.2f}, "
            f"E_hot={pyo.value(model.E_hot[t_end]):.2f}, "
            f"E_cold={pyo.value(model.E_cold[t_end]):.2f}"
        )


def export_results(model: pyo.ConcreteModel, output_path: str = "dc_h2_schedule.csv"):
    rows = []
    for t in model.T:
        rows.append(
            {
                "t": int(t),
                "P_buy": pyo.value(model.P_buy[t]),
                "P_green_buy": pyo.value(model.P_green_buy[t]),
                "P_sell": pyo.value(model.P_sell[t]),
                "P_cur": pyo.value(model.P_cur[t]),
                "P_green_direct": pyo.value(model.P_green_direct[t]),
                "grid_carbon_factor": pyo.value(model.grid_carbon_factor[t]),
                "co2_grid_import": pyo.value(model.P_buy[t]) * pyo.value(model.grid_carbon_factor[t]) * model.dt,
                "P_it": pyo.value(model.P_it[t]),
                "P_cool": pyo.value(model.P_cool[t]),
                "P_hp": pyo.value(model.P_hp[t]),
                "P_el": pyo.value(model.P_el[t]),
                "P_fc": pyo.value(model.P_fc[t]),
                "P_fc_green": pyo.value(model.P_fc_green[t]),
                "green_use_ratio": (pyo.value(model.P_green_direct[t]) + pyo.value(model.P_fc_green[t])) / max(
                    1e-6,
                    pyo.value(model.P_it[t]) + pyo.value(model.P_cool[t]) + pyo.value(model.P_hp[t]),
                ),
                "Q": pyo.value(model.Q[t]),
                "T_amb": pyo.value(model.T_amb[t]),
                "T_sa": pyo.value(model.T_sa[t]),
                "T_agg_base": pyo.value(model.T_agg_base[t]),
                "T_agg": pyo.value(model.T_agg[t]),
                "T_ra_base": pyo.value(model.T_ra_base[t]),
                "T_ra": pyo.value(model.T_ra[t]),
                "m_air": pyo.value(model.m_air[t]),
                "COP_ch": pyo.value(model.COP_ch[t]),
                "COP_hp": pyo.value(model.COP_hp[t]),
                "Q_cool_load": pyo.value(model.Q_cool_load[t]),
                "Q_ch": pyo.value(model.Q_ch[t]),
                "Q_dc_wh": pyo.value(model.Q_dc_wh[t]),
                "thermal_headroom": pyo.value(model.thermal_headroom[t]),
                "H_hp": pyo.value(model.H_hp[t]),
                "H_fc": pyo.value(model.H_fc[t]),
                "H_src": pyo.value(model.H_src[t]),
                "H_sup": pyo.value(model.H_sup[t]),
                "h_in_src": pyo.value(model.h_in_src[t]),
                "h_out_src": pyo.value(model.h_out_src[t]),
                "h_load": pyo.value(model.h_load[t]),
                "z_load": pyo.value(model.z_load[t]),
                "z_unload": pyo.value(model.z_unload[t]),
                "z_tran": pyo.value(model.z_tran[t]),
                "h_arr": pyo.value(model.h_arr[t]),
                "h_unload": pyo.value(model.h_unload[t]),
                "m_fc": pyo.value(model.m_fc[t]),
                "m_h2_green": pyo.value(model.m_h2_green[t]),
                "m_fc_green": pyo.value(model.m_fc_green[t]),
                "S_green_h2": pyo.value(model.S_green_h2[t]),
                "S_src": pyo.value(model.S_src[t]),
                "S_trk": pyo.value(model.S_trk[t]),
                "S_loc": pyo.value(model.S_loc[t]),
                "E_hot": pyo.value(model.E_hot[t]),
                "E_cold": pyo.value(model.E_cold[t]),
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False)


if __name__ == "__main__":
    csv_path = resolve_local_path("package/dataset_B302_1 2026.01.15.csv")
    try:
        p = load_params_from_csv(csv_path)
        print(f"已从 CSV 载入参数: {csv_path} (T={p.T}, W={p.W})")
    except Exception as e:
        print(f"CSV 载入失败，回退默认参数: {e}")
        p = default_params()

    m = build_model(p)

    # 可改为 "gurobi" / "cbc" / "glpk"
    res = solve_model(m, solver_name=None, tee=False)
    print(res.solver.status, res.solver.termination_condition)
    summarize(m)
    export_results(m, output_path=str(BASE_DIR / "dc_h2_schedule.csv"))
