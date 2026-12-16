import glob
import re
import threading
import warnings
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html
from plotly.subplots import make_subplots
from scipy.optimize import brentq
from scipy.stats import norm

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DEFAULT_DATA_PATTERN = str(SCRIPT_DIR / "data" / "spx_eod_2023*.csv")

PALETTE = [
    "#1b6ca8", "#d95f02", "#2ca02c", "#7570b3",
    "#e7298a", "#66a61e", "#e6ab02", "#a6761d",
]


# =====================================================================
# 1. Black-Scholes-Merton Model (ACT/365 Daycount)
# =====================================================================
class BSM365:
    DAYCOUNT = 365.0

    @staticmethod
    def call_price(S: np.ndarray, K: float, T_days: float, r: float, q: float, sigma: float) -> np.ndarray:
        S_arr = np.asarray(S, dtype=float)
        T = max(float(T_days) / BSM365.DAYCOUNT, 1e-9)
        sigma = max(float(sigma), 1e-6)
        sqT = np.sqrt(T)
        d1 = (np.log(S_arr / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
        d2 = d1 - sigma * sqT
        return S_arr * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    @staticmethod
    def call_greeks(S: float, K: float, T_days: float, r: float, q: float, sigma: float) -> Dict[str, float]:
        T = max(float(T_days) / BSM365.DAYCOUNT, 1e-9)
        sigma = max(float(sigma), 1e-6)
        sqT = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
        d2 = d1 - sigma * sqT

        disc_q = np.exp(-q * T)
        disc_r = np.exp(-r * T)
        pdf_d1 = norm.pdf(d1)
        cdf_d1 = norm.cdf(d1)
        cdf_d2 = norm.cdf(d2)

        price = S * disc_q * cdf_d1 - K * disc_r * cdf_d2
        delta = disc_q * cdf_d1
        gamma = (disc_q * pdf_d1) / (S * sigma * sqT)
        theta = (
            -(S * sigma * disc_q * pdf_d1) / (2.0 * sqT)
            - r * K * disc_r * cdf_d2
            + q * S * disc_q * cdf_d1
        ) / BSM365.DAYCOUNT
        vega = S * disc_q * pdf_d1 * sqT / 100.0
        return {
            "price": float(price),
            "delta": float(delta),
            "gamma": float(gamma),
            "theta": float(theta),
            "vega": float(vega),
        }

    @staticmethod
    def implied_vol_call(mkt_price: float, S: float, K: float, T_days: float, r: float, q: float) -> float:
        T = max(float(T_days) / BSM365.DAYCOUNT, 1e-9)
        intrinsic = max(0.0, S * np.exp(-q * T) - K * np.exp(-r * T))
        if not np.isfinite(mkt_price) or mkt_price <= intrinsic + 1e-5:
            return np.nan
        try:
            return float(
                brentq(
                    lambda sig: float(BSM365.call_price(S, K, T_days, r, q, sig)) - mkt_price,
                    1e-4,
                    5.0,
                    xtol=1e-7,
                )
            )
        except ValueError:
            return np.nan

    @staticmethod
    def imply_dividend_yield(chain_df: pd.DataFrame, S: float, T_days: float, r: float) -> float:
        T = max(float(T_days) / BSM365.DAYCOUNT, 1e-6)
        atm = chain_df.iloc[(chain_df["STRIKE"] - S).abs().argsort()[:5]]
        qs = []
        for _, row in atm.iterrows():
            c_mid = 0.5 * (row["C_BID"] + row["C_ASK"])
            p_mid = 0.5 * (row["P_BID"] + row["P_ASK"])
            K = row["STRIKE"]
            lhs = c_mid - p_mid + K * np.exp(-r * T)
            if lhs > 0:
                qs.append(-np.log(lhs / S) / T)
        return float(np.clip(np.nanmedian(qs), -0.05, 0.08)) if qs else 0.015


# =====================================================================
# 2. Configuration, Data Loading & One-Time Weekly BSM Pre-Cache
# =====================================================================
@dataclass
class BacktestConfig:
    ratios: Tuple[float, float, float] = (-10.0, -33.0, 50.0)
    itm_delta_range: Tuple[float, float] = (0.60, 0.62)
    itm_delta_bounds: Tuple[float, float] = (0.45, 0.92)
    otm_delta_range: Tuple[float, float] = (0.35, 0.40)
    otm_min_delta: float = 0.30                                # HARD FLOOR: delta_K2 > 0.30
    otm_max_delta: float = 0.45
    min_entry_debit_pts: float = 0.05
    max_entry_debit_pts: float = 10.0                          # Structure debit < 10.0 SPX pts ($1,000)
    target_debit_band_pts: Tuple[float, float] = (1.0, 9.5)
    target_spot_pnl_multiple: float = 10.0
    stressed_vol_drop_pct: float = 0.10
    ltd_hours_remaining: float = 6.5
    risk_free_rate: float = 0.05
    starting_equity: float = 100_000.0
    contract_multiplier: float = 100.0
    slippage_pct_spread: float = 0.0
    always_enter_weekly: bool = True


def load_spx_2023_data(file_pattern: str = DEFAULT_DATA_PATTERN) -> pd.DataFrame:
    files = sorted(glob.glob(file_pattern))
    if not files:
        fallback = sorted(glob.glob(str(SCRIPT_DIR / "spx_eod_2023*.csv")))
        files = fallback
    if not files:
        raise FileNotFoundError(
            f"No files matched {file_pattern}. Place spx_eod_2023*.csv files in {SCRIPT_DIR / 'data'}."
        )

    keep_cols = {
        "QUOTE_DATE", "UNDERLYING_LAST", "EXPIRE_DATE", "EXPIRE_UNIX",
        "DTE", "STRIKE", "C_DELTA", "C_IV", "C_BID", "C_ASK", "P_BID", "P_ASK",
    }
    chunks = []
    for f in files:
        df = pd.read_csv(f, usecols=lambda c: c.strip().strip("[]") in keep_cols, low_memory=False)
        df.columns = [c.strip().strip("[]") for c in df.columns]
        for s_col in ["QUOTE_DATE", "EXPIRE_DATE"]:
            df[s_col] = df[s_col].astype(str).str.strip()
        for n_col in keep_cols - {"QUOTE_DATE", "EXPIRE_DATE"}:
            df[n_col] = pd.to_numeric(df[n_col], errors="coerce")
        df = df.dropna(subset=["UNDERLYING_LAST", "STRIKE", "C_BID", "C_ASK"])
        max_unix = df.groupby(["QUOTE_DATE", "EXPIRE_DATE"])["EXPIRE_UNIX"].transform("max")
        df = df[df["EXPIRE_UNIX"] == max_unix].copy()
        df = df.drop_duplicates(subset=["QUOTE_DATE", "EXPIRE_DATE", "STRIKE"], keep="last")
        chunks.append(df)

    return pd.concat(chunks, ignore_index=True)


def build_weekly_schedule(full_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    all_dates = sorted(full_df["QUOTE_DATE"].unique())
    dt_df = pd.DataFrame({"date_str": all_dates, "dt": pd.to_datetime(all_dates)})
    iso = dt_df["dt"].dt.isocalendar()
    dt_df["yw"] = iso.year * 100 + iso.week
    eow_dates = dt_df.groupby("yw")["date_str"].max().tolist()
    return all_dates, eow_dates


def find_t2_expiry(t1_date: str, all_trading_dates: List[str], available_expiries: List[str]) -> Optional[str]:
    avail_sorted = sorted(available_expiries)
    if t1_date in all_trading_dates:
        idx = all_trading_dates.index(t1_date)
        if idx + 2 < len(all_trading_dates):
            target = all_trading_dates[idx + 2]
            if target in avail_sorted:
                return target
    t1_dt = pd.to_datetime(t1_date)
    future_exps = [e for e in avail_sorted if (pd.to_datetime(e) - t1_dt).days >= 4]
    return future_exps[0] if future_exps else None


def build_week_market_cache(full_df: pd.DataFrame, base_cfg: BacktestConfig) -> List[Dict]:
    """
    Precomputes ratio-independent BSM IVs, Greeks, unit option payoff curves (LTD, Stressed LTD, Expiry),
    and Thursday exit quotes once per week so testing ANY custom ratio takes milliseconds.
    """
    all_dates, eow_dates = build_weekly_schedule(full_df)
    grouped = {d: g for d, g in full_df.groupby("QUOTE_DATE")}
    r = base_cfg.risk_free_rate
    stress_mult = 1.0 - base_cfg.stressed_vol_drop_pct

    week_caches: List[Dict] = []
    week_counter = 0

    for i in range(len(eow_dates) - 1):
        entry_date = eow_dates[i]
        t1_date = eow_dates[i + 1]
        t1_idx = all_dates.index(t1_date)
        if t1_idx == 0:
            continue
        thursday_exit_date = all_dates[t1_idx - 1]
        if thursday_exit_date <= entry_date:
            continue

        entry_df = grouped[entry_date]
        exit_df = grouped[thursday_exit_date]
        t2_date = find_t2_expiry(t1_date, all_dates, entry_df["EXPIRE_DATE"].unique().tolist())
        if t2_date is None:
            continue

        c1 = entry_df[entry_df["EXPIRE_DATE"] == t1_date].set_index("STRIKE").sort_index().copy()
        c2 = entry_df[entry_df["EXPIRE_DATE"] == t2_date].set_index("STRIKE").sort_index().copy()
        c1_exit = exit_df[exit_df["EXPIRE_DATE"] == t1_date].set_index("STRIKE").sort_index()
        c2_exit = exit_df[exit_df["EXPIRE_DATE"] == t2_date].set_index("STRIKE").sort_index()
        if c1.empty or c2.empty or c1_exit.empty or c2_exit.empty:
            continue

        S0 = float(entry_df["UNDERLYING_LAST"].iloc[0])
        S_exit = float(exit_df["UNDERLYING_LAST"].iloc[0])

        t0_dt, t1_dt, t2_dt = pd.to_datetime(entry_date), pd.to_datetime(t1_date), pd.to_datetime(t2_date)
        T1_entry_days = max(float((t1_dt - t0_dt).days), 1.0)
        T2_entry_days = max(float((t2_dt - t0_dt).days), T1_entry_days + 1.0)
        gap_days = max(float((t2_dt - t1_dt).days), 1.0)

        T1_ltd_days = base_cfg.ltd_hours_remaining / 24.0
        T2_ltd_days = gap_days + T1_ltd_days

        q1 = BSM365.imply_dividend_yield(c1.reset_index(), S0, T1_entry_days, r)
        q2 = BSM365.imply_dividend_yield(c2.reset_index(), S0, T2_entry_days, r)

        c1["C_MID"] = 0.5 * (c1["C_BID"] + c1["C_ASK"])
        c2["C_MID"] = 0.5 * (c2["C_BID"] + c2["C_ASK"])

        # Grid covers both standard [-10%, +12%] band and actual Thursday S_exit
        grid_min = min(S0 * 0.90, S_exit * 0.97)
        grid_max = max(S0 * 1.12, S_exit * 1.03)
        S_grid = np.linspace(grid_min, grid_max, 260)

        # Only keep strikes that also exist on Thursday close so mark_exit never fails
        c1_sub = c1[(c1.index >= S0 * 0.85) & (c1.index <= S0 * 1.10)]
        iv1_map, d1_map, th1_map = {}, {}, {}
        unit_t1_ltd, unit_t1_stress, unit_t1_exp = {}, {}, {}
        unit_t1_spot_ltd, unit_t1_exit_ltd, unit_t1_exit_exp = {}, {}, {}

        for k, row in c1_sub.iterrows():
            if k not in c1_exit.index:
                continue
            iv = BSM365.implied_vol_call(row["C_MID"], S0, k, T1_entry_days, r, q1)
            if np.isfinite(iv):
                g = BSM365.call_greeks(S0, k, T1_entry_days, r, q1, iv)
                iv1_map[k], d1_map[k], th1_map[k] = iv, g["delta"], g["theta"]
                unit_t1_ltd[k] = BSM365.call_price(S_grid, k, T1_ltd_days, r, q1, iv)
                unit_t1_stress[k] = BSM365.call_price(S_grid, k, T1_ltd_days, r, q1, iv * stress_mult)
                unit_t1_exp[k] = np.maximum(S_grid - k, 0.0)
                unit_t1_spot_ltd[k] = float(BSM365.call_price(S0, k, T1_ltd_days, r, q1, iv))
                unit_t1_exit_ltd[k] = float(BSM365.call_price(S_exit, k, T1_ltd_days, r, q1, iv))
                unit_t1_exit_exp[k] = max(S_exit - k, 0.0)

        if not d1_map:
            continue

        iv2_map, th2_map = {}, {}
        unit_t2_ltd, unit_t2_stress, unit_t2_exp = {}, {}, {}
        unit_t2_spot_ltd, unit_t2_exit_ltd, unit_t2_exit_exp = {}, {}, {}

        for k in sorted(d1_map.keys()):
            if k not in c2.index or k not in c2_exit.index:
                continue
            iv2 = BSM365.implied_vol_call(c2.loc[k, "C_MID"], S0, k, T2_entry_days, r, q2)
            if np.isfinite(iv2):
                g2 = BSM365.call_greeks(S0, k, T2_entry_days, r, q2, iv2)
                iv2_map[k], th2_map[k] = iv2, g2["theta"]
                unit_t2_ltd[k] = BSM365.call_price(S_grid, k, T2_ltd_days, r, q2, iv2)
                unit_t2_stress[k] = BSM365.call_price(S_grid, k, T2_ltd_days, r, q2, iv2 * stress_mult)
                unit_t2_exp[k] = BSM365.call_price(S_grid, k, gap_days, r, q2, iv2)
                unit_t2_spot_ltd[k] = float(BSM365.call_price(S0, k, T2_ltd_days, r, q2, iv2))
                unit_t2_exit_ltd[k] = float(BSM365.call_price(S_exit, k, T2_ltd_days, r, q2, iv2))
                unit_t2_exit_exp[k] = float(BSM365.call_price(S_exit, k, gap_days, r, q2, iv2))

        if not iv2_map:
            continue

        week_counter += 1
        week_caches.append({
            "week_num": week_counter,
            "entry_date": entry_date,
            "exit_date": thursday_exit_date,
            "t1_date": t1_date,
            "t2_date": t2_date,
            "S0": S0,
            "S_exit": S_exit,
            "S_grid": S_grid,
            "c1": c1,
            "c2": c2,
            "c1_exit": c1_exit,
            "c2_exit": c2_exit,
            "iv1_map": iv1_map,
            "d1_map": d1_map,
            "th1_map": th1_map,
            "iv2_map": iv2_map,
            "th2_map": th2_map,
            "unit_t1_ltd": unit_t1_ltd,
            "unit_t1_stress": unit_t1_stress,
            "unit_t1_exp": unit_t1_exp,
            "unit_t1_spot_ltd": unit_t1_spot_ltd,
            "unit_t1_exit_ltd": unit_t1_exit_ltd,
            "unit_t1_exit_exp": unit_t1_exit_exp,
            "unit_t2_ltd": unit_t2_ltd,
            "unit_t2_stress": unit_t2_stress,
            "unit_t2_exp": unit_t2_exp,
            "unit_t2_spot_ltd": unit_t2_spot_ltd,
            "unit_t2_exit_ltd": unit_t2_exit_ltd,
            "unit_t2_exit_exp": unit_t2_exit_exp,
        })

    return week_caches


# =====================================================================
# 3. Cached Fast Structure Selector & Backtest Engine
# =====================================================================
def select_and_mark_week_cached(wk: Dict, cfg: BacktestConfig) -> Optional[Dict]:
    w1, w2, w3 = cfg.ratios
    S0, S_exit, S_grid = wk["S0"], wk["S_exit"], wk["S_grid"]
    c1, c2 = wk["c1"], wk["c2"]
    c1_exit, c2_exit = wk["c1_exit"], wk["c2_exit"]
    d1_map, iv1_map, th1_map = wk["d1_map"], wk["iv1_map"], wk["th1_map"]
    iv2_map, th2_map = wk["iv2_map"], wk["th2_map"]

    all_k1 = sorted(d1_map.keys())
    # Enforce HARD FLOOR: delta_K2 > 0.30 (strictly greater than 30 delta)
    k2_pool = [k for k in sorted(iv2_map.keys()) if cfg.otm_min_delta < d1_map[k] <= cfg.otm_max_delta]
    if not k2_pool:
        above_30 = [k for k in sorted(iv2_map.keys()) if d1_map[k] > cfg.otm_min_delta]
        k2_pool = sorted(above_30, key=lambda k: d1_map[k])[:5]
    if not k2_pool:
        return None
    k2_pool = sorted(k2_pool)

    k1_pool = [k for k in all_k1 if cfg.itm_delta_bounds[0] <= d1_map[k] <= cfg.itm_delta_bounds[1]]
    if not k1_pool:
        k1_pool = all_k1
    k1_pool = sorted(k1_pool, key=lambda k: abs(d1_map[k] - 0.61))

    strict_best: Optional[Tuple[float, Tuple[float, float, float, float]]] = None
    relaxed_best: Optional[Tuple[float, Tuple[float, float, float, float]]] = None

    for k2 in k2_pool:
        right_idx = np.where(S_grid > k2)[0]
        if len(right_idx) == 0:
            continue
        k2_widen_pen = (
            max(0.0, cfg.otm_delta_range[0] - d1_map[k2]) * 15.0
            + max(0.0, d1_map[k2] - cfg.otm_delta_range[1]) * 20.0
        )

        p2 = float(c1.loc[k2, "C_MID"])
        p3 = float(c2.loc[k2, "C_MID"])
        hsp2 = 0.5 * max(0.0, float(c1.loc[k2, "C_ASK"] - c1.loc[k2, "C_BID"]))
        hsp3 = 0.5 * max(0.0, float(c2.loc[k2, "C_ASK"] - c2.loc[k2, "C_BID"]))

        u_k2_ltd = w2 * wk["unit_t1_ltd"][k2] + w3 * wk["unit_t2_ltd"][k2]
        u_k2_str = w2 * wk["unit_t1_stress"][k2] + w3 * wk["unit_t2_stress"][k2]
        spot_k2_ltd = w2 * wk["unit_t1_spot_ltd"][k2] + w3 * wk["unit_t2_spot_ltd"][k2]
        th_k2 = w2 * th1_map[k2] + w3 * th2_map[k2]

        for k1 in k1_pool:
            if k2 <= k1:
                continue

            p1 = float(c1.loc[k1, "C_MID"])
            hsp1 = 0.5 * max(0.0, float(c1.loc[k1, "C_ASK"] - c1.loc[k1, "C_BID"]))
            entry_slip = cfg.slippage_pct_spread * (abs(w1) * hsp1 + abs(w2) * hsp2 + abs(w3) * hsp3)

            debit_mid = float(w1 * p1 + w2 * p2 + w3 * p3)
            debit_exec = float(debit_mid + entry_slip)
            if debit_mid <= 0.0 or debit_exec < cfg.min_entry_debit_pts:
                continue

            net_theta = float(w1 * th1_map[k1] + th_k2)
            val_ltd = w1 * wk["unit_t1_ltd"][k1] + u_k2_ltd
            val_str = w1 * wk["unit_t1_stress"][k1] + u_k2_str

            pnl_curve = val_ltd - debit_mid
            pnl_str = val_str - debit_mid
            pnl_spot_ltd = float(w1 * wk["unit_t1_spot_ltd"][k1] + spot_k2_ltd - debit_mid)

            trough_pos = right_idx[int(np.argmin(pnl_curve[right_idx]))]
            trough_stressed = float(np.min(pnl_str[right_idx]))

            right_convex = (w1 + w2 + w3 > 0) and (pnl_curve[-1] > pnl_curve[trough_pos])
            left_flat = abs(float(pnl_curve[5] - pnl_curve[0])) < 1.8

            ratio_multiple = pnl_spot_ltd / max(debit_mid, 0.1)
            ratio_err = min(abs(ratio_multiple - cfg.target_spot_pnl_multiple), 25.0)
            k1_widen_pen = max(
                0.0, cfg.itm_delta_range[0] - d1_map[k1], d1_map[k1] - cfg.itm_delta_range[1]
            ) * 18.0
            low_pts, high_pts = cfg.target_debit_band_pts
            band_pen = max(0.0, low_pts - debit_exec, debit_exec - high_pts) * 0.6
            trough_pen = 0.0 if trough_stressed > 0 else abs(trough_stressed) * 0.03

            if debit_exec < cfg.max_entry_debit_pts and net_theta > 0 and right_convex and left_flat:
                sc = ratio_err + k2_widen_pen + k1_widen_pen + band_pen + trough_pen
                if strict_best is None or sc < strict_best[0]:
                    strict_best = (sc, (k1, k2, debit_mid, debit_exec))

            if cfg.always_enter_weekly:
                over_cap_pen = max(0.0, debit_exec - cfg.max_entry_debit_pts) * 60.0
                theta_pen = 0.0 if net_theta > 0 else (abs(net_theta) * 10.0 + 15.0)
                shape_pen = (0.0 if right_convex else 20.0) + (0.0 if left_flat else 8.0)
                rsc = (
                    over_cap_pen + theta_pen + shape_pen + k2_widen_pen + k1_widen_pen + band_pen + 0.25 * ratio_err
                )
                if relaxed_best is None or rsc < relaxed_best[0]:
                    relaxed_best = (rsc, (k1, k2, debit_mid, debit_exec))

    chosen = strict_best[1] if strict_best is not None else (relaxed_best[1] if relaxed_best is not None else None)
    if chosen is None:
        return None

    k1, k2, debit_mid, debit_exec = chosen

    # Compute and cache ALL curves (LTD, Stressed LTD, T1 Expiry) + Thursday close realized mark
    val_ltd_curve = w1 * wk["unit_t1_ltd"][k1] + w2 * wk["unit_t1_ltd"][k2] + w3 * wk["unit_t2_ltd"][k2]
    val_ltd_stressed = w1 * wk["unit_t1_stress"][k1] + w2 * wk["unit_t1_stress"][k2] + w3 * wk["unit_t2_stress"][k2]
    val_exp_curve = w1 * wk["unit_t1_exp"][k1] + w2 * wk["unit_t1_exp"][k2] + w3 * wk["unit_t2_exp"][k2]

    pnl_spot_ltd = float(
        w1 * wk["unit_t1_spot_ltd"][k1] + w2 * wk["unit_t1_spot_ltd"][k2] + w3 * wk["unit_t2_spot_ltd"][k2] - debit_mid
    )
    proj_ltd_val_at_exit = float(
        w1 * wk["unit_t1_exit_ltd"][k1] + w2 * wk["unit_t1_exit_ltd"][k2] + w3 * wk["unit_t2_exit_ltd"][k2]
    )
    proj_exp_val_at_exit = float(
        w1 * wk["unit_t1_exit_exp"][k1] + w2 * wk["unit_t1_exit_exp"][k2] + w3 * wk["unit_t2_exit_exp"][k2]
    )

    # Thursday close market pricing
    bid1, ask1 = float(c1_exit.loc[k1, "C_BID"]), float(c1_exit.loc[k1, "C_ASK"])
    bid2, ask2 = float(c1_exit.loc[k2, "C_BID"]), float(c1_exit.loc[k2, "C_ASK"])
    bid3, ask3 = float(c2_exit.loc[k2, "C_BID"]), float(c2_exit.loc[k2, "C_ASK"])

    exit_p1_mid = 0.5 * (bid1 + ask1)
    exit_p2_mid = 0.5 * (bid2 + ask2)
    exit_p3_mid = 0.5 * (bid3 + ask3)

    exit_slip = cfg.slippage_pct_spread * (
        abs(w1) * 0.5 * max(0.0, ask1 - bid1)
        + abs(w2) * 0.5 * max(0.0, ask2 - bid2)
        + abs(w3) * 0.5 * max(0.0, ask3 - bid3)
    )
    exit_val_exec = float(w1 * exit_p1_mid + w2 * exit_p2_mid + w3 * exit_p3_mid - exit_slip)
    pnl_pts = exit_val_exec - debit_exec
    pnl_usd = pnl_pts * cfg.contract_multiplier

    return {
        "week_num": wk["week_num"],
        "entry_date": wk["entry_date"],
        "exit_date": wk["exit_date"],
        "t1_date": wk["t1_date"],
        "t2_date": wk["t2_date"],
        "S_entry": S0,
        "S_exit": S_exit,
        "K1": float(k1),
        "K2": float(k2),
        "delta_K1": float(d1_map[k1]),
        "delta_K2": float(d1_map[k2]),
        "entry_p1_mid": float(c1.loc[k1, "C_MID"]),
        "entry_p2_mid": float(c1.loc[k2, "C_MID"]),
        "entry_p3_mid": float(c2.loc[k2, "C_MID"]),
        "exit_p1_mid": exit_p1_mid,
        "exit_p2_mid": exit_p2_mid,
        "exit_p3_mid": exit_p3_mid,
        "debit_mid": debit_mid,
        "debit_exec": debit_exec,
        "entry_debit_usd": debit_exec * cfg.contract_multiplier,
        "exit_value_pts": exit_val_exec,
        "exit_value_usd": exit_val_exec * cfg.contract_multiplier,
        "proj_ltd_val_at_exit_pts": proj_ltd_val_at_exit,
        "proj_exp_val_at_exit_pts": proj_exp_val_at_exit,
        "pnl_pts": pnl_pts,
        "pnl_usd": pnl_usd,
        "spot_debit_multiple": float(pnl_spot_ltd / max(debit_mid, 0.1)),
        "S_grid": S_grid,
        "val_ltd_curve": val_ltd_curve,
        "val_ltd_stressed": val_ltd_stressed,
        "val_exp_curve": val_exp_curve,
    }


RATIO_RESULT_CACHE: Dict[Tuple, Tuple[pd.DataFrame, Dict, Dict[int, Dict]]] = {}


def get_cached_backtest(
    week_caches: List[Dict],
    ratios: Tuple[float, float, float],
    max_debit_pts: float = 10.0,
    otm_min_delta: float = 0.30,
) -> Tuple[pd.DataFrame, Dict, Dict[int, Dict]]:
    """Returns cached (trades_df, summary_metrics, week_dict) for a ratio tuple; computes & caches on miss."""
    cache_key = (tuple(round(float(x), 4) for x in ratios), round(float(max_debit_pts), 4), round(float(otm_min_delta), 4))
    if cache_key in RATIO_RESULT_CACHE:
        return RATIO_RESULT_CACHE[cache_key]

    cfg = BacktestConfig(
        ratios=cache_key[0],
        max_entry_debit_pts=max_debit_pts,
        target_debit_band_pts=(min(1.0, max_debit_pts * 0.2), max_debit_pts * 0.95),
        otm_min_delta=otm_min_delta,
        always_enter_weekly=True,
    )

    records = []
    week_map: Dict[int, Dict] = {}
    for wk in week_caches:
        rec = select_and_mark_week_cached(wk, cfg)
        if rec is not None:
            records.append(rec)
            week_map[wk["week_num"]] = rec

    trades_df = pd.DataFrame(records)
    if trades_df.empty:
        return trades_df, {}, {}

    trades_df["cum_pnl_usd"] = trades_df["pnl_usd"].cumsum()
    trades_df["equity"] = cfg.starting_equity + trades_df["cum_pnl_usd"]

    prev_eq = trades_df["equity"].shift(1).fillna(cfg.starting_equity)
    trades_df["weekly_ret"] = trades_df["pnl_usd"] / np.where(prev_eq > 0, prev_eq, cfg.starting_equity)

    peak = np.maximum(cfg.starting_equity, trades_df["equity"].cummax())
    dd_usd = trades_df["equity"] - peak
    dd_pct = dd_usd / peak
    trades_df["drawdown_usd"] = dd_usd
    trades_df["drawdown_pct"] = dd_pct * 100.0

    n_weeks = len(trades_df)
    end_eq = float(trades_df["equity"].iloc[-1])
    total_ret = (end_eq / cfg.starting_equity) - 1.0
    cagr = (end_eq / cfg.starting_equity) ** (52.0 / max(n_weeks, 1)) - 1.0 if end_eq > 0 else np.nan
    vol_ann = trades_df["weekly_ret"].std(ddof=1) * np.sqrt(52.0)
    sharpe = (trades_df["weekly_ret"].mean() * 52.0) / vol_ann if vol_ann > 0 else np.nan
    downside = trades_df.loc[trades_df["weekly_ret"] < 0, "weekly_ret"]
    down_vol = np.sqrt((downside**2).sum() / max(n_weeks, 1)) * np.sqrt(52.0)
    sortino = (trades_df["weekly_ret"].mean() * 52.0) / down_vol if down_vol > 0 else np.nan

    gross_win = trades_df.loc[trades_df["pnl_usd"] > 0, "pnl_usd"].sum()
    gross_loss = abs(trades_df.loc[trades_df["pnl_usd"] < 0, "pnl_usd"].sum())

    r_disp = tuple(int(x) if float(x).is_integer() else round(float(x), 2) for x in cache_key[0])
    metrics = {
        "Ratios": str(r_disp),
        "Trades": n_weeks,
        "Starting Equity": f"${cfg.starting_equity:,.0f}",
        "Ending Equity": f"${end_eq:,.2f}",
        "Total PnL": f"{'+' if trades_df['pnl_usd'].sum() >= 0 else '-'}${abs(trades_df['pnl_usd'].sum()):,.2f}",
        "Total Return": f"{total_ret * 100.0:+.2f}%",
        "Ann. Return": f"{cagr * 100.0:+.2f}%" if np.isfinite(cagr) else "N/A",
        "Avg Debit": f"${trades_df['entry_debit_usd'].mean():,.2f} ({trades_df['debit_exec'].mean():.2f} pts)",
        "Max Debit": f"${trades_df['entry_debit_usd'].max():,.2f} ({trades_df['debit_exec'].max():.2f} pts)",
        "Min K2 Delta": f"{trades_df['delta_K2'].min():.3f}",
        "Sharpe": f"{sharpe:.2f}" if np.isfinite(sharpe) else "N/A",
        "Sortino": f"{sortino:.2f}" if np.isfinite(sortino) else "N/A",
        "Max DD ($)": f"-${abs(dd_usd.min()):,.2f}",
        "Max DD (%)": f"{dd_pct.min() * 100.0:.2f}%",
        "Win Rate": f"{(trades_df['pnl_usd'] > 0).mean() * 100.0:.1f}%",
        "Profit Factor": f"{gross_win / gross_loss:.2f}" if gross_loss > 0 else "Inf",
        "Avg Spot/Debit": f"{trades_df['spot_debit_multiple'].mean():.2f}x",
    }

    result = (trades_df, metrics, week_map)
    RATIO_RESULT_CACHE[cache_key] = result
    return result


def parse_ratios_text(text: str) -> List[Tuple[float, float, float]]:
    """Parses semicolon or newline separated ratio triplets like '(-10, -30, 50); (-10, -33, 50)'."""
    ratios: List[Tuple[float, float, float]] = []
    chunks = re.split(r"[;\n]+", text.strip())
    for ch in chunks:
        nums = re.findall(r"[-+]?\d*\.?\d+", ch)
        if len(nums) == 3:
            tup = (float(nums[0]), float(nums[1]), float(nums[2]))
            if tup not in ratios:
                ratios.append(tup)
    return ratios


# =====================================================================
# 4. Plotly Dash Interactive Browser App
# =====================================================================
def create_dash_app(week_caches: List[Dict]) -> Dash:
    default_ratios = [
        (-10, -30, 50),
        (-10, -33, 50),
        (-12, -25, 50),
        (-9, -35, 50),
        (-11, -30, 50),
    ]
    for r_tup in default_ratios:
        get_cached_backtest(week_caches, r_tup, max_debit_pts=10.0, otm_min_delta=0.30)

    max_weeks = len(week_caches)
    slider_marks = {
        w["week_num"]: {
            "label": f"W{w['week_num']}\n{w['exit_date'][5:]}",
            "style": {"fontSize": "10px"},
        }
        for w in week_caches
        if w["week_num"] == 1 or w["week_num"] == max_weeks or w["week_num"] % 4 == 0
    }

    default_text = "; ".join(f"({a}, {b}, {c})" for a, b, c in default_ratios)

    app = Dash(__name__)
    app.title = "2023 SPX Ratio-Diagonal Backtest Explorer"

    card_style = {
        "backgroundColor": "#ffffff",
        "border": "1px solid #d8dee4",
        "borderRadius": "8px",
        "padding": "14px 18px",
        "marginBottom": "14px",
        "boxShadow": "0 1px 3px rgba(0,0,0,0.04)",
    }

    app.layout = html.Div(
        style={"fontFamily": "Inter, -apple-system, Segoe UI, Arial, sans-serif", "backgroundColor": "#f4f6f9", "padding": "18px 24px"},
        children=[
            html.H2(
                "2023 SPX Weekly Ratio-Diagonal Explorer (Cached BSM Model vs. Realized Thursday Close)",
                style={"margin": "0 0 12px 0", "color": "#1f2328"},
            ),

            # Top Control Bar: Ratio Editor + Strategy / Plot Toggles
            html.Div(
                style=card_style,
                children=[
                    html.Div(
                        style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "alignItems": "flex-end"},
                        children=[
                            html.Div(
                                style={"flex": "2.4", "minWidth": "340px"},
                                children=[
                                    html.Label(
                                        "Active Leg Ratios (ITM_Fri, OTM_Fri, OTM_Tue) — separated by ';' (edit or add any ratio):",
                                        style={"fontWeight": "600", "fontSize": "13px", "display": "block", "marginBottom": "5px"},
                                    ),
                                    dcc.Input(
                                        id="ratios-input",
                                        type="text",
                                        value=default_text,
                                        debounce=False,
                                        style={
                                            "width": "100%",
                                            "padding": "8px 10px",
                                            "borderRadius": "6px",
                                            "border": "1px solid #cbd5e1",
                                            "fontSize": "13.5px",
                                            "boxSizing": "border-box",
                                        },
                                    ),
                                ],
                            ),
                            html.Div(
                                style={"display": "flex", "gap": "6px", "alignItems": "flex-end"},
                                children=[
                                    dcc.Input(id="add-w1", type="number", placeholder="w1 (-10)", value=-10, style={"width": "72px", "padding": "7px"}),
                                    dcc.Input(id="add-w2", type="number", placeholder="w2 (-32)", value=-32, style={"width": "72px", "padding": "7px"}),
                                    dcc.Input(id="add-w3", type="number", placeholder="w3 (50)", value=50, style={"width": "72px", "padding": "7px"}),
                                    html.Button(
                                        "+ Add Ratio",
                                        id="add-ratio-btn",
                                        n_clicks=0,
                                        style={
                                            "padding": "8px 13px",
                                            "backgroundColor": "#1b6ca8",
                                            "color": "white",
                                            "border": "none",
                                            "borderRadius": "6px",
                                            "cursor": "pointer",
                                            "fontWeight": "600",
                                        },
                                    ),
                                ],
                            ),
                            html.Div(
                                children=[
                                    html.Label("Max Debit Cap (pts):", style={"fontWeight": "600", "fontSize": "12.5px", "display": "block", "marginBottom": "4px"}),
                                    dcc.Input(
                                        id="max-debit-input",
                                        type="number",
                                        value=10.0,
                                        min=0.5,
                                        max=100.0,
                                        step=0.5,
                                        style={"width": "90px", "padding": "7px", "borderRadius": "6px", "border": "1px solid #cbd5e1"},
                                    ),
                                ]
                            ),
                            html.Div(
                                children=[
                                    html.Label("Portfolio Curve:", style={"fontWeight": "600", "fontSize": "12.5px", "display": "block", "marginBottom": "4px"}),
                                    dcc.RadioItems(
                                        id="portfolio-mode",
                                        options=[
                                            {"label": " Equity ($100k)", "value": "equity"},
                                            {"label": " Cum PnL ($0)", "value": "pnl"},
                                        ],
                                        value="equity",
                                        inline=True,
                                        style={"fontSize": "13px", "display": "flex", "gap": "10px"},
                                    ),
                                ]
                            ),
                        ],
                    ),
                ],
            ),

            # Section 1: Equity / Cumulative PnL + Drawdown Subplot
            html.Div(
                style=card_style,
                children=[
                    html.Div(
                        "Tip: Click any week's point on the Equity/PnL curve below (or drag the Week Slider) to inspect its model vs. realized structure curve.",
                        style={"fontSize": "12px", "color": "#57606a", "marginBottom": "4px"},
                    ),
                    dcc.Graph(id="equity-drawdown-graph", style={"height": "500px"}),
                ],
            ),

            # Section 2: Full Performance Metrics Comparison Table
            html.Div(
                style=card_style,
                children=[
                    html.H4("2023 Multi-Ratio Performance & Debit Metrics ($100 Multiplier | K2 Delta > 0.30)", style={"margin": "0 0 10px 0", "color": "#1f2328"}),
                    dash_table.DataTable(
                        id="metrics-table",
                        style_table={"overflowX": "auto"},
                        style_header={
                            "backgroundColor": "#1b6ca8",
                            "color": "white",
                            "fontWeight": "bold",
                            "fontSize": "12.5px",
                            "textAlign": "center",
                        },
                        style_cell={
                            "padding": "7px 10px",
                            "fontSize": "12.5px",
                            "textAlign": "center",
                            "border": "1px solid #e1e4e8",
                        },
                        style_data_conditional=[
                            {"if": {"row_index": "odd"}, "backgroundColor": "#f8fafc"},
                            {"if": {"column_id": "Ratios"}, "fontWeight": "bold", "backgroundColor": "#eef3f8"},
                        ],
                    ),
                ],
            ),

            # Section 3: Interactive Week Slider + Model vs. Realized Curve Explorer
            html.Div(
                style=card_style,
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "12px", "marginBottom": "10px"},
                        children=[
                            html.H4(id="week-header-title", style={"margin": "0", "color": "#1f2328"}),
                            html.Div(
                                style={"display": "flex", "gap": "18px", "alignItems": "center", "flexWrap": "wrap"},
                                children=[
                                    dcc.Checklist(
                                        id="curve-layers",
                                        options=[
                                            {"label": " Projected LTD", "value": "ltd"},
                                            {"label": " Stressed LTD (-10% IV)", "value": "stress"},
                                            {"label": " Projected T1 Expiry", "value": "exp"},
                                        ],
                                        value=["ltd", "stress", "exp"],
                                        inline=True,
                                        style={"fontSize": "13px", "display": "flex", "gap": "12px"},
                                    ),
                                    dcc.RadioItems(
                                        id="week-y-mode",
                                        options=[
                                            {"label": " Net PnL (Value - Debit)", "value": "pnl"},
                                            {"label": " Closing Structure Price", "value": "val"},
                                        ],
                                        value="pnl",
                                        inline=True,
                                        style={"fontSize": "13px", "display": "flex", "gap": "10px"},
                                    ),
                                    dcc.RadioItems(
                                        id="week-unit",
                                        options=[
                                            {"label": " SPX Pts", "value": "pts"},
                                            {"label": " USD ($)", "value": "usd"},
                                        ],
                                        value="pts",
                                        inline=True,
                                        style={"fontSize": "13px", "display": "flex", "gap": "10px"},
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        style={"padding": "4px 12px 18px 12px"},
                        children=[
                            dcc.Slider(
                                id="week-slider",
                                min=1,
                                max=max_weeks,
                                step=1,
                                value=1,
                                marks=slider_marks,
                                tooltip={"placement": "top", "always_visible": True},
                                updatemode="drag",
                            ),
                        ],
                    ),
                    dcc.Graph(id="week-curve-graph", style={"height": "520px"}),
                    html.H5("Selected Week — Entry Selection vs. Actual Thursday Close Pricing Breakdown", style={"margin": "14px 0 8px 0", "color": "#1f2328"}),
                    dash_table.DataTable(
                        id="week-detail-table",
                        style_table={"overflowX": "auto"},
                        style_header={
                            "backgroundColor": "#24292f",
                            "color": "white",
                            "fontWeight": "bold",
                            "fontSize": "12px",
                            "textAlign": "center",
                        },
                        style_cell={
                            "padding": "6px 9px",
                            "fontSize": "12px",
                            "textAlign": "center",
                            "border": "1px solid #e1e4e8",
                        },
                        style_data_conditional=[
                            {"if": {"row_index": "odd"}, "backgroundColor": "#f8fafc"},
                        ],
                    ),
                ],
            ),
        ],
    )

    # Callback 1: Append a new ratio tuple via the "+ Add Ratio" button
    @app.callback(
        Output("ratios-input", "value"),
        Input("add-ratio-btn", "n_clicks"),
        State("add-w1", "value"),
        State("add-w2", "value"),
        State("add-w3", "value"),
        State("ratios-input", "value"),
        prevent_initial_call=True,
    )
    def append_ratio(_, w1, w2, w3, current_text):
        if w1 is None or w2 is None or w3 is None:
            return current_text
        existing = parse_ratios_text(current_text or "")
        new_tup = (float(w1), float(w2), float(w3))
        if new_tup not in existing:
            existing.append(new_tup)
        return "; ".join(
            f"({int(a) if a.is_integer() else a}, {int(b) if b.is_integer() else b}, {int(c) if c.is_integer() else c})"
            for a, b, c in existing
        )

    # Callback 2: Clicking any point on the Equity/PnL chart jumps the Week Slider to that week
    @app.callback(
        Output("week-slider", "value"),
        Input("equity-drawdown-graph", "clickData"),
        State("week-slider", "value"),
        prevent_initial_call=True,
    )
    def sync_slider_from_click(click_data, current_week):
        if not click_data or "points" not in click_data:
            return current_week
        pt = click_data["points"][0]
        custom = pt.get("customdata")
        if custom and isinstance(custom, list) and custom[0] is not None:
            w_clicked = int(custom[0])
            if 1 <= w_clicked <= max_weeks:
                return w_clicked
        return current_week

    # Callback 3: Update Equity/PnL + Drawdown chart & Full Metrics Table (cached per ratio)
    @app.callback(
        Output("equity-drawdown-graph", "figure"),
        Output("metrics-table", "data"),
        Output("metrics-table", "columns"),
        Input("ratios-input", "value"),
        Input("max-debit-input", "value"),
        Input("portfolio-mode", "value"),
        Input("week-slider", "value"),
    )
    def update_portfolio_views(ratios_text, max_debit_pts, portfolio_mode, selected_week):
        ratio_list = parse_ratios_text(ratios_text or "")
        if not ratio_list:
            ratio_list = [(-10.0, -33.0, 50.0)]
        max_deb = float(max_debit_pts) if max_debit_pts else 10.0

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07,
            row_heights=[0.70, 0.30],
            subplot_titles=(
                "Account Equity ($100,000 Baseline)" if portfolio_mode == "equity" else "Cumulative PnL ($0 Baseline)",
                "Underwater Drawdown (%)",
            ),
        )

        y_col = "equity" if portfolio_mode == "equity" else "cum_pnl_usd"
        baseline = 100_000.0 if portfolio_mode == "equity" else 0.0
        metrics_rows = []
        selected_exit_date = week_caches[selected_week - 1]["exit_date"] if 1 <= selected_week <= max_weeks else None

        for idx, r_tup in enumerate(ratio_list):
            color = PALETTE[idx % len(PALETTE)]
            t_df, m, _ = get_cached_backtest(week_caches, r_tup, max_debit_pts=max_deb, otm_min_delta=0.30)
            if t_df.empty:
                continue
            metrics_rows.append(m)

            x_dates = [t_df["entry_date"].iloc[0]] + t_df["exit_date"].tolist()
            y_vals = [baseline] + t_df[y_col].tolist()
            dd_vals = [0.0] + t_df["drawdown_pct"].tolist()
            wk_nums = [[None]] + [[int(w)] for w in t_df["week_num"].tolist()]

            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=y_vals,
                    customdata=wk_nums,
                    mode="lines+markers",
                    marker=dict(size=5.5),
                    line=dict(width=2.2, color=color),
                    name=f"{m['Ratios']} ({m['Total PnL']})",
                    hovertemplate="Exit: %{x}<br>Value: $%{y:,.2f}<extra>" + m["Ratios"] + "</extra>",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=dd_vals,
                    customdata=wk_nums,
                    mode="lines",
                    line=dict(width=1.6, color=color),
                    fill="tozeroy" if idx == 0 else None,
                    name=f"{m['Ratios']} DD",
                    showlegend=False,
                    hovertemplate="Exit: %{x}<br>Drawdown: %{y:.2f}%<extra>" + m["Ratios"] + "</extra>",
                ),
                row=2,
                col=1,
            )

        fig.add_hline(y=baseline, line_dash="dash", line_color="gray", row=1, col=1)
        if selected_exit_date:
            fig.add_vline(
                x=selected_exit_date,
                line_width=1.8,
                line_dash="dot",
                line_color="#d62728",
            )

        fig.update_layout(
            template="plotly_white",
            margin=dict(l=55, r=25, t=42, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
            hovermode="x unified",
        )
        fig.update_yaxes(title_text="Equity ($)" if portfolio_mode == "equity" else "Cum PnL ($)", row=1, col=1)
        fig.update_yaxes(title_text="DD (%)", row=2, col=1)

        cols = [{"name": k, "id": k} for k in metrics_rows[0].keys()] if metrics_rows else []
        return fig, metrics_rows, cols

    # Callback 4: Update Selected Week Model vs. Realized Curves & Leg Pricing Table (0 ms cache lookup)
    @app.callback(
        Output("week-header-title", "children"),
        Output("week-curve-graph", "figure"),
        Output("week-detail-table", "data"),
        Output("week-detail-table", "columns"),
        Input("week-slider", "value"),
        Input("ratios-input", "value"),
        Input("max-debit-input", "value"),
        Input("curve-layers", "value"),
        Input("week-y-mode", "value"),
        Input("week-unit", "value"),
    )
    def update_week_inspector(week_num, ratios_text, max_debit_pts, layers, y_mode, y_unit):
        ratio_list = parse_ratios_text(ratios_text or "")
        if not ratio_list:
            ratio_list = [(-10.0, -33.0, 50.0)]
        max_deb = float(max_debit_pts) if max_debit_pts else 10.0
        layers = set(layers or ["ltd"])

        wk_meta = week_caches[week_num - 1]
        S0, S_exit = wk_meta["S0"], wk_meta["S_exit"]
        mult = 100.0 if y_unit == "usd" else 1.0
        unit_label = "USD ($)" if y_unit == "usd" else "SPX Index Pts"

        header = (
            f"Week {week_num} / {max_weeks}  |  Entry (Fri): {wk_meta['entry_date']} (S0={S0:.2f})  →  "
            f"Exit (Thu Close): {wk_meta['exit_date']} (Actual Spot={S_exit:.2f}, {S_exit - S0:+.2f} pts)  |  "
            f"T1={wk_meta['t1_date']}, T2={wk_meta['t2_date']}"
        )

        fig = go.Figure()
        detail_rows = []

        for idx, r_tup in enumerate(ratio_list):
            color = PALETTE[idx % len(PALETTE)]
            _, m, week_map = get_cached_backtest(week_caches, r_tup, max_debit_pts=max_deb, otm_min_delta=0.30)
            rec = week_map.get(week_num)
            if rec is None:
                continue

            r_label = m["Ratios"]
            S_grid = rec["S_grid"]
            offset = 0.0 if y_mode == "val" else rec["debit_exec"]

            y_ltd = (rec["val_ltd_curve"] - offset) * mult
            y_str = (rec["val_ltd_stressed"] - offset) * mult
            y_exp = (rec["val_exp_curve"] - offset) * mult

            y_actual = (rec["exit_value_pts"] - offset) * mult
            y_model_ltd_exit = (rec["proj_ltd_val_at_exit_pts"] - offset) * mult

            if "ltd" in layers:
                fig.add_trace(
                    go.Scatter(
                        x=S_grid,
                        y=y_ltd,
                        mode="lines",
                        line=dict(color=color, width=2.4),
                        name=f"{r_label} LTD (K1={rec['K1']:.0f}, K2={rec['K2']:.0f})",
                    )
                )
            if "stress" in layers:
                fig.add_trace(
                    go.Scatter(
                        x=S_grid,
                        y=y_str,
                        mode="lines",
                        line=dict(color=color, width=1.5, dash="dash"),
                        opacity=0.75,
                        name=f"{r_label} LTD -10% IV",
                    )
                )
            if "exp" in layers:
                fig.add_trace(
                    go.Scatter(
                        x=S_grid,
                        y=y_exp,
                        mode="lines",
                        line=dict(color=color, width=1.8, dash="dot"),
                        opacity=0.85,
                        name=f"{r_label} T1 Expiry",
                    )
                )

            # Model LTD point at S_exit (circle) vs Actual Realized Thursday Close Pricing (star)
            fig.add_trace(
                go.Scatter(
                    x=[S_exit],
                    y=[y_model_ltd_exit],
                    mode="markers",
                    marker=dict(color=color, size=9, symbol="circle-open", line=dict(width=2, color=color)),
                    name=f"{r_label} Model LTD @ Close ({y_model_ltd_exit:+,.2f})" if y_mode == "pnl" else f"{r_label} Model LTD Price ({y_model_ltd_exit:,.2f})",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[S_exit],
                    y=[y_actual],
                    mode="markers",
                    marker=dict(color=color, size=15, symbol="star", line=dict(width=1.1, color="#111111")),
                    name=(
                        f"{r_label} Actual Thu Close: Price={rec['exit_value_pts']:.2f} pts | "
                        f"PnL={rec['pnl_pts']:+.2f} pts (${rec['pnl_usd']:+,.0f})"
                    ),
                )
            )

            detail_rows.append({
                "Ratios": r_label,
                "K1 (Δ)": f"{rec['K1']:.0f} ({rec['delta_K1']:.3f})",
                "K2 (Δ)": f"{rec['K2']:.0f} ({rec['delta_K2']:.3f})",
                "Entry Mids (p1 / p2 / p3)": f"{rec['entry_p1_mid']:.2f} / {rec['entry_p2_mid']:.2f} / {rec['entry_p3_mid']:.2f}",
                "Thu Close Mids (p1 / p2 / p3)": f"{rec['exit_p1_mid']:.2f} / {rec['exit_p2_mid']:.2f} / {rec['exit_p3_mid']:.2f}",
                "Entry Debit": f"{rec['debit_exec']:.2f} pts (${rec['entry_debit_usd']:,.0f})",
                "Model LTD @ S_exit": f"{rec['proj_ltd_val_at_exit_pts']:.2f} pts (${rec['proj_ltd_val_at_exit_pts']*100:,.0f})",
                "Model Exp @ S_exit": f"{rec['proj_exp_val_at_exit_pts']:.2f} pts (${rec['proj_exp_val_at_exit_pts']*100:,.0f})",
                "Actual Thu Close Price": f"{rec['exit_value_pts']:.2f} pts (${rec['exit_value_usd']:,.0f})",
                "Realized PnL": f"{rec['pnl_pts']:+.2f} pts (${rec['pnl_usd']:+,.0f})",
            })

        fig.add_vline(
            x=S0,
            line_dash="dot",
            line_color="#1f2328",
            line_width=1.5,
            annotation_text=f"Entry S0 ({S0:.1f})",
            annotation_position="top left",
        )
        fig.add_vline(
            x=S_exit,
            line_dash="solid",
            line_color="#d62728",
            line_width=2.0,
            annotation_text=f"Thu Close ({S_exit:.1f})",
            annotation_position="top right",
        )
        fig.add_hline(y=0.0, line_color="gray", line_width=1.0)

        y_title = f"{'Structure Net PnL' if y_mode == 'pnl' else 'Structure Value / Pricing'} ({unit_label})"
        fig.update_layout(
            template="plotly_white",
            margin=dict(l=55, r=25, t=35, b=45),
            xaxis_title="SPX Underlying Price",
            yaxis_title=y_title,
            legend=dict(orientation="v", yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.85)"),
            hovermode="x unified",
        )

        cols = [{"name": k, "id": k} for k in detail_rows[0].keys()] if detail_rows else []
        return header, fig, detail_rows, cols

    return app


if __name__ == "__main__":
    print("Loading 2023 SPX EOD data...")
    spx_df = load_spx_2023_data()

    print("Precomputing & caching weekly BSM market curves (one-time startup)...")
    WEEK_MARKET_CACHE = build_week_market_cache(spx_df, BacktestConfig())
    print(f"Cached {len(WEEK_MARKET_CACHE)} weekly cycles. Launching Dash browser dashboard at http://127.0.0.1:8050 ...")

    dash_app = create_dash_app(WEEK_MARKET_CACHE)
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8050")).start()

    run_fn = getattr(dash_app, "run", None) or getattr(dash_app, "run_server")
    run_fn(debug=False, port=8050)