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

# NYSE full market holidays (2022-2025) for exact business-day counting
NYSE_HOLIDAYS = np.array(
    [
        "2022-12-26",
        "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07",
        "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04",
        "2023-11-23", "2023-12-25",
        "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29",
        "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02",
        "2024-11-28", "2024-12-25",
        "2025-01-01", "2025-01-20",
    ],
    dtype="datetime64[D]",
)


def count_business_days(start_date: str, end_date: str) -> int:
    """
    Counts exact NYSE trading sessions in (start_date, end_date] (close-to-close),
    deleting all weekends and NYSE market holidays.
    """
    d0 = np.datetime64(pd.to_datetime(start_date).strftime("%Y-%m-%d"), "D") + np.timedelta64(1, "D")
    d1 = np.datetime64(pd.to_datetime(end_date).strftime("%Y-%m-%d"), "D") + np.timedelta64(1, "D")
    return int(np.busday_count(d0, d1, holidays=NYSE_HOLIDAYS))


# =====================================================================
# 1. Black-Scholes-Merton Business-Day Model (ACT/251 Daycount)
# =====================================================================
class BSM251:
    DAYCOUNT = 251.0

    @staticmethod
    def call_price(S: np.ndarray, K: float, T_bdays: float, r: float, q: float, sigma: float) -> np.ndarray:
        S_arr = np.asarray(S, dtype=float)
        T = max(float(T_bdays) / BSM251.DAYCOUNT, 1e-9)
        sigma = max(float(sigma), 1e-6)
        sqT = np.sqrt(T)
        d1 = (np.log(S_arr / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
        d2 = d1 - sigma * sqT
        return S_arr * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    @staticmethod
    def call_greeks(S: float, K: float, T_bdays: float, r: float, q: float, sigma: float) -> Dict[str, float]:
        T = max(float(T_bdays) / BSM251.DAYCOUNT, 1e-9)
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
        # Theta per business day (1/251 yr)
        theta = (
            -(S * sigma * disc_q * pdf_d1) / (2.0 * sqT)
            - r * K * disc_r * cdf_d2
            + q * S * disc_q * cdf_d1
        ) / BSM251.DAYCOUNT
        vega = S * disc_q * pdf_d1 * sqT / 100.0
        return {
            "price": float(price),
            "delta": float(delta),
            "gamma": float(gamma),
            "theta": float(theta),
            "vega": float(vega),
        }

    @staticmethod
    def implied_vol_call(mkt_price: float, S: float, K: float, T_bdays: float, r: float, q: float) -> float:
        T = max(float(T_bdays) / BSM251.DAYCOUNT, 1e-9)
        intrinsic = max(0.0, S * np.exp(-q * T) - K * np.exp(-r * T))
        if not np.isfinite(mkt_price) or mkt_price <= intrinsic + 1e-5:
            return np.nan
        try:
            return float(
                brentq(
                    lambda sig: float(BSM251.call_price(S, K, T_bdays, r, q, sig)) - mkt_price,
                    1e-4,
                    5.0,
                    xtol=1e-7,
                )
            )
        except ValueError:
            return np.nan

    @staticmethod
    def imply_dividend_yield(chain_df: pd.DataFrame, S: float, T_bdays: float, r: float) -> float:
        """Implies continuous carry/dividend rate q on 251-business-day time fraction from ATM put-call parity."""
        T = max(float(T_bdays) / BSM251.DAYCOUNT, 1e-6)
        atm = chain_df.iloc[(chain_df["STRIKE"] - S).abs().argsort()[:5]]
        qs = []
        for _, row in atm.iterrows():
            c_mid = 0.5 * (row["C_BID"] + row["C_ASK"])
            p_mid = 0.5 * (row["P_BID"] + row["P_ASK"])
            K = row["STRIKE"]
            lhs = c_mid - p_mid + K * np.exp(-r * T)
            if lhs > 0:
                qs.append(-np.log(lhs / S) / T)
        return float(np.clip(np.nanmedian(qs), -0.08, 0.10)) if qs else 0.015


# Backwards-compatible alias
BSM365 = BSM251


# =====================================================================
# 2. Configuration, Data Loading & One-Time Weekly BSM-251 Pre-Cache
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
    risk_free_rate: float = 0.05
    starting_equity: float = 100_000.0
    contract_multiplier: float = 100.0
    slippage_pct_spread: float = 0.0
    always_enter_weekly: bool = True


def load_spx_2023_data(file_pattern: str = DEFAULT_DATA_PATTERN) -> pd.DataFrame:
    files = sorted(glob.glob(file_pattern))
    if not files:
        files = sorted(glob.glob(str(SCRIPT_DIR / "spx_eod_2023*.csv")))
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
    """Finds the expiry 2 business days after Friday T1 expiry (weekends & holidays excluded)."""
    avail_sorted = sorted(available_expiries)
    if t1_date in all_trading_dates:
        idx = all_trading_dates.index(t1_date)
        if idx + 2 < len(all_trading_dates):
            target = all_trading_dates[idx + 2]
            if target in avail_sorted:
                return target
    future_exps = [e for e in avail_sorted if count_business_days(t1_date, e) >= 2]
    return future_exps[0] if future_exps else None


def build_week_market_cache(full_df: pd.DataFrame, base_cfg: BacktestConfig) -> List[Dict]:
    """
    Precomputes ratio-independent BSM-251 IVs, Greeks, and unit option payoff curves
    using business days only (weekends and NYSE holidays deleted, 251 daycount).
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

        # Exact business-day counts (weekends & NYSE holidays deleted)
        T1_entry_bdays = max(float(count_business_days(entry_date, t1_date)), 1.0)
        T2_entry_bdays = max(float(count_business_days(entry_date, t2_date)), T1_entry_bdays + 1.0)
        gap_bdays = max(float(count_business_days(t1_date, t2_date)), 1.0)

        # At Thursday close (exit_date), remaining trading time is exact business days to T1 and T2
        T1_ltd_bdays = max(float(count_business_days(thursday_exit_date, t1_date)), 1.0)
        T2_ltd_bdays = max(float(count_business_days(thursday_exit_date, t2_date)), T1_ltd_bdays + gap_bdays)

        q1 = BSM251.imply_dividend_yield(c1.reset_index(), S0, T1_entry_bdays, r)
        q2 = BSM251.imply_dividend_yield(c2.reset_index(), S0, T2_entry_bdays, r)

        c1["C_MID"] = 0.5 * (c1["C_BID"] + c1["C_ASK"])
        c2["C_MID"] = 0.5 * (c2["C_BID"] + c2["C_ASK"])

        grid_min = min(S0 * 0.90, S_exit * 0.97)
        grid_max = max(S0 * 1.12, S_exit * 1.03)
        S_grid = np.linspace(grid_min, grid_max, 260)

        c1_sub = c1[(c1.index >= S0 * 0.85) & (c1.index <= S0 * 1.10)]
        iv1_map, d1_map, th1_map = {}, {}, {}
        unit_t1_ltd, unit_t1_stress, unit_t1_exp = {}, {}, {}
        unit_t1_spot_ltd, unit_t1_exit_ltd, unit_t1_exit_exp = {}, {}, {}

        for k, row in c1_sub.iterrows():
            if k not in c1_exit.index:
                continue
            iv = BSM251.implied_vol_call(row["C_MID"], S0, k, T1_entry_bdays, r, q1)
            if np.isfinite(iv):
                g = BSM251.call_greeks(S0, k, T1_entry_bdays, r, q1, iv)
                iv1_map[k], d1_map[k], th1_map[k] = iv, g["delta"], g["theta"]
                unit_t1_ltd[k] = BSM251.call_price(S_grid, k, T1_ltd_bdays, r, q1, iv)
                unit_t1_stress[k] = BSM251.call_price(S_grid, k, T1_ltd_bdays, r, q1, iv * stress_mult)
                unit_t1_exp[k] = np.maximum(S_grid - k, 0.0)
                unit_t1_spot_ltd[k] = float(BSM251.call_price(S0, k, T1_ltd_bdays, r, q1, iv))
                unit_t1_exit_ltd[k] = float(BSM251.call_price(S_exit, k, T1_ltd_bdays, r, q1, iv))
                unit_t1_exit_exp[k] = max(S_exit - k, 0.0)

        if not d1_map:
            continue

        iv2_map, th2_map = {}, {}
        unit_t2_ltd, unit_t2_stress, unit_t2_exp = {}, {}, {}
        unit_t2_spot_ltd, unit_t2_exit_ltd, unit_t2_exit_exp = {}, {}, {}

        for k in sorted(d1_map.keys()):
            if k not in c2.index or k not in c2_exit.index:
                continue
            iv2 = BSM251.implied_vol_call(c2.loc[k, "C_MID"], S0, k, T2_entry_bdays, r, q2)
            if np.isfinite(iv2):
                g2 = BSM251.call_greeks(S0, k, T2_entry_bdays, r, q2, iv2)
                iv2_map[k], th2_map[k] = iv2, g2["theta"]
                unit_t2_ltd[k] = BSM251.call_price(S_grid, k, T2_ltd_bdays, r, q2, iv2)
                unit_t2_stress[k] = BSM251.call_price(S_grid, k, T2_ltd_bdays, r, q2, iv2 * stress_mult)
                unit_t2_exp[k] = BSM251.call_price(S_grid, k, gap_bdays, r, q2, iv2)
                unit_t2_spot_ltd[k] = float(BSM251.call_price(S0, k, T2_ltd_bdays, r, q2, iv2))
                unit_t2_exit_ltd[k] = float(BSM251.call_price(S_exit, k, T2_ltd_bdays, r, q2, iv2))
                unit_t2_exit_exp[k] = float(BSM251.call_price(S_exit, k, gap_bdays, r, q2, iv2))

        if not iv2_map:
            continue

        week_counter += 1
        week_caches.append({
            "week_num": week_counter,
            "entry_date": entry_date,
            "exit_date": thursday_exit_date,
            "t1_date": t1_date,
            "t2_date": t2_date,
            "T1_entry_bdays": T1_entry_bdays,
            "T2_entry_bdays": T2_entry_bdays,
            "T1_ltd_bdays": T1_ltd_bdays,
            "T2_ltd_bdays": T2_ltd_bdays,
            "gap_bdays": gap_bdays,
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
# 3. Cached Fast Structure Selector & Realized vs. Modeled Backtest
# =====================================================================
def select_and_mark_week_cached(wk: Dict, cfg: BacktestConfig) -> Optional[Dict]:
    w1, w2, w3 = cfg.ratios
    S0, S_exit, S_grid = wk["S0"], wk["S_exit"], wk["S_grid"]
    c1, c2 = wk["c1"], wk["c2"]
    c1_exit, c2_exit = wk["c1_exit"], wk["c2_exit"]
    d1_map, th1_map = wk["d1_map"], wk["th1_map"]
    iv2_map, th2_map = wk["iv2_map"], wk["th2_map"]

    all_k1 = sorted(d1_map.keys())
    # HARD FLOOR: delta_K2 > 0.30 (strictly greater than 30 delta)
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
            inst_theta_pen = 0.0 if net_theta > 0 else abs(net_theta) * 2.5

            # Positive carry to Thursday close (pnl_spot_ltd > 0) + debit < cap + convex shape
            if debit_exec < cfg.max_entry_debit_pts and pnl_spot_ltd > 0 and right_convex and left_flat:
                sc = ratio_err + k2_widen_pen + k1_widen_pen + band_pen + trough_pen + inst_theta_pen
                if strict_best is None or sc < strict_best[0]:
                    strict_best = (sc, (k1, k2, debit_mid, debit_exec))

            if cfg.always_enter_weekly:
                over_cap_pen = max(0.0, debit_exec - cfg.max_entry_debit_pts) * 60.0
                carry_pen = 0.0 if pnl_spot_ltd > 0 else (abs(pnl_spot_ltd) * 4.0 + 12.0)
                shape_pen = (0.0 if right_convex else 20.0) + (0.0 if left_flat else 8.0)
                rsc = (
                    over_cap_pen + carry_pen + inst_theta_pen + shape_pen
                    + k2_widen_pen + k1_widen_pen + band_pen + 0.25 * ratio_err
                )
                if relaxed_best is None or rsc < relaxed_best[0]:
                    relaxed_best = (rsc, (k1, k2, debit_mid, debit_exec))

    chosen = strict_best[1] if strict_best is not None else (relaxed_best[1] if relaxed_best is not None else None)
    if chosen is None:
        return None

    k1, k2, debit_mid, debit_exec = chosen

    # BSM-251 Modeled Curves & Point Projections at actual Thursday Close Spot (S_exit)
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

    # Actual Thursday Close Market Pricing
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

    # Realized vs. Modeled PnL (evaluated at actual Thursday S_exit with exact remaining business days)
    pnl_pts = exit_val_exec - debit_exec
    pnl_usd = pnl_pts * cfg.contract_multiplier

    modeled_pnl_pts = proj_ltd_val_at_exit - debit_exec
    modeled_pnl_usd = modeled_pnl_pts * cfg.contract_multiplier

    pnl_diff_pts = pnl_pts - modeled_pnl_pts
    pnl_diff_usd = pnl_usd - modeled_pnl_usd

    return {
        "week_num": wk["week_num"],
        "entry_date": wk["entry_date"],
        "exit_date": wk["exit_date"],
        "t1_date": wk["t1_date"],
        "t2_date": wk["t2_date"],
        "T1_entry_bdays": wk["T1_entry_bdays"],
        "T2_entry_bdays": wk["T2_entry_bdays"],
        "T1_ltd_bdays": wk["T1_ltd_bdays"],
        "T2_ltd_bdays": wk["T2_ltd_bdays"],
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
        "modeled_pnl_pts": modeled_pnl_pts,
        "modeled_pnl_usd": modeled_pnl_usd,
        "pnl_diff_pts": pnl_diff_pts,
        "pnl_diff_usd": pnl_diff_usd,
        "spot_debit_multiple": float(pnl_spot_ltd / max(debit_mid, 0.1)),
        "S_grid": S_grid,
        "val_ltd_curve": val_ltd_curve,
        "val_ltd_stressed": val_ltd_stressed,
        "val_exp_curve": val_exp_curve,
    }


RATIO_RESULT_CACHE: Dict[Tuple, Tuple[pd.DataFrame, Dict, Dict[int, Dict]]] = {}


def format_signed_usd(val: float) -> str:
    return f"+${val:,.2f}" if val >= 0 else f"-${abs(val):,.2f}"


def get_cached_backtest(
    week_caches: List[Dict],
    ratios: Tuple[float, float, float],
    max_debit_pts: float = 10.0,
    otm_min_delta: float = 0.30,
) -> Tuple[pd.DataFrame, Dict, Dict[int, Dict]]:
    cache_key = (
        tuple(round(float(x), 4) for x in ratios),
        round(float(max_debit_pts), 4),
        round(float(otm_min_delta), 4),
    )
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

    trades_df["cum_modeled_pnl_usd"] = trades_df["modeled_pnl_usd"].cumsum()
    trades_df["modeled_equity"] = cfg.starting_equity + trades_df["cum_modeled_pnl_usd"]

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
    vol_ann = trades_df["weekly_ret"].std(ddof=1) * np.sqrt(52.0)
    sharpe = (trades_df["weekly_ret"].mean() * 52.0) / vol_ann if vol_ann > 0 else np.nan
    downside = trades_df.loc[trades_df["weekly_ret"] < 0, "weekly_ret"]
    down_vol = np.sqrt((downside**2).sum() / max(n_weeks, 1)) * np.sqrt(52.0)
    sortino = (trades_df["weekly_ret"].mean() * 52.0) / down_vol if down_vol > 0 else np.nan

    gross_win = trades_df.loc[trades_df["pnl_usd"] > 0, "pnl_usd"].sum()
    gross_loss = abs(trades_df.loc[trades_df["pnl_usd"] < 0, "pnl_usd"].sum())

    realized_tot = float(trades_df["pnl_usd"].sum())
    modeled_tot = float(trades_df["modeled_pnl_usd"].sum())
    diff_tot = realized_tot - modeled_tot
    mae_usd = float(trades_df["pnl_diff_usd"].abs().mean())
    corr = (
        float(trades_df["pnl_usd"].corr(trades_df["modeled_pnl_usd"]))
        if n_weeks > 2 and trades_df["modeled_pnl_usd"].std() > 0
        else np.nan
    )

    r_disp = tuple(int(x) if float(x).is_integer() else round(float(x), 2) for x in cache_key[0])
    metrics = {
        "Ratios": str(r_disp),
        "Trades": n_weeks,
        "Realized PnL": format_signed_usd(realized_tot),
        "Modeled PnL (251d)": format_signed_usd(modeled_tot),
        "Realized - Modeled": format_signed_usd(diff_tot),
        "Weekly MAE": f"${mae_usd:,.0f}",
        "Model Corr": f"{corr:.2f}" if np.isfinite(corr) else "N/A",
        "Total Return": f"{total_ret * 100.0:+.2f}%",
        "Avg Debit": f"${trades_df['entry_debit_usd'].mean():,.0f} ({trades_df['debit_exec'].mean():.2f}p)",
        "Max Debit": f"${trades_df['entry_debit_usd'].max():,.0f} ({trades_df['debit_exec'].max():.2f}p)",
        "Min K2 Δ": f"{trades_df['delta_K2'].min():.3f}",
        "Sharpe": f"{sharpe:.2f}" if np.isfinite(sharpe) else "N/A",
        "Sortino": f"{sortino:.2f}" if np.isfinite(sortino) else "N/A",
        "Max DD": f"{dd_pct.min() * 100.0:.2f}%",
        "Win Rate": f"{(trades_df['pnl_usd'] > 0).mean() * 100.0:.1f}%",
        "Profit Factor": f"{gross_win / gross_loss:.2f}" if gross_loss > 0 else "Inf",
    }

    result = (trades_df, metrics, week_map)
    RATIO_RESULT_CACHE[cache_key] = result
    return result


def parse_ratios_text(text: str) -> List[Tuple[float, float, float]]:
    ratios: List[Tuple[float, float, float]] = []
    chunks = re.split(r"[;\n]+", text.strip())
    for ch in chunks:
        nums = re.findall(r"[-+]?\d*\.?\d+", ch)
        if len(nums) == 3:
            tup = (float(nums[0]), float(nums[1]), float(nums[2]))
            if tup not in ratios:
                ratios.append(tup)
    return ratios


def format_ratio_label(r_tup: Tuple[float, float, float]) -> str:
    return str(tuple(int(x) if float(x).is_integer() else round(float(x), 2) for x in r_tup))


# =====================================================================
# 4. Plotly Dash Interactive Browser App
# =====================================================================
def create_dash_app(week_caches: List[Dict]) -> Dash:
    default_ratios = [
        (-10.0, -30.0, 50.0),
        (-10.0, -33.0, 50.0),
        (-12.0, -25.0, 50.0),
        (-9.0, -35.0, 50.0),
        (-11.0, -30.0, 50.0),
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

    default_text = "; ".join(format_ratio_label(r) for r in default_ratios)
    default_dropdown_opts = [{"label": format_ratio_label(r), "value": format_ratio_label(r)} for r in default_ratios]

    app = Dash(__name__)
    app.title = "2023 SPX Ratio-Diagonal Explorer (BSM-251 Business Days)"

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
                "2023 SPX Weekly Ratio-Diagonal Explorer — Business-Day BSM (ACT/251, Weekends & Holidays Deleted)",
                style={"margin": "0 0 12px 0", "color": "#1f2328"},
            ),

            # Top Control Bar
            html.Div(
                style=card_style,
                children=[
                    html.Div(
                        style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "alignItems": "flex-end"},
                        children=[
                            html.Div(
                                style={"flex": "2.2", "minWidth": "320px"},
                                children=[
                                    html.Label(
                                        "Active Leg Ratios (ITM_Fri, OTM_Fri, OTM_Tue) — separated by ';':",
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
                                    dcc.Input(id="add-w1", type="number", placeholder="w1", value=-10, style={"width": "68px", "padding": "7px"}),
                                    dcc.Input(id="add-w2", type="number", placeholder="w2", value=-32, style={"width": "68px", "padding": "7px"}),
                                    dcc.Input(id="add-w3", type="number", placeholder="w3", value=50, style={"width": "68px", "padding": "7px"}),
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
                                        style={"width": "86px", "padding": "7px", "borderRadius": "6px", "border": "1px solid #cbd5e1"},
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
                                        value="pnl",
                                        inline=True,
                                        style={"fontSize": "13px", "display": "flex", "gap": "10px"},
                                    ),
                                ]
                            ),
                            html.Div(
                                children=[
                                    dcc.Checklist(
                                        id="show-modeled-overlay",
                                        options=[{"label": " Overlay Modeled BSM-251 (Dashed)", "value": "show"}],
                                        value=["show"],
                                        style={"fontSize": "13px", "fontWeight": "600", "paddingBottom": "4px"},
                                    )
                                ]
                            ),
                        ],
                    ),
                ],
            ),

            # Section 1: Realized vs. Modeled Equity / Cumulative PnL + Drawdown
            html.Div(
                style=card_style,
                children=[
                    html.Div(
                        "Solid lines = Realized Thursday Close PnL/Equity | Dashed lines = BSM-251 Modeled PnL/Equity at actual Thursday S_exit. Click any point to inspect that week & ratio.",
                        style={"fontSize": "12px", "color": "#57606a", "marginBottom": "4px"},
                    ),
                    dcc.Graph(id="equity-drawdown-graph", style={"height": "510px"}),
                ],
            ),

            # Section 2: Realized vs. Modeled BSM-251 Performance Metrics Table
            html.Div(
                style=card_style,
                children=[
                    html.H4(
                        "2023 Realized vs. BSM-251 Modeled Metrics ($100 Multiplier | Business Days ACT/251 | K2 Δ > 0.30)",
                        style={"margin": "0 0 10px 0", "color": "#1f2328"},
                    ),
                    dash_table.DataTable(
                        id="metrics-table",
                        style_table={"overflowX": "auto"},
                        style_header={
                            "backgroundColor": "#1b6ca8",
                            "color": "white",
                            "fontWeight": "bold",
                            "fontSize": "12px",
                            "textAlign": "center",
                        },
                        style_cell={
                            "padding": "7px 9px",
                            "fontSize": "12px",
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

            # Section 3: Single-Ratio Weekly Inspector + Week-by-Week Realized vs. Modeled PnL
            html.Div(
                style=card_style,
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "14px", "marginBottom": "12px"},
                        children=[
                            html.H4(id="week-header-title", style={"margin": "0", "color": "#1f2328", "fontSize": "15px"}),
                            html.Div(
                                style={"display": "flex", "gap": "16px", "alignItems": "center", "flexWrap": "wrap"},
                                children=[
                                    html.Div(
                                        style={"display": "flex", "alignItems": "center", "gap": "8px"},
                                        children=[
                                            html.Label("Inspect Ratio:", style={"fontWeight": "700", "fontSize": "13px", "color": "#1f2328"}),
                                            dcc.Dropdown(
                                                id="single-ratio-selector",
                                                options=default_dropdown_opts,
                                                value=format_ratio_label((-10.0, -33.0, 50.0)),
                                                clearable=False,
                                                style={"width": "175px", "fontSize": "13px"},
                                            ),
                                        ],
                                    ),
                                    dcc.Checklist(
                                        id="curve-layers",
                                        options=[
                                            {"label": " Projected LTD (251d)", "value": "ltd"},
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
                    html.H5(
                        "Weekly Realized vs. BSM-251 Modeled PnL Across All Weeks (Click any bar to jump to that week)",
                        style={"margin": "14px 0 4px 0", "color": "#1f2328"},
                    ),
                    dcc.Graph(id="week-pnl-compare-graph", style={"height": "320px"}),
                    html.H5("Selected Ratio & Week — Business-Day BSM-251 vs. Actual Thursday Close Breakdown", style={"margin": "14px 0 8px 0", "color": "#1f2328"}),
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
                    ),
                ],
            ),
        ],
    )

    # Callback 1: Append a new ratio tuple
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
        return "; ".join(format_ratio_label(r) for r in existing)

    # Callback 2: Sync Single-Ratio Dropdown and Week Slider from inputs & chart clicks
    @app.callback(
        Output("single-ratio-selector", "options"),
        Output("single-ratio-selector", "value"),
        Output("week-slider", "value"),
        Input("ratios-input", "value"),
        Input("equity-drawdown-graph", "clickData"),
        Input("week-pnl-compare-graph", "clickData"),
        State("single-ratio-selector", "value"),
        State("week-slider", "value"),
    )
    def sync_ratio_selector_and_week(ratios_text, eq_click, bar_click, current_ratio_val, current_week):
        ratio_list = parse_ratios_text(ratios_text or "")
        if not ratio_list:
            ratio_list = [(-10.0, -33.0, 50.0)]

        labels = [format_ratio_label(r) for r in ratio_list]
        options = [{"label": lbl, "value": lbl} for lbl in labels]

        new_ratio_val = current_ratio_val if current_ratio_val in labels else labels[0]
        new_week = current_week

        if ctx.triggered_id == "equity-drawdown-graph" and eq_click and "points" in eq_click:
            custom = eq_click["points"][0].get("customdata")
            if custom and isinstance(custom, list):
                if custom[0] is not None and 1 <= int(custom[0]) <= max_weeks:
                    new_week = int(custom[0])
                if len(custom) > 1 and custom[1] in labels:
                    new_ratio_val = custom[1]
        elif ctx.triggered_id == "week-pnl-compare-graph" and bar_click and "points" in bar_click:
            custom = bar_click["points"][0].get("customdata")
            if custom and isinstance(custom, list) and custom[0] is not None:
                if 1 <= int(custom[0]) <= max_weeks:
                    new_week = int(custom[0])

        return options, new_ratio_val, new_week

    # Callback 3: Multi-Ratio Realized vs. Modeled Portfolio Chart & Metrics Table
    @app.callback(
        Output("equity-drawdown-graph", "figure"),
        Output("metrics-table", "data"),
        Output("metrics-table", "columns"),
        Input("ratios-input", "value"),
        Input("max-debit-input", "value"),
        Input("portfolio-mode", "value"),
        Input("show-modeled-overlay", "value"),
        Input("week-slider", "value"),
    )
    def update_portfolio_views(ratios_text, max_debit_pts, portfolio_mode, show_modeled_vals, selected_week):
        ratio_list = parse_ratios_text(ratios_text or "")
        if not ratio_list:
            ratio_list = [(-10.0, -33.0, 50.0)]
        max_deb = float(max_debit_pts) if max_debit_pts else 10.0
        show_modeled = "show" in (show_modeled_vals or [])

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.70, 0.30],
            subplot_titles=(
                "Realized vs. BSM-251 Modeled Account Equity ($100,000 Baseline)"
                if portfolio_mode == "equity"
                else "Realized vs. BSM-251 Modeled Cumulative PnL ($0 Baseline)",
                "Realized Underwater Drawdown (%)",
            ),
        )

        y_col = "equity" if portfolio_mode == "equity" else "cum_pnl_usd"
        y_mod_col = "modeled_equity" if portfolio_mode == "equity" else "cum_modeled_pnl_usd"
        baseline = 100_000.0 if portfolio_mode == "equity" else 0.0
        metrics_rows = []
        selected_exit_date = week_caches[selected_week - 1]["exit_date"] if 1 <= selected_week <= max_weeks else None

        for idx, r_tup in enumerate(ratio_list):
            color = PALETTE[idx % len(PALETTE)]
            r_lbl = format_ratio_label(r_tup)
            t_df, m, _ = get_cached_backtest(week_caches, r_tup, max_debit_pts=max_deb, otm_min_delta=0.30)
            if t_df.empty:
                continue
            metrics_rows.append(m)

            x_dates = [t_df["entry_date"].iloc[0]] + t_df["exit_date"].tolist()
            y_vals = [baseline] + t_df[y_col].tolist()
            y_mod_vals = [baseline] + t_df[y_mod_col].tolist()
            dd_vals = [0.0] + t_df["drawdown_pct"].tolist()
            custom_meta = [[None, r_lbl]] + [[int(w), r_lbl] for w in t_df["week_num"].tolist()]

            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=y_vals,
                    customdata=custom_meta,
                    mode="lines+markers",
                    marker=dict(size=5.5),
                    line=dict(width=2.3, color=color),
                    name=f"{r_lbl} Realized ({m['Realized PnL']})",
                    hovertemplate="Exit: %{x}<br>Realized: $%{y:,.2f}<extra>" + r_lbl + "</extra>",
                ),
                row=1,
                col=1,
            )
            if show_modeled:
                fig.add_trace(
                    go.Scatter(
                        x=x_dates,
                        y=y_mod_vals,
                        customdata=custom_meta,
                        mode="lines",
                        line=dict(width=1.8, color=color, dash="dash"),
                        opacity=0.82,
                        name=f"{r_lbl} Modeled 251d ({m['Modeled PnL (251d)']})",
                        hovertemplate="Exit: %{x}<br>Modeled (251d): $%{y:,.2f}<extra>" + r_lbl + " Model</extra>",
                    ),
                    row=1,
                    col=1,
                )

            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=dd_vals,
                    customdata=custom_meta,
                    mode="lines",
                    line=dict(width=1.6, color=color),
                    fill="tozeroy" if idx == 0 else None,
                    name=f"{r_lbl} DD",
                    showlegend=False,
                    hovertemplate="Exit: %{x}<br>Drawdown: %{y:.2f}%<extra>" + r_lbl + "</extra>",
                ),
                row=2,
                col=1,
            )

        fig.add_hline(y=baseline, line_dash="dash", line_color="gray", row=1, col=1)
        if selected_exit_date:
            fig.add_vline(x=selected_exit_date, line_width=1.8, line_dash="dot", line_color="#d62728")

        fig.update_layout(
            template="plotly_white",
            margin=dict(l=60, r=25, t=35, b=95),
            legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="left", x=0.0, font=dict(size=11)),
            hovermode="x unified",
        )
        fig.update_yaxes(title_text="Equity ($)" if portfolio_mode == "equity" else "Cum PnL ($)", row=1, col=1)
        fig.update_yaxes(title_text="DD (%)", row=2, col=1)

        cols = [{"name": k, "id": k} for k in metrics_rows[0].keys()] if metrics_rows else []
        return fig, metrics_rows, cols

    # Callback 4: Single-Ratio Weekly Curve Inspector + All-Weeks Realized vs. Modeled Bar Chart
    @app.callback(
        Output("week-header-title", "children"),
        Output("week-curve-graph", "figure"),
        Output("week-pnl-compare-graph", "figure"),
        Output("week-detail-table", "data"),
        Output("week-detail-table", "columns"),
        Input("week-slider", "value"),
        Input("single-ratio-selector", "value"),
        Input("max-debit-input", "value"),
        Input("curve-layers", "value"),
        Input("week-y-mode", "value"),
        Input("week-unit", "value"),
    )
    def update_week_inspector(week_num, selected_ratio_str, max_debit_pts, layers, y_mode, y_unit):
        parsed = parse_ratios_text(selected_ratio_str or "")
        r_tup = parsed[0] if parsed else (-10.0, -33.0, 50.0)
        r_label = format_ratio_label(r_tup)

        max_deb = float(max_debit_pts) if max_debit_pts else 10.0
        layers = set(layers or ["ltd"])

        wk_meta = week_caches[week_num - 1]
        S0, S_exit = wk_meta["S0"], wk_meta["S_exit"]
        mult = 100.0 if y_unit == "usd" else 1.0
        unit_label = "USD ($)" if y_unit == "usd" else "SPX Index Pts"
        unit_sym = "$" if y_unit == "usd" else "pts"

        t_df, _, week_map = get_cached_backtest(week_caches, r_tup, max_debit_pts=max_deb, otm_min_delta=0.30)
        rec = week_map.get(week_num)

        if rec is not None:
            header = (
                f"Week {week_num}/{max_weeks} | Ratios {r_label} | "
                f"{wk_meta['entry_date']} ({rec['T1_entry_bdays']:.0f}/{rec['T2_entry_bdays']:.0f} bdays) → "
                f"{wk_meta['exit_date']} ({rec['T1_ltd_bdays']:.0f}/{rec['T2_ltd_bdays']:.0f} bdays left) | "
                f"Modeled PnL: {rec['modeled_pnl_pts']:+.2f}p (${rec['modeled_pnl_usd']:+,.0f}) vs. "
                f"Realized PnL: {rec['pnl_pts']:+.2f}p (${rec['pnl_usd']:+,.0f}) "
                f"[Diff: {rec['pnl_diff_pts']:+.2f}p / ${rec['pnl_diff_usd']:+,.0f}]"
            )
        else:
            header = f"Week {week_num}/{max_weeks} | Ratios {r_label}"

        fig = go.Figure()
        detail_rows = []

        if rec is not None:
            S_grid = rec["S_grid"]
            k1, k2 = rec["K1"], rec["K2"]
            offset = 0.0 if y_mode == "val" else rec["debit_exec"]

            y_ltd = (rec["val_ltd_curve"] - offset) * mult
            y_str = (rec["val_ltd_stressed"] - offset) * mult
            y_exp = (rec["val_exp_curve"] - offset) * mult

            y_actual = (rec["exit_value_pts"] - offset) * mult
            y_model_ltd_exit = (rec["proj_ltd_val_at_exit_pts"] - offset) * mult
            y_model_exp_exit = (rec["proj_exp_val_at_exit_pts"] - offset) * mult

            if "ltd" in layers:
                fig.add_trace(
                    go.Scatter(
                        x=S_grid,
                        y=y_ltd,
                        mode="lines",
                        line=dict(color="#1b6ca8", width=2.7),
                        name=f"BSM-251 Projected LTD ({rec['T1_ltd_bdays']:.0f}d / {rec['T2_ltd_bdays']:.0f}d bdays)",
                    )
                )
            if "stress" in layers:
                fig.add_trace(
                    go.Scatter(
                        x=S_grid,
                        y=y_str,
                        mode="lines",
                        line=dict(color="#ff7f0e", width=1.9, dash="dash"),
                        name="BSM-251 Stressed LTD (-10% IV)",
                    )
                )
            if "exp" in layers:
                fig.add_trace(
                    go.Scatter(
                        x=S_grid,
                        y=y_exp,
                        mode="lines",
                        line=dict(color="#6a3d9a", width=2.1, dash="dot"),
                        name="BSM-251 Projected T1 Expiry (T1=0)",
                    )
                )

            # Strike verticals with labels outside top border
            fig.add_vline(x=k1, line_dash="dash", line_color="#8c959f", line_width=1.2)
            fig.add_vline(x=k2, line_dash="dash", line_color="#8c959f", line_width=1.2)
            fig.add_annotation(
                x=k1, y=1.02, xref="x", yref="paper",
                text=f"K1={k1:.0f}", showarrow=False,
                yanchor="bottom", font=dict(size=10.5, color="#57606a"),
            )
            fig.add_annotation(
                x=k2, y=1.02, xref="x", yref="paper",
                text=f"K2={k2:.0f}", showarrow=False,
                yanchor="bottom", font=dict(size=10.5, color="#57606a"),
            )

            if y_mode == "val":
                fig.add_trace(
                    go.Scatter(
                        x=[S_grid[0], S_grid[-1]],
                        y=[rec["debit_exec"] * mult, rec["debit_exec"] * mult],
                        mode="lines",
                        line=dict(color="#2ca02c", width=1.4, dash="dot"),
                        name=f"Entry Debit ({rec['debit_exec']*mult:,.2f} {unit_sym})",
                    )
                )

            fig.add_trace(
                go.Scatter(
                    x=[S_exit],
                    y=[y_model_ltd_exit],
                    mode="markers",
                    marker=dict(color="#1b6ca8", size=11, symbol="circle-open", line=dict(width=2.5, color="#1b6ca8")),
                    name=(
                        f"Modeled 251d @ Close ({y_model_ltd_exit:+,.2f} {unit_sym})"
                        if y_mode == "pnl"
                        else f"Modeled 251d Price ({y_model_ltd_exit:,.2f} {unit_sym})"
                    ),
                )
            )
            if "exp" in layers:
                fig.add_trace(
                    go.Scatter(
                        x=[S_exit],
                        y=[y_model_exp_exit],
                        mode="markers",
                        marker=dict(color="#6a3d9a", size=9, symbol="diamond-open", line=dict(width=2.0, color="#6a3d9a")),
                        name=(
                            f"Modeled Expiry @ Close ({y_model_exp_exit:+,.2f} {unit_sym})"
                            if y_mode == "pnl"
                            else f"Modeled Expiry Price ({y_model_exp_exit:,.2f} {unit_sym})"
                        ),
                    )
                )

            fig.add_trace(
                go.Scatter(
                    x=[S_exit],
                    y=[y_actual],
                    mode="markers",
                    marker=dict(color="#d62728", size=17, symbol="star", line=dict(width=1.2, color="#111111")),
                    name=(
                        f"Actual Thu Close: Price={rec['exit_value_pts']:.2f}p | "
                        f"Realized PnL={rec['pnl_pts']:+.2f}p (${rec['pnl_usd']:+,.0f})"
                    ),
                    hovertemplate=(
                        f"<b>Actual Thu Close ({rec['exit_date']})</b><br>"
                        f"Spot: {S_exit:.2f} ({S_exit - S0:+.1f} pts)<br>"
                        f"Close Price: {rec['exit_value_pts']:.2f} pts (${rec['exit_value_usd']:,.0f})<br>"
                        f"Realized PnL: {rec['pnl_pts']:+.2f} pts (${rec['pnl_usd']:+,.0f})<br>"
                        f"Modeled PnL (251d): {rec['modeled_pnl_pts']:+.2f} pts (${rec['modeled_pnl_usd']:+,.0f})<extra></extra>"
                    ),
                )
            )

            detail_rows.append({
                "Ratios": r_label,
                "Entry / Exit BDays": f"{rec['T1_entry_bdays']:.0f}d,{rec['T2_entry_bdays']:.0f}d → {rec['T1_ltd_bdays']:.0f}d,{rec['T2_ltd_bdays']:.0f}d",
                "K1 (Δ)": f"{k1:.0f} ({rec['delta_K1']:.3f})",
                "K2 (Δ)": f"{k2:.0f} ({rec['delta_K2']:.3f})",
                "Entry Debit": f"{rec['debit_exec']:.2f}p (${rec['entry_debit_usd']:,.0f})",
                "Modeled Price (251d)": f"{rec['proj_ltd_val_at_exit_pts']:.2f}p (${rec['proj_ltd_val_at_exit_pts']*100:,.0f})",
                "Actual Close Price": f"{rec['exit_value_pts']:.2f}p (${rec['exit_value_usd']:,.0f})",
                "Modeled PnL (251d)": f"{rec['modeled_pnl_pts']:+.2f}p (${rec['modeled_pnl_usd']:+,.0f})",
                "Realized PnL": f"{rec['pnl_pts']:+.2f}p (${rec['pnl_usd']:+,.0f})",
                "Realized - Modeled": f"{rec['pnl_diff_pts']:+.2f}p (${rec['pnl_diff_usd']:+,.0f})",
            })

        # Unobstructed outside top annotations & external bottom legend
        fig.add_vline(x=S0, line_dash="dot", line_color="#1f2328", line_width=1.6)
        fig.add_vline(x=S_exit, line_dash="solid", line_color="#d62728", line_width=2.0)
        fig.add_annotation(
            x=S0, y=1.08, xref="x", yref="paper",
            text=f"<b>S0={S0:.1f}</b>", showarrow=False,
            yanchor="bottom", font=dict(size=11, color="#1f2328"),
        )
        fig.add_annotation(
            x=S_exit, y=1.08, xref="x", yref="paper",
            text=f"<b>Thu={S_exit:.1f}</b>", showarrow=False,
            yanchor="bottom", font=dict(size=11, color="#d62728"),
        )
        fig.add_hline(y=0.0, line_color="gray", line_width=1.0)

        y_title = f"{'Structure Net PnL' if y_mode == 'pnl' else 'Structure Value / Pricing'} ({unit_label})"
        fig.update_layout(
            template="plotly_white",
            margin=dict(l=60, r=25, t=52, b=105),
            xaxis_title="SPX Underlying Price",
            yaxis_title=y_title,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="left",
                x=0.0,
                bgcolor="rgba(255,255,255,0)",
                font=dict(size=11.5),
            ),
            hovermode="x unified",
        )

        # Build Weekly Realized vs. Modeled PnL Bar Comparison Chart for Selected Ratio
        bar_fig = go.Figure()
        if not t_df.empty:
            r_col = "pnl_usd" if y_unit == "usd" else "pnl_pts"
            m_col = "modeled_pnl_usd" if y_unit == "usd" else "modeled_pnl_pts"
            d_col = "pnl_diff_usd" if y_unit == "usd" else "pnl_diff_pts"
            wk_custom = [[int(w)] for w in t_df["week_num"].tolist()]
            x_labels = [f"W{int(w)} ({d[5:]})" for w, d in zip(t_df["week_num"], t_df["exit_date"])]

            bar_fig.add_trace(
                go.Bar(
                    x=x_labels,
                    y=t_df[r_col],
                    customdata=wk_custom,
                    name="Realized Thu Close PnL",
                    marker_color="#d62728",
                    opacity=0.85,
                )
            )
            bar_fig.add_trace(
                go.Bar(
                    x=x_labels,
                    y=t_df[m_col],
                    customdata=wk_custom,
                    name="Modeled BSM-251 PnL",
                    marker_color="#1b6ca8",
                    opacity=0.85,
                )
            )
            bar_fig.add_trace(
                go.Scatter(
                    x=x_labels,
                    y=t_df[d_col],
                    customdata=wk_custom,
                    mode="lines+markers",
                    marker=dict(size=5, color="#2ca02c"),
                    line=dict(width=1.6, color="#2ca02c", dash="dot"),
                    name="Residual (Realized - Modeled)",
                )
            )

            sel_idx = t_df.index[t_df["week_num"] == week_num].tolist()
            if sel_idx:
                sel_label = x_labels[sel_idx[0]]
                bar_fig.add_vline(x=sel_label, line_width=1.8, line_dash="dash", line_color="#111111")

        bar_fig.update_layout(
            template="plotly_white",
            barmode="group",
            margin=dict(l=60, r=25, t=20, b=85),
            yaxis_title=f"Weekly PnL ({unit_label})",
            legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="left", x=0.0, font=dict(size=11.5)),
            hovermode="x unified",
        )

        cols = [{"name": k, "id": k} for k in detail_rows[0].keys()] if detail_rows else []
        return header, fig, bar_fig, detail_rows, cols

    return app


if __name__ == "__main__":
    print("Loading 2023 SPX EOD data...")
    spx_df = load_spx_2023_data()

    print("Precomputing & caching weekly Business-Day BSM-251 curves (weekends & NYSE holidays deleted)...")
    WEEK_MARKET_CACHE = build_week_market_cache(spx_df, BacktestConfig())
    print(f"Cached {len(WEEK_MARKET_CACHE)} weekly cycles. Launching Dash browser dashboard at http://127.0.0.1:8050 ...")

    dash_app = create_dash_app(WEEK_MARKET_CACHE)
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8050")).start()

    run_fn = getattr(dash_app, "run", None) or getattr(dash_app, "run_server")
    run_fn(debug=False, port=8050)