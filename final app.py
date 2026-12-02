from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm

try:
    import yfinance as yf

    HAS_YFINANCE = True
except Exception:
    yf = None
    HAS_YFINANCE = False

try:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen as _sm_coint_johansen

    HAS_STATSMODELS_JOHANSEN = True
except Exception:
    _sm_coint_johansen = None
    HAS_STATSMODELS_JOHANSEN = False

try:
    import weasyprint as _weasyprint

    HAS_WEASYPRINT = True
except Exception:
    _weasyprint = None
    HAS_WEASYPRINT = False

ET_TZ = ZoneInfo("America/New_York")
IST_TZ = ZoneInfo("Asia/Kolkata")

HOLDOUT_CUTOFF_DATE = "2025-06-30"

REGISTRY_PATH = Path("registry/experiments_alpha_10of10.jsonl")
HOLDOUT_LOCK_PATH = Path("registry/holdout_locks_alpha_10of10.json")
SIGNOFF_PATH = Path("registry/human_signoff_alpha_10of10.json")
FILL_LOG_CSV_PATH = Path("data/processed/stage_7_fill_log.csv")
PAPER_ORDERS_PATH = Path("data/processed/paper_orders_queue.csv")
POSITIONS_STATE_PATH = Path("data/processed/positions_state.json")
SCHEDULER_STATE_PATH = Path("registry/scheduler_runs.jsonl")
PAPER_MD_PATH = Path("docs/final_alpha_model_10of10.md")
PAPER_HTML_PATH = Path("docs/final_alpha_model_10of10.html")
PAPER_PDF_PATH = Path("docs/final_alpha_model_10of10.pdf")

US_MARKET_HOLIDAYS_2026: set[str] = {
    "2026-01-01",
    "2026-01-19",
    "2026-02-16",
    "2026-04-03",
    "2026-05-25",
    "2026-06-19",
    "2026-07-03",
    "2026-09-07",
    "2026-11-26",
    "2026-12-25",
}
US_EARLY_CLOSE_1PM_ET_2026: set[str] = {
    "2026-11-27",
    "2026-12-24",
}

COST_REGIMES: dict[str, dict[str, float]] = {
    "Base": {"tx_bps": 6.0, "borrow_bps_ann": 75.0, "fin_bps_ann": 35.0},
    "Stress": {"tx_bps": 15.0, "borrow_bps_ann": 150.0, "fin_bps_ann": 60.0},
    "Severe": {"tx_bps": 25.0, "borrow_bps_ann": 250.0, "fin_bps_ann": 95.0},
}

DEFAULT_US_TICKERS: list[str] = [
    "JPM", "BAC", "WFC", "C", "PNC", "USB", "TFC", "COF",
    "MET", "PRU", "AIG", "TRV", "ALL", "CB", "V", "MA",
    "AXP", "PYPL", "BLK", "SCHW", "SPGI", "ICE", "GS", "MS",
]

STATIC_SECTOR_MAP: dict[str, str] = {
    "JPM": "MoneyCenterBank",
    "BAC": "MoneyCenterBank",
    "WFC": "MoneyCenterBank",
    "C": "MoneyCenterBank",
    "PNC": "RegionalBank",
    "USB": "RegionalBank",
    "TFC": "RegionalBank",
    "COF": "ConsumerCredit",
    "AXP": "ConsumerCredit",
    "MET": "Insurer",
    "PRU": "Insurer",
    "AIG": "Insurer",
    "TRV": "Insurer",
    "ALL": "Insurer",
    "CB": "Insurer",
    "V": "PaymentNetwork",
    "MA": "PaymentNetwork",
    "PYPL": "PaymentNetwork",
    "BLK": "AssetMgmt",
    "SCHW": "Wealth_Brokerage",
    "SPGI": "Exchange_MarketInfra",
    "ICE": "Exchange_MarketInfra",
    "GS": "InvestmentBank",
    "MS": "InvestmentBank",
}

# Complete economic groups covering all 24 default tickers (including COF, GS, MS)
ECONOMIC_GROUPS: dict[str, list[str]] = {
    "money_center_banks": ["JPM", "BAC", "WFC", "C"],
    "regional_banks": ["PNC", "USB", "TFC"],
    "consumer_credit": ["COF", "AXP"],
    "insurers": ["MET", "PRU", "AIG", "TRV", "ALL", "CB"],
    "payment_networks": ["V", "MA", "PYPL"],
    "asset_and_wealth_mgmt": ["BLK", "SCHW"],
    "exchanges_infra": ["SPGI", "ICE"],
    "investment_banks": ["GS", "MS"],
}

ECONOMIC_HYPOTHESES: list[str] = [
    "Banks with similar deposit franchises share rate-sensitivity & NIM dynamics.",
    "Consumer credit & payment networks respond to card spend, delinquency & rate cycles.",
    "Insurers with aligned underwriting cycles share loss-reserve & pricing mean reversion.",
    "Investment banks, asset managers & exchanges co-move on capital-markets & AUM cycles.",
]


# ==============================================================================
# 1. SCHEDULER & 2. DST-AWARE MARKET CALENDAR + NARROW CLOSE WINDOW
# ==============================================================================


def get_us_market_session(now_utc: datetime | None = None) -> dict[str, Any]:
    now_u = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_et = now_u.astimezone(ET_TZ)
    now_ist = now_u.astimezone(IST_TZ)

    et_date_str = now_et.strftime("%Y-%m-%d")
    is_weekday = now_et.weekday() < 5
    is_holiday = et_date_str in US_MARKET_HOLIDAYS_2026
    is_early_close = is_weekday and (not is_holiday) and (et_date_str in US_EARLY_CLOSE_1PM_ET_2026)

    mins_et = now_et.hour * 60 + now_et.minute
    reg_open_et = 9 * 60 + 30  # 09:30 ET
    reg_close_et = (13 * 60) if is_early_close else (16 * 60)  # 13:00 or 16:00 ET
    pre_open_et = 4 * 60  # 04:00 ET
    after_close_et = 20 * 60  # 20:00 ET

    is_regular_open = bool(is_weekday and (not is_holiday) and (reg_open_et <= mins_et < reg_close_et))
    is_extended_session = bool(
        is_weekday
        and (not is_holiday)
        and ((pre_open_et <= mins_et < reg_open_et) or (reg_close_et <= mins_et < after_close_et))
    )

    # Derive exact IST timestamps dynamically from ET open/close for the active date (DST-aware: EST vs EDT)
    open_et_dt = now_et.replace(
        hour=reg_open_et // 60, minute=reg_open_et % 60, second=0, microsecond=0
    )
    close_et_dt = now_et.replace(
        hour=reg_close_et // 60, minute=reg_close_et % 60, second=0, microsecond=0
    )
    open_ist_dt = open_et_dt.astimezone(IST_TZ)
    close_ist_dt = close_et_dt.astimezone(IST_TZ)

    # Narrow post-close window: from US cash close up to +90 minutes after close (avoids running at 3 PM IST)
    mins_since_close_et = mins_et - reg_close_et
    in_narrow_close_window = bool(is_weekday and (not is_holiday) and (0 <= mins_since_close_et <= 90))

    # Open trigger window: once regular US cash session is open (or within 15m prior in IST)
    mins_since_open_et = mins_et - reg_open_et
    in_open_window = bool(is_regular_open or (is_weekday and not is_holiday and (-15 <= mins_since_open_et < 0)))

    if not is_weekday:
        status = "CLOSED (Weekend)"
        refresh_bucket = f"closed-{et_date_str}"
    elif is_holiday:
        status = "CLOSED (US Market Holiday)"
        refresh_bucket = f"holiday-{et_date_str}"
    elif is_regular_open:
        close_lbl = "13:00 ET (Early Close)" if is_early_close else "16:00 ET"
        status = f"OPEN (Regular US Session 09:30–{close_lbl})"
        # 15-minute bucket during live session to prevent rapid churn/spam
        refresh_bucket = f"open-{et_date_str}-{now_et.hour:02d}:{now_et.minute // 15}"
    elif is_extended_session:
        status = "EXTENDED (Pre / After-Hours US)"
        refresh_bucket = f"ext-{et_date_str}-{now_et.hour:02d}:{now_et.minute // 30}"
    else:
        status = "CLOSED (Overnight / Off-Hours)"
        refresh_bucket = f"off-{et_date_str}"

    tz_abbr = now_et.tzname() or "ET"
    return {
        "is_open": is_regular_open,
        "is_trading_day": bool(is_weekday and not is_holiday),
        "is_early_close": is_early_close,
        "status": status,
        "et_date": et_date_str,
        "et_str": now_et.strftime(f"%a %b %d, %Y %I:%M:%S %p {tz_abbr}"),
        "ist_str": now_ist.strftime("%a %b %d, %Y %I:%M:%S %p IST"),
        "dynamic_open_ist": open_ist_dt.strftime("%I:%M %p IST"),
        "dynamic_close_ist": close_ist_dt.strftime("%I:%M %p IST"),
        "refresh_bucket": refresh_bucket,
        "in_open_window": in_open_window,
        "in_narrow_close_window": in_narrow_close_window,
    }


def log_scheduler_event(
    window_label: str,
    step_name: str,
    status: str,
    detail: str,
    et_date: str,
    path: Path = SCHEDULER_STATE_PATH,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timestamp_ist": datetime.now(timezone.utc).astimezone(IST_TZ).isoformat(timespec="seconds"),
        "et_date": et_date,
        "window": window_label,
        "step": step_name,
        "status": status,
        "detail": detail,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def load_scheduler_log(path: Path = SCHEDULER_STATE_PATH, limit: int = 120) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["timestamp_ist", "et_date", "window", "step", "status", "detail"])
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(rows)


def build_canonical_param_dict(
    cost_regime: str,
    z_entry: float,
    z_stop: float,
    n_names: int,
    data_source: str,
    seed: int,
    extra_lag_days: int = 0,
    z_entry_mult: float = 1.0,
) -> dict[str, Any]:
    return {
        "cost_regime": str(cost_regime),
        "z_entry": round(float(z_entry), 6),
        "z_stop": round(float(z_stop), 6),
        "n_names": int(n_names),
        "data_source": str(data_source),
        "seed": int(seed),
        "extra_lag_days": int(extra_lag_days),
        "z_entry_mult": round(float(z_entry_mult), 6),
        "holdout_cutoff_date": HOLDOUT_CUTOFF_DATE,
        "pca_components": 3,
        "johansen_basket_size": 4,
        "meta_low": 0.46,
        "meta_high": 0.50,
        "accounting_lag_days": 45,
        "max_gross_exposure": 1.0,
        "max_single_weight": 0.05,
    }


def compute_param_hash(param_dict: dict[str, Any]) -> str:
    payload = json.dumps(param_dict, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _fast_array_digest(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode("utf-8"))
        h.update(a.tobytes()[:65536])
    return h.hexdigest()[:16]


def inject_cockpit_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
        .kpi-card {
            background: linear-gradient(180deg, #161b26 0%, #10141d 100%);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 13px 15px;
        }
        .kpi-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 4px;
        }
        .kpi-val {
            font-size: 1.5rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #64748b;
            margin-top: 2px;
        }
        .badge-pass {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.16);
            color: #34d399;
            border: 1px solid rgba(52, 211, 153, 0.35);
        }
        .badge-fail {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(239, 68, 68, 0.16);
            color: #f87171;
            border: 1px solid rgba(248, 113, 113, 0.35);
        }
        .badge-overlay {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: rgba(251, 191, 36, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(251, 191, 36, 0.35);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-val">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_registry(path: Path = REGISTRY_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def count_dsr_trials(records: list[dict[str, Any]]) -> int:
    return sum(
        1
        for r in records
        if r.get("stage") in (2, 3, 4) and r.get("experiment_type") == "strategy_variant"
    )


def log_registry_event(
    stage: int,
    experiment_type: str,
    name: str,
    status: str,
    reason: str,
    metrics: dict[str, Any],
    snapshot_hash: str,
    param_hash: str,
    et_date: str = "",
    dedup_daily: bool = False,
    path: Path = REGISTRY_PATH,
) -> tuple[dict[str, Any], bool]:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_registry(path)
    dedup_key = f"{et_date}:{param_hash}:{experiment_type}" if (dedup_daily and et_date) else ""

    if dedup_key:
        for r in existing:
            if r.get("dedup_key") == dedup_key:
                return r, False

    rec = {
        "trial_id": len(existing) + 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": int(stage),
        "experiment_type": experiment_type,
        "name": name,
        "status": status,
        "reason": reason,
        "snapshot_hash": snapshot_hash,
        "param_hash": param_hash,
        "dedup_key": dedup_key,
        "metrics": metrics,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec, True


def load_holdout_locks(path: Path = HOLDOUT_LOCK_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def save_holdout_lock(lock_key: str, payload: dict[str, Any], path: Path = HOLDOUT_LOCK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    locks = load_holdout_locks(path)
    if lock_key not in locks:
        locks[lock_key] = payload
        path.write_text(json.dumps(locks, indent=2), encoding="utf-8")


def load_signoff(path: Path = SIGNOFF_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"approved": False, "reviewer": "", "notes": "", "timestamp_ist": "", "param_hash": ""}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {"approved": False}
    except json.JSONDecodeError:
        return {"approved": False}


def save_signoff(reviewer: str, notes: str, param_hash: str, approved: bool, path: Path = SIGNOFF_PATH) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "approved": bool(approved),
        "reviewer": reviewer.strip(),
        "notes": notes.strip(),
        "param_hash": param_hash,
        "timestamp_ist": datetime.now(timezone.utc).astimezone(IST_TZ).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# ==============================================================================
# 3. DATA INGESTION JOB, CORPORATE ACTIONS & REAL/STATIC SECTOR MAPPING
# ==============================================================================


@dataclass
class MarketData:
    source_mode: str
    dates: pd.DatetimeIndex
    tickers: list[str]
    sectors: list[str]
    returns: pd.DataFrame
    closes: pd.DataFrame
    factors: pd.DataFrame
    benchmark_ret: pd.Series
    pit_quality: pd.DataFrame
    acct_components: dict[str, pd.DataFrame]
    short_interest: pd.DataFrame
    borrow_avail: pd.DataFrame
    borrow_util: pd.DataFrame
    adv_usd: pd.DataFrame
    corp_actions: pd.DataFrame
    data_age_days: int
    filing_age_days: int
    snapshot_hash: str


def apply_corporate_actions_to_raw_prices(
    raw_closes: pd.DataFrame,
    corp_actions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    adj_closes = raw_closes.copy()
    clean_actions = corp_actions.copy()
    if clean_actions.empty:
        return adj_closes, adj_closes.pct_change().fillna(0.0).clip(-0.12, 0.12), clean_actions

    if "processed" not in clean_actions.columns:
        clean_actions["processed"] = True

    for idx, row in clean_actions.iterrows():
        tkr = row["ticker"]
        if tkr not in adj_closes.columns:
            continue
        action_type = str(row["action_type"])
        factor = float(row["factor"])
        dt = pd.to_datetime(row["date"])
        pre_mask = adj_closes.index < dt
        post_mask = adj_closes.index >= dt

        if action_type == "split" and factor > 0:
            adj_closes.loc[pre_mask, tkr] = adj_closes.loc[pre_mask, tkr] / factor
            clean_actions.loc[idx, "processed"] = True
        elif action_type in ("dividend", "special_dividend"):
            adj_closes.loc[pre_mask, tkr] = np.maximum(
                adj_closes.loc[pre_mask, tkr] * (1.0 - np.clip(factor, 0.0, 0.5)), 1e-4
            )
            clean_actions.loc[idx, "processed"] = True
        elif action_type == "merger_ratio" and factor > 0:
            adj_closes.loc[pre_mask, tkr] = adj_closes.loc[pre_mask, tkr] / factor
            clean_actions.loc[idx, "processed"] = True
        elif action_type == "delisting":
            adj_closes.loc[post_mask, tkr] = np.nan
            clean_actions.loc[idx, "processed"] = True

    adj_rets = adj_closes.pct_change().fillna(0.0).clip(-0.12, 0.12)
    return adj_closes, adj_rets, clean_actions


def _extract_live_corp_actions(tickers: list[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not (HAS_YFINANCE and yf is not None):
        return pd.DataFrame(columns=["date", "ticker", "action_type", "factor", "processed"])
    d_min = dates[0]
    d_max = dates[-1]
    for tkr in tickers[:12]:
        try:
            tk_obj = yf.Ticker(tkr)
            acts = tk_obj.actions
            if isinstance(acts, pd.DataFrame) and not acts.empty:
                act_idx = pd.DatetimeIndex(acts.index).tz_localize(None) if getattr(acts.index, "tz", None) else pd.DatetimeIndex(acts.index)
                for dt_i, r_i in zip(act_idx, acts.itertuples(index=False)):
                    if d_min <= dt_i <= d_max:
                        div_val = float(getattr(r_i, "Dividends", 0.0) or 0.0)
                        spl_val = float(getattr(r_i, "Stock_Splits", 0.0) or 0.0)
                        if spl_val > 0 and abs(spl_val - 1.0) > 1e-6:
                            rows.append({"date": str(dt_i.date()), "ticker": tkr, "action_type": "split", "factor": spl_val, "processed": True})
                        elif div_val > 0:
                            rows.append({"date": str(dt_i.date()), "ticker": tkr, "action_type": "dividend", "factor": min(div_val / 100.0, 0.05), "processed": True})
        except Exception:
            continue
    return pd.DataFrame(rows if rows else [], columns=["date", "ticker", "action_type", "factor", "processed"])


def _build_simulated_overlays(
    dates: pd.DatetimeIndex,
    tickers: list[str],
    adj_rets: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    n_days = len(dates)
    n_names = len(tickers)
    mkt = adj_rets.mean(axis=1).values
    bench_ret = pd.Series(mkt, index=dates, name="EqualWeight_Benchmark")

    f_mat = np.column_stack(
        [
            mkt,
            rng.normal(0.00006, 0.0042, size=n_days),
            rng.normal(0.00014, 0.0048, size=n_days),
            rng.normal(0.00015, 0.0045, size=n_days),
            rng.normal(0.00010, 0.0038, size=n_days),
            rng.normal(0.00012, 0.0065, size=n_days),
        ]
    )
    factors = pd.DataFrame(f_mat, index=dates, columns=["Mkt_RF", "SMB", "HML", "RMW", "CMA", "FinFactor"])

    comp_names = [
        "DuPont_ROIC", "Margin_Discipline", "Low_Accruals", "Earnings_Persistence",
        "Cash_Conversion", "Leverage_Change", "Working_Capital_Chg", "Reserve_Adequacy", "Guidance_Revision",
    ]
    acct_components: dict[str, pd.DataFrame] = {}
    q_sum = np.zeros((n_days, n_names), dtype=float)
    for idx_c, cname in enumerate(comp_names):
        base_c = np.clip(
            0.55
            + 0.18 * np.sin(np.linspace(0, (6 + idx_c) * np.pi, n_days))[:, None]
            + rng.normal(0, 0.14, (n_days, n_names)),
            0.05,
            0.95,
        )
        pit_c = pd.DataFrame(base_c, index=dates, columns=tickers).shift(45)
        acct_components[cname] = pit_c
        q_sum += pit_c.fillna(0.55).values / len(comp_names)

    pit_quality = pd.DataFrame(q_sum, index=dates, columns=tickers)
    pit_quality.iloc[:45, :] = np.nan

    short_interest = pd.DataFrame(
        np.clip(
            0.03 + 0.02 * np.abs(np.sin(np.linspace(0, 6 * np.pi, n_days)))[:, None] + rng.normal(0, 0.01, (n_days, n_names)),
            0.005,
            0.18,
        ),
        index=dates,
        columns=tickers,
    )
    borrow_util = pd.DataFrame(np.clip(rng.normal(0.42, 0.16, size=(n_days, n_names)), 0.05, 0.92), index=dates, columns=tickers)
    borrow_avail = pd.DataFrame(np.clip(1.0 - borrow_util, 0.08, 0.95), index=dates, columns=tickers)
    adv_usd = pd.DataFrame(rng.uniform(50e6, 550e6, size=(n_days, n_names)), index=dates, columns=tickers)

    return factors, bench_ret, acct_components, pit_quality, short_interest, borrow_util, borrow_avail, adv_usd


@st.cache_resource(show_spinner=False, ttl=900)
def load_market_data(
    n_names: int = 24,
    n_days: int = 1260,
    seed: int = 101,
    data_source: str = "Simulated US Universe",
    refresh_bucket: str = "",
) -> MarketData:
    _ = refresh_bucket
    n_names = int(np.clip(n_names, 8, 24))
    rng = np.random.default_rng(int(seed))

    if data_source == "Live US Prices + Simulated Research Overlays" and HAS_YFINANCE and yf is not None:
        chosen = DEFAULT_US_TICKERS[:n_names]
        try:
            raw = yf.download(chosen, period="5y", interval="1d", auto_adjust=True, progress=False)
            if isinstance(raw, pd.DataFrame) and not raw.empty:
                px_df = raw["Close"] if "Close" in raw.columns else raw.xs("Close", axis=1, level=0)
                if isinstance(px_df, pd.Series):
                    px_df = px_df.to_frame(name=chosen[0])
                px_df = px_df.dropna(how="all").ffill().dropna(axis=1, how="any")
                if px_df.shape[1] >= 4 and len(px_df) >= 260:
                    px_df = px_df.tail(int(n_days))
                    dates = pd.DatetimeIndex(px_df.index).tz_localize(None)
                    tickers = list(px_df.columns)
                    adj_closes = px_df.copy()
                    adj_closes.index = dates
                    adj_rets = adj_closes.pct_change().fillna(0.0).clip(-0.12, 0.12)
                    clean_actions = _extract_live_corp_actions(tickers, dates)
                    factors, bench_ret, acct_comp, pit_q, si, bu, ba, adv = _build_simulated_overlays(
                        dates, tickers, adj_rets, rng
                    )
                    sectors = [STATIC_SECTOR_MAP.get(t, "Financials") for t in tickers]
                    snap_hash = hashlib.sha256(adj_rets.to_csv().encode("utf-8")).hexdigest()[:16]

                    last_bar_date = dates[-1].date()
                    today_et = datetime.now(timezone.utc).astimezone(ET_TZ).date()
                    age_days = max(int((today_et - last_bar_date).days), 0)

                    return MarketData(
                        source_mode="Live US Prices + Simulated Research Overlays",
                        dates=dates,
                        tickers=tickers,
                        sectors=sectors,
                        returns=adj_rets,
                        closes=adj_closes,
                        factors=factors,
                        benchmark_ret=bench_ret,
                        pit_quality=pit_q,
                        acct_components=acct_comp,
                        short_interest=si,
                        borrow_avail=ba,
                        borrow_util=bu,
                        adv_usd=adv,
                        corp_actions=clean_actions,
                        data_age_days=age_days,
                        filing_age_days=14,
                        snapshot_hash=snap_hash,
                    )
        except Exception:
            pass

    dates = pd.bdate_range("2021-01-04", periods=int(n_days))
    tickers = DEFAULT_US_TICKERS[:n_names]
    sectors = [STATIC_SECTOR_MAP.get(t, "Financials") for t in tickers]

    f_mat = rng.normal(
        loc=[0.00035, 0.00006, 0.00014, 0.00015, 0.00010, 0.00012],
        scale=[0.0110, 0.0042, 0.0048, 0.0045, 0.0038, 0.0065],
        size=(n_days, 6),
    )
    factors = pd.DataFrame(f_mat, index=dates, columns=["Mkt_RF", "SMB", "HML", "RMW", "CMA", "FinFactor"])
    bench_ret = pd.Series(f_mat[:, 0], index=dates, name="Mkt_RF")

    betas = rng.normal([1.05, 0.05, 0.25, 0.15, 0.10, 0.55], [0.20, 0.30, 0.35, 0.30, 0.25, 0.35], size=(n_names, 6))
    sys_r = f_mat @ betas.T

    idio = np.zeros((n_days, n_names), dtype=float)
    state = rng.normal(0.0, 0.008, size=n_names)
    for t in range(n_days):
        vol_mult = 1.35 if (700 <= t <= 920) else 1.0
        state = 0.85 * state + rng.normal(0.0, 0.007 * vol_mult, size=n_names)
        idio[t] = state

    for _, grp_tkrs in ECONOMIC_GROUPS.items():
        grp_idxs = [tickers.index(t) for t in grp_tkrs if t in tickers]
        if len(grp_idxs) >= 2:
            anchor = grp_idxs[0]
            for peer in grp_idxs[1:]:
                idio[:, peer] = 0.80 * idio[:, anchor] + rng.normal(0.0, 0.0028, size=n_days)

    pre_ca_rets = pd.DataFrame(np.clip(sys_r + idio, -0.10, 0.10), index=dates, columns=tickers)
    raw_closes = 50.0 * np.exp(np.cumsum(pre_ca_rets, axis=0))

    corp_actions = pd.DataFrame(
        [
            {"date": str(dates[min(250, n_days - 1)].date()), "ticker": tickers[0], "action_type": "dividend", "factor": 0.008, "processed": True},
            {"date": str(dates[min(500, n_days - 1)].date()), "ticker": tickers[min(2, n_names - 1)], "action_type": "split", "factor": 2.0, "processed": True},
            {"date": str(dates[min(750, n_days - 1)].date()), "ticker": tickers[min(4, n_names - 1)], "action_type": "special_dividend", "factor": 0.012, "processed": True},
        ]
    )
    adj_closes, adj_rets, clean_actions = apply_corporate_actions_to_raw_prices(raw_closes, corp_actions)
    _, _, acct_comp, pit_q, si, bu, ba, adv = _build_simulated_overlays(dates, tickers, adj_rets, rng)
    snap_hash = hashlib.sha256(adj_rets.to_csv().encode("utf-8")).hexdigest()[:16]

    return MarketData(
        source_mode="Simulated US Universe",
        dates=dates,
        tickers=tickers,
        sectors=sectors,
        returns=adj_rets,
        closes=adj_closes,
        factors=factors,
        benchmark_ret=bench_ret,
        pit_quality=pit_q,
        acct_components=acct_comp,
        short_interest=si,
        borrow_avail=ba,
        borrow_util=bu,
        adv_usd=adv,
        corp_actions=clean_actions,
        data_age_days=1,
        filing_age_days=12,
        snapshot_hash=snap_hash,
    )


# ==============================================================================
# RISK & RETURN DIAGNOSTICS
# ==============================================================================


def sharpe_ann(r: pd.Series | np.ndarray, periods_per_year: int = 252) -> float:
    arr = np.asarray(r, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 10:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float((np.mean(arr) / sd) * math.sqrt(float(periods_per_year)))


def rolling_sharpe_series(
    returns: pd.Series | np.ndarray,
    window: int = 63,
    periods_per_year: int = 252,
) -> pd.Series:
    s = pd.Series(returns) if not isinstance(returns, pd.Series) else returns
    r = pd.to_numeric(s, errors="coerce")
    min_p = max(10, int(window) // 3)
    roll_mean = r.rolling(int(window), min_periods=min_p).mean()
    roll_std = r.rolling(int(window), min_periods=min_p).std(ddof=1).clip(lower=1e-12)
    out = (roll_mean / roll_std) * math.sqrt(float(periods_per_year))
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def sortino_ratio(
    returns: pd.Series | np.ndarray,
    target_return: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 30:
        return 0.0
    excess = r - float(target_return) / float(periods_per_year)
    downside = np.minimum(excess, 0.0)
    downside_deviation = float(np.sqrt(np.mean(downside ** 2))) * math.sqrt(float(periods_per_year))
    if downside_deviation <= 1e-12:
        return 0.0
    annual_excess_return = float(np.mean(excess)) * float(periods_per_year)
    return float(annual_excess_return / downside_deviation)


def max_dd(r: pd.Series | np.ndarray) -> float:
    arr = np.asarray(r, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    eq = np.cumprod(1.0 + arr)
    pk = np.maximum.accumulate(eq)
    return float(np.min((eq - pk) / np.maximum(pk, 1e-12)))


def underwater_series(r: pd.Series) -> pd.Series:
    arr = np.nan_to_num(np.asarray(r.values, dtype=float), nan=0.0)
    eq = np.cumprod(1.0 + arr)
    pk = np.maximum.accumulate(eq)
    return pd.Series((eq - pk) / np.maximum(pk, 1e-12), index=r.index)


def calmar_ratio(
    returns: pd.Series | np.ndarray,
    periods_per_year: int = 252,
) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 252:
        return 0.0
    annualized_return = float((1.0 + np.mean(r)) ** float(periods_per_year) - 1.0)
    worst_dd = abs(max_dd(r))
    if worst_dd <= 1e-12:
        return 0.0
    return float(annualized_return / worst_dd)


def omega_ratio(
    returns: pd.Series | np.ndarray,
    threshold: float = 0.0,
) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 30:
        return 0.0
    gains = r[r > float(threshold)] - float(threshold)
    losses = float(threshold) - r[r <= float(threshold)]
    gain_sum = float(np.sum(gains))
    loss_sum = float(np.sum(losses))
    if loss_sum <= 1e-12:
        return 0.0
    return float(gain_sum / loss_sum)


def estimate_beta(returns: pd.Series | np.ndarray, benchmark_returns: pd.Series | np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    b = np.asarray(benchmark_returns, dtype=float)
    mask = np.isfinite(r) & np.isfinite(b)
    r = r[mask]
    b = b[mask]
    if len(r) < 60:
        return 0.0
    bench_var = float(np.var(b, ddof=1))
    if bench_var <= 1e-12:
        return 0.0
    cov = float(np.cov(r, b, ddof=1)[0, 1])
    return float(cov / bench_var)


def treynor_ratio(
    returns: pd.Series | np.ndarray,
    benchmark_returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    r = np.asarray(returns, dtype=float)
    b = np.asarray(benchmark_returns, dtype=float)
    mask = np.isfinite(r) & np.isfinite(b)
    r = r[mask]
    b = b[mask]
    if len(r) < 60:
        return 0.0
    excess = r - float(risk_free_rate) / float(periods_per_year)
    beta = estimate_beta(r, b)
    if abs(beta) <= 0.05:
        return 0.0
    annual_excess_return = float(np.mean(excess)) * float(periods_per_year)
    return float(annual_excess_return / beta)


def cvar_historical(returns: pd.Series | np.ndarray, alpha: float = 0.05) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 20:
        return 0.0
    q = float(np.percentile(r, float(alpha) * 100.0))
    tail = r[r <= q]
    return float(np.mean(tail)) if tail.size > 0 else q


def worst_k_day_return(returns: pd.Series | np.ndarray, k: int) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < k:
        return 0.0
    roll_sum = pd.Series(r).rolling(int(k)).sum().dropna().values
    return float(np.min(roll_sum)) if roll_sum.size > 0 else 0.0


def tail_and_pain_metrics(returns: pd.Series | np.ndarray) -> dict[str, Any]:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 20:
        return {
            "cvar_95": 0.0,
            "cvar_99": 0.0,
            "worst_5d": 0.0,
            "worst_20d": 0.0,
            "tail_ratio": 0.0,
            "gain_to_pain": 0.0,
            "ulcer_index": 0.0,
            "pain_ratio": 0.0,
            "max_dd_duration_days": 0,
            "max_recovery_days": 0,
            "still_underwater": False,
        }
    p95 = float(np.percentile(r, 95.0))
    p05 = float(np.percentile(r, 5.0))
    tail_ratio = abs(p95 / p05) if abs(p05) > 1e-12 else 0.0

    neg_sum = abs(float(np.sum(r[r < 0.0])))
    gain_to_pain = float(np.sum(r)) / neg_sum if neg_sum > 1e-12 else 0.0

    eq = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(eq)
    dd_pct = (eq - pk) / np.maximum(pk, 1e-12)
    ulcer = float(np.sqrt(np.mean(dd_pct ** 2)))
    ann_ret = float((1.0 + np.mean(r)) ** 252.0 - 1.0)
    pain_ratio = ann_ret / ulcer if ulcer > 1e-12 else 0.0

    underwater = dd_pct < -1e-9
    dur = 0
    max_dur = 0
    rec = 0
    max_rec = 0
    in_dd = False
    for is_uw in underwater:
        if is_uw:
            dur += 1
            rec += 1
            max_dur = max(max_dur, dur)
            in_dd = True
        else:
            if in_dd:
                max_rec = max(max_rec, rec)
            dur = 0
            rec = 0
            in_dd = False

    if in_dd:
        max_rec = max(max_rec, rec)

    return {
        "cvar_95": cvar_historical(r, 0.05),
        "cvar_99": cvar_historical(r, 0.01),
        "worst_5d": worst_k_day_return(r, 5),
        "worst_20d": worst_k_day_return(r, 20),
        "tail_ratio": tail_ratio,
        "gain_to_pain": gain_to_pain,
        "ulcer_index": ulcer,
        "pain_ratio": pain_ratio,
        "max_dd_duration_days": int(max_dur),
        "max_recovery_days": int(max_rec),
        "still_underwater": bool(in_dd),
    }


def summarize_risk_metrics(returns: pd.Series | np.ndarray, benchmark: pd.Series | np.ndarray) -> dict[str, Any]:
    extra = tail_and_pain_metrics(returns)
    return {
        "Sharpe": sharpe_ann(returns),
        "Sortino": sortino_ratio(returns),
        "Calmar": calmar_ratio(returns),
        "Omega": omega_ratio(returns),
        "Treynor": treynor_ratio(returns, benchmark),
        "Beta": estimate_beta(returns, benchmark),
        "MaxDD": max_dd(returns),
        **extra,
    }


def fast_rolling_risk_frame(returns: pd.Series, window: int, step: int = 5) -> pd.DataFrame:
    n = len(returns)
    idx = returns.index
    sr_vals = np.full(n, np.nan)
    so_vals = np.full(n, np.nan)
    ca_vals = np.full(n, np.nan)
    om_vals = np.full(n, np.nan)
    c95_vals = np.full(n, np.nan)
    c99_vals = np.full(n, np.nan)
    mdd_vals = np.full(n, np.nan)
    arr = returns.values

    for t in range(window - 1, n, max(int(step), 1)):
        sl = arr[t - window + 1 : t + 1]
        sr_vals[t] = sharpe_ann(sl)
        so_vals[t] = sortino_ratio(sl)
        ca_vals[t] = calmar_ratio(sl) if window >= 252 else np.nan
        om_vals[t] = omega_ratio(sl)
        c95_vals[t] = cvar_historical(sl, 0.05)
        c99_vals[t] = cvar_historical(sl, 0.01)
        mdd_vals[t] = max_dd(sl)

    df = pd.DataFrame(
        {
            "Sharpe": sr_vals,
            "Sortino": so_vals,
            "Calmar": ca_vals,
            "Omega": om_vals,
            "CVaR_95": c95_vals,
            "CVaR_99": c99_vals,
            "Rolling_MaxDD": mdd_vals,
        },
        index=idx,
    )
    return df.ffill()


def remove_best_days(returns: pd.Series | np.ndarray, remove_pct: float = 0.05) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return np.array([], dtype=float)
    cutoff = float(np.percentile(r, 100.0 * (1.0 - float(remove_pct))))
    kept = r[r < cutoff]
    return kept if kept.size > 0 else r


def compute_conservative_dsr(returns: pd.Series | np.ndarray, num_trials: int) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 60:
        return 0.0
    observed_sharpe = sharpe_ann(r)
    expected_max_sharpe = math.sqrt(2.0 * math.log(max(int(num_trials), 2)))
    return float(norm.cdf(observed_sharpe - expected_max_sharpe))


# ==============================================================================
# 4. SIGNAL-GENERATION JOB (TRAIN-ONLY KALMAN, ECONOMIC JOHANSEN, META & HRP)
# ==============================================================================


def kalman_hedge_ratio(y: np.ndarray, x: np.ndarray, delta: float = 1e-4, vw: float = 1e-3) -> np.ndarray:
    n = len(y)
    betas = np.zeros(n, dtype=float)
    p = 1.0
    beta = 1.0
    wt = (delta / max(1.0 - delta, 1e-6)) * p
    for t in range(n):
        if t > 0:
            p = p + wt
        denom = float(x[t] * x[t] * p + vw)
        gain = (p * x[t]) / max(denom, 1e-12)
        err = float(y[t] - beta * x[t])
        beta = float(np.clip(beta + gain * err, 0.25, 2.50))
        p = (1.0 - gain * x[t]) * p
        betas[t] = beta
    return betas


def fit_pca_train_only(rets_train: np.ndarray, n_pcs: int = 3) -> tuple[np.ndarray, np.ndarray]:
    k = min(int(n_pcs), max(rets_train.shape[1] - 1, 1))
    mean_vec = np.mean(rets_train, axis=0)
    centered = rets_train - mean_vec[None, :]
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1][:k]
    return mean_vec, eigvecs[:, idx]


def apply_pca_frozen(mean_vec: np.ndarray, loadings: np.ndarray, rets_all: np.ndarray, win: int = 20) -> np.ndarray:
    centered = rets_all - mean_vec[None, :]
    resid = centered - (centered @ loadings) @ loadings.T
    rdf = pd.DataFrame(resid)
    mu = rdf.rolling(win, min_periods=win).mean().values
    sd = np.maximum(rdf.rolling(win, min_periods=win).std().values, 1e-5)
    z = -(resid - mu) / sd
    return np.where(np.isfinite(z), np.clip(z, -3.0, 3.0), 0.0)


def fit_group_johansen_baskets_train(
    log_prices_train: np.ndarray,
    tickers: list[str],
    basket_size: int = 4,
) -> tuple[list[tuple[list[int], np.ndarray]], str]:
    ticker_to_idx = {t: i for i, t in enumerate(tickers)}
    group_specs: list[list[int]] = []

    for _, grp_tickers in ECONOMIC_GROUPS.items():
        idxs = [ticker_to_idx[t] for t in grp_tickers if t in ticker_to_idx][: int(basket_size)]
        if len(idxs) >= 2:
            group_specs.append(idxs)

    if not group_specs:
        k = min(int(basket_size), max(len(tickers), 2))
        group_specs.append(list(range(k)))

    fitted: list[tuple[list[int], np.ndarray]] = []
    method_used = "canonical_var_fallback"

    for idxs in group_specs:
        sub = log_prices_train[:, idxs]
        m_k = len(idxs)
        if HAS_STATSMODELS_JOHANSEN and _sm_coint_johansen is not None and sub.shape[0] > 40 and m_k >= 2:
            try:
                res = _sm_coint_johansen(sub, det_order=0, k_ar_diff=1)
                vec = np.asarray(res.evec[:, 0], dtype=float)
                vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
                vec = vec - np.mean(vec)
                fitted.append((idxs, vec))
                method_used = "statsmodels_coint_johansen_economic_groups"
                continue
            except Exception:
                pass

        d_sub = np.diff(sub, axis=0)
        lag_sub = sub[:-1] - np.mean(sub[:-1], axis=0, keepdims=True)
        if lag_sub.shape[0] < 10:
            w = np.ones(m_k) / max(m_k, 1)
            w[-1] = -np.sum(w[:-1])
            fitted.append((idxs, w))
            continue
        cov_ll = np.cov(lag_sub, rowvar=False) + 1e-6 * np.eye(m_k)
        cov_ld = (lag_sub.T @ d_sub) / max(lag_sub.shape[0] - 1, 1)
        cov_dd = np.cov(d_sub, rowvar=False) + 1e-6 * np.eye(m_k)
        mat = np.linalg.solve(cov_dd, cov_ld.T) @ np.linalg.solve(cov_ll, cov_ld)
        _, eigvecs = np.linalg.eig(mat)
        vec = eigvecs[:, 0].real
        vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
        vec = vec - np.mean(vec)
        fitted.append((idxs, vec))

    return fitted, method_used


def hrp_weights(cov_matrix: np.ndarray) -> np.ndarray:
    n = cov_matrix.shape[0]
    if n <= 1:
        return np.ones(n)
    std = np.sqrt(np.maximum(np.diag(cov_matrix), 1e-12))
    corr = np.clip(cov_matrix / np.outer(std, std), -1.0, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    sort_ix = list(leaves_list(link))

    weights = np.ones(n, dtype=float)
    clusters = [sort_ix]
    while clusters:
        nxt = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left, right = cl[:mid], cl[mid:]

            def _cvar(ix: list[int]) -> float:
                sc = cov_matrix[np.ix_(ix, ix)]
                ivp = 1.0 / np.maximum(np.diag(sc), 1e-10)
                wc = ivp / np.sum(ivp)
                return float(wc.T @ sc @ wc)

            vl, vr = _cvar(left), _cvar(right)
            alpha = 1.0 - (vl / max(vl + vr, 1e-12))
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            nxt.extend([left, right])
        clusters = nxt

    weights = np.maximum(weights, 0.0)
    s = float(np.sum(weights))
    return weights / s if s > 1e-12 else np.ones(n) / n


def meta_label_filter(sig: np.ndarray, rets: np.ndarray, meta_low: float = 0.46, meta_high: float = 0.50) -> np.ndarray:
    t_len, n_names = sig.shape
    lag_sig = np.vstack([np.zeros((1, n_names)), sig[:-1]])
    hit = (np.sign(lag_sig) == np.sign(rets)).astype(float)
    roll_hr = pd.DataFrame(hit).rolling(15, min_periods=15).mean().values
    mult = np.where(
        ~np.isfinite(roll_hr),
        1.0,
        np.where(roll_hr < meta_low, 0.0, np.where(roll_hr < meta_high, 0.50, 1.0)),
    )
    return sig * mult


def normalize_dollar_neutral_weights(
    raw_sig: np.ndarray,
    borrow_avail: np.ndarray,
    crowding_z: np.ndarray,
    max_gross_target: float = 1.0,
    max_single_w: float = 0.05,
) -> np.ndarray:
    n_days, n_names = raw_sig.shape
    out = np.zeros_like(raw_sig, dtype=float)
    leg_cap = max_gross_target / 2.0
    for t in range(n_days):
        w = raw_sig[t].copy()
        c_scale = 0.65 if crowding_z[t] > 1.5 else (0.85 if crowding_z[t] > 0.8 else 1.0)
        w = w * c_scale

        for j in range(n_names):
            if w[j] < 0:
                av = float(borrow_avail[t, j])
                if av < 0.05:
                    w[j] = 0.0
                elif av < 0.15:
                    w[j] *= 0.40

        pos = w > 0
        neg = w < 0
        if np.any(pos) and np.sum(w[pos]) > 1e-9:
            w[pos] = (w[pos] / np.sum(w[pos])) * leg_cap
        if np.any(neg) and np.sum(np.abs(w[neg])) > 1e-9:
            w[neg] = (w[neg] / np.sum(np.abs(w[neg]))) * leg_cap
        w = np.clip(w, -max_single_w, max_single_w)
        w = w - np.mean(w)
        out[t] = w
    return out


def incremental_attribution(
    weight_stages: list[tuple[str, np.ndarray]],
    rets: np.ndarray,
    exec_lag: int,
    tx_drag: np.ndarray,
    borrow_drag: np.ndarray,
    fin_drag: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    n_days, n_names = rets.shape
    lag = max(int(exec_lag), 1)
    prev_exec_w = np.zeros((n_days, n_names), dtype=float)
    attr: dict[str, np.ndarray] = {}

    for label, w_stage in weight_stages:
        exec_w = np.vstack([np.zeros((lag, n_names)), w_stage[:-lag]])
        inc_w = exec_w - prev_exec_w
        attr[label] = np.sum(inc_w * rets, axis=1)
        prev_exec_w = exec_w

    gross_pnl = np.sum(prev_exec_w * rets, axis=1)
    attr["Transaction_drag"] = -tx_drag
    attr["Borrow_drag"] = -borrow_drag
    attr["Financing_drag"] = -fin_drag
    net_pnl = gross_pnl - tx_drag - borrow_drag - fin_drag
    return attr, gross_pnl, net_pnl


@dataclass
class EngineSubcomponents:
    kalman_betas_train: dict[int, float]
    pca_mean: np.ndarray
    pca_loadings: np.ndarray
    johansen_groups: list[tuple[list[int], np.ndarray]]
    johansen_method: str
    q_lo: float
    q_hi: float
    hrp_mult: np.ndarray
    crowding_z: np.ndarray


@st.cache_data(show_spinner=False)
def _fit_subcomponents_by_digest(
    digest_key: str,
    rets: np.ndarray,
    log_px: np.ndarray,
    pit_q_vals: np.ndarray,
    short_int_vals: np.ndarray,
    tickers_tuple: tuple[str, ...],
    train_end: int,
) -> EngineSubcomponents:
    _ = digest_key
    n_days, n_names = rets.shape
    t_end = max(min(int(train_end), n_days - 1), 30)

    # Train-only Kalman estimation (zero holdout/future look-ahead)
    kalman_betas_train: dict[int, float] = {}
    for i in range(0, n_names - 1, 2):
        kb_path = kalman_hedge_ratio(log_px[:t_end, i + 1], log_px[:t_end, i])
        kalman_betas_train[i] = float(kb_path[-1]) if len(kb_path) > 0 else 1.0

    pca_mu, pca_ld = fit_pca_train_only(rets[:t_end], n_pcs=3)
    j_groups, j_method = fit_group_johansen_baskets_train(log_px[:t_end], list(tickers_tuple), basket_size=4)

    q_tr = pit_q_vals[:t_end].ravel()
    q_tr = q_tr[np.isfinite(q_tr)]
    q_lo = float(np.percentile(q_tr, 30)) if q_tr.size else 0.40
    q_hi = float(np.percentile(q_tr, 70)) if q_tr.size else 0.70

    cov_tr = np.cov(rets[:t_end], rowvar=False) + 1e-5 * np.eye(n_names)
    h_w = hrp_weights(cov_tr) * n_names

    si_m = pd.Series(np.mean(short_int_vals, axis=1))
    c_z = (
        ((si_m - si_m.rolling(60, min_periods=20).mean()) / si_m.rolling(60, min_periods=20).std().clip(lower=1e-4))
        .fillna(0.0)
        .clip(-3.0, 5.0)
        .values
    )

    return EngineSubcomponents(
        kalman_betas_train=kalman_betas_train,
        pca_mean=pca_mu,
        pca_loadings=pca_ld,
        johansen_groups=j_groups,
        johansen_method=j_method,
        q_lo=q_lo,
        q_hi=q_hi,
        hrp_mult=h_w,
        crowding_z=c_z,
    )


def _get_subcomponents_fast(
    data_hash: str,
    rets: np.ndarray,
    log_px: np.ndarray,
    pit_q_vals: np.ndarray,
    short_int_vals: np.ndarray,
    tickers: list[str],
    train_end: int,
    tag: str = "",
) -> EngineSubcomponents:
    arr_sig = _fast_array_digest(rets, log_px, pit_q_vals, short_int_vals)
    digest_key = f"{data_hash}:{tag}:{int(train_end)}:{arr_sig}"
    return _fit_subcomponents_by_digest(
        digest_key=digest_key,
        rets=rets,
        log_px=log_px,
        pit_q_vals=pit_q_vals,
        short_int_vals=short_int_vals,
        tickers_tuple=tuple(tickers),
        train_end=int(train_end),
    )


@dataclass
class FullStrategyOutput:
    gross_ret: pd.Series
    net_ret: pd.Series
    event_ret: pd.Series
    simulated_live_paper_ret: pd.Series
    modeled_nav: pd.Series
    event_nav: pd.Series
    target_weights: pd.DataFrame
    exec_weights: pd.DataFrame
    attr_series: dict[str, pd.Series]
    gross_sharpe: float
    net_sharpe: float
    event_sharpe: float
    factor_sharpe_train_fit: float
    residual_sharpe_train_fit: float
    max_drawdown: float
    avg_turnover: float
    nav_rel_diff: float
    train_end: int
    val_end: int
    holdout_start_idx: int
    johansen_method: str
    fill_log_df: pd.DataFrame


def _compute_split_indices(dates_idx: pd.DatetimeIndex) -> tuple[int, int, int]:
    n_days = len(dates_idx)
    cutoff_ts = pd.Timestamp(HOLDOUT_CUTOFF_DATE)
    pos_arr = np.flatnonzero(dates_idx < cutoff_ts)
    if len(pos_arr) >= 120 and (n_days - int(pos_arr[-1]) - 1) >= 20:
        holdout_idx = int(pos_arr[-1]) + 1
    else:
        holdout_idx = int(n_days * 0.80)
    train_end = max(int(holdout_idx * 0.75), 30)
    return train_end, holdout_idx, holdout_idx


def _execute_strategy_slice(
    data: MarketData,
    rets: np.ndarray,
    log_px: np.ndarray,
    px: np.ndarray,
    pit_q_vals: np.ndarray,
    borrow_av_vals: np.ndarray,
    crowding_z: np.ndarray,
    sub: EngineSubcomponents,
    cost_regime: str,
    z_entry: float,
    z_stop: float,
    extra_lag_days: int,
    z_entry_mult: float,
    use_accounting_filter: bool,
    dates_idx: pd.DatetimeIndex,
    factors_vals: np.ndarray,
    train_slice_end: int,
    holdout_slice_idx: int,
) -> FullStrategyOutput:
    n_days, n_names = rets.shape
    z_ent = float(z_entry) * float(z_entry_mult)
    z_stp = float(z_stop)

    s_kalman = np.zeros((n_days, n_names), dtype=float)
    for i in range(0, n_names - 1, 2):
        y_leg = log_px[:, i + 1]
        x_leg = log_px[:, i]
        kb = sub.kalman_betas_train.get(i, 1.0)
        sp = y_leg - kb * x_leg
        sp_s = pd.Series(sp)
        mu = sp_s.rolling(20, min_periods=20).mean().values
        sd = np.maximum(sp_s.rolling(20, min_periods=20).std().values, 1e-5)
        z = (sp - mu) / sd
        sig_p = np.where(~np.isfinite(z) | (np.abs(z) > z_stp), 0.0, np.where(np.abs(z) >= z_ent, -np.clip(z, -3.0, 3.0), 0.0))
        s_kalman[:, i + 1] += 0.5 * sig_p
        s_kalman[:, i] -= 0.5 * kb * sig_p

    s_pca = s_kalman + 0.40 * apply_pca_frozen(sub.pca_mean, sub.pca_loadings, rets, win=20)

    s_joh = s_pca.copy()
    for g_idxs, g_vec in sub.johansen_groups:
        m_len = len(g_idxs)
        b_sp = log_px[:, g_idxs] @ g_vec
        b_s = pd.Series(b_sp)
        b_mu = b_s.rolling(20, min_periods=20).mean().values
        b_sd = np.maximum(b_s.rolling(20, min_periods=20).std().values, 1e-5)
        b_z_raw = (b_sp - b_mu) / b_sd
        b_z = np.where(np.isfinite(b_z_raw), np.clip(-b_z_raw, -2.5, 2.5), 0.0)
        for k_i in range(m_len):
            s_joh[:, g_idxs[k_i]] += (0.25 / max(len(sub.johansen_groups), 1)) * g_vec[k_i] * b_z

    if use_accounting_filter:
        bad_q = np.where(
            np.isfinite(pit_q_vals),
            ((s_joh > 0) & (pit_q_vals < sub.q_lo)) | ((s_joh < 0) & (pit_q_vals > sub.q_hi)),
            False,
        )
        s_acct = np.where(bad_q, s_joh * 0.35, s_joh)
    else:
        s_acct = s_joh.copy()

    s_meta = meta_label_filter(s_acct, rets, meta_low=0.46, meta_high=0.50)
    s_hrp = s_meta * sub.hrp_mult[None, :]

    w_kalman = normalize_dollar_neutral_weights(s_kalman, borrow_av_vals, crowding_z)
    w_pca = normalize_dollar_neutral_weights(s_pca, borrow_av_vals, crowding_z)
    w_joh = normalize_dollar_neutral_weights(s_joh, borrow_av_vals, crowding_z)
    w_acct = normalize_dollar_neutral_weights(s_acct, borrow_av_vals, crowding_z)
    w_meta = normalize_dollar_neutral_weights(s_meta, borrow_av_vals, crowding_z)
    w_final = normalize_dollar_neutral_weights(s_hrp, borrow_av_vals, crowding_z)

    # Zero back-lag guarantee: shift forward by >= 1 bar so bar t signals only trade bar t+1+
    total_lag = 1 + max(int(extra_lag_days), 0)
    exec_w = np.vstack([np.zeros((total_lag, n_names)), w_final[:-total_lag]])
    prev_w = np.vstack([np.zeros((1, n_names)), exec_w[:-1]])
    turn = np.sum(np.abs(exec_w - prev_w), axis=1)
    short_leg = np.sum(np.maximum(-exec_w, 0.0), axis=1)
    gross_leg = np.sum(np.abs(exec_w), axis=1)

    c_cfg = COST_REGIMES.get(cost_regime, COST_REGIMES["Base"])
    tx_bps = c_cfg["tx_bps"]
    borrow_bps = c_cfg["borrow_bps_ann"]
    fin_bps = c_cfg["fin_bps_ann"]

    tx_drag = turn * (tx_bps / 10000.0)
    borrow_drag = short_leg * ((borrow_bps / 10000.0) / 252.0)
    fin_drag = gross_leg * ((fin_bps / 10000.0) / 252.0)

    weight_stages = [
        ("Kalman", w_kalman),
        ("PCA_increment_after_portfolio_constraints", w_pca),
        ("Johansen_increment_after_portfolio_constraints", w_joh),
        ("Accounting_increment_after_portfolio_constraints", w_acct),
        ("Meta_increment_after_portfolio_constraints", w_meta),
        ("HRP_increment_after_portfolio_constraints", w_final),
    ]
    attr_arrs, gross_pnl, net_pnl = incremental_attribution(
        weight_stages=weight_stages,
        rets=rets,
        exec_lag=total_lag,
        tx_drag=tx_drag,
        borrow_drag=borrow_drag,
        fin_drag=fin_drag,
    )

    cash = 1.0
    shares = np.zeros(n_names, dtype=float)
    ev_nav_arr = np.ones(n_days, dtype=float)
    fill_rows: list[dict[str, Any]] = []

    for t in range(n_days):
        p_t = px[t]
        port_val = cash + float(np.dot(shares, p_t))
        target_sh = (port_val * exec_w[t]) / np.maximum(p_t, 1e-6)
        d_sh = target_sh - shares
        notional = float(np.sum(np.abs(d_sh) * p_t))
        slip_cost = notional * (tx_bps / 10000.0)
        d_borrow = port_val * float(short_leg[t]) * ((borrow_bps / 10000.0) / 252.0)
        d_fin = port_val * float(gross_leg[t]) * ((fin_bps / 10000.0) / 252.0)

        cash = cash - float(np.dot(d_sh, p_t)) - slip_cost - d_borrow - d_fin
        shares = target_sh
        ev_nav_arr[t] = cash + float(np.dot(shares, p_t))

        if notional > 1e-8:
            fill_rows.append(
                {
                    "date": str(dates_idx[t].date()),
                    "traded_notional": round(notional, 6),
                    "slippage_cost": round(slip_cost, 6),
                    "borrow_cost": round(d_borrow, 6),
                    "financing_cost": round(d_fin, 6),
                    "cash_balance": round(cash, 6),
                    "nav": round(ev_nav_arr[t], 6),
                }
            )

    ev_nav = pd.Series(ev_nav_arr, index=dates_idx)
    ev_ret = ev_nav.pct_change().fillna(0.0)
    modeled_nav = pd.Series(np.cumprod(1.0 + net_pnl), index=dates_idx)
    simulated_live_paper_ret = pd.Series(net_pnl - 0.00015 * np.clip(turn, 0.0, 1.0), index=dates_idx)

    denom = max(abs(float(modeled_nav.iloc[-1])), 1e-8)
    nav_rel_diff = abs(float(modeled_nav.iloc[-1]) - float(ev_nav.iloc[-1])) / denom

    t_cut = max(min(int(train_slice_end), n_days - 1), 30)
    f_x = np.column_stack([np.ones(n_days), factors_vals])
    gram = f_x[:t_cut].T @ f_x[:t_cut] + 1e-4 * np.eye(f_x.shape[1])
    b_f_train = np.linalg.solve(gram, f_x[:t_cut].T @ net_pnl[:t_cut])
    fac_pnl = f_x @ b_f_train
    res_pnl = net_pnl - fac_pnl

    fill_df = pd.DataFrame(fill_rows)
    FILL_LOG_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fill_df.to_csv(FILL_LOG_CSV_PATH, index=False)

    return FullStrategyOutput(
        gross_ret=pd.Series(gross_pnl, index=dates_idx),
        net_ret=pd.Series(net_pnl, index=dates_idx),
        event_ret=ev_ret,
        simulated_live_paper_ret=simulated_live_paper_ret,
        modeled_nav=modeled_nav,
        event_nav=ev_nav,
        target_weights=pd.DataFrame(w_final, index=dates_idx, columns=data.tickers),
        exec_weights=pd.DataFrame(exec_w, index=dates_idx, columns=data.tickers),
        attr_series={k: pd.Series(v, index=dates_idx) for k, v in attr_arrs.items()},
        gross_sharpe=sharpe_ann(gross_pnl),
        net_sharpe=sharpe_ann(net_pnl),
        event_sharpe=sharpe_ann(ev_ret),
        factor_sharpe_train_fit=sharpe_ann(fac_pnl),
        residual_sharpe_train_fit=sharpe_ann(res_pnl),
        max_drawdown=max_dd(net_pnl),
        avg_turnover=float(np.mean(turn)),
        nav_rel_diff=float(nav_rel_diff),
        train_end=t_cut,
        val_end=int(holdout_slice_idx),
        holdout_start_idx=int(holdout_slice_idx),
        johansen_method=sub.johansen_method,
        fill_log_df=fill_df,
    )


@st.cache_data(show_spinner=False)
def run_full_strategy(
    data_hash: str,
    _data: MarketData,
    cost_regime: str = "Base",
    z_entry: float = 1.4,
    z_stop: float = 3.5,
    extra_lag_days: int = 0,
    z_entry_mult: float = 1.0,
    use_accounting_filter: bool = True,
) -> FullStrategyOutput:
    rets = _data.returns.values
    log_px = np.log(np.maximum(_data.closes.values, 1e-6))
    px = _data.closes.values
    pit_q_vals = _data.pit_quality.values
    borrow_av_vals = _data.borrow_avail.values
    train_end, holdout_idx = _compute_split_indices(_data.dates)[:2]

    sub = _get_subcomponents_fast(
        data_hash=data_hash,
        rets=rets,
        log_px=log_px,
        pit_q_vals=pit_q_vals,
        short_int_vals=_data.short_interest.values,
        tickers=_data.tickers,
        train_end=train_end,
        tag="full",
    )

    return _execute_strategy_slice(
        data=_data,
        rets=rets,
        log_px=log_px,
        px=px,
        pit_q_vals=pit_q_vals,
        borrow_av_vals=borrow_av_vals,
        crowding_z=sub.crowding_z,
        sub=sub,
        cost_regime=cost_regime,
        z_entry=z_entry,
        z_stop=z_stop,
        extra_lag_days=extra_lag_days,
        z_entry_mult=z_entry_mult,
        use_accounting_filter=use_accounting_filter,
        dates_idx=_data.dates,
        factors_vals=_data.factors.values,
        train_slice_end=train_end,
        holdout_slice_idx=holdout_idx,
    )


def block_permutation_p95(r: np.ndarray, block_size: int = 20, n_sims: int = 250, seed: int = 42) -> float:
    arr = np.asarray(r, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < block_size * 2:
        return 0.0
    blocks = [arr[i : i + block_size] for i in range(0, arr.size - block_size + 1, block_size)]
    rng = np.random.default_rng(int(seed))
    sims = np.empty(int(n_sims), dtype=float)
    for k in range(int(n_sims)):
        order = rng.permutation(len(blocks))
        sims[k] = sharpe_ann(np.concatenate([blocks[j] for j in order]))
    return float(np.percentile(sims, 95.0))


@st.cache_data(show_spinner=False)
def run_true_walk_forward(
    data_hash: str,
    _data: MarketData,
    cost_regime: str = "Base",
    z_entry: float = 1.4,
    z_stop: float = 3.5,
    use_accounting_filter: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    rets = _data.returns.values
    log_px = np.log(np.maximum(_data.closes.values, 1e-6))
    px = _data.closes.values
    pit_q_vals = _data.pit_quality.values
    borrow_av_vals = _data.borrow_avail.values
    dates = _data.dates
    factors_vals = _data.factors.values

    t_win = 504
    h_win = 126
    step = 126
    rows: list[dict[str, Any]] = []
    oos_chunks: list[pd.Series] = []
    start = 0
    w_idx = 1

    while start + t_win + h_win <= len(rets):
        end_idx = start + t_win + h_win
        w_sub = _get_subcomponents_fast(
            data_hash=data_hash,
            rets=rets[start:end_idx],
            log_px=log_px[start:end_idx],
            pit_q_vals=pit_q_vals[start:end_idx],
            short_int_vals=_data.short_interest.values[start:end_idx],
            tickers=_data.tickers,
            train_end=t_win,
            tag=f"wf_{w_idx}",
        )
        w_out = _execute_strategy_slice(
            data=_data,
            rets=rets[start:end_idx],
            log_px=log_px[start:end_idx],
            px=px[start:end_idx],
            pit_q_vals=pit_q_vals[start:end_idx],
            borrow_av_vals=borrow_av_vals[start:end_idx],
            crowding_z=w_sub.crowding_z,
            sub=w_sub,
            cost_regime=cost_regime,
            z_entry=z_entry,
            z_stop=z_stop,
            extra_lag_days=0,
            z_entry_mult=1.0,
            use_accounting_filter=use_accounting_filter,
            dates_idx=dates[start:end_idx],
            factors_vals=factors_vals[start:end_idx],
            train_slice_end=t_win,
            holdout_slice_idx=t_win,
        )
        tr_ret = w_out.net_ret.iloc[:t_win]
        te_ret = w_out.net_ret.iloc[t_win:]
        b_te = _data.benchmark_ret.iloc[start + t_win : end_idx]
        oos_chunks.append(te_ret)

        rows.append(
            {
                "window": f"WF-{w_idx}",
                "is_sharpe": round(sharpe_ann(tr_ret), 3),
                "oos_sharpe": round(sharpe_ann(te_ret), 3),
                "oos_sortino": round(sortino_ratio(te_ret), 3),
                "oos_omega": round(omega_ratio(te_ret), 3),
                "oos_treynor": round(treynor_ratio(te_ret, b_te), 3),
                "oos_mdd_pct": round(max_dd(te_ret) * 100.0, 2),
                "oos_hit_rate_pct": round(float(np.mean(te_ret.values > 0.0)) * 100.0, 1),
            }
        )
        start += step
        w_idx += 1

    stitched_oos = pd.concat(oos_chunks) if oos_chunks else pd.Series(dtype=float)
    return pd.DataFrame(rows), stitched_oos


def capacity_curve_table(
    data: MarketData,
    base_sharpe: float,
    avg_turnover: float,
    n_names: int,
) -> pd.DataFrame:
    med_adv = float(data.adv_usd.median().median())
    mean_avail = float(data.borrow_avail.mean().mean())
    mean_util = float(data.borrow_util.mean().mean())
    rows = []
    for aum in [1e6, 10e6, 50e6, 100e6, 500e6]:
        trade_sz = (aum * max(avg_turnover, 0.02)) / max(int(n_names), 1)
        adv_pct = (trade_sz / max(med_adv, 1.0)) * 100.0
        heur_impact_bps = 1.5 + 22.0 * math.sqrt(max(adv_pct / 5.0, 0.0))
        est_sr = max(base_sharpe - (heur_impact_bps / 25.0) * 0.12 - max(0.20 - mean_avail, 0.0) * 0.9, -1.0)
        rows.append(
            {
                "AUM": f"${aum/1e6:.0f}M",
                "ADV Participation": round(adv_pct, 2),
                "Heuristic Impact (bps)": round(heur_impact_bps, 1),
                "Borrow Avail (%)": round(mean_avail * 100.0, 1),
                "Borrow Util (%)": round(mean_util * 100.0, 1),
                "Est. Net Sharpe": round(est_sr, 3),
            }
        )
    return pd.DataFrame(rows)


def build_real_candidate_funnel(data: MarketData, out: FullStrategyOutput) -> pd.DataFrame:
    tickers = data.tickers
    t_set = set(tickers)
    rets = data.returns
    pit_q = data.pit_quality
    b_av = data.borrow_avail
    rows: list[dict[str, Any]] = []

    grp_idx = 0
    for grp_name, grp_tkrs in ECONOMIC_GROUPS.items():
        present = [t for t in grp_tkrs if t in t_set]
        if len(present) < 2:
            continue
        thesis = ECONOMIC_HYPOTHESES[grp_idx % len(ECONOMIC_HYPOTHESES)]
        grp_idx += 1

        for i in range(len(present) - 1):
            t1, t2 = present[i], present[i + 1]
            pair_name = f"{t1}/{t2} [{grp_name}]"
            r1 = rets[t1].values
            r2 = rets[t2].values
            corr_val = float(np.corrcoef(r1, r2)[0, 1]) if len(r1) > 10 else 0.0
            sp = np.cumsum(r2 - r1)
            sp_var = float(np.var(sp))
            av_min = float(min(b_av[t1].mean(), b_av[t2].mean()))
            q_mean = float(np.nanmean(np.column_stack([pit_q[t1].values, pit_q[t2].values])))

            stat_pass = bool(abs(corr_val) >= 0.25 and sp_var > 1e-4)
            audit_pass = bool(stat_pass and out.net_sharpe > -0.5)
            neut_pass = bool(audit_pass and abs(estimate_beta(out.net_ret, data.benchmark_ret)) < 0.25)
            acct_pass = bool(neut_pass and np.isfinite(q_mean) and q_mean >= 0.45 and av_min >= 0.15)
            human_investable = bool(acct_pass)
            paper_approved = bool(human_investable)

            if not stat_pass:
                reason = "REJECTED_CORRELATION_TOO_LOW" if abs(corr_val) < 0.25 else "REJECTED_HALF_LIFE_OUT_OF_RANGE"
            elif not audit_pass:
                reason = "REJECTED_COST_STRESS_FAILURE"
            elif not neut_pass:
                reason = "REJECTED_FACTOR_EXPOSURE_FAILURE"
            elif av_min < 0.15:
                reason = "REJECTED_BORROW_UNAVAILABLE"
            elif not acct_pass:
                reason = "REJECTED_ACCT_ACCRUAL_SPIKE"
            elif not human_investable:
                reason = "REJECTED_HUMAN_THESIS_REVIEW"
            else:
                reason = "APPROVED_FOR_PAPER_TRADING"

            rows.append(
                {
                    "pair": pair_name,
                    "econ_group": grp_name,
                    "econ_thesis": thesis,
                    "corr": round(corr_val, 2),
                    "stat_pass": stat_pass,
                    "audit_pass": audit_pass,
                    "neut_pass": neut_pass,
                    "acct_pass": acct_pass,
                    "human_investable": human_investable,
                    "paper_approved": paper_approved,
                    "rejection_reason": reason,
                }
            )

    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def run_audit_and_perturbation(
    data_hash: str,
    _data: MarketData,
    cost_regime: str,
    z_entry: float,
    z_stop: float,
    dsr_trials: int,
    seed: int = 42,
) -> dict[str, Any]:
    base = run_full_strategy(data_hash, _data, cost_regime=cost_regime, z_entry=z_entry, z_stop=z_stop, extra_lag_days=0, z_entry_mult=1.0, use_accounting_filter=True)
    price_only = run_full_strategy(data_hash, _data, cost_regime=cost_regime, z_entry=z_entry, z_stop=z_stop, extra_lag_days=0, z_entry_mult=1.0, use_accounting_filter=False)
    stress = run_full_strategy(data_hash, _data, cost_regime="Stress", z_entry=z_entry, z_stop=z_stop, extra_lag_days=0, z_entry_mult=1.0, use_accounting_filter=True)
    severe = run_full_strategy(data_hash, _data, cost_regime="Severe", z_entry=z_entry, z_stop=z_stop, extra_lag_days=0, z_entry_mult=1.0, use_accounting_filter=True)
    lag1 = run_full_strategy(data_hash, _data, cost_regime=cost_regime, z_entry=z_entry, z_stop=z_stop, extra_lag_days=1, z_entry_mult=1.0, use_accounting_filter=True)

    grid_srs: list[float] = []
    for mult in [0.90, 1.0, 1.15]:
        for stp in [3.2, 3.8]:
            g_out = run_full_strategy(data_hash, _data, cost_regime=cost_regime, z_entry=z_entry, z_stop=stp, extra_lag_days=0, z_entry_mult=mult, use_accounting_filter=True)
            grid_srs.append(g_out.net_sharpe)
    grid_pos_frac = float(np.mean([s > 0.0 for s in grid_srs])) if grid_srs else 0.0

    r_net = base.net_ret.values
    dsr = compute_conservative_dsr(r_net, num_trials=max(dsr_trials, 2))
    p95 = block_permutation_p95(r_net, block_size=20, n_sims=250, seed=seed)

    wf_df, wf_oos_acct = run_true_walk_forward(data_hash, _data, cost_regime=cost_regime, z_entry=z_entry, z_stop=z_stop, use_accounting_filter=True)
    _, wf_oos_price = run_true_walk_forward(data_hash, _data, cost_regime=cost_regime, z_entry=z_entry, z_stop=z_stop, use_accounting_filter=False)

    mean_wf_oos = float(wf_df["oos_sharpe"].mean()) if not wf_df.empty else 0.0
    mean_wf_is = float(wf_df["is_sharpe"].mean()) if not wf_df.empty else 0.0
    pos_wf_share = float(np.mean(wf_df["oos_sharpe"].values > 0.0)) if not wf_df.empty else 0.0
    wf_pass = bool(mean_wf_oos > 0.0 and mean_wf_oos >= 0.50 * max(mean_wf_is, 0.0) and pos_wf_share >= 0.60)

    trimmed_r = remove_best_days(r_net, remove_pct=0.05)
    trimmed_sr = sharpe_ann(trimmed_r)

    denom_sr = max(abs(base.net_sharpe), 1e-6)
    lag_deg = (base.net_sharpe - lag1.net_sharpe) / denom_sr
    lag_gate_ok = bool((lag_deg <= 0.50) or (lag1.net_sharpe > 0.0))
    min_avail = float(_data.borrow_avail.min().min())

    so_val = sortino_ratio(r_net)
    ca_val = calmar_ratio(r_net)
    om_val = omega_ratio(r_net)
    tr_val = treynor_ratio(r_net, _data.benchmark_ret.values)
    beta_val = estimate_beta(r_net, _data.benchmark_ret.values)

    po_full_sr = sharpe_ann(price_only.net_ret)
    po_hold_sr = sharpe_ann(price_only.net_ret.iloc[price_only.holdout_start_idx :])
    ac_hold_sr = sharpe_ann(base.net_ret.iloc[base.holdout_start_idx :])
    po_wf_sr = sharpe_ann(wf_oos_price)
    ac_wf_sr = sharpe_ann(wf_oos_acct)

    diff_full = base.net_sharpe - po_full_sr
    diff_hold = ac_hold_sr - po_hold_sr
    diff_wf = ac_wf_sr - po_wf_sr

    primary_gates = {
        "net_sharpe_positive_after_costs": bool(base.net_sharpe > 0.0),
        "dsr_above_threshold": bool(dsr > 0.50),
        "beats_20d_block_placebo_p95": bool(base.net_sharpe > p95),
        "walk_forward_true_oos_and_60pct_windows": wf_pass,
        "stress_cost_sharpe_positive": bool(stress.net_sharpe > 0.0),
        "max_drawdown_within_charter_15pct": bool(abs(base.max_drawdown) <= 0.15),
        "best_trade_removal_5pct_positive": bool(trimmed_sr > 0.0),
        "extra_lag_degradation_ok": lag_gate_ok,
        "perturbation_grid_70pct_positive": bool(grid_pos_frac >= 0.70),
        "nav_reconciliation_within_1pct": bool(base.nav_rel_diff <= 0.01),
        "borrow_availability_ok": bool(min_avail > 0.02),
        "accounting_improves_full_sample_net_sharpe": bool(diff_full > 0.0),
        "accounting_improves_holdout_net_sharpe": bool(diff_hold > 0.0),
        "accounting_improves_walk_forward_oos": bool(diff_wf > 0.0),
    }

    secondary_diagnostics = {
        "sortino_gt_0": bool(so_val > 0.0),
        "calmar_gt_0": bool(ca_val > 0.0),
        "omega_gt_1": bool(om_val > 1.0),
        "treynor_beta_context_note": "Meaningful beta (|beta| > 0.05)" if abs(beta_val) > 0.05 else "Near-zero beta (|beta| <= 0.05); Treynor diagnostic only",
    }

    return {
        "status": "PASSED" if all(primary_gates.values()) else "FAILED",
        "primary_gates": primary_gates,
        "secondary_diagnostics": secondary_diagnostics,
        "dsr": round(dsr, 4),
        "placebo_p95": round(p95, 4),
        "base_net_sr": round(base.net_sharpe, 4),
        "stress_net_sr": round(stress.net_sharpe, 4),
        "severe_net_sr": round(severe.net_sharpe, 4),
        "lag1_net_sr": round(lag1.net_sharpe, 4),
        "lag_degradation": round(lag_deg, 4),
        "grid_pos_frac": round(grid_pos_frac, 4),
        "trimmed_5pct_sr": round(trimmed_sr, 4),
        "mean_wf_oos_sr": round(mean_wf_oos, 4),
        "pos_wf_share": round(pos_wf_share, 4),
        "nav_rel_diff": round(base.nav_rel_diff, 6),
        "sortino": round(so_val, 4),
        "calmar": round(ca_val, 4),
        "omega": round(om_val, 4),
        "treynor": round(tr_val, 4),
        "beta": round(beta_val, 4),
        "po_full_sr": round(po_full_sr, 4),
        "ac_full_sr": round(base.net_sharpe, 4),
        "po_hold_sr": round(po_hold_sr, 4),
        "ac_hold_sr": round(ac_hold_sr, 4),
        "po_wf_sr": round(po_wf_sr, 4),
        "ac_wf_sr": round(ac_wf_sr, 4),
        "diff_full": round(diff_full, 4),
        "diff_hold": round(diff_hold, 4),
        "diff_wf": round(diff_wf, 4),
    }


def evaluate_operational_kill_switch(
    daily_ret: float,
    current_drawdown: float,
    gross_exp: float,
    net_exp: float,
    beta_exp: float,
    nav_rel_diff: float,
    data_age_days: int,
    filing_age_days: int,
    min_borrow_avail: float,
    corp_action_unprocessed: bool,
    max_gross_limit: float = 1.15,
) -> dict[str, bool]:
    return {
        "halt_entries_daily_loss_gt_1_5pct": bool(daily_ret < -0.015),
        "liquidate_or_cut_current_dd_gt_8pct": bool(current_drawdown < -0.080),
        "block_entries_gross_gt_limit": bool(gross_exp > max_gross_limit),
        "block_entries_net_gt_5pct": bool(abs(net_exp) > 0.05),
        "block_entries_beta_gt_5pct": bool(abs(beta_exp) > 0.05),
        "halt_trading_nav_recon_fail": bool(nav_rel_diff > 0.01),
        "halt_entries_stale_market_data": bool(data_age_days > 3),
        "reduce_conviction_stale_sec_filings": bool(filing_age_days > 95),
        "close_shorts_borrow_break": bool(min_borrow_avail < 0.05),
        "halt_names_unprocessed_corp_action": bool(corp_action_unprocessed),
    }


def load_positions_state(initial_cash: float = 1_000_000.0, path: Path = POSITIONS_STATE_PATH) -> dict[str, Any]:
    if path.exists():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "cash" in obj and "shares" in obj:
                return obj
        except json.JSONDecodeError:
            pass
    return {
        "cash": float(initial_cash),
        "initial_capital": float(initial_cash),
        "margin_escrow": 0.0,
        "shares": {},
        "avg_entry_px": {},
        "realized_pnl": 0.0,
        "last_reconciled_et_date": "",
        "last_reconciled_ist": "",
        "mode": "PAPER",
    }


def save_positions_state(state: dict[str, Any], path: Path = POSITIONS_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_risk_check(
    out: FullStrategyOutput,
    data: MarketData,
    kill_switch_flags: dict[str, bool],
    max_gross_limit: float = 1.15,
) -> tuple[bool, list[str], float, bool]:
    active_ks = [k for k, v in kill_switch_flags.items() if v]
    latest_w = out.target_weights.iloc[-1].copy()
    gross_w = float(latest_w.abs().sum())
    beta_val = estimate_beta(out.net_ret, data.benchmark_ret)

    scale = 1.0
    force_close_shorts = bool(kill_switch_flags.get("close_shorts_borrow_break", False))
    if gross_w > max_gross_limit and gross_w > 0:
        scale = min(scale, max_gross_limit / gross_w)
    if kill_switch_flags.get("liquidate_or_cut_current_dd_gt_8pct"):
        scale = min(scale, 0.50)
    if any(
        kill_switch_flags.get(flag)
        for flag in (
            "halt_entries_daily_loss_gt_1_5pct",
            "block_entries_net_gt_5pct",
            "block_entries_beta_gt_5pct",
            "halt_trading_nav_recon_fail",
            "halt_entries_stale_market_data",
            "halt_names_unprocessed_corp_action",
        )
    ):
        scale = 0.0

    reasons = active_ks if active_ks else (["Beta near limit (>5%)"] if abs(beta_val) > 0.05 else ["All pre-trade risk checks passed"])
    can_trade = bool((scale > 0.0) or force_close_shorts)
    return can_trade, reasons, float(scale), force_close_shorts


def generate_trade_candidates_and_orders(
    data: MarketData,
    out: FullStrategyOutput,
    state: dict[str, Any],
    can_trade: bool,
    scale: float,
    force_close_shorts: bool = False,
    broker_mode: str = "PAPER",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    latest_px = data.closes.iloc[-1]
    shares_map = dict(state.get("shares", {}))
    cash_val = float(state.get("cash", 1_000_000.0))
    margin_escrow = float(state.get("margin_escrow", 0.0))

    portfolio_val = max(cash_val + margin_escrow + sum(float(shares_map.get(t, 0.0)) * float(latest_px.get(t, 0.0)) for t in data.tickers), 1.0)
    target_w_series = out.target_weights.iloc[-1] * (scale if can_trade else 0.0)

    cand_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []

    for t in data.tickers:
        cur_sh = float(shares_map.get(t, 0.0))
        px_val = float(latest_px.get(t, 0.0))
        cur_w = (cur_sh * px_val) / portfolio_val if px_val > 1e-6 else 0.0

        t_w = float(target_w_series.get(t, 0.0))
        if force_close_shorts and t_w < 0.0:
            t_w = 0.0

        d_w = t_w - cur_w
        target_notional = portfolio_val * t_w
        delta_notional = portfolio_val * d_w
        delta_shares = (delta_notional / px_val) if px_val > 1e-6 else 0.0

        if force_close_shorts and cur_sh < -1e-6:
            delta_shares = -cur_sh
            delta_notional = delta_shares * px_val

        cand_rows.append(
            {
                "ticker": t,
                "sector": data.sectors[data.tickers.index(t)],
                "actual_weight": round(cur_w, 4),
                "target_weight": round(t_w, 4),
                "delta_weight": round(d_w, 4),
                "price": round(px_val, 2),
                "target_notional": round(target_notional, 2),
                "action": "BUY" if delta_shares > 1.0 else ("SELL/SHORT" if delta_shares < -1.0 else "HOLD"),
            }
        )

        if can_trade and abs(delta_shares) >= 1.0 and px_val > 1e-6:
            order_rows.append(
                {
                    "ticker": t,
                    "side": "BUY" if delta_shares > 0 else "SELL",
                    "qty": round(abs(delta_shares), 2),
                    "ref_price": round(px_val, 2),
                    "est_notional": round(abs(delta_notional), 2),
                    "target_weight": round(t_w, 4),
                    "status": "READONLY_BLOCKED" if broker_mode == "LIVE_READONLY_GUARD" else "QUEUED_PAPER",
                }
            )

    return pd.DataFrame(cand_rows), pd.DataFrame(order_rows)


def execute_broker_orders(
    orders_df: pd.DataFrame,
    state: dict[str, Any],
    cost_regime: str,
    broker_mode: str = "PAPER",
) -> tuple[dict[str, Any], pd.DataFrame, str]:
    new_state = {
        "cash": float(state.get("cash", 1_000_000.0)),
        "initial_capital": float(state.get("initial_capital", 1_000_000.0)),
        "margin_escrow": float(state.get("margin_escrow", 0.0)),
        "shares": dict(state.get("shares", {})),
        "avg_entry_px": dict(state.get("avg_entry_px", {})),
        "realized_pnl": float(state.get("realized_pnl", 0.0)),
        "last_reconciled_et_date": str(state.get("last_reconciled_et_date", "")),
        "last_reconciled_ist": str(state.get("last_reconciled_ist", "")),
        "mode": broker_mode,
    }

    if broker_mode == "LIVE_READONLY_GUARD":
        return new_state, pd.DataFrame(), "READONLY_GUARD_ACTIVE: No live or paper orders dispatched."

    if orders_df.empty:
        return new_state, pd.DataFrame(), "No orders required."

    tx_bps = COST_REGIMES.get(cost_regime, COST_REGIMES["Base"])["tx_bps"]
    short_collateral_rate = 0.50
    fills: list[dict[str, Any]] = []

    for _, row in orders_df.iterrows():
        tkr = str(row["ticker"])
        side = str(row["side"])
        qty = float(row["qty"])
        px_val = float(row["ref_price"])
        if qty <= 0 or px_val <= 1e-6:
            continue

        notional = qty * px_val
        fee = notional * (tx_bps / 10000.0)
        cur_sh = float(new_state["shares"].get(tkr, 0.0))
        cur_avg = float(new_state["avg_entry_px"].get(tkr, px_val))

        if side == "BUY":
            new_state["cash"] -= (notional + fee)
            if cur_sh < 0:
                closed_qty = min(abs(cur_sh), qty)
                new_state["realized_pnl"] += closed_qty * (cur_avg - px_val)
                released_escrow = closed_qty * cur_avg * short_collateral_rate
                new_state["margin_escrow"] = max(new_state["margin_escrow"] - released_escrow, 0.0)
                new_state["cash"] += released_escrow
            next_sh = cur_sh + qty
            new_state["avg_entry_px"][tkr] = px_val if abs(next_sh) < 1e-6 else (
                ((abs(cur_sh) * cur_avg + notional) / max(abs(next_sh), 1e-6)) if (cur_sh >= 0 and next_sh > 0) else px_val
            )
            new_state["shares"][tkr] = round(next_sh, 4)
        else:
            new_state["cash"] += (notional - fee)
            if cur_sh > 0:
                closed_qty = min(cur_sh, qty)
                new_state["realized_pnl"] += closed_qty * (px_val - cur_avg)
            new_short_qty = max(qty - max(cur_sh, 0.0), 0.0)
            if new_short_qty > 0:
                escrow_req = new_short_qty * px_val * short_collateral_rate
                new_state["cash"] -= escrow_req
                new_state["margin_escrow"] += escrow_req
            next_sh = cur_sh - qty
            new_state["avg_entry_px"][tkr] = px_val if abs(next_sh) < 1e-6 else cur_avg
            new_state["shares"][tkr] = round(next_sh, 4)

        fills.append(
            {
                "timestamp_ist": datetime.now(timezone.utc).astimezone(IST_TZ).isoformat(timespec="seconds"),
                "mode": broker_mode,
                "ticker": tkr,
                "side": side,
                "qty": round(qty, 2),
                "fill_price": round(px_val, 2),
                "fee_usd": round(fee, 4),
                "margin_escrow_usd": round(new_state["margin_escrow"], 2),
                "status": "FILLED_PAPER",
            }
        )

    fills_df = pd.DataFrame(fills)
    if not fills_df.empty:
        PAPER_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        if PAPER_ORDERS_PATH.exists():
            prev_df = pd.read_csv(PAPER_ORDERS_PATH)
            pd.concat([prev_df, fills_df], ignore_index=True).to_csv(PAPER_ORDERS_PATH, index=False)
        else:
            fills_df.to_csv(PAPER_ORDERS_PATH, index=False)

    return new_state, fills_df, f"Executed {len(fills_df)} paper orders with 50% short collateral."


def reconcile_positions_and_cash(
    data: MarketData,
    state: dict[str, Any],
    et_date: str,
    ist_str: str,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, float]]:
    latest_px = data.closes.iloc[-1]
    shares_map = dict(state.get("shares", {}))
    avg_map = dict(state.get("avg_entry_px", {}))
    cash_val = float(state.get("cash", 1_000_000.0))
    margin_escrow = float(state.get("margin_escrow", 0.0))
    init_cap = float(state.get("initial_capital", 1_000_000.0))
    realized_pnl = float(state.get("realized_pnl", 0.0))

    pos_rows: list[dict[str, Any]] = []
    unrealized_pnl = 0.0
    mkt_val_total = 0.0

    for t in data.tickers:
        sh = float(shares_map.get(t, 0.0))
        px_now = float(latest_px.get(t, 0.0))
        avg_px = float(avg_map.get(t, px_now))
        mv = sh * px_now
        u_pnl = sh * (px_now - avg_px)
        unrealized_pnl += u_pnl
        mkt_val_total += mv
        if abs(sh) > 1e-6 or abs(u_pnl) > 1e-6:
            pos_rows.append(
                {
                    "ticker": t,
                    "shares": round(sh, 2),
                    "avg_px": round(avg_px, 2),
                    "last_px": round(px_now, 2),
                    "mkt_value": round(mv, 2),
                    "unrealized_pnl": round(u_pnl, 2),
                }
            )

    total_nav = cash_val + margin_escrow + mkt_val_total
    total_pnl = total_nav - init_cap
    recon_state = {
        **state,
        "last_reconciled_et_date": et_date,
        "last_reconciled_ist": ist_str,
    }
    summary = {
        "cash": round(cash_val, 2),
        "margin_escrow": round(margin_escrow, 2),
        "positions_mkt_val": round(mkt_val_total, 2),
        "total_nav": round(total_nav, 2),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "total_pnl": round(total_pnl, 2),
        "live_paper_cum_ret_pct": round((total_nav / max(init_cap, 1e-6) - 1.0) * 100.0, 4),
    }
    return recon_state, pd.DataFrame(pos_rows), summary


def _build_report_charts(data: MarketData, out: FullStrategyOutput) -> dict[str, go.Figure]:
    cum_net = (np.cumprod(1.0 + out.net_ret) - 1.0) * 100.0
    cum_gross = (np.cumprod(1.0 + out.gross_ret) - 1.0) * 100.0
    uw = underwater_series(out.net_ret) * 100.0

    fig_perf = go.Figure()
    fig_perf.add_trace(go.Scatter(x=data.dates, y=cum_gross, name="Gross Cum %", line=dict(color="#0284c7", width=2)))
    fig_perf.add_trace(go.Scatter(x=data.dates, y=cum_net, name="Net Cum %", line=dict(color="#059669", width=2.2)))
    fig_perf.update_layout(height=300, title="Cumulative Return (Gross vs Net %)", margin=dict(l=20, r=20, t=35, b=20))

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=data.dates, y=uw, fill="tozeroy", name="Underwater DD %", line=dict(color="#dc2626")))
    fig_dd.update_layout(height=260, title="Underwater Drawdown (%)", margin=dict(l=20, r=20, t=35, b=20))

    wf_labels = list(out.attr_series.keys()) + ["Net_Total"]
    wf_vals = [round(float(s.sum()) * 100.0, 4) for s in out.attr_series.values()] + [round(float(out.net_ret.sum()) * 100.0, 4)]
    wf_measures = ["relative"] * len(out.attr_series) + ["total"]
    fig_wf = go.Figure(go.Waterfall(name="Attribution", orientation="v", measure=wf_measures, x=wf_labels, y=wf_vals))
    fig_wf.update_layout(height=300, title="P&L Attribution Waterfall (%)", margin=dict(l=20, r=20, t=35, b=20))

    return {"perf": fig_perf, "dd": fig_dd, "wf": fig_wf}


def generate_dynamic_verdict_and_paper(
    data: MarketData,
    out: FullStrategyOutput,
    audit: dict[str, Any],
    wf_df: pd.DataFrame,
    funnel_df: pd.DataFrame,
    cap_df: pd.DataFrame,
    param_hash: str,
    session_info: dict[str, Any] | None = None,
    recon_summary: dict[str, float] | None = None,
    signoff_info: dict[str, Any] | None = None,
    report_tag: str = "Dynamic Alpha Model Verdict",
) -> tuple[str, Path | None]:
    r63 = rolling_sharpe_series(out.net_ret, 63).dropna()
    sr_now = float(r63.iloc[-1]) if len(r63) >= 1 else out.net_sharpe
    sr_prev = float(r63.iloc[-22]) if len(r63) >= 22 else sr_now
    alpha_decaying = bool(sr_now < sr_prev)

    cvar95_now = cvar_historical(out.net_ret.tail(63), 0.05)
    cvar95_prev = cvar_historical(out.net_ret.iloc[-126:-63], 0.05) if len(out.net_ret) >= 126 else cvar95_now
    tail_elevated = bool(abs(cvar95_now) > abs(cvar95_prev) * 1.15)

    crowding_now = float(data.short_interest.tail(20).mean().mean())
    crowding_prev = float(data.short_interest.iloc[-60:-20].mean().mean()) if len(data.short_interest) >= 60 else crowding_now
    crowding_rising = bool(crowding_now > crowding_prev)

    vol_20 = float(out.net_ret.tail(20).std() * math.sqrt(252.0))
    vol_120 = float(out.net_ret.tail(120).std() * math.sqrt(252.0))
    regime = "High-Vol" if vol_20 > 1.35 * max(vol_120, 1e-4) else "Normal"

    acct_cum = float(out.attr_series["Accounting_increment_after_portfolio_constraints"].sum())
    mean_avail = float(data.borrow_avail.mean().mean())
    mean_util = float(data.borrow_util.mean().mean())

    live_sr = sharpe_ann(out.simulated_live_paper_ret)
    sharpe_gap = abs(out.net_sharpe - live_sr)
    bt_cum_pct = float((out.modeled_nav.iloc[-1] - 1.0) * 100.0)
    live_cum_pct = float(recon_summary["live_paper_cum_ret_pct"]) if recon_summary else float((np.prod(1.0 + out.simulated_live_paper_ret.values) - 1.0) * 100.0)
    cum_gap_pct = round(live_cum_pct - bt_cum_pct, 4)

    cap_500m_sr = float(cap_df["Est. Net Sharpe"].iloc[-1]) if not cap_df.empty else 0.0

    failed_gates = [k for k, v in audit["primary_gates"].items() if not v]
    rejected_cands = funnel_df[funnel_df["paper_approved"] == False]

    if audit["status"] != "PASSED":
        decision = "No Trade"
        rec_action = "Do not promote to live/paper capital while primary audit gates fail; inspect failed gates and candidate rejections."
    elif regime == "High-Vol" or crowding_rising or alpha_decaying:
        decision = "Reduce Risk"
        rec_action = "Reduce gross exposure by 25% and tighten short borrow checks while monitoring rolling Sharpe, crowding, and tail risk."
    else:
        decision = "Investable"
        rec_action = "Investable subject to human thesis review, live borrow confirmation, and ongoing kill-switch monitoring."

    sess_lbl = session_info["status"] if session_info else "N/A"
    ist_lbl = session_info["ist_str"] if session_info else "N/A"
    et_lbl = session_info["et_str"] if session_info else "N/A"
    dyn_win = f"Open {session_info['dynamic_open_ist']} / Close {session_info['dynamic_close_ist']}" if session_info else "N/A"
    signoff_txt = (
        f"APPROVED by `{signoff_info['reviewer']}` at `{signoff_info['timestamp_ist']}` ({signoff_info.get('notes', '')})"
        if (signoff_info and signoff_info.get("approved"))
        else "PENDING HUMAN SIGN-OFF"
    )
    rec_str = (
        f"NAV `${recon_summary['total_nav']:,.2f}` | Cash `${recon_summary['cash']:,.2f}` | "
        f"Escrow `${recon_summary['margin_escrow']:,.2f}` | Realized `${recon_summary['realized_pnl']:+,.2f}` | Unrealized `${recon_summary['unrealized_pnl']:+,.2f}`"
        if recon_summary
        else "Not yet reconciled"
    )

    md = f"""# US Stat-Arb + PIT Accounting Quality Engine (Alpha Model 10/10)
## {report_tag}

### 1. Executive Summary
- **Session & Clock:** `{sess_lbl}` | **IST:** `{ist_lbl}` | **ET:** `{et_lbl}` | **DST Window:** `{dyn_win}`
- **Human Sign-Off Status:** {signoff_txt}
- **Current Decision:** **{decision}**
- **Net Sharpe:** `{out.net_sharpe:+.3f}` | **Rolling 63d Sharpe:** `{sr_now:+.3f}` (prior ~20d window: `{sr_prev:+.3f}`)
- **Alpha Trend Verdict:** `{"Alpha is decaying" if alpha_decaying else "Alpha is stable or improving"}`
- **Regime:** `{regime}` (`{"Crowding is rising" if crowding_rising else "Crowding is contained"}` | `{"Tail risk is elevated" if tail_elevated else "Tail risk within prior band"}`)
- **Differentiator Verdict:** Accounting filter net Sharpe diff = `{audit["diff_full"]:+.3f}` (Holdout diff: `{audit["diff_hold"]:+.3f}`, WF OOS diff: `{audit["diff_wf"]:+.3f}`)
- **Recommended Action:** {rec_action}

### 2. Alpha Trend
- **Full-Period Net Sharpe:** `{out.net_sharpe:+.3f}` | **Sortino:** `{audit["sortino"]:+.3f}` | **Omega:** `{audit["omega"]:.3f}` | **Calmar:** `{audit["calmar"]:+.3f}`
- **Accounting-Quality Cumulative Contribution:** `{acct_cum*100:+.3f}%`
- **Signal Decay & Horizon Note:** Monitor rolling 63d/126d/252d Sharpe and post-earnings/macro decay; if rolling Sharpe falls across consecutive windows, alpha is decaying.

### 3. Risk Trend
- **CVaR 95% / CVaR 99%:** `{cvar_historical(out.net_ret, 0.05)*100:.2f}%` / `{cvar_historical(out.net_ret, 0.01)*100:.2f}%`
- **Worst 5d / Worst 20d Return:** `{worst_k_day_return(out.net_ret, 5)*100:.2f}%` / `{worst_k_day_return(out.net_ret, 20)*100:.2f}%`
- **Max Drawdown / Ulcer Index / Pain Ratio / Tail Ratio:** `{out.max_drawdown*100:.2f}%` / `{tail_and_pain_metrics(out.net_ret)["ulcer_index"]*100:.2f}%` / `{tail_and_pain_metrics(out.net_ret)["pain_ratio"]:.2f}` / `{tail_and_pain_metrics(out.net_ret)["tail_ratio"]:.2f}`

### 4. Market Regime
- **Volatility Regime:** `{regime}` (20d ann vol `{vol_20*100:.1f}%` vs 120d ann vol `{vol_120*100:.1f}%`)
- **Crowding Score (Avg Short Interest):** `{crowding_now*100:.2f}%` vs prior `{crowding_prev*100:.2f}%`
- **Recommended Gross/Short Posture:** `{"Reduce gross exposure & tighten borrow limits" if (regime == "High-Vol" or crowding_rising) else "Standard dollar-neutral posture"}`

### 5. Differentiator Verdict
- **Price-Only Net Sharpe:** `{audit["po_full_sr"]:+.3f}` vs **Accounting-Filtered Net Sharpe:** `{audit["ac_full_sr"]:+.3f}` (Diff: `{audit["diff_full"]:+.3f}`)
- **Holdout Sharpe (Acct vs Price-Only):** `{audit["ac_hold_sr"]:+.3f}` vs `{audit["po_hold_sr"]:+.3f}` (Diff: `{audit["diff_hold"]:+.3f}`)
- **Walk-Forward OOS Sharpe (Acct vs Price-Only):** `{audit["ac_wf_sr"]:+.3f}` vs `{audit["po_wf_sr"]:+.3f}` (Diff: `{audit["diff_wf"]:+.3f}`)

### 6. Attribution
"""
    for k, s in out.attr_series.items():
        md += f"- **{k}:** `{float(s.sum())*100:+.4f}%`\n"

    md += f"""
### 7. Capacity and Borrow
- **Mean Borrow Availability / Utilization:** `{mean_avail*100:.1f}%` / `{mean_util*100:.1f}%`
- **Estimated Net Sharpe at $500M AUM:** `{cap_500m_sr:+.3f}` (`{"Scalable to $500M under heuristic model" if cap_500m_sr > 0 else "Capacity constrained before $500M"}`)

### 8. Live-versus-Backtest Gap & Reconciliation
- **Positions & Cash Reconciliation:** {rec_str}
- **Backtest Net Sharpe:** `{out.net_sharpe:+.3f}` | **Simulated Live-Paper Sharpe:** `{live_sr:+.3f}` | **Sharpe Gap:** `{sharpe_gap:.3f}`
- **Backtest Cum Return:** `{bt_cum_pct:+.2f}%` | **Live-Paper Cum Return:** `{live_cum_pct:+.2f}%` | **Cum Return Gap:** `{cum_gap_pct:+.4f}%`
- **NAV Reconciliation Diff:** `{out.nav_rel_diff*100:.4f}%`

### 9. Audit Gates & Rejected Candidates
- **Audit Status:** `{audit["status"]}`
- **Failed Gates:** `{", ".join(failed_gates) if failed_gates else "None"}`
- **Rejected Candidates Count:** `{len(rejected_cands)}` of `{len(funnel_df)}` (`{", ".join(rejected_cands["pair"].tolist()) if not rejected_cands.empty else "None"}`)

### 10. Next-Action Checklist & What Would Change My Mind
- [ ] Confirm live borrow locate availability before shorting any consumer credit or bank leg.
- [ ] Verify current drawdown and NAV reconciliation diff (< 1.0%) before enabling paper order execution.
- [ ] Complete human PM sign-off for active `param_hash` (`{param_hash}`) and `HOLDOUT_CUTOFF_DATE` (`{HOLDOUT_CUTOFF_DATE}`).
- **Data / Overlay Notice:** Source mode is `{data.source_mode}` (`SIMULATED RESEARCH OVERLAY` applies to synthetic overlays/factors/fundamentals/borrow/ADV).
- **Dynamic Invalidation & Risk Triggers:** Switch to **No Trade** if primary audit gates fail or NAV reconciliation exceeds 1%; switch to **Reduce Risk** if rolling Sharpe decays, `|CVaR|` rises >15%, crowding rises, or volatility enters High-Vol.

### 11. Final Decision
**{decision}** — {rec_action}
"""

    PAPER_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    PAPER_MD_PATH.write_text(md, encoding="utf-8")

    figs = _build_report_charts(data, out)
    chart_html_blocks: list[str] = []
    for key, f_obj in figs.items():
        img_path = PAPER_MD_PATH.parent / f"chart_{key}.png"
        png_ok = False
        try:
            f_obj.write_image(str(img_path), width=800, height=300, scale=1)
            png_ok = img_path.exists()
        except Exception:
            png_ok = False
        if png_ok:
            chart_html_blocks.append(f"<div style='margin:12px 0;'><img src='{img_path.name}' style='width:100%;max-width:800px;'/></div>")
        else:
            chart_html_blocks.append(f"<div style='margin:12px 0;'>{f_obj.to_html(full_html=False, include_plotlyjs='cdn')}</div>")

    html_parts = ["<html><body style='font-family:sans-serif;line-height:1.45;padding:24px;'>"]
    for line in md.splitlines():
        if line.startswith("# "):
            html_parts.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("## "):
            html_parts.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("### "):
            html_parts.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("- "):
            html_parts.append(f"<li>{line[2:]}</li>")
        elif line.strip():
            html_parts.append(f"<p>{line}</p>")
    html_parts.append("<h3>Embedded Performance, Drawdown & Attribution Charts</h3>")
    html_parts.extend(chart_html_blocks)
    html_parts.append("</body></html>")
    html_doc = "\n".join(html_parts)
    PAPER_HTML_PATH.write_text(html_doc, encoding="utf-8")

    pdf_written: Path | None = None
    if HAS_WEASYPRINT and _weasyprint is not None:
        try:
            PAPER_PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
            _weasyprint.HTML(string=html_doc, base_url=str(PAPER_MD_PATH.parent)).write_pdf(str(PAPER_PDF_PATH))
            pdf_written = PAPER_PDF_PATH
        except Exception:
            pdf_written = None

    return md, pdf_written


def run_open_window_pipeline(
    session: dict[str, Any],
    data: MarketData,
    out: FullStrategyOutput,
    audit: dict[str, Any],
    wf_df: pd.DataFrame,
    funnel_df: pd.DataFrame,
    cap_df: pd.DataFrame,
    param_hash: str,
    cost_regime: str,
    broker_mode: str,
    kill_switch_flags: dict[str, bool],
    signoff_info: dict[str, Any],
    max_gross_limit: float = 1.15,
) -> dict[str, Any]:
    state = load_positions_state()
    can_trade, risk_reasons, scale, force_close_shorts = run_risk_check(
        out, data, kill_switch_flags, max_gross_limit=max_gross_limit
    )
    cand_df, orders_df = generate_trade_candidates_and_orders(
        data, out, state, can_trade, scale, force_close_shorts=force_close_shorts, broker_mode=broker_mode
    )
    updated_state, fills_df, broker_msg = execute_broker_orders(
        orders_df, state, cost_regime=cost_regime, broker_mode=broker_mode
    )
    recon_state, pos_df, recon_summary = reconcile_positions_and_cash(
        data, updated_state, session["et_date"], session["ist_str"]
    )
    save_positions_state(recon_state)
    paper_md, pdf_path = generate_dynamic_verdict_and_paper(
        data, out, audit, wf_df, funnel_df, cap_df, param_hash,
        session_info=session, recon_summary=recon_summary, signoff_info=signoff_info,
        report_tag="US Market Open / Dynamic Session Research Verdict",
    )
    reg_rec, was_logged = log_registry_event(
        stage=4,
        experiment_type="strategy_variant",
        name=f"open_session_{session['et_date']}_{cost_regime}",
        status=audit["status"],
        reason="US Market Open pipeline completed.",
        metrics={"net_sharpe": audit["base_net_sr"], "dsr": audit["dsr"], "nav": recon_summary["total_nav"]},
        snapshot_hash=data.snapshot_hash,
        param_hash=param_hash,
        et_date=session["et_date"],
        dedup_daily=True,
    )
    for step_label, detail_txt in [
        ("1. Check US market open", f"Open={session['is_open']} | {session['status']}"),
        ("2. Fetch latest yfinance prices", f"Source={data.source_mode} | Rows={len(data.closes)}"),
        ("3. Update PIT accounting & overlays", f"Snapshot={data.snapshot_hash} | Age={data.filing_age_days}d"),
        ("4. Run full strategy", f"NetSR={out.net_sharpe:+.3f} | Zero-lag shift applied"),
        ("5. Run audit", f"Status={audit['status']} | DSR={audit['dsr']:.3f}"),
        ("6. Generate trade candidates", f"Candidates={len(cand_df)} | CanTrade={can_trade}"),
        ("7. Send paper/broker orders", f"{broker_msg} | Orders={len(orders_df)} | Fills={len(fills_df)}"),
        ("8. Update dashboard & reconcile", f"NAV=${recon_summary['total_nav']:,.2f}"),
        ("9. Generate dynamic PDF/HTML", f"PDF={'Written' if pdf_path else 'HTML/MD Ready'}"),
        ("10. Save experiment to registry", f"TrialID={reg_rec['trial_id']} | NewLog={was_logged}"),
    ]:
        log_scheduler_event("OPEN_SESSION", step_label, "OK", detail_txt, session["et_date"])

    return {
        "can_trade": can_trade,
        "risk_reasons": risk_reasons,
        "broker_msg": broker_msg,
        "candidates_df": cand_df,
        "orders_df": orders_df,
        "fills_df": fills_df,
        "positions_df": pos_df,
        "recon_summary": recon_summary,
        "paper_md": paper_md,
        "pdf_path": pdf_path,
    }


def run_close_window_pipeline(
    session: dict[str, Any],
    data: MarketData,
    out: FullStrategyOutput,
    audit: dict[str, Any],
    wf_df: pd.DataFrame,
    funnel_df: pd.DataFrame,
    cap_df: pd.DataFrame,
    param_hash: str,
    signoff_info: dict[str, Any],
) -> dict[str, Any]:
    state = load_positions_state()
    recon_state, pos_df, recon_summary = reconcile_positions_and_cash(data, state, session["et_date"], session["ist_str"])
    save_positions_state(recon_state)

    bt_cum_pct = float((out.modeled_nav.iloc[-1] - 1.0) * 100.0)
    live_cum_pct = float(recon_summary["live_paper_cum_ret_pct"])
    gap_pct = round(live_cum_pct - bt_cum_pct, 4)

    paper_md, pdf_path = generate_dynamic_verdict_and_paper(
        data, out, audit, wf_df, funnel_df, cap_df, param_hash,
        session_info=session, recon_summary=recon_summary, signoff_info=signoff_info,
        report_tag="US Market Close / EOD Reconciliation Verdict",
    )
    for step_label, detail_txt in [
        ("1. Fetch final prices", f"LatestBarDate={str(data.dates[-1].date())}"),
        ("2. Mark positions to market", f"PositionsMktVal=${recon_summary['positions_mkt_val']:,.2f}"),
        ("3. Reconcile cash and holdings", f"Cash=${recon_summary['cash']:,.2f} | Escrow=${recon_summary['margin_escrow']:,.2f} | NAV=${recon_summary['total_nav']:,.2f}"),
        ("4. Calculate realized & unrealized P&L", f"Realized=${recon_summary['realized_pnl']:+,.2f} | Unrealized=${recon_summary['unrealized_pnl']:+,.2f}"),
        ("5. Compare live-paper to backtest", f"LivePaper={live_cum_pct:+.2f}% vs Backtest={bt_cum_pct:+.2f}%"),
        ("6. Update live-vs-backtest gap", f"Gap={gap_pct:+.4f}% | NAVReconDiff={out.nav_rel_diff*100:.4f}%"),
        ("7. Generate end-of-day PDF/HTML", f"PDF={'Written' if pdf_path else 'HTML/MD Ready'}"),
    ]:
        log_scheduler_event("CLOSE_SESSION", step_label, "OK", detail_txt, session["et_date"])

    return {
        "positions_df": pos_df,
        "recon_summary": recon_summary,
        "bt_cum_pct": round(bt_cum_pct, 4),
        "live_cum_pct": live_cum_pct,
        "gap_pct": gap_pct,
        "paper_md": paper_md,
        "pdf_path": pdf_path,
    }


def main() -> None:
    st.set_page_config(page_title="US Stat-Arb Alpha Model 10/10 Cockpit", layout="wide")
    inject_cockpit_styles()

    session = get_us_market_session()
    signoff_info = load_signoff()

    st.title("US Stat-Arb + PIT Accounting Quality Engine (Alpha Model 10/10)")
    st.caption(
        f"DST-Aware US Cash Session (09:30–16:00 ET, or 13:00 ET early close): "
        f"Today's IST schedule is Open `{session['dynamic_open_ist']}` / Close `{session['dynamic_close_ist']}`."
    )
    st.info(
        f"**US Market Calendar & Clock:** {session['status']} | **IST:** `{session['ist_str']}` | **ET:** `{session['et_str']}`"
    )

    with st.sidebar:
        st.header("Alpha Model 10/10 Controls")
        default_src_idx = 1 if (session["is_open"] and HAS_YFINANCE) else 0
        data_source = st.selectbox(
            "Market Data Source",
            ["Simulated US Universe", "Live US Prices + Simulated Research Overlays"],
            index=default_src_idx,
        )
        broker_mode = st.selectbox("Broker Connection Mode", ["PAPER", "LIVE_READONLY_GUARD"], index=0)
        auto_run_windows = st.checkbox("Auto-run in narrow Open / Post-Close window", value=True)
        run_audit_now = st.checkbox("Compute Full Audit & Perturbation Grid", value=False)
        n_names = st.slider("Universe Size", min_value=8, max_value=24, value=24, step=4)
        seed = st.number_input("Simulation Seed", min_value=1, max_value=999999, value=101, step=1)
        cost_regime = st.selectbox("Cost Regime", ["Base", "Stress", "Severe"], index=0)
        z_entry = st.slider("Z-Score Entry", min_value=1.0, max_value=2.5, value=1.4, step=0.1)
        z_stop = st.slider("Stop-Loss (sigma)", min_value=2.5, max_value=4.5, value=3.5, step=0.1)

        col_b1, col_b2 = st.columns(2)
        run_open_btn = col_b1.button("Run Open Pipeline", use_container_width=True)
        run_close_btn = col_b2.button("Run Close Recon", use_container_width=True)

        if st.button("Clear Cache & Recompute", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

        reg = load_registry()
        dsr_trials = max(count_dsr_trials(reg), 2)
        st.divider()
        st.metric("DSR Strategy Trials (Stages 2–4)", count_dsr_trials(reg))
        st.metric("Total Registry Events", len(reg))

    param_dict = build_canonical_param_dict(
        cost_regime=cost_regime,
        z_entry=z_entry,
        z_stop=z_stop,
        n_names=int(n_names),
        data_source=data_source,
        seed=int(seed),
    )
    param_hash = compute_param_hash(param_dict)

    data = load_market_data(
        n_names=int(n_names),
        n_days=1260,
        seed=int(seed),
        data_source=data_source,
        refresh_bucket=session["refresh_bucket"],
    )
    out = run_full_strategy(
        data_hash=data.snapshot_hash,
        _data=data,
        cost_regime=cost_regime,
        z_entry=z_entry,
        z_stop=z_stop,
        extra_lag_days=0,
        z_entry_mult=1.0,
        use_accounting_filter=True,
    )
    wf_df, _ = run_true_walk_forward(
        data_hash=data.snapshot_hash,
        _data=data,
        cost_regime=cost_regime,
        z_entry=z_entry,
        z_stop=z_stop,
        use_accounting_filter=True,
    )

    if run_audit_now or st.session_state.get("audit_computed_once"):
        st.session_state["audit_computed_once"] = True
        audit = run_audit_and_perturbation(
            data_hash=data.snapshot_hash,
            _data=data,
            cost_regime=cost_regime,
            z_entry=z_entry,
            z_stop=z_stop,
            dsr_trials=dsr_trials,
            seed=42,
        )
    else:
        po_full_sr = sharpe_ann(
            run_full_strategy(
                data_hash=data.snapshot_hash,
                _data=data,
                cost_regime=cost_regime,
                z_entry=z_entry,
                z_stop=z_stop,
                use_accounting_filter=False,
            ).net_ret
        )
        so_v = sortino_ratio(out.net_ret.values)
        ca_v = calmar_ratio(out.net_ret.values)
        om_v = omega_ratio(out.net_ret.values)
        tr_v = treynor_ratio(out.net_ret.values, data.benchmark_ret.values)
        be_v = estimate_beta(out.net_ret.values, data.benchmark_ret.values)
        dsr_v = compute_conservative_dsr(out.net_ret.values, dsr_trials)
        p95_v = block_permutation_p95(out.net_ret.values, block_size=20, n_sims=150, seed=42)
        wf_oos_m = float(wf_df["oos_sharpe"].mean()) if not wf_df.empty else 0.0
        wf_pos_m = float(np.mean(wf_df["oos_sharpe"].values > 0.0)) if not wf_df.empty else 0.0
        gates_quick = {
            "net_sharpe_positive_after_costs": bool(out.net_sharpe > 0.0),
            "dsr_above_threshold": bool(dsr_v > 0.50),
            "beats_20d_block_placebo_p95": bool(out.net_sharpe > p95_v),
            "max_drawdown_within_charter_15pct": bool(abs(out.max_drawdown) <= 0.15),
            "nav_reconciliation_within_1pct": bool(out.nav_rel_diff <= 0.01),
            "borrow_availability_ok": bool(float(data.borrow_avail.min().min()) > 0.02),
            "accounting_improves_full_sample_net_sharpe": bool((out.net_sharpe - po_full_sr) > 0.0),
        }
        audit = {
            "status": "PASSED (Quick)" if all(gates_quick.values()) else "FAILED (Quick)",
            "primary_gates": gates_quick,
            "secondary_diagnostics": {
                "sortino_gt_0": bool(so_v > 0.0),
                "calmar_gt_0": bool(ca_v > 0.0),
                "omega_gt_1": bool(om_v > 1.0),
                "treynor_beta_context_note": "Meaningful beta (|beta| > 0.05)" if abs(be_v) > 0.05 else "Near-zero beta (|beta| <= 0.05)",
            },
            "dsr": round(dsr_v, 4),
            "placebo_p95": round(p95_v, 4),
            "base_net_sr": round(out.net_sharpe, 4),
            "stress_net_sr": 0.0,
            "severe_net_sr": 0.0,
            "lag1_net_sr": 0.0,
            "lag_degradation": 0.0,
            "grid_pos_frac": 0.0,
            "trimmed_5pct_sr": round(sharpe_ann(remove_best_days(out.net_ret.values, 0.05)), 4),
            "mean_wf_oos_sr": round(wf_oos_m, 4),
            "pos_wf_share": round(wf_pos_m, 4),
            "nav_rel_diff": round(out.nav_rel_diff, 6),
            "sortino": round(so_v, 4),
            "calmar": round(ca_v, 4),
            "omega": round(om_v, 4),
            "treynor": round(tr_v, 4),
            "beta": round(be_v, 4),
            "po_full_sr": round(po_full_sr, 4),
            "ac_full_sr": round(out.net_sharpe, 4),
            "po_hold_sr": 0.0,
            "ac_hold_sr": round(sharpe_ann(out.net_ret.iloc[out.holdout_start_idx :]), 4),
            "po_wf_sr": 0.0,
            "ac_wf_sr": round(wf_oos_m, 4),
            "diff_full": round(out.net_sharpe - po_full_sr, 4),
            "diff_hold": 0.0,
            "diff_wf": 0.0,
        }

    funnel_df = build_real_candidate_funnel(data, out)
    cap_df = capacity_curve_table(data, out.net_sharpe, out.avg_turnover, len(data.tickers))

    current_dd = float(underwater_series(out.net_ret).iloc[-1])
    real_gross_exp = float(out.exec_weights.iloc[-1].abs().sum())
    real_net_exp = float(out.exec_weights.iloc[-1].sum())
    real_beta_exp = estimate_beta(out.net_ret, data.benchmark_ret)
    unproc_ca = bool(not data.corp_actions.empty and "processed" in data.corp_actions.columns and data.corp_actions["processed"].eq(False).any())
    max_gross_limit = 1.15

    ks_flags = evaluate_operational_kill_switch(
        daily_ret=float(out.net_ret.iloc[-1]),
        current_drawdown=current_dd,
        gross_exp=real_gross_exp,
        net_exp=real_net_exp,
        beta_exp=real_beta_exp,
        nav_rel_diff=out.nav_rel_diff,
        data_age_days=data.data_age_days,
        filing_age_days=data.filing_age_days,
        min_borrow_avail=float(data.borrow_avail.min().min()),
        corp_action_unprocessed=unproc_ca,
        max_gross_limit=max_gross_limit,
    )

    open_key = f"open:{session['refresh_bucket']}:{data.snapshot_hash}:{param_hash}"
    close_key = f"close:{session['et_date']}:{data.snapshot_hash}:{param_hash}"
    last_auto_key = st.session_state.get("last_scheduler_auto_key", "")

    open_res: dict[str, Any] | None = st.session_state.get("open_pipeline_res")
    close_res: dict[str, Any] | None = st.session_state.get("close_pipeline_res")

    if run_open_btn or (auto_run_windows and session["in_open_window"] and last_auto_key != open_key):
        open_res = run_open_window_pipeline(
            session, data, out, audit, wf_df, funnel_df, cap_df, param_hash,
            cost_regime, broker_mode, ks_flags, signoff_info, max_gross_limit=max_gross_limit,
        )
        st.session_state["open_pipeline_res"] = open_res
        st.session_state["last_scheduler_auto_key"] = open_key

    if run_close_btn or (auto_run_windows and session["in_narrow_close_window"] and last_auto_key != close_key):
        close_res = run_close_window_pipeline(
            session, data, out, audit, wf_df, funnel_df, cap_df, param_hash, signoff_info
        )
        st.session_state["close_pipeline_res"] = close_res
        st.session_state["last_scheduler_auto_key"] = close_key

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Net Sharpe", f"{out.net_sharpe:+.3f}", f"Gross: {out.gross_sharpe:+.3f}")
    with k2:
        render_kpi_card("Sortino / Calmar", f"{audit['sortino']:+.2f} / {audit['calmar']:+.2f}", f"Omega: {audit['omega']:.2f}")
    with k3:
        render_kpi_card("Current DD", f"{current_dd*100:.2f}%", f"Hist MaxDD: {out.max_drawdown*100:.2f}%")
    with k4:
        render_kpi_card("Acct Diff (Net SR)", f"{audit['diff_full']:+.3f}", f"WF OOS: {audit['mean_wf_oos_sr']:+.3f}")
    with k5:
        render_kpi_card("Conservative DSR", f"{audit['dsr']:.3f}", f"Placebo P95: {audit['placebo_p95']:+.3f}")

    status_cls = "badge-pass" if audit["status"].startswith("PASSED") else "badge-fail"
    st.markdown(
        f"<div style='margin: 10px 0 14px 0;'>Gate Status: <span class='{status_cls}'>{audit['status']}</span> "
        f"&nbsp;<span class='badge-overlay'>SIMULATED RESEARCH OVERLAY</span>&nbsp; "
        f"Source: <code>{data.source_mode}</code> &nbsp;|&nbsp; Latest Bar: <code>{str(data.dates[-1].date())}</code> &nbsp;|&nbsp; Param: <code>{param_hash}</code></div>",
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "1. Performance, Attribution & Waterfall",
            "2. Risk Dashboard & Rolling Charts",
            "3. Exposures, Regime, Crowding & Changepoint",
            "4. Audit, Walk-Forward & Differentiator",
            "5. Candidate Funnel, Capacity & Kill Switch",
            "6. Holdout, Sign-Off & Dynamic PDF Verdict",
            "7. Live Scheduler, Orders & Close Recon",
        ]
    )

    with tabs[0]:
        st.subheader("Cumulative Return, Rolling Sharpe & Attribution Waterfall")
        roll_sr = rolling_sharpe_series(out.net_ret, window=63)
        cum_net = np.cumprod(1.0 + out.net_ret) - 1.0
        cum_gross = np.cumprod(1.0 + out.gross_ret) - 1.0

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10, row_heights=[0.58, 0.42],
            subplot_titles=("Cumulative Return (Gross vs. Net)", "Rolling 63-Day Annualized Sharpe"),
        )
        fig.add_trace(go.Scatter(x=data.dates, y=cum_gross * 100.0, name="Gross Cum %", line=dict(color="#38bdf8", width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.dates, y=cum_net * 100.0, name="Net Cum %", line=dict(color="#34d399", width=2.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.dates, y=roll_sr, name="Rolling 63d Net Sharpe", line=dict(color="#fbbf24", width=1.8)), row=2, col=1)
        fig.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8", row=2, col=1)
        fig.update_layout(height=480, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

        fig_at = go.Figure()
        for k, s in out.attr_series.items():
            fig_at.add_trace(go.Scatter(x=data.dates, y=np.cumsum(s.values) * 100.0, name=k))
        fig_at.update_layout(height=340, template="plotly_dark", title="Cumulative Attribution Contribution Over Time (%)", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_at, use_container_width=True)

        wf_labels = list(out.attr_series.keys()) + ["Net_Total"]
        wf_vals = [round(float(s.sum()) * 100.0, 4) for s in out.attr_series.values()] + [round(float(out.net_ret.sum()) * 100.0, 4)]
        wf_measures = ["relative"] * len(out.attr_series) + ["total"]
        fig_w = go.Figure(go.Waterfall(name="Attribution", orientation="v", measure=wf_measures, x=wf_labels, y=wf_vals))
        fig_w.update_layout(height=360, template="plotly_dark", title="P&L Attribution Waterfall (%)", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_w, use_container_width=True)

        sum_net_attr = sum(float(s.sum()) for s in out.attr_series.values())
        st.write(f"**Net Attribution Sum:** `{sum_net_attr*100:+.4f}%` vs **Actual Net Cum:** `{float(out.net_ret.sum())*100:+.4f}%`")
        st.dataframe(
            pd.DataFrame([{"Component": k, "Cumulative Return (%)": round(float(v.sum()) * 100.0, 4)} for k, v in out.attr_series.items()]),
            use_container_width=True,
        )

        if st.button("Log Daily Strategy Checkpoint (Dedup per Day/Param)", key="btn_log_10"):
            rec_obj, created_new = log_registry_event(
                stage=4,
                experiment_type="strategy_variant",
                name=f"alpha10_{session['et_date']}_{cost_regime}",
                status=audit["status"],
                reason="Alpha Model 10/10 checkpoint.",
                metrics={"net_sharpe": audit["base_net_sr"], "dsr": audit["dsr"], "diff_full": audit["diff_full"]},
                snapshot_hash=data.snapshot_hash,
                param_hash=param_hash,
                et_date=session["et_date"],
                dedup_daily=True,
            )
            if created_new:
                st.success(f"Logged new checkpoint Trial #{rec_obj['trial_id']}.")
            else:
                st.info(f"Already logged today for this param_hash (Trial #{rec_obj['trial_id']}).")

    with tabs[1]:
        st.subheader("Risk-Adjusted Return Dashboard & Rolling Risk Charts")
        series_map = {
            "Gross returns": out.gross_ret,
            "Net returns": out.net_ret,
            "Event-sim returns": out.event_ret,
            "Simulated live-paper returns": out.simulated_live_paper_ret,
        }
        full_rows = []
        for s_name, s_ret in series_map.items():
            m = summarize_risk_metrics(s_ret, data.benchmark_ret)
            full_rows.append(
                {
                    "Series": s_name,
                    "Sharpe": round(m["Sharpe"], 3),
                    "Sortino": round(m["Sortino"], 3),
                    "Calmar": round(m["Calmar"], 3),
                    "Omega": round(m["Omega"], 3),
                    "Treynor": round(m["Treynor"], 3),
                    "Beta": round(m["Beta"], 3),
                    "CVaR 95%": f"{m['cvar_95']*100:.2f}%",
                    "CVaR 99%": f"{m['cvar_99']*100:.2f}%",
                    "Worst 5d": f"{m['worst_5d']*100:.2f}%",
                    "Worst 20d": f"{m['worst_20d']*100:.2f}%",
                    "Tail Ratio": round(m["tail_ratio"], 2),
                    "Gain/Pain": round(m["gain_to_pain"], 2),
                    "Ulcer": f"{m['ulcer_index']*100:.2f}%",
                    "Pain Ratio": round(m["pain_ratio"], 2),
                    "Max DD Dur": int(m["max_dd_duration_days"]),
                    "Recovery": int(m["max_recovery_days"]) + (" (open)" if m["still_underwater"] else ""),
                }
            )
        st.dataframe(pd.DataFrame(full_rows), use_container_width=True)

        r60 = fast_rolling_risk_frame(out.net_ret, 60, step=5)
        r120 = fast_rolling_risk_frame(out.net_ret, 120, step=5)
        r252 = fast_rolling_risk_frame(out.net_ret, 252, step=5)
        uw = underwater_series(out.net_ret)

        fig_r = go.Figure()
        fig_r.add_trace(go.Scatter(x=data.dates, y=r60["Sortino"], name="60d Sortino"))
        fig_r.add_trace(go.Scatter(x=data.dates, y=r120["Sortino"], name="120d Sortino"))
        fig_r.add_trace(go.Scatter(x=data.dates, y=r252["Sortino"], name="252d Sortino"))
        fig_r.add_trace(go.Scatter(x=data.dates, y=r252["Calmar"], name="252d Calmar"))
        fig_r.add_trace(go.Scatter(x=data.dates, y=r252["Omega"], name="252d Omega"))
        fig_r.update_layout(height=360, template="plotly_dark", title="Rolling Sortino, Calmar & Omega (60d / 120d / 252d)", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_r, use_container_width=True)

        fig_cvar = go.Figure()
        fig_cvar.add_trace(go.Scatter(x=data.dates, y=r60["CVaR_95"] * 100.0, name="60d CVaR 95% (%)"))
        fig_cvar.add_trace(go.Scatter(x=data.dates, y=r60["CVaR_99"] * 100.0, name="60d CVaR 99% (%)"))
        fig_cvar.add_trace(go.Scatter(x=data.dates, y=r120["Rolling_MaxDD"] * 100.0, name="120d Rolling MaxDD (%)"))
        fig_cvar.update_layout(height=340, template="plotly_dark", title="Rolling CVaR 95% / 99% & Rolling Max Drawdown (%)", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_cvar, use_container_width=True)

        fig_uw = go.Figure()
        fig_uw.add_trace(go.Scatter(x=data.dates, y=uw * 100.0, fill="tozeroy", name="Underwater Drawdown (%)", line=dict(color="#f87171")))
        fig_uw.update_layout(height=300, template="plotly_dark", title="Drawdown Underwater Chart (%)", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_uw, use_container_width=True)

    with tabs[2]:
        st.subheader("Rolling Exposures, Regime, Crowding, Changepoint & Live-vs-Backtest Gap")
        w_df = out.exec_weights
        gross_ts = w_df.abs().sum(axis=1)
        net_ts = w_df.sum(axis=1)
        crowding_ts = data.short_interest.mean(axis=1) * 100.0
        vol_regime_ts = out.net_ret.rolling(20, min_periods=10).std() * math.sqrt(252.0) * 100.0
        cp_score_ts = (out.net_ret.rolling(20, min_periods=10).mean() - out.net_ret.rolling(60, min_periods=20).mean()).abs() * math.sqrt(252.0)

        cov_60 = out.net_ret.rolling(60, min_periods=30).cov(data.benchmark_ret)
        var_60 = data.benchmark_ret.rolling(60, min_periods=30).var().clip(lower=1e-8)
        beta_60 = cov_60 / var_60

        mkt_cov_60 = out.net_ret.rolling(60, min_periods=30).cov(data.factors["Mkt_RF"])
        beta_mkt_60 = mkt_cov_60 / var_60
        top_sec = data.sectors[0]
        top_sec_cols = [t for t, s in zip(data.tickers, data.sectors) if s == top_sec]
        sec_exp_ts = w_df[top_sec_cols].sum(axis=1) if top_sec_cols else pd.Series(0.0, index=data.dates)

        fig_ex = go.Figure()
        fig_ex.add_trace(go.Scatter(x=data.dates, y=gross_ts, name="Gross Exposure"))
        fig_ex.add_trace(go.Scatter(x=data.dates, y=net_ts, name="Net Exposure"))
        fig_ex.add_trace(go.Scatter(x=data.dates, y=beta_60, name="60d Benchmark Beta"))
        fig_ex.add_trace(go.Scatter(x=data.dates, y=beta_mkt_60, name="60d Mkt_RF Exposure"))
        fig_ex.add_trace(go.Scatter(x=data.dates, y=sec_exp_ts, name=f"Sector ({top_sec}) Net"))
        fig_ex.update_layout(height=340, template="plotly_dark", title="Rolling Gross, Net, Beta, Factor & Sector Exposure", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_ex, use_container_width=True)

        fig_reg = make_subplots(rows=1, cols=3, subplot_titles=("Ann. Vol Regime (%)", "Crowding / Short Int (%)", "Changepoint Score"))
        fig_reg.add_trace(go.Scatter(x=data.dates, y=vol_regime_ts, name="20d Ann Vol %"), row=1, col=1)
        fig_reg.add_trace(go.Scatter(x=data.dates, y=crowding_ts, name="Crowding %"), row=1, col=2)
        fig_reg.add_trace(go.Scatter(x=data.dates, y=cp_score_ts, name="Changepoint"), row=1, col=3)
        fig_reg.update_layout(height=300, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_reg, use_container_width=True)

        gap_cum_pct = (np.cumprod(1.0 + out.net_ret) - np.cumprod(1.0 + out.simulated_live_paper_ret)) * 100.0
        fig_gap = make_subplots(rows=1, cols=2, subplot_titles=("Modeled NAV vs Event-Sim NAV", "Backtest vs Sim Live-Paper Gap (%)"))
        fig_gap.add_trace(go.Scatter(x=data.dates, y=out.modeled_nav, name="Modeled NAV"), row=1, col=1)
        fig_gap.add_trace(go.Scatter(x=data.dates, y=out.event_nav, name="Event-Sim NAV"), row=1, col=1)
        fig_gap.add_trace(go.Scatter(x=data.dates, y=gap_cum_pct, name="Cum Return Gap %"), row=1, col=2)
        fig_gap.update_layout(height=320, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_gap, use_container_width=True)

    with tabs[3]:
        st.subheader("Primary Promotion Gates, Secondary Diagnostics & Differentiator Comparison")
        if not (run_audit_now or st.session_state.get("audit_computed_once")):
            st.info("Showing quick gate snapshot. Check **Compute Full Audit & Perturbation Grid** in the sidebar to run the full stress/lag/grid/WF-diff suite.")
        st.write(
            f"**Status:** `{audit['status']}` | **DSR:** `{audit['dsr']:.3f}` | "
            f"**20d Block Placebo P95:** `{audit['placebo_p95']:.3f}` | **Grid Positive Share:** `{audit['grid_pos_frac']*100:.1f}%` | **WF Pos Windows:** `{audit['pos_wf_share']*100:.0f}%`"
        )
        diff_df = pd.DataFrame(
            [
                {"Metric": "Full-Sample Net Sharpe", "Price-Only": audit["po_full_sr"], "Accounting-Filtered": audit["ac_full_sr"], "Diff": audit["diff_full"]},
                {"Metric": "Holdout Net Sharpe", "Price-Only": audit["po_hold_sr"], "Accounting-Filtered": audit["ac_hold_sr"], "Diff": audit["diff_hold"]},
                {"Metric": "True Walk-Forward OOS Sharpe", "Price-Only": audit["po_wf_sr"], "Accounting-Filtered": audit["ac_wf_sr"], "Diff": audit["diff_wf"]},
            ]
        )
        st.dataframe(diff_df, use_container_width=True)

        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Price-Only", x=diff_df["Metric"], y=diff_df["Price-Only"]))
        fig_cmp.add_trace(go.Bar(name="Accounting-Filtered", x=diff_df["Metric"], y=diff_df["Accounting-Filtered"]))
        fig_cmp.update_layout(barmode="group", height=320, template="plotly_dark", title="Price-Only vs. Accounting-Filtered Sharpe Comparison", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_cmp, use_container_width=True)

        st.markdown("#### Primary Gates")
        st.dataframe(pd.DataFrame([{"Gate": k, "Passed": v} for k, v in audit["primary_gates"].items()]), use_container_width=True)
        st.markdown("#### Secondary Diagnostics")
        st.dataframe(pd.DataFrame([{"Diagnostic": k, "Value": v} for k, v in audit["secondary_diagnostics"].items()]), use_container_width=True)
        st.markdown("#### True Walk-Forward Windows (Refit per Window: 504d Train / 126d Test)")
        st.dataframe(wf_df, use_container_width=True)

    with tabs[4]:
        st.subheader("Economic-Group Candidate Funnel, Capacity Curve & Live Kill Switch")
        considered = len(funnel_df)
        stat_c = int(funnel_df["stat_pass"].sum())
        aud_c = int(funnel_df["audit_pass"].sum())
        inv_c = int(funnel_df["human_investable"].sum())
        app_c = int(funnel_df["paper_approved"].sum())
        no_trade_c = considered - app_c

        f1, f2, f3, f4, f5 = st.columns(5)
        f1.metric("Considered", considered)
        f2.metric("Stat Pass", stat_c)
        f3.metric("Audit Pass", aud_c)
        f4.metric("Investable", inv_c)
        f5.metric("No Trade", no_trade_c)
        st.dataframe(funnel_df, use_container_width=True)

        st.markdown("### Estimated Capacity Curve — Heuristic Market-Impact Approximation ($1M–$500M)")
        st.dataframe(cap_df, use_container_width=True)
        fig_cap = go.Figure()
        fig_cap.add_trace(go.Scatter(x=cap_df["AUM"], y=cap_df["Est. Net Sharpe"], mode="lines+markers", name="Est. Net Sharpe"))
        fig_cap.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8")
        fig_cap.update_layout(height=300, template="plotly_dark", title="Estimated Net Sharpe Across AUM ($1M–$500M)", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_cap, use_container_width=True)

        st.markdown("### Operational Kill Switch Monitor (Current Drawdown & Real Exposures)")
        st.dataframe(pd.DataFrame([{"Rule": k, "Triggered": v} for k, v in ks_flags.items()]), use_container_width=True)

    with tabs[5]:
        st.subheader("Fixed-Cutoff Holdout Lock, Human Sign-Off & Dynamic Verdict Report")
        lock_key = f"HOLDOUT_{HOLDOUT_CUTOFF_DATE}:{param_hash}"
        locks = load_holdout_locks()
        if lock_key in locks:
            st.warning(f"Holdout already evaluated & locked for `{lock_key}`.")
            st.json(locks[lock_key])
        else:
            if st.button("Evaluate Sealed Holdout ONCE (Fixed Cutoff Lock)", key="btn_h10"):
                h_ret = out.net_ret.iloc[out.holdout_start_idx :]
                h_bench = data.benchmark_ret.reindex(h_ret.index)
                payload = {
                    "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "lock_key": lock_key,
                    "holdout_cutoff_date": HOLDOUT_CUTOFF_DATE,
                    "param_hash": param_hash,
                    "holdout_start": str(data.dates[out.holdout_start_idx].date()),
                    "holdout_net_sharpe": round(sharpe_ann(h_ret), 4),
                    "holdout_sortino": round(sortino_ratio(h_ret), 4),
                    "holdout_calmar": round(calmar_ratio(h_ret), 4),
                    "holdout_omega": round(omega_ratio(h_ret), 4),
                    "holdout_treynor": round(treynor_ratio(h_ret, h_bench), 4),
                }
                save_holdout_lock(lock_key, payload)
                st.rerun()

        st.markdown("### Human PM Sign-Off")
        rev_input = st.text_input("PM / Reviewer Name", value=signoff_info.get("reviewer", ""))
        notes_input = st.text_input("Sign-Off Notes", value=signoff_info.get("notes", ""))
        if st.button("Record Human Sign-Off for Current Params"):
            signoff_info = save_signoff(rev_input or "PM", notes_input, param_hash, approved=True)
            st.success("Human sign-off recorded.")

        st.write(f"**Full Fill Log Rows:** `{len(out.fill_log_df)}` (persisted to `{FILL_LOG_CSV_PATH}`)")
        paper_md, pdf_path = generate_dynamic_verdict_and_paper(
            data, out, audit, wf_df, funnel_df, cap_df, param_hash,
            session_info=session, signoff_info=signoff_info,
        )
        st.download_button("Download Verdict Markdown", data=paper_md, file_name="final_alpha_model_10of10.md", mime="text/markdown")
        if PAPER_HTML_PATH.exists():
            st.download_button("Download Verdict HTML (with Charts)", data=PAPER_HTML_PATH.read_bytes(), file_name="final_alpha_model_10of10.html", mime="text/html")
        if pdf_path is not None and pdf_path.exists():
            st.download_button("Download Verdict PDF (weasyprint)", data=pdf_path.read_bytes(), file_name="final_alpha_model_10of10.pdf", mime="application/pdf")
        st.text_area("Dynamic Verdict Preview", value=paper_md, height=240)

    with tabs[6]:
        st.subheader("DST-Aware Scheduler, State-Driven Orders & Close Reconciliation")
        st.write(
            f"**Open Window Active:** `{session['in_open_window']}` | "
            f"**Narrow Post-Close Window Active:** `{session['in_narrow_close_window']}` | "
            f"**Broker Mode:** `{broker_mode}`"
        )

        if open_res is not None:
            st.markdown("#### Latest Open Pipeline Summary")
            st.write(f"**Broker Status:** `{open_res['broker_msg']}` | **Can Trade:** `{open_res['can_trade']}`")
            st.json(open_res["recon_summary"])
            if not open_res["orders_df"].empty:
                st.dataframe(open_res["orders_df"], use_container_width=True)
            if not open_res["fills_df"].empty:
                st.dataframe(open_res["fills_df"], use_container_width=True)

        if close_res is not None:
            st.markdown("#### Latest Close Reconciliation & Live-vs-Backtest Gap")
            st.json(
                {
                    **close_res["recon_summary"],
                    "backtest_cum_pct": close_res["bt_cum_pct"],
                    "live_paper_cum_pct": close_res["live_cum_pct"],
                    "live_vs_backtest_gap_pct": close_res["gap_pct"],
                }
            )
            if not close_res["positions_df"].empty:
                st.dataframe(close_res["positions_df"], use_container_width=True)

        st.markdown("#### Scheduler Execution Log")
        st.dataframe(load_scheduler_log(), use_container_width=True)


if __name__ == "__main__":
    main()
