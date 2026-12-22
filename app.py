from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_DIRS = [BASE_DIR, BASE_DIR / "outputs"]


def resolve_data_dir() -> Path:
    for d in CANDIDATE_DIRS:
        if (d / "run_config.json").exists() and (d / "nav_comparison.csv").exists():
            return d
    return BASE_DIR


def find_file(filename: str) -> Path | None:
    """同時搜尋 repo 根目錄與 outputs/，避免檔案位置不一致導致漏讀。"""
    for d in CANDIDATE_DIRS:
        p = d / filename
        if p.exists():
            return p
    return None


DATA_DIR = resolve_data_dir()

APP_VERSION = "v2.4"
DATA_CUTOFF = "2026-11-30"
REPO_URL = "https://github.com/williamli0302/robo-advisor-demo"

st.set_page_config(page_title="跨資產理財機器人 Demo", layout="wide")

st.title("跨資產動態風險理財機器人")
st.caption(
    f"IVP 逆波動率加權 × 120 日均線趨勢濾網 × SHV 30% 上限 × ±5% 門檻再平衡 "
    f"（資料截至 {DATA_CUTOFF}｜{APP_VERSION}）"
)


@st.cache_data(ttl=60)
def load_artifacts() -> dict:
    cfg_path = find_file("run_config.json")
    nav_path = find_file("nav_comparison.csv")
    trades_path = find_file("trades.csv")
    fixed_trades_path = find_file("fixed_60_40_trades.csv")
    stress_path = find_file("stress_periods.csv")
    sens_path = find_file("sensitivity_grid.csv")

    if not all([cfg_path, nav_path, trades_path, fixed_trades_path, stress_path, sens_path]):
        raise FileNotFoundError("缺少核心必要檔案（run_config.json / nav_comparison.csv / trades.csv 等）。")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    optional_names = [
        "ablation_summary.csv",
        "oos_split.csv",
        "weights_history.csv",
        "walk_forward_summary.csv",
        "walk_forward_nav.csv",
        "asset_returns.csv",
    ]
    paths = {name: find_file(name) for name in optional_names}
    status = {name: (p is not None) for name, p in paths.items()}

    return {
        "cfg": cfg,
        "nav_df": pd.read_csv(nav_path, index_col=0, parse_dates=True),
        "trades_df": pd.read_csv(trades_path),
        "fixed_trades_df": pd.read_csv(fixed_trades_path),
        "stress_df": pd.read_csv(stress_path),
        "sens_df": pd.read_csv(sens_path),
        "ablation_df": pd.read_csv(paths["ablation_summary.csv"]) if paths["ablation_summary.csv"] else None,
        "oos_df": pd.read_csv(paths["oos_split.csv"]) if paths["oos_split.csv"] else None,
        "weights_df": (
            pd.read_csv(paths["weights_history.csv"], index_col=0, parse_dates=True)
            if paths["weights_history.csv"]
            else None
        ),
        "wf_summary_df": (
            pd.read_csv(paths["walk_forward_summary.csv"])
            if paths["walk_forward_summary.csv"]
            else None
        ),
        "wf_nav_df": (
            pd.read_csv(paths["walk_forward_nav.csv"], index_col=0, parse_dates=True)
            if paths["walk_forward_nav.csv"]
            else None
        ),
        "asset_ret_df": (
            pd.read_csv(paths["asset_returns.csv"], index_col=0, parse_dates=True)
            if paths["asset_returns.csv"]
            else None
        ),
        "file_status": status,
    }


try:
    artifacts = load_artifacts()
except Exception as e:
    st.error(f"讀取檔案失敗，請確認必要資料檔已上傳至 GitHub 根目錄或 outputs/。錯誤訊息：{e}")
    st.stop()

cfg = artifacts["cfg"]
nav_df = artifacts["nav_df"]
trades_df = artifacts["trades_df"]
fixed_trades_df = artifacts["fixed_trades_df"]
stress_df = artifacts["stress_df"]
sens_df = artifacts["sens_df"]
ablation_df = artifacts["ablation_df"]
oos_df = artifacts["oos_df"]
weights_df = artifacts["weights_df"]
wf_summary_df = artifacts["wf_summary_df"]
wf_nav_df = artifacts["wf_nav_df"]
asset_ret_df = artifacts["asset_ret_df"]
file_status = artifacts["file_status"]

has_walk_forward = wf_summary_df is not None and not wf_summary_df.empty


def sanitize_config(obj):
    hidden_key_words = ("path", "dir", "cache", "seed", "file", "output")
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(w in kl for w in hidden_key_words):
                continue
            if isinstance(v, str) and (
                v.startswith("/Users/") or v.startswith("/mount/") or ".yf_cache" in v or "outputs/" in v
            ):
                continue
            cleaned[k] = sanitize_config(v)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_config(x) for x in obj]
    return obj


def calc_recovery_months(s: pd.Series) -> tuple[float | None, str]:
    running_max = s.cummax()
    dd = s / running_max - 1.0
    trough_date = dd.idxmin()
    peak_before_trough = running_max.loc[trough_date]

    post_trough = s.loc[trough_date:]
    recovered = post_trough[post_trough >= peak_before_trough]
    if not recovered.empty:
        rec_date = recovered.index[0]
        days = (rec_date - trough_date).days
        months = round(days / 30.4375, 1)
        return months, f"{months:.1f} 個月"
    return None, "未完全修復"


def calc_metrics_raw(s: pd.Series) -> dict:
    dr = s.pct_change().dropna()
    yrs = max(len(s) / 252.0, 1e-6)
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0
    vol = dr.std() * (252.0 ** 0.5)
    sharpe = (dr.mean() * 252.0) / vol if vol > 0 else 0.0
    mdd = (s / s.cummax() - 1.0).min()
    calmar = (cagr / abs(mdd)) if mdd < 0 else 0.0
    rec_num, rec_text = calc_recovery_months(s)

    annual_ret = s.resample("YE").last().pct_change().dropna()
    worst_yr = float(annual_ret.min()) if not annual_ret.empty else 0.0
    best_yr = float(annual_ret.max()) if not annual_ret.empty else 0.0

    roll_3y = (s / s.shift(252 * 3) - 1.0).dropna()
    worst_3y = float(roll_3y.min()) if not roll_3y.empty else 0.0

    return {
        "final": float(s.iloc[-1]),
        "cagr": float(cagr),
        "vol": float(vol),
