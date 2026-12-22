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

APP_VERSION = "v2.3"
DATA_CUTOFF = "2026-11-30"
REPO_URL = "https://github.com/williamli0302/robo-advisor-demo"

st.set_page_config(page_title="跨資產理財機器人 Demo", layout="wide")

st.title("跨資產動態風險理財機器人")
st.caption(
    f"IVP 逆波動率加權 × 120 日均線趨勢濾網 × SHV 30% 上限 × ±5% 門檻再平衡 "
    f"（資料截至 {DATA_CUTOFF}｜{APP_VERSION}）"
)


@st.cache_data(ttl=60)
def load_artifacts():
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
    nav_df = pd.read_csv(nav_path, index_col=0, parse_dates=True)
    trades_df = pd.read_csv(trades_path)
    fixed_trades_df = pd.read_csv(fixed_trades_path)
    stress_df = pd.read_csv(stress_path)
    sens_df = pd.read_csv(sens_path)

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

    ablation_df = pd.read_csv(paths["ablation_summary.csv"]) if paths["ablation_summary.csv"] else None
    oos_df = pd.read_csv(paths["oos_split.csv"]) if paths["oos_split.csv"] else None
    weights_df = (
        pd.read_csv(paths["weights_history.csv"], index_col=0, parse_dates=True)
        if paths["weights_history.csv"]
        else None
    )
    wf_summary_df = (
        pd.read_csv(paths["walk_forward_summary.csv"])
        if paths["walk_forward_summary.csv"]
        else None
    )
    wf_nav_df = (
        pd.read_csv(paths["walk_forward_nav.csv"], index_col=0, parse_dates=True)
        if paths["walk_forward_nav.csv"]
        else None
    )
    asset_ret_df = (
        pd.read_csv(paths["asset_returns.csv"], index_col=0, parse_dates=True)
        if paths["asset_returns.csv"]
        else None
    )
    return (
        cfg, nav_df, trades_df, fixed_trades_df, stress_df, sens_df,
        ablation_df, oos_df, weights_df, wf_summary_df, wf_nav_df, asset_ret_df, status,
    )


try:
    (
        cfg, nav_df, trades_df, fixed_trades_df, stress_df, sens_df,
        ablation_df, oos_df, weights_df
