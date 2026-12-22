from __future__ import annotations

from datetime import date, datetime
import json
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:
    go = None
    HAS_PLOTLY = False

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

APP_VERSION = "v3.9-homepage-locked"
DATA_CUTOFF = "2026-11-30"
REPO_URL = "https://github.com/williamli0302/robo-advisor-demo"

QUESTIONS = [
    ("1. 你的預計投資期限？", ["1 年以內", "1～3 年", "3～5 年", "5 年以上"], 2),
    ("2. 如果投資組合下跌 20%，你會怎麼做？", ["立即賣出", "賣出部分資產", "繼續持有", "考慮增加投資"], 2),
    ("3. 你的投資經驗？", ["完全沒有經驗", "有定期定額經驗", "有股票及 ETF 投資經驗", "熟悉資產配置與風險管理"], 1),
    ("4. 你的主要投資目標？", ["保本及資產穩定", "穩定累積財富", "長期資本增值", "追求較高投資報酬"], 1),
    ("5. 你能接受的單年最大虧損幅度？", ["5% 以內", "10% 以內", "20% 以內", "超過 20% 也可以"], 1),
    ("6. 你目前的收入或現金流穩定度？", ["不太穩定／無固定收入", "尚可，偶有波動", "穩定，能定期結餘", "非常穩定且有成長空間"], 2),
    ("7. 扣除這筆投資後，你的緊急預備金足夠嗎？", ["不到 3 個月生活費", "約 3～6 個月生活費", "約 6～12 個月生活費", "超過 12 個月生活費"], 2),
    ("8. 這筆預計投資金額佔你可投資總資產的比例？", ["超過 75%", "50%～75%", "25%～50%", "25% 以下"], 2),
    ("9. 如果帳戶連續半年處於帳面虧損，你最可能的反應？", ["很焦慮，想全數出場", "有點擔心，會考慮減碼", "照原計畫持有或定期投入", "視為加碼機會"], 2),
    ("10. 若策略波動較低，但長期報酬落後美股大盤，你能接受嗎？", ["完全無法接受", "不太能接受", "可以接受，只要跌得少", "非常認同，穩健優先"], 2),
]

REC_MAP = {
    "保守型": {"SPY": 15, "VXUS": 10, "IEF": 35, "GLD": 15, "SHV": 25},
    "穩健型": {"SPY": 35, "VXUS": 15, "IEF": 25, "GLD": 10, "SHV": 15},
    "積極型": {"SPY": 50, "VXUS": 25, "IEF": 10, "GLD": 10, "SHV": 5},
}

TICKER_NAMES = {
    "SPY": "美股大盤 (SPY)",
    "VXUS": "國際股票 (VXUS)",
    "IEF": "美國中期公債 (IEF)",
    "GLD": "黃金 (GLD)",
    "SHV": "美國短債／現金 (SHV)",
}

ASSET_COLORS = {
    "SPY": "#1D4ED8",
    "VXUS": "#0284C7",
    "IEF": "#0D9488",
    "GLD": "#D97706",
    "SHV": "#64748B",
    "現金／其他": "#94A3B8",
}

LOCKED_PLOTLY_CONFIG = {
    "scrollZoom": False,
    "displayModeBar": False,
    "doubleClick": False,
}

st.set_page_config(
    page_title="跨資產智能投資顧問｜Robo-Advisor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #F4F7FB;
        color: #0F172A;
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.6rem;
        max-width: 1380px;
    }
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 55%, #0369A1 100%);
        color: #FFFFFF;
        padding: 1.45rem 1.8rem;
        border-radius: 18px;
        margin-bottom: 1rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.72rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.93rem;
        color: rgba(255, 255, 255, 0.88);
    }
    .status-pill {
        display: inline-block;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #FFFFFF;
        margin-right: 0.45rem;
        margin-top: 0.6rem;
    }
    .tab-purpose {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1D4ED8;
        padding: 0.65rem 0.95rem;
        border-radius: 10px;
        color: #334155;
        font-size: 0.91rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .formula-box {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        font-size: 0.88rem;
        color: #1E293B;
        margin-top: 0.5rem;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] > div {
        font-weight: 600;
        color: #475569;
    }
    div[data-testid="stMetricValue"] > div {
        font-size: clamp(1.18rem, 1.45vw, 1.52rem);
        color: #0F172A;
    }
    .kpi-sub {
        margin-top: -0.45rem;
        margin-bottom: 0.8rem;
        font-size: 0.77rem;
        color: #64748B;
        text-align: center;
    }
    div[data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: #E2E8F0;
        padding: 0.3rem;
        border-radius: 12px;
        margin-bottom: 0.85rem;
        overflow-x: auto;
    }
    button[data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.52rem 0.9rem;
        font-weight: 600;
        color: #334155;
        border: none;
        white-space: nowrap;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #FFFFFF;
        color: #1D4ED8;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def clean_zero(val: float, eps: float = 1e-4) -> float:
    return 0.0 if abs(val) < eps else val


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
        "ml_regime_overlay.csv",
        "iteration_roadmap.csv",
    ]
    paths = {name: find_file(name) for name in optional_names}
    status = {name: (p is not None) for name, p in paths.items()}

    nav_df = pd.read_csv(nav_path, index_col=0, parse_dates=True).sort_index()
    weights_df = (
        pd.read_csv(paths["weights_history.csv"], index_col=0, parse_dates=True).sort_index()
        if paths["weights_history.csv"]
        else None
    )
    wf_nav_df = (
        pd.read_csv(paths["walk_forward_nav.csv"], index_col=0, parse_dates=True).sort_index()
        if paths["walk_forward_nav.csv"]
        else None
    )
    asset_ret_df = (
        pd.read_csv(paths["asset_returns.csv"], index_col=0, parse_dates=True).sort_index()
        if paths["asset_returns.csv"]
        else None
    )
    ml_overlay_df = (
        pd.read_csv(paths["ml_regime_overlay.csv"], index_col=0, parse_dates=True).sort_index()
        if paths["ml_regime_overlay.csv"]
        else None
    )

    return {
        "cfg": cfg,
        "nav_df": nav_df,
        "trades_df": pd.read_csv(trades_path),
        "fixed_trades_df": pd.read_csv(fixed_trades_path),
        "stress_df": pd.read_csv(stress_path),
        "sens_df": pd.read_csv(sens_path),
        "ablation_df": pd.read_csv(paths["ablation_summary.csv"]) if paths["ablation_summary.csv"] else None,
        "oos_df": pd.read_csv(paths["oos_split.csv"]) if paths["oos_split.csv"] else None,
        "weights_df": weights_df,
        "wf_summary_df": (
            pd.read_csv(paths["walk_forward_summary.csv"])
            if paths["walk_forward_summary.csv"]
            else None
        ),
        "wf_nav_df": wf_nav_df,
        "asset_ret_df": asset_ret_df,
        "ml_overlay_df": ml_overlay_df,
        "roadmap_csv_df": (
            pd.read_csv(paths["iteration_roadmap.csv"])
            if paths["iteration_roadmap.csv"]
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
ml_overlay_df = artifacts["ml_overlay_df"]
roadmap_csv_df = artifacts["roadmap_csv_df"]
file_status = artifacts["file_status"]

required_nav_cols = ["Robo_IVP_Trend", "Fixed_60_40", "SPY_Buy_Hold"]
missing_nav_cols = [c for c in required_nav_cols if c not in nav_df.columns]
if missing_nav_cols:
    st.error(f"nav_comparison.csv 缺少必要欄位：{', '.join(missing_nav_cols)}")
    st.stop()

has_walk_forward = wf_summary_df is not None and not wf_summary_df.empty
has_ml_overlay = ml_overlay_df is not None and not ml_overlay_df.empty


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
    s = s.dropna()
    if len(s) < 2:
        return None, "資料不足"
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
    """單一真實來源（SSOT）：統一以交易日曆年化（252 天）計算 CAGR/波動/夏普，確保與敏感度表口徑一致。"""
    s = s.dropna()
    if len(s) < 2:
        return {
            "final": float(s.iloc[-1]) if len(s) == 1 else 0.0,
            "cagr": 0.0,
            "vol": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "calmar": 0.0,
            "recovery_months": None,
            "recovery_text": "資料不足",
            "worst_yr": 0.0,
            "best_yr": 0.0,
            "worst_3y": 0.0,
        }
    dr = s.pct_change().dropna()
    yrs = max(len(s) / 252.0, 1e-6)
    base = float(s.iloc[0])
    final = float(s.iloc[-1])
    cagr = (final / base) ** (1.0 / yrs) - 1.0 if base > 0 else 0.0
    vol = float(dr.std() * (252.0 ** 0.5)) if len(dr) > 1 else 0.0
    sharpe = float((dr.mean() * 252.0) / vol) if vol > 0 else 0.0
    mdd = float((s / s.cummax() - 1.0).min())
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0
    rec_num, rec_text = calc_recovery_months(s)

    annual_ret = s.resample("YE").last().pct_change().dropna()
    worst_yr = float(annual_ret.min()) if not annual_ret.empty else 0.0
    best_yr = float(annual_ret.max()) if not annual_ret.empty else 0.0

    monthly_s = s.resample("ME").last().dropna()
    roll_3y = (monthly_s / monthly_s.shift(36) - 1.0).dropna()
    worst_3y = float(roll_3y.min()) if not roll_3y.empty else 0.0

    return {
        "final": final,
        "cagr": float(cagr),
        "vol": vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "calmar": calmar,
        "recovery_months": rec_num,
        "recovery_text": rec_text,
        "worst_yr": worst_yr,
        "best_yr": best_yr,
        "worst_3y": worst_3y,
    }


def format_metrics(m: dict) -> dict:
    return {
        "期末淨值": f"${m['final']:,.2f}",
        "年化報酬 (CAGR)": f"{m['cagr']:.2%}",
        "年化波動度": f"{m['vol']:.2%}",
        "夏普比率": f"{m['sharpe']:.2f}",
        "最大回撤 (MDD)": f"{m['mdd']:.2%}",
        "MDD 修復時間": m["recovery_text"],
        "Calmar 比率": f"{m['calmar']:.2f}",
        "最差單年": f"{m['worst_yr']:.2%}",
        "最佳單年": f"{m['best_yr']:.2%}",
        "滾動3年最差": f"{m['worst_3y']:.2%}",
    }


def vol_match_series(target_s: pd.Series, bench_s: pd.Series) -> pd.Series:
    target_s = target_s.dropna()
    bench_s = bench_s.dropna()
    aligned = pd.DataFrame({"t": target_s, "b": bench_s}).dropna()
    if len(aligned) < 2:
        return bench_s
    dr_t = aligned["t"].pct_change().dropna()
    dr_b = aligned["b"].pct_change().dropna()
    scale = (dr_t.std() / dr_b.std()) if dr_b.std() > 0 else 1.0
    scaled_ret = dr_b * scale
    nav = (1.0 + scaled_ret).cumprod() * float(aligned["b"].iloc[0])
    nav.loc[aligned.index[0]] = float(aligned["b"].iloc[0])
    return nav.sort_index()


def effective_monthly_rate(cagr_pct: float) -> float:
    return (1.0 + cagr_pct / 100.0) ** (1.0 / 12.0) - 1.0


def set_profile_state(profile: str, score: int | None, preset_used: bool):
    st.session_state["risk_profile"] = profile
    st.session_state["risk_score"] = score
    st.session_state["quiz_preset_used"] = preset_used
    try:
        st.query_params["profile"] = profile
    except Exception:
        pass


def apply_quiz_preset(profile: str):
    target_map = {"保守型": 0, "穩健型": 2, "積極型": 3}
    idx = target_map[profile]
    for i in range(1, len(QUESTIONS) + 1):
        st.session_state[f"quiz_q_{i}"] = QUESTIONS[i - 1][1][idx]
    score_map = {"保守型": 15, "穩健型": 25, "積極型": 36}
    set_profile_state(profile, score_map[profile], True)
    st.toast(f"已套用「{profile}」示範問卷")


def reset_quiz_defaults():
    for i, (_, opts, default_idx) in enumerate(QUESTIONS, start=1):
        st.session_state[f"quiz_q_{i}"] = opts[default_idx]
    st.session_state["risk_profile"] = None
    st.session_state["risk_score"] = None
    st.session_state["quiz_preset_used"] = False
    try:
        if "profile" in st.query_params:
            del st.query_params["profile"]
    except Exception:
        pass
    st.toast("已重設問卷預設值")


def clamp_date_range(start_d: date, end_d: date, min_d: date, max_d: date) -> tuple[date, date]:
    s = max(min_d, min(start_d, max_d))
    e = max(s, min(end_d, max_d))
    return (s, e)


def queue_custom_weights(w_list: list[int], toast_msg: str | None = None):
    st.session_state["pending_custom_weights"] = [int(x) for x in w_list]
    if toast_msg:
        st.toast(toast_msg)


def queue_drift_weights(w_dict: dict[str, int], toast_msg: str | None = None):
    st.session_state["pending_drift_weights"] = {k: int(v) for k, v in w_dict.items()}
    if toast_msg:
        st.toast(toast_msg)


def calc_custom_weights_metrics(w_pct: list[int]) -> dict:
    w_vec = np.array(w_pct, dtype=float) / 100.0
    cols_5 = ["SPY", "VXUS", "IEF", "GLD", "SHV"]
    if asset_ret_df is not None and all(c in asset_ret_df.columns for c in cols_5):
        port_dr = asset_ret_df[cols_5].dropna() @ w_vec
        port_nav = (1.0 + port_dr).cumprod() * 100000.0
        m = calc_metrics_raw(port_nav)
        return {"cagr": m["cagr"], "vol": m["vol"], "sharpe": m["sharpe"], "mdd": m["mdd"], "exact": True}
    approx_cagr = (
        w_vec[0] * raw_spy["cagr"]
        + w_vec[1] * (raw_spy["cagr"] * 0.8)
        + w_vec[2] * 0.025
        + w_vec[3] * (raw_spy["cagr"] * 0.7)
        + w_vec[4] * 0.02
    )
    approx_vol = float(np.sqrt((w_vec[0] * raw_spy["vol"]) ** 2 + (w_vec[2] * 0.07) ** 2 + (w_vec[4] * 0.01) ** 2))
    approx_sharpe = approx_cagr / approx_vol if approx_vol > 0 else 0.0
    approx_mdd = -(approx_vol * 2.2)
    return {"cagr": approx_cagr, "vol": approx_vol, "sharpe": approx_sharpe, "mdd": approx_mdd, "exact": False}


def render_donut_chart(weight_dict: dict, title: str):
    if not HAS_PLOTLY or go is None:
        df_bar = pd.DataFrame([
            {"asset": k, "weight": float(v)} for k, v in weight_dict.items()
        ])
        chart = (
            alt.Chart(df_bar)
            .mark_bar()
            .encode(
                x=alt.X("asset:N", title="資產", sort=list(weight_dict.keys())),
                y=alt.Y("weight:Q", title="權重 (%)", scale=alt.Scale(domain=[0, max(weight_dict.values()) * 1.15])),
                color=alt.Color("asset:N", legend=None),
            )
            .properties(height=240, title=title)
        )
        st.altair_chart(chart, use_container_width=True)
        st.caption("靜態圖表已鎖定軸向，不支援滾輪縮放。")
        return
    labels = [TICKER_NAMES.get(k, k) for k in weight_dict.keys()]
    values = list(weight_dict.values())
    colors = [ASSET_COLORS.get(k, "#1D4ED8") for k in weight_dict.keys()]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                hovertemplate="%{label}<br>權重：%{value}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=14, color="#0F172A")),
        height=275,
        margin=dict(l=8, r=8, t=38, b=8),
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True, config=LOCKED_PLOTLY_CONFIG)
    st.caption("已停用滾輪縮放與工具列誤觸，捲動頁面不會改變圖表。")


def render_annual_returns_chart(df: pd.DataFrame, label_map: dict):
    yr_ends = df.resample("YE").last().dropna(how="all")
    if len(yr_ends) < 2:
        return
    annual = yr_ends.pct_change().dropna(how="all") * 100.0
    idx_labels = ["2026 (至11月底)" if ts.year == 2026 else str(ts.year) for ts in annual.index]
    annual.index = idx_labels

    long_rows = []
    for yr_lbl, row in annual.iterrows():
        for col in annual.columns:
            val = row[col]
            if pd.notna(val):
                long_rows.append({
                    "year": yr_lbl,
                    "strategy": label_map.get(col, col),
                    "return_pct": float(val),
                })
    long_df = pd.DataFrame(long_rows)
    if long_df.empty:
        return

    y_min = min(-25.0, float(np.floor(long_df["return_pct"].min() / 5.0) * 5.0))
    y_max = max(45.0, float(np.ceil(long_df["return_pct"].max() / 5.0) * 5.0))

    color_domain = [label_map.get(k, k) for k in ["Robo_IVP_Trend", "Fixed_60_40", "SPY_Buy_Hold", "Robo_ML_Regime"]]
    color_range = ["#1D4ED8", "#0D9488", "#D97706", "#7C3AED"]

    base = alt.Chart(long_df).encode(
        x=alt.X("year:O", title="年度", sort=idx_labels),
        y=alt.Y("return_pct:Q", title="報酬 (%)", scale=alt.Scale(domain=[y_min, y_max])),
        color=alt.Color(
            "strategy:N",
            title="策略",
            scale=alt.Scale(domain=color_domain, range=color_range),
        ),
        xOffset="strategy:N",
        tooltip=[
            alt.Tooltip("year:O", title="年度"),
            alt.Tooltip("strategy:N", title="策略"),
            alt.Tooltip("return_pct:Q", title="報酬 (%)", format="+.2f"),
        ],
    )
    bars = base.mark_bar()
    zero_line = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[3, 3], color="#64748B").encode(y="y:Q")
    chart = (bars + zero_line).properties(height=320)
    st.altair_chart(chart, use_container_width=True)


def render_plotly_perf(df: pd.DataFrame, mode: str, label_map: dict):
    if not HAS_PLOTLY or go is None:
        sub = df.rename(columns=label_map)
        if mode == "回撤幅度 (%)":
            st.area_chart((sub / sub.cummax() - 1.0) * 100.0, height=380)
        elif mode == "起點歸一化 (=100)":
            st.line_chart(sub.div(sub.iloc[0]).mul(100.0), height=380)
        else:
            st.line_chart(sub, height=380)
        return
    fig = go.Figure()
    palette = {
        "Robo_IVP_Trend": "#1D4ED8",
        "Fixed_60_40": "#0D9488",
        "SPY_Buy_Hold": "#D97706",
        "Robo_ML_Regime": "#7C3AED",
    }
    y_title = "帳戶淨值 (USD)"
    for col in df.columns:
        s = df[col].dropna()
        if s.empty:
            continue
        if mode == "回撤幅度 (%)":
            y_vals = (s / s.cummax() - 1.0) * 100.0
            y_title = "回撤幅度 (%)"
        elif mode == "起點歸一化 (=100)":
            y_vals = (s / s.iloc[0]) * 100.0
            y_title = "區間指數（起日 = 100）"
        else:
            y_vals = s
            y_title = "帳戶淨值 (USD)"
        fig.add_trace(
            go.Scatter(
                x=s.index,
                y=y_vals,
                mode="lines",
                name=label_map.get(col, col),
                line=dict(
                    width=2.8 if col == "Robo_IVP_Trend" else 1.8,
                    dash="dash" if col == "Robo_ML_Regime" else "solid",
                    color=palette.get(col),
                ),
                fill="tozeroy" if mode == "回撤幅度 (%)" and col == "Robo_IVP_Trend" else None,
            )
        )
    stress_bands = [
        ("2020-02-19", "2020-04-30", "rgba(239, 68, 68, 0.10)", "2020 疫情"),
        ("2022-01-03", "2022-10-31", "rgba(245, 158, 11, 0.10)", "2022 升息"),
    ]
    for start_d, end_d, fill_c, txt in stress_bands:
        if df.index.min() <= pd.Timestamp(end_d) and df.index.max() >= pd.Timestamp(start_d):
            fig.add_vrect(
                x0=start_d,
                x1=end_d,
                fillcolor=fill_c,
                layer="below",
                line_width=0,
                annotation_text=txt,
                annotation_position="top left",
            )
    fig.update_layout(
        height=400,
        hovermode="x unified",
        margin=dict(l=12, r=12, t=28, b=12),
        xaxis=dict(fixedrange=True),
        yaxis=dict(title=y_title, fixedrange=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig, use_container_width=True, config=LOCKED_PLOTLY_CONFIG)


def render_weights_stacked_altair(w_df: pd.DataFrame):
    if w_df is None or w_df.empty:
        st.info("無權重資料可供繪製。")
        return

    w_clean = w_df.copy().fillna(0.0).clip(lower=0.0)
    if float(w_clean.max().max()) <= 1.5:
        w_clean = w_clean * 100.0

    row_sums = w_clean.sum(axis=1)
    gap_mask = (100.0 - row_sums) > 0.5
    has_cash_gap = bool(gap_mask.any())
    if has_cash_gap:
        w_clean["現金／其他"] = (100.0 - row_sums).clip(lower=0.0)
    elif "SHV" not in w_clean.columns:
        w_clean["SHV"] = (100.0 - row_sums).clip(lower=0.0)

    ordered_cols = [c for c in ["SPY", "VXUS", "IEF", "GLD", "SHV", "現金／其他"] if c in w_clean.columns] + [
        c for c in w_clean.columns if c not in ["SPY", "VXUS", "IEF", "GLD", "SHV", "現金／其他"]
    ]
    w_clean = w_clean[ordered_cols]

    long_df = (
        w_clean.reset_index()
        .rename(columns={w_clean.index.name or "index": "date"})
        .melt(id_vars="date", var_name="asset", value_name="weight")
    )
    long_df["date"] = pd.to_datetime(long_df["date"])

    color_domain = [c for c in ordered_cols if c in ASSET_COLORS]
    color_range = [ASSET_COLORS[c] for c in color_domain]

    chart = (
        alt.Chart(long_df)
        .mark_area(opacity=0.88)
        .encode(
            x=alt.X("date:T", title="日期"),
            y=alt.Y(
                "weight:Q",
                stack="zero",
                scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(title="權重 (%)", values=[0, 25, 50, 75, 100]),
            ),
            color=alt.Color(
                "asset:N",
                title="資產",
                scale=alt.Scale(domain=color_domain, range=color_range) if color_domain else alt.Undefined,
            ),
            order=alt.Order("asset:N"),
            tooltip=[
                alt.Tooltip("date:T", title="日期"),
                alt.Tooltip("asset:N", title="資產"),
                alt.Tooltip("weight:Q", title="權重 (%)", format=".1f"),
            ],
        )
        .properties(height=320, title="資產權重（0–100% 堆疊）")
    )
    st.altair_chart(chart, use_container_width=True)
    if has_cash_gap:
        st.caption("偵測到部分日期權重加總低於 100%，已將差額列為「現金／其他」（未做比例正規化）。")


def enrich_with_trade_cost_cols(
    df: pd.DataFrame,
    base_trades: int,
    base_cost: float,
    initial_capital: float,
    fallback_note: str,
) -> pd.DataFrame:
    out = df.copy()
    cap = max(float(initial_capital), 1e-6)
    if "trades_count" in out.columns and "交易筆數" not in out.columns:
        out["交易筆數"] = out["trades_count"]
    elif "交易筆數" not in out.columns:
        out["交易筆數"] = f"基準 {base_trades:,}（未逐格重跑）"

    if "total_cost_usd" in out.columns:
        if "總成本($)" not in out.columns:
            out["總成本($)"] = out["total_cost_usd"].apply(lambda x: f"${float(x):,.0f}")
        if "成本佔初始本金 %" not in out.columns:
            out["成本佔初始本金 %"] = out["total_cost_usd"].apply(lambda x: f"{float(x) / cap * 100:.2f}%")
    else:
        if "總成本($)" not in out.columns:
            out["總成本($)"] = f"基準 ${base_cost:,.0f}（未逐格重跑）"
        if "成本佔初始本金 %" not in out.columns:
            out["成本佔初始本金 %"] = f"{base_cost / cap * 100:.2f}%（基準）"

    if "口徑註記" not in out.columns:
        out["口徑註記"] = fallback_note
    return out


def build_roadmap_table(
    roadmap_df: pd.DataFrame | None,
    ssot_trades: int,
    ssot_cost: float,
    ssot_cagr: float,
    ssot_sharpe: float,
    ssot_mdd: float,
    align_baseline_to_ssot: bool,
) -> pd.DataFrame:
    if roadmap_df is not None and not roadmap_df.empty:
        base = roadmap_df.iloc[0]

        def p_pct(val) -> float:
            return float(str(val).replace("%", "").strip())

        b_cagr_csv = p_pct(base["net_cagr"])
        b_mdd_csv = p_pct(base["max_dd"])
        b_sh_csv = float(base["sharpe"])
        b_oos = float(base["oos_sharpe"])
        b_wf = p_pct(base["wf_8win_pass"])

        b_cagr_ref = ssot_cagr * 100.0 if align_baseline_to_ssot else b_cagr_csv
        b_mdd_ref = ssot_mdd * 100.0 if align_baseline_to_ssot else b_mdd_csv
        b_sh_ref = ssot_sharpe if align_baseline_to_ssot else b_sh_csv

        rows = []
        for idx, r in roadmap_df.iterrows():
            cagr_val = ssot_cagr * 100.0 if (idx == 0 and align_baseline_to_ssot) else p_pct(r["net_cagr"])
            mdd_val = ssot_mdd * 100.0 if (idx == 0 and align_baseline_to_ssot) else p_pct(r["max_dd"])
            sh_val = ssot_sharpe if (idx == 0 and align_baseline_to_ssot) else float(r["sharpe"])
            trades_val = ssot_trades if (idx == 0 and align_baseline_to_ssot) else int(r["trades_count"])
            cost_val = ssot_cost if (idx == 0 and align_baseline_to_ssot) else float(r["total_cost_usd"])
            oos = float(r["oos_sharpe"])
            wf = p_pct(r["wf_8win_pass"])

            c1 = (cagr_val > b_cagr_ref) or (sh_val > b_sh_ref)
            c2 = mdd_val >= (b_mdd_ref - 1.0)
            c3 = oos >= b_oos
            c4 = wf >= b_wf
            passed = c1 and c2 and c3 and c4

            if idx == 0:
                verdict = "主線錨點（SSOT 對齊）" if align_baseline_to_ssot else "主線錨點（CSV 原始口徑）"
                scope = "全站 SSOT（trades.csv / nav_comparison.csv）" if align_baseline_to_ssot else "外部 Roadmap CSV（與全站有口徑差）"
            elif "Ablation" in str(r["candidate"]):
                verdict = "拆解對照（不直接升主線）"
                scope = "外部 Roadmap CSV"
            elif passed:
                verdict = "四項全過 → 建議採用"
                scope = "外部 Roadmap CSV"
            else:
                missing = [
                    lbl
                    for lbl, ok in [("淨報酬/夏普", c1), ("回撤", c2), ("OOS", c3), ("WF", c4)]
                    if not ok
                ]
                verdict = f"未過關（缺：{','.join(missing)}）"
                scope = "外部 Roadmap CSV"

            cand_label = f"Baseline {APP_VERSION} / Robo_IVP_Trend" if idx == 0 else r["candidate"]
            rows.append({
                "候選方案": cand_label,
                "口徑來源": scope,
                "交易筆數": f"{trades_val:,}",
                "年化換手": r["ann_turnover"],
                "總成本($)": f"${cost_val:,.0f}",
                "淨 CAGR": f"{cagr_val:.2f}%" if (idx == 0 and align_baseline_to_ssot) else r["net_cagr"],
                "MDD": f"{mdd_val:.2f}%" if (idx == 0 and align_baseline_to_ssot) else r["max_dd"],
                "夏普": f"{sh_val:.2f}",
                "OOS 夏普": f"{oos:.2f}",
                "WF 8窗": r["wf_8win_pass"],
                "四項全過": "—" if idx == 0 else ("✅" if passed else "❌"),
                "判定": verdict,
            })
        return pd.DataFrame(rows)

    return pd.DataFrame([
        {
            "優先序": "主線基準（SSOT）",
            "候選方案": f"Baseline {APP_VERSION} / Robo_IVP_Trend",
            "口徑來源": "全站 SSOT",
            "交易筆數": f"{ssot_trades:,}",
            "年化換手": "以 trades.csv 核算",
            "總成本($)": f"${ssot_cost:,.0f}",
            "淨 CAGR": f"{ssot_cagr:.2%}",
            "MDD": f"{ssot_mdd:.2%}",
            "夏普": f"{ssot_sharpe:.2f}",
            "OOS 夏普": "待匯入",
            "WF 8窗": "待匯入",
            "四項全過": "—",
            "判定": "主線錨點（請放入 iteration_roadmap.csv 比較候選）",
        },
    ])


clean_cfg = sanitize_config(cfg)
initial_capital = float(clean_cfg.get("initial_capital", 100000))

for i, (_, opts, default_idx) in enumerate(QUESTIONS, start=1):
    if f"quiz_q_{i}" not in st.session_state:
        st.session_state[f"quiz_q_{i}"] = opts[default_idx]
if "risk_profile" not in st.session_state:
    qp = st.query_params.get("profile") if hasattr(st, "query_params") else None
    st.session_state["risk_profile"] = qp if qp in REC_MAP else None
if "risk_score" not in st.session_state:
    st.session_state["risk_score"] = None
if "quiz_preset_used" not in st.session_state:
    st.session_state["quiz_preset_used"] = False
if "show_quiz_tip" not in st.session_state:
    st.session_state["show_quiz_tip"] = False
if "dry_run_receipt" not in st.session_state:
    st.session_state["dry_run_receipt"] = None
if "custom_snapshots" not in st.session_state:
    st.session_state["custom_snapshots"] = {}
if "pending_custom_weights" not in st.session_state:
    st.session_state["pending_custom_weights"] = None
if "pending_drift_weights" not in st.session_state:
    st.session_state["pending_drift_weights"] = None

active_profile = st.session_state["risk_profile"] or "穩健型"
kyc_badge = f"KYC：{st.session_state['risk_profile']}" if st.session_state["risk_profile"] else "KYC：預設穩健"
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-top">
            <div>
                <h1>跨資產智能投資顧問</h1>
                <p>IVP 逆波動率加權 × 120 日均線趨勢濾網 × SHV 30% 上限 × ±5% 門檻再平衡（含等號）</p>
            </div>
        </div>
        <div>
            <span class="status-pill">{kyc_badge}</span>
            <span class="status-pill">資料截至 {DATA_CUTOFF}</span>
            <span class="status-pill">版本 {APP_VERSION}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

missing_opt = [k for k, ok in file_status.items() if not ok and k != "ml_regime_overlay.csv"]
if missing_opt:
    st.warning(f"部分選配資料檔尚未載入（已自動降級）：{', '.join(missing_opt)}")

with st.sidebar:
    st.header("策略設定與可重現性")
    st.caption(f"版本：{APP_VERSION} ｜ 資料截至：{DATA_CUTOFF}")
    st.caption("修訂註記：首頁圖表鎖定防捲動、Roadmap 標籤對齊全站版本、CAGR 註明 252 日交易日年化、修正 -0.00。")
    st.write(f"**標的池：** {', '.join(clean_cfg.get('tickers', []))}")
    st.write(f"**回測起日：** `{clean_cfg.get('backtest_start', '')}`")
    st.write(f"**初始本金：** `${initial_capital:,.0f}`")
    st.write(f"**波動度窗期：** `{clean_cfg.get('vol_window', 60)}` 日")
    st.write(f"**均線濾網：** `{clean_cfg.get('ma_window', 120)}` 日（跌破減半轉 SHV）")
    st.write(f"**SHV 上限：** `{float(clean_cfg.get('max_shv_weight', 0.30)):.0%}`")
    st.write(f"**再平衡門檻：** `±{float(clean_cfg.get('drift_threshold', 0.05)):.0%}`（含等號）")
    st.write(f"**手續費 / 滑價：** 各 `{float(clean_cfg.get('fee_rate', 0.0005)):.2%}`")

    loaded_cnt = sum(1 for v in file_status.values() if v)
    st.caption(f"選配檔狀態：{loaded_cnt} / {len(file_status)} 已載入")
    st.markdown(f"**評估進度：** {'已完成' if st.session_state['risk_profile'] else '未完成（預設穩健範例）'}")
    if st.session_state["risk_profile"]:
        st.success(f"目前風險分型：{st.session_state['risk_profile']}")
    with st.expander("選配資料檔明細", expanded=False):
        for fname, ok in file_status.items():
            st.write(f"{'已載入' if ok else '未上傳'}：`{fname}`")
    if st.button("清除快取並重新載入資料", use_container_width=True):
        st.cache_data.clear()
        st.toast("已清除資料快取並重新載入")
        st.rerun()
    st.link_button("查看 GitHub 原始碼", REPO_URL, use_container_width=True)

raw_robo = calc_metrics_raw(nav_df["Robo_IVP_Trend"])
raw_6040 = calc_metrics_raw(nav_df["Fixed_60_40"])
raw_spy = calc_metrics_raw(nav_df["SPY_Buy_Hold"])

vm_6040_s = vol_match_series(nav_df["Robo_IVP_Trend"], nav_df["Fixed_60_40"])
vm_spy_s = vol_match_series(nav_df["Robo_IVP_Trend"], nav_df["SPY_Buy_Hold"])
vm_6040 = calc_metrics_raw(vm_6040_s)
vm_spy = calc_metrics_raw(vm_spy_s)

total_robo_trades = int(len(trades_df))
total_robo_fee = float(trades_df["fee_tax"].sum()) if "fee_tax" in trades_df.columns else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Robo 期末淨值", f"${raw_robo['final']:,.2f}", help="回測期間結束時的帳戶總淨值")
c1.markdown('<div class="kpi-sub">截至 2026-11-30</div>', unsafe_allow_html=True)
c2.metric("夏普比率", f"{raw_robo['sharpe']:.2f}", help="每承擔 1 單位總波動所換得的超額報酬，越高越穩")
c2.markdown(f'<div class="kpi-sub">CAGR {raw_robo["cagr"]:.2%}（252日年化；日曆年反推約5.41%）</div>', unsafe_allow_html=True)
c3.metric("最大回撤 (MDD)", f"{raw_robo['mdd']:.2%}", help="歷史高點跌到谷底的最大跌幅，越接近 0% 代表跌幅越淺")
c3.markdown('<div class="kpi-sub">抗跌優先</div>', unsafe_allow_html=True)
c4.metric("MDD 修復時間", raw_robo["recovery_text"], help="最大回撤谷底回到前高所需的時間")
c4.markdown('<div class="kpi-sub">谷底回前高</div>', unsafe_allow_html=True)
c5.metric("總交易筆數", f"{total_robo_trades:,} 筆", help="回測期間實際執行的買賣成交紀錄總數")
c5.markdown(f'<div class="kpi-sub">成本 ${total_robo_fee:,.0f}</div>', unsafe_allow_html=True)

if raw_robo["cagr"] >= vm_6040["cagr"] and raw_robo["cagr"] >= vm_spy["cagr"]:
    vm_verdict = (
        f"在同波動度縮放基準下（對齊 Robo 年化波動度 {raw_robo['vol']:.2%}、CAGR {raw_robo['cagr']:.2%}），"
        f"Robo（夏普 {raw_robo['sharpe']:.2f}）高於縮放後的 60/40（{vm_6040['cagr']:.2%} / {vm_6040['sharpe']:.2f}）"
        f"與 SPY（{vm_spy['cagr']:.2%} / {vm_spy['sharpe']:.2f}）。"
    )
else:
    vm_verdict = (
        f"在同波動度縮放基準下（對齊 Robo 年化波動度 {raw_robo['vol']:.2%}、CAGR {raw_robo['cagr']:.2%}），"
        f"Robo（夏普 {raw_robo['sharpe']:.2f}）低於縮放後的 60/40（{vm_6040['cagr']:.2%} / {vm_6040['sharpe']:.2f}）"
        f"與 SPY（{vm_spy['cagr']:.2%} / {vm_spy['sharpe']:.2f}）。"
    )

with st.container(border=True):
    col_sum, col_donut, col_cta = st.columns([3.1, 1.8, 1.15], gap="medium")
    with col_sum:
        st.markdown(
            f"**帳戶策略摘要：** {vm_verdict} "
            "完整策略保留 SHV 30% 上限與 ±5% 門檻（含等號），主要是為了控管集中度、避免頻繁換手摩擦並維持規則紀律。\n\n"
            "- **適合誰：** 重視回撤控管、能接受報酬低於大盤、希望降低震盪期間情緒干擾的投資人。\n"
            "- **不適合誰：** 追求極大化長期總報酬、且能承受 -25% 以上最大回撤的投資人。"
        )
    with col_donut:
        render_donut_chart(REC_MAP[active_profile], f"目標配置：{active_profile}")
    with col_cta:
        st.info("完成 10 題風險評估，更新您的個人化配置。")
        if st.button("開始投資評估", use_container_width=True):
            st.session_state["show_quiz_tip"] = True
        if st.session_state["show_quiz_tip"]:
            st.caption("請點選下方第一個分頁「風險評估」開始作答。")

st.caption("提示：窄螢幕或手機檢視表格時，可左右滑動查看右側欄位。")

tab_quiz, tab_rec, tab_perf, tab_stress, tab_sim, tab_custom, tab_audit = st.tabs([
    "風險評估",
    "配置、再平衡與下單",
    "回測績效與年度表現",
    "壓力區間與拆解",
    "複利與蒙地卡羅",
    "自訂投資組合",
    "稽核、合規與報告",
])

# ==================== Tab 1: 風險評估 ====================
with tab_quiz:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>透過 10 題風險問卷計算客戶承受度並對應目標配置，作為後續再平衡與下單預覽的基準。</div>', unsafe_allow_html=True)
    st.subheader("投資人風險屬性問卷（10 題）")
    st.caption("請依實際情況作答，總分 10～40 分；展示時也可使用快捷鍵一秒套用示範。")

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("保守型示範", use_container_width=True):
        apply_quiz_preset("保守型")
        st.rerun()
    if b2.button("穩健型示範", use_container_width=True):
        apply_quiz_preset("穩健型")
        st.rerun()
    if b3.button("積極型示範", use_container_width=True):
        apply_quiz_preset("積極型")
        st.rerun()
    if b4.button("重設預設值", use_container_width=True):
        reset_quiz_defaults()
        st.rerun()

    live_score = sum(
        options.index(st.session_state[f"quiz_q_{i}"]) + 1
        for i, (_, options, _) in enumerate(QUESTIONS, start=1)
    )
    live_band = "保守型區間" if live_score <= 19 else ("穩健型區間" if live_score <= 30 else "積極型區間")
    st.progress(live_score / 40.0, text=f"即時試算：{live_score} / 40 分（{live_band}）")

    q_left, q_right = st.columns(2, gap="large")
    with q_left:
        for idx in range(1, 6):
            q_text, options, _ = QUESTIONS[idx - 1]
            st.radio(q_text, options, key=f"quiz_q_{idx}")
    with q_right:
        for idx in range(6, 11):
            q_text, options, _ = QUESTIONS[idx - 1]
            st.radio(q_text, options, key=f"quiz_q_{idx}")

    if st.button("完成風險評估並更新配置", type="primary"):
        if live_score <= 19:
            profile = "保守型"
        elif live_score <= 30:
            profile = "穩健型"
        else:
            profile = "積極型"
        set_profile_state(profile, live_score, False)
        st.toast(f"評估完成：{profile}（{live_score}/40）")
        st.rerun()

    if st.session_state["risk_profile"]:
        p = st.session_state["risk_profile"]
        show_score = st.session_state.get("risk_score")
        score_txt = f"{show_score} / 40" if show_score is not None else "網址參數帶入"
        tag = "（快捷示範）" if st.session_state.get("quiz_preset_used") else ""
        st.success(f"評估分數：{score_txt} ｜ 你的風險屬性為：**{p}** {tag}")

# ==================== Tab 2: 配置、再平衡監控與模擬下單 ====================
with tab_rec:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>檢視目標配置、用 ±5%（含等號）門檻監控持倉偏離，並產生模擬委託單預覽。</div>', unsafe_allow_html=True)
    st.subheader("個人化配置與帳戶健康度")
    profile = st.session_state["risk_profile"] or "穩健型"
    rec_w = REC_MAP[profile]
    drift_thresh = float(clean_cfg.get("drift_threshold", 0.05)) * 100.0

    col_rc1, col_rc2 = st.columns([1.15, 1.35])
    with col_rc1:
        render_donut_chart(rec_w, f"{profile} 目標資產配置")
    with col_rc2:
        st.info(
            "說明：此處權重為**靜態分型示範配置**，用於 KYC 對應；"
            "實際回測引擎（`Robo_IVP_Trend`）會依 60 日逆波動率、120 日均線濾網與 ±5% 門檻（含等號）動態調整。"
        )
        st.dataframe(
            pd.DataFrame([{"資產類別": TICKER_NAMES[k], "代碼": k, "目標權重 (%)": v} for k, v in rec_w.items()]),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("再平衡偏離監控（Drift Monitor｜模擬現有持倉）")
    st.caption(f"判定規則：**|目前 - 目標| ≥ {drift_thresh:.1f}%（含等號）** 即觸發再平衡建議；例如剛好 -5.0% 會建議調整。")

    pending_drift = st.session_state.get("pending_drift_weights")
    if pending_drift is not None:
        for tkr, val in pending_drift.items():
            st.session_state[f"drift_cur_{tkr}"] = int(val)
        st.session_state["pending_drift_weights"] = None

    acct_val = st.number_input("目前帳戶總市值 (USD)", min_value=1000, max_value=10000000, value=100000, step=5000, key="drift_acct_val")

    dr_b1, dr_b2, dr_b3 = st.columns(3)
    sample_drift = {
        "SPY": min(100, rec_w["SPY"] + 7),
        "VXUS": rec_w["VXUS"],
        "IEF": max(0, rec_w["IEF"] - 5),
        "GLD": rec_w["GLD"],
        "SHV": max(0, rec_w["SHV"] - 2),
    }
    edge_drift = {
        "SPY": min(100, rec_w["SPY"] + 5),
        "VXUS": rec_w["VXUS"],
        "IEF": max(0, rec_w["IEF"] - 5),
        "GLD": rec_w["GLD"],
        "SHV": rec_w["SHV"],
    }
    if dr_b1.button("載入偏離示範（SPY +7%）", use_container_width=True):
        queue_drift_weights(sample_drift, "已載入偏離示範")
        st.rerun()
    if dr_b2.button("測試邊界等號（±5.0%）", use_container_width=True):
        queue_drift_weights(edge_drift, "已載入 ±5.0% 邊界示範")
        st.rerun()
    if dr_b3.button("一鍵對齊目標配置", use_container_width=True):
        queue_drift_weights(rec_w, "已對齊目標配置")
        st.rerun()

    d_cols = st.columns(5)
    cur_pcts = {}
    for col_d, tkr in zip(d_cols, ["SPY", "VXUS", "IEF", "GLD", "SHV"]):
        cur_pcts[tkr] = col_d.number_input(
            f"{tkr} 目前 (%)",
            min_value=0,
            max_value=100,
            value=int(sample_drift[tkr]),
            step=1,
            key=f"drift_cur_{tkr}",
        )

    cur_sum = sum(cur_pcts.values())
    if cur_sum != 100:
        st.warning(f"目前持倉合計為 {cur_sum}%（請調整至 100% 以精確試算再平衡差額）。")
    else:
        fee_slip_rate = float(clean_cfg.get("fee_rate", 0.0005)) + float(clean_cfg.get("slippage_rate", 0.0005))
        drift_rows = []
        need_rebal = False
        est_rebal_cost = 0.0
        for tkr in ["SPY", "VXUS", "IEF", "GLD", "SHV"]:
            tgt = rec_w[tkr]
            cur = cur_pcts[tkr]
            diff_pct = float(cur - tgt)
            trade_usd = (tgt - cur) / 100.0 * acct_val
            flag = (abs(diff_pct) + 1e-9) >= drift_thresh
            if flag:
                need_rebal = True
                est_rebal_cost += abs(trade_usd) * fee_slip_rate
            action = "維持" if abs(diff_pct) < 0.5 else ("買進" if trade_usd > 0 else "賣出")
            drift_rows.append({
                "標的": tkr,
                "目標權重": f"{tgt}%",
                "目前權重": f"{cur}%",
                "偏離幅度": f"{diff_pct:+.1f}%",
                "觸發門檻 (≥5.0%)": "是（建議調整）" if flag else "否",
                "建議動作": action,
                "預估調整金額 ($)": round(trade_usd, 0),
            })
        if need_rebal:
            st.warning(f"偵測到偏離 ≥ ±{drift_thresh:.1f}%（含等號），建議調整；預估再平衡成本約 **${est_rebal_cost:,.2f}**。")
        else:
            st.success(f"所有資產偏離皆嚴格小於 ±{drift_thresh:.1f}%，目前**無需再平衡**，避免無謂交易成本。")
        drift_df = pd.DataFrame(drift_rows)
        st.dataframe(drift_df, use_container_width=True, hide_index=True)
        st.download_button(
            "下載再平衡建議單 CSV",
            drift_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="rebalance_plan.csv",
            mime="text/csv",
        )

    with st.expander("模擬券商委託預覽（Dry-run Mock｜未連線真實券商）", expanded=False):
        st.caption("僅示範新資金投入時的配置金額與交易成本拆解；不會儲存憑證、也不會送出任何真實委託。")
        inv_amt = st.number_input("預計新投入金額 (USD)", min_value=1000, max_value=10000000, value=100000, step=5000)
        include_fx_wire = st.toggle("包含匯率換算與假設海外電匯費 ($25)", value=False)
        fx_rate = st.number_input("USD/TWD 匯率（Dry-run）", min_value=25.0, max_value=40.0, value=32.5, step=0.1) if include_fx_wire else 1.0
        wire_fee = 25.0 if include_fx_wire else 0.0

        fee_slip_rate = float(clean_cfg.get("fee_rate", 0.0005)) + float(clean_cfg.get("slippage_rate", 0.0005))
        order_rows = []
        for tkr, pct in rec_w.items():
            notional = inv_amt * (pct / 100.0)
            est_cost = notional * fee_slip_rate
            order_rows.append({
                "標的": tkr,
                "方向": "BUY (模擬)",
                "目標權重": f"{pct}%",
                "預估投入金額 ($)": round(notional, 2),
                "預估成本（手續費+滑價 0.10%）": round(est_cost, 2),
            })
        order_df = pd.DataFrame(order_rows)
        st.dataframe(order_df, use_container_width=True, hide_index=True)
        total_cost = float(order_df["預估成本（手續費+滑價 0.10%）"].sum()) + wire_fee
        st.write(f"預估總交易成本：**${total_cost:,.2f}**" + (f"（約 NT${total_cost * fx_rate:,.0f}，含電匯 $25）" if include_fx_wire else ""))
        ack = st.checkbox("我了解此為課程展示用模擬委託清單，非實際券商下單與投資建議。")
        col_r1, col_r2 = st.columns([2, 1])
        if col_r1.button("產生模擬確認單（Dry-run）", disabled=not ack, use_container_width=True):
            oid = f"DRY-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            st.session_state["dry_run_receipt"] = {
                "order_id": oid,
                "profile": profile,
                "amount_usd": float(inv_amt),
                "est_cost_usd": round(total_cost, 2),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            st.toast(f"已產生模擬單 {oid}")
        if col_r2.button("清除確認單", use_container_width=True):
            st.session_state["dry_run_receipt"] = None
            st.toast("已清除模擬確認單")
            st.rerun()

        if st.session_state["dry_run_receipt"]:
            rcp = st.session_state["dry_run_receipt"]
            with st.container(border=True):
                st.markdown(
                    f"**模擬確認單（未送出）**｜單號：`{rcp['order_id']}`｜時間：{rcp['created_at']}\n\n"
                    f"- 分型：{rcp['profile']}｜投入本金：${rcp['amount_usd']:,.2f}｜預估成本：${rcp['est_cost_usd']:,.2f}"
                )

# ==================== Tab 3: 回測績效與年度表現 ====================
with tab_perf:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>對照策略與基準在各區間的淨值、回撤、年度報酬、樣本內外切分與同波動度基準。</div>', unsafe_allow_html=True)
    st.subheader("互動式淨值 / 回撤曲線")
    all_strats = ["Robo_IVP_Trend", "Fixed_60_40", "SPY_Buy_Hold"]
    if has_ml_overlay and "Robo_ML_Regime" in ml_overlay_df.columns:
        all_strats.append("Robo_ML_Regime")

    min_date, max_date = nav_df.index.min().date(), nav_df.index.max().date()
    if "perf_sel_strats" not in st.session_state:
        st.session_state["perf_sel_strats"] = all_strats.copy()
    if "perf_date_range" not in st.session_state:
        st.session_state["perf_date_range"] = (min_date, max_date)

    q_cols = st.columns(6)
    quick_presets = [
        ("全部", (min_date, max_date)),
        ("近 1 年", (date(max_date.year - 1, max_date.month, max_date.day), max_date)),
        ("近 3 年", (date(max_date.year - 3, max_date.month, max_date.day), max_date)),
        ("近 5 年", (date(max_date.year - 5, max_date.month, max_date.day), max_date)),
        ("2020 疫情", (date(2020, 1, 1), date(2020, 12, 31))),
        ("2022 升息", (date(2022, 1, 1), date(2022, 12, 31))),
    ]
    for q_col, (q_label, (qs, qe)) in zip(q_cols, quick_presets):
        if q_col.button(q_label, use_container_width=True, key=f"qrange_{q_label}"):
            st.session_state["perf_date_range"] = clamp_date_range(qs, qe, min_date, max_date)
            st.toast(f"已切換區間：{q_label}")
            st.rerun()

    col_t1, col_t2, col_t3, col_t4 = st.columns([2.0, 1.5, 1.9, 0.8])
    sel_strats = col_t1.multiselect("選擇要顯示的策略", all_strats, key="perf_sel_strats")
    chart_mode = col_t2.radio("圖表類型", ["淨值曲線", "起點歸一化 (=100)", "回撤幅度 (%)"], horizontal=True)
    date_range = col_t3.slider("選擇檢視期間", min_value=min_date, max_value=max_date, key="perf_date_range")
    if col_t4.button("還原預設", use_container_width=True, key="perf_reset"):
        st.session_state["perf_sel_strats"] = all_strats.copy()
        st.session_state["perf_date_range"] = (min_date, max_date)
        st.toast("已還原回測預設")
        st.rerun()

    label_map = {
        "Robo_IVP_Trend": "Robo_IVP_Trend（本專案策略）",
        "Fixed_60_40": "Fixed_60_40（固定股債再平衡）",
        "SPY_Buy_Hold": "SPY_Buy_Hold（大盤買入持有）",
        "Robo_ML_Regime": "Robo_ML_Regime（離線 ML 輔助對照）",
    }

    combined_nav = nav_df.copy()
    if has_ml_overlay and "Robo_ML_Regime" in ml_overlay_df.columns:
        combined_nav = combined_nav.join(ml_overlay_df[["Robo_ML_Regime"]], how="left")

    if sel_strats:
        valid_cols = [c for c in sel_strats if c in combined_nav.columns]
        sub_nav = combined_nav.loc[str(date_range[0]):str(date_range[1]), valid_cols]
        render_plotly_perf(sub_nav, mode=chart_mode, label_map=label_map)

        st.subheader("所選區間績效與抗跌指標比較表")
        comp_rows = []
        raw_map = {}
        for name in valid_cols:
            m_raw = calc_metrics_raw(sub_nav[name])
            raw_map[name] = m_raw
            row = {"策略名稱": label_map.get(name, name)}
            row.update(format_metrics(m_raw))
            comp_rows.append(row)
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        if raw_map:
            best_sharpe = max(raw_map.items(), key=lambda kv: kv[1]["sharpe"])[0]
            best_mdd = max(raw_map.items(), key=lambda kv: kv[1]["mdd"])[0]
            st.caption(
                f"區間亮點：效率第一（最高夏普）為 **{label_map.get(best_sharpe, best_sharpe)}**；"
                f"抗跌第一（最淺回撤）為 **{label_map.get(best_mdd, best_mdd)}**。"
            )

        st.divider()
        st.subheader("各年度報酬對照（Calendar Year Returns）")
        st.caption(f"口徑說明：2026 年資料僅至 **{DATA_CUTOFF}**（11 月底），非完整年度；採靜態 Altair 圖表，無滾輪縮放。")
        render_annual_returns_chart(combined_nav[valid_cols], label_map)
    else:
        st.warning("請至少勾選一項策略。")

    if weights_df is not None and not weights_df.empty:
        st.divider()
        st.subheader("資產權重（0–100% 堆疊）")
        w_plot = weights_df.loc[str(date_range[0]):str(date_range[1])].resample("ME").last().fillna(0.0)
        render_weights_stacked_altair(w_plot)
        st.caption("採 Altair `stack='zero'` 真堆疊、縱軸固定 [0, 100]、無 `.interactive()`。")

    st.divider()
    st.subheader("樣本內 vs 樣本外期間切分驗證（單一切分點：2017–2021 vs 2022–2026）")
    if oos_df is not None and not oos_df.empty:
        st.dataframe(oos_df, use_container_width=True, hide_index=True)
    else:
        split_rows = []
        for period_name, df_part in [
            ("2017–2021 (前半段)", nav_df.loc[:"2021-12-31"]),
            ("2022–2026 (後半段)", nav_df.loc["2022-01-01":]),
        ]:
            if len(df_part) < 20:
                continue
            for s_col in ["Robo_IVP_Trend", "Fixed_60_40", "SPY_Buy_Hold"]:
                m = calc_metrics_raw(df_part[s_col])
                split_rows.append({
                    "Period": period_name,
                    "Strategy": s_col,
                    "CAGR": f"{m['cagr']:.2%}",
                    "Vol": f"{m['vol']:.2%}",
                    "Sharpe": f"{m['sharpe']:.2f}",
                    "MDD": f"{m['mdd']:.2%}",
                })
        st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)

    if has_walk_forward:
        st.divider()
        st.subheader("滾動 Walk-Forward 驗證")
        st.dataframe(wf_summary_df, use_container_width=True, hide_index=True)
        if wf_nav_df is not None and not wf_nav_df.empty:
            joined_wf = nav_df[["Robo_IVP_Trend", "Fixed_60_40"]].join(wf_nav_df, how="inner")
            st.line_chart(joined_wf, height=300)

    st.divider()
    st.subheader("同波動度基準比較（將基準每日報酬等比縮放至與 Robo 相同年化波動度，CAGR 口徑全站同步）")
    vm_rows = []
    for name, m in [
        ("Robo_IVP_Trend（原策略）", raw_robo),
        ("Fixed_60_40（同波動度縮放）", vm_6040),
        ("SPY_Buy_Hold（同波動度縮放）", vm_spy),
    ]:
        vm_rows.append({
            "策略名稱": name,
            "年化報酬 (CAGR)": f"{m['cagr']:.2%}",
            "年化波動度": f"{m['vol']:.2%}",
            "夏普比率": f"{m['sharpe']:.2f}",
            "最大回撤 (MDD)": f"{m['mdd']:.2%}",
        })
    st.dataframe(pd.DataFrame(vm_rows), use_container_width=True, hide_index=True)
    st.caption(f"解讀：{vm_verdict}")

    chart_file = find_file("performance_overview.png")
    if chart_file is not None:
        st.subheader("靜態回測與回撤雙面板圖")
        st.image(str(chart_file), use_container_width=True)

# ==================== Tab 4: 壓力區間與拆解 ====================
with tab_stress:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>檢視歷史與假設極端情境抗跌度、參數敏感度、策略拆解，以及分級迭代路線與驗證門檻。</div>', unsafe_allow_html=True)
    st.subheader("極端市場壓力區間拆解")
    periods = stress_df["Period"].unique().tolist()
    sel_period = st.radio("選擇壓力區間", ["全部"] + periods, horizontal=True)
    show_stress = stress_df if sel_period == "全部" else stress_df[stress_df["Period"] == sel_period]
    st.dataframe(show_stress, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("假設極端情境壓力測試（股債同跌 20% + 匯率貶 10%）")
    profile_stress = st.session_state["risk_profile"] or "穩健型"
    w_stress = REC_MAP[profile_stress]
    eq_bd_w = (w_stress["SPY"] + w_stress["VXUS"] + w_stress["IEF"]) / 100.0
    gld_w = w_stress["GLD"] / 100.0
    shv_w = w_stress["SHV"] / 100.0

    include_gold_shock = st.checkbox(
        "納入額外假設：黃金（GLD）同步下跌 5%（未勾選則僅計算股債同跌 20%）",
        value=True,
        key="stress_include_gold",
    )
    gold_shock_rate = -0.05 if include_gold_shock else 0.0
    eq_bd_shock = eq_bd_w * (-0.20)
    gold_shock = gld_w * gold_shock_rate
    usd_shock = eq_bd_shock + gold_shock + shv_w * 0.0
    twd_shock = (1.0 + usd_shock) * 1.10 - 1.0

    s_c1, s_c2, s_c3 = st.columns(3)
    s_c1.metric(f"{profile_stress} 假設衝擊 (USD)", f"{usd_shock:.2%}")
    s_c2.metric(f"{profile_stress} 假設衝擊 (TWD，貶10%)", f"{twd_shock:.2%}")
    s_c3.metric("對照：60/40 假設衝擊 (TWD)", f"{((1.0 - 0.20) * 1.10 - 1.0):.2%}")

    st.markdown(
        f'<div class="formula-box">'
        f'<strong>拆解明細（{profile_stress} 靜態配置）：</strong>'
        f'股債合計 {eq_bd_w:.0%} × (-20%) = <strong>{eq_bd_shock:.2%}</strong>'
        f'{" ＋ 黃金 " + f"{gld_w:.0%}" + " × (-5%) = <strong>" + f"{gold_shock:.2%}" + "</strong>（額外假設）" if include_gold_shock else "（未含黃金額外假設）"}'
        f' → USD 合計 <strong>{usd_shock:.2%}</strong>；'
        f'若台幣貶 10%（乘以 1.10），TWD 衝擊為 <strong>{twd_shock:.2%}</strong>。'
        f'（註：此為靜態假設試算，與歷史回測最大回撤 {raw_robo["mdd"]:.2%} 為不同口徑。）'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("參數敏感度互動查詢")
    col_s1, col_s2 = st.columns(2)
    ma_opts = sorted(sens_df["MA_Window"].unique().tolist())
    drift_opts = sens_df["Drift_Threshold"].unique().tolist()

    default_ma = clean_cfg.get("ma_window", 120)
    default_drift = f"{int(round(float(clean_cfg.get('drift_threshold', 0.05)) * 100))}%"

    sel_ma = col_s1.radio("均線天數 (MA_Window)", ma_opts, index=ma_opts.index(default_ma) if default_ma in ma_opts else 0, horizontal=True)
    sel_drift = col_s2.radio("再平衡偏離門檻 (Drift_Threshold)", drift_opts, index=drift_opts.index(default_drift) if default_drift in drift_opts else 0, horizontal=True)

    hit = sens_df[(sens_df["MA_Window"] == sel_ma) & (sens_df["Drift_Threshold"] == sel_drift)]
    if not hit.empty:
        r = hit.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("年化報酬 (CAGR)", r["CAGR"])
        m2.metric("夏普比率 (Sharpe)", r["Sharpe"])
        m3.metric("最大回撤 (Max_DD)", r["Max_DD"])

    sort_sens = st.toggle("依夏普比率排序敏感度表", value=False)
    sens_show = sens_df.sort_values("Sharpe", ascending=False) if sort_sens and "Sharpe" in sens_df.columns else sens_df
    sens_enriched = enrich_with_trade_cost_cols(
        sens_show,
        base_trades=total_robo_trades,
        base_cost=total_robo_fee,
        initial_capital=initial_capital,
        fallback_note="sensitivity_grid.csv 未含逐格筆數／成本，先列 SSOT 基準對照（不手填估算）",
    )
    st.dataframe(sens_enriched, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("分級迭代路線與驗證門檻（Roadmap｜四項全過才採用）")
    st.warning(
        f"口徑提醒：全站 SSOT（`trades.csv` / `nav_comparison.csv`）為 **{total_robo_trades:,} 筆**、成本 **${total_robo_fee:,.0f}**、CAGR **{raw_robo['cagr']:.2%}**。"
        "若外部 `iteration_roadmap.csv` 的 Baseline 為舊切分或不同成本口徑，請保持下方對齊開關開啟或於答辯時明確註明。"
    )
    align_ssot = st.toggle(
        "將 Roadmap 第一列 Baseline 對齊全站 SSOT 口徑（建議開啟，避免與 KPI 卡衝突）",
        value=True,
        key="roadmap_align_ssot",
    )
    roadmap_table_df = build_roadmap_table(
        roadmap_csv_df,
        ssot_trades=total_robo_trades,
        ssot_cost=total_robo_fee,
        ssot_cagr=raw_robo["cagr"],
        ssot_sharpe=raw_robo["sharpe"],
        ssot_mdd=raw_robo["mdd"],
        align_baseline_to_ssot=align_ssot,
    )
    st.dataframe(roadmap_table_df, use_container_width=True, hide_index=True)

    st.caption(
        "明確不做（紅線）：(1) 試參數到報酬最高（防過度配適）；"
        "(2) 加槓桿（破壞怕跌客群定位）；(3) 換長債衝報酬（2022 壓力表教訓）。"
    )

    if ablation_df is not None and not ablation_df.empty:
        st.divider()
        st.subheader("策略拆解分析（Ablation Study）")
        ablation_enriched = enrich_with_trade_cost_cols(
            ablation_df,
            base_trades=total_robo_trades,
            base_cost=total_robo_fee,
            initial_capital=initial_capital,
            fallback_note="ablation_summary.csv 未含逐組筆數／成本，先列 SSOT 基準對照",
        )
        st.dataframe(ablation_enriched, use_container_width=True, hide_index=True)
        st.caption(
            "拆解判讀：部分簡化組合在單一歷史樣本內表現高於完整策略，"
            "顯示現行規則在防集中度、避免單一訊號失靈與降低實務換手摩擦之間採取了保守取捨。"
        )

# ==================== Tab 5: 複利與蒙地卡羅 ====================
with tab_sim:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>模擬長期複利與蒙地卡羅區間，並檢視小額投入時固定成本與整股限制的拖累。</div>', unsafe_allow_html=True)
    st.subheader("互動式假設參數與蒙地卡羅區間模擬器")
    st.caption("採用等效月複利 (1+r)^(1/12)-1 換算；可切換扣除假設 2% 通膨之實質購買力。")

    robo_cagr_pct = round(raw_robo["cagr"] * 100.0, 2)
    f6040_cagr_pct = round(raw_6040["cagr"] * 100.0, 2)
    spy_cagr_pct = round(raw_spy["cagr"] * 100.0, 2)

    preset_labels = [
        f"Robo 實測 ({robo_cagr_pct:.2f}%)",
        f"60/40 實測 ({f6040_cagr_pct:.2f}%)",
        f"SPY 實測 ({spy_cagr_pct:.2f}%)",
        "保守抗跌 (4.00%)",
        "自訂",
    ]
    rate_map = {
        preset_labels[0]: robo_cagr_pct,
        preset_labels[1]: f6040_cagr_pct,
        preset_labels[2]: spy_cagr_pct,
        preset_labels[3]: 4.0,
    }

    if "sim_exp_cagr" not in st.session_state:
        st.session_state["sim_exp_cagr"] = float(robo_cagr_pct)
    if "sim_preset" not in st.session_state:
        st.session_state["sim_preset"] = preset_labels[0]

    def sync_rate_from_preset():
        chosen = st.session_state["sim_preset"]
        if chosen in rate_map:
            st.session_state["sim_exp_cagr"] = float(rate_map[chosen])

    col_ctrl, col_chart = st.columns([1.15, 1.85])
    with col_ctrl:
        st.radio("一鍵套用策略報酬假設", preset_labels, key="sim_preset", on_change=sync_rate_from_preset)
        init_cap = st.slider("初始本金 ($)", 10000, 1000000, int(initial_capital), 10000, key="sim_init")
        monthly_add = st.slider("每月投入金額 ($)", 0, 50000, 3000, 1000, key="sim_add")
        exp_cagr = st.slider("策略假設年化報酬率 (%)", 0.0, 20.0, step=0.01, key="sim_exp_cagr")
        bench_cagr = st.slider("基準假設年化報酬率 (%)", 0.0, 20.0, float(f6040_cagr_pct), 0.01, key="sim_bench")
        horizon_yrs = st.slider("投資期間（年）", 1, 30, 10, 1, key="sim_yrs")
        real_mode = st.toggle("扣除假設通膨 2%（實質購買力）", value=False, key="sim_real")

        with st.expander("簡化匯率與稅務估算（方向性參考）", expanded=False):
            usd_twd = st.number_input("USD/TWD 匯率", min_value=25.0, max_value=40.0, value=32.5, step=0.1, key="sim_fx")
            div_yield = st.slider("假設年化股息殖利率 (%)", 0.0, 6.0, 1.8, 0.1, key="sim_div")
            withholding_tax = st.slider("股息預扣稅率 (%)", 0.0, 30.0, 30.0, 1.0, key="sim_tax")
        annual_drag_pct = (div_yield / 100.0) * (withholding_tax / 100.0) * 100.0

        if st.button("一鍵還原模擬預設", use_container_width=True):
            st.session_state["sim_preset"] = preset_labels[0]
            st.session_state["sim_exp_cagr"] = float(robo_cagr_pct)
            st.session_state["sim_init"] = int(initial_capital)
            st.session_state["sim_add"] = 3000
            st.session_state["sim_bench"] = float(f6040_cagr_pct)
            st.session_state["sim_yrs"] = 10
            st.session_state["sim_real"] = False
            st.session_state["sim_fx"] = 32.5
            st.session_state["sim_div"] = 1.8
            st.session_state["sim_tax"] = 30.0
            st.toast("已還原模擬預設")
            st.rerun()

    infl_rate = 0.02 if real_mode else 0.0
    pre_tax_strat_cagr = ((1.0 + exp_cagr / 100.0) / (1.0 + infl_rate) - 1.0) * 100.0
    eff_strat_cagr = pre_tax_strat_cagr - annual_drag_pct
    eff_bench_cagr = ((1.0 + bench_cagr / 100.0) / (1.0 + infl_rate) - 1.0) * 100.0 - annual_drag_pct

    r_s = effective_monthly_rate(max(eff_strat_cagr, -99.0))
    r_pre = effective_monthly_rate(max(pre_tax_strat_cagr, -99.0))
    r_b = effective_monthly_rate(max(eff_bench_cagr, -99.0))

    years_arr = list(range(0, horizon_yrs + 1))
    strat_vals, pre_vals, bench_vals = [], [], []
    for y in years_arr:
        m = y * 12
        if m == 0:
            strat_vals.append(float(init_cap))
            pre_vals.append(float(init_cap))
            bench_vals.append(float(init_cap))
        else:
            s_val = init_cap * ((1 + r_s) ** m) + (monthly_add * (((1 + r_s) ** m - 1) / r_s) if abs(r_s) > 1e-9 else monthly_add * m)
            p_val = init_cap * ((1 + r_pre) ** m) + (monthly_add * (((1 + r_pre) ** m - 1) / r_pre) if abs(r_pre) > 1e-9 else monthly_add * m)
            b_val = init_cap * ((1 + r_b) ** m) + (monthly_add * (((1 + r_b) ** m - 1) / r_b) if abs(r_b) > 1e-9 else monthly_add * m)
            strat_vals.append(round(s_val, 2))
            pre_vals.append(round(p_val, 2))
            bench_vals.append(round(b_val, 2))

    rng = np.random.default_rng(42)
    n_sims, n_months = 500, horizon_yrs * 12
    mu_m = np.log1p(max(r_s, -0.99))
    sig_m = raw_robo["vol"] / np.sqrt(12.0)
    paths = np.zeros((n_sims, horizon_yrs + 1))
    paths[:, 0] = init_cap
    cur = np.full(n_sims, float(init_cap))
    for m in range(1, n_months + 1):
        shocks = np.exp(rng.normal(mu_m, sig_m, size=n_sims)) - 1.0
        cur = np.maximum(0.0, cur * (1.0 + shocks) + monthly_add)
        if m % 12 == 0:
            paths[:, m // 12] = cur

    mc_df = pd.DataFrame({
        "投資年數": years_arr,
        "悲觀 (10%)": np.percentile(paths, 10, axis=0),
        "中性 (50%)": np.percentile(paths, 50, axis=0),
        "樂觀 (90%)": np.percentile(paths, 90, axis=0),
    }).set_index("投資年數")

    sim_df = pd.DataFrame({"投資年數": years_arr, "策略複利（稅後）": strat_vals, "基準複利（稅後）": bench_vals}).set_index("投資年數")

    with col_chart:
        st.line_chart(sim_df, height=230)
        contrib_total = float(init_cap) + float(monthly_add) * horizon_yrs * 12
        tax_diff = pre_vals[-1] - strat_vals[-1]
        st.caption(
            f"累計投入本金 ${contrib_total:,.0f}｜期末策略稅前 ${pre_vals[-1]:,.0f} vs 稅後 ${strat_vals[-1]:,.0f}"
            f"（預扣稅拖累約 ${tax_diff:,.0f}｜年化 {annual_drag_pct:.2f}%）。"
        )
        st.line_chart(mc_df, height=230)
        st.caption("蒙地卡羅區間模擬（500 次對數報酬抽樣；僅供情境理解，非保證）")
        k1, k2, k3 = st.columns(3)
        k1.metric("期末悲觀 (10%)", f"${mc_df['悲觀 (10%)'].iloc[-1]:,.0f}", f"NT${mc_df['悲觀 (10%)'].iloc[-1] * usd_twd:,.0f}")
        k2.metric("期末中性 (50%)", f"${mc_df['中性 (50%)'].iloc[-1]:,.0f}", f"NT${mc_df['中性 (50%)'].iloc[-1] * usd_twd:,.0f}")
        k3.metric("期末樂觀 (90%)", f"${mc_df['樂觀 (90%)'].iloc[-1]:,.0f}", f"NT${mc_df['樂觀 (90%)'].iloc[-1] * usd_twd:,.0f}")

        st.download_button(
            "下載蒙地卡羅百分位表 (CSV)",
            mc_df.reset_index().to_csv(index=False).encode("utf-8-sig"),
            file_name="monte_carlo_percentiles.csv",
            mime="text/csv",
        )

        med_final = float(mc_df["中性 (50%)"].iloc[-1])
        p10_final = float(mc_df["悲觀 (10%)"].iloc[-1])
        p90_final = float(mc_df["樂觀 (90%)"].iloc[-1])
        spread_ratio = (p90_final - p10_final) / med_final if med_final > 0 else 0.0
        st.markdown(
            f"**規則式解讀：** {horizon_yrs} 年後悲觀（10%）至樂觀（90%）區間落差約為中位數的 {spread_ratio:.1%}；"
            f"歷史回測波動度 {raw_robo['vol']:.2%}、MDD {raw_robo['mdd']:.2%}，實際結果仍受市場順序與稅務影響。"
        )

    st.divider()
    st.subheader("真實資金規模敏感度（固定手續費與整股限制）")
    st.caption("假設每次再平衡買進 5 檔 ETF，若券商有固定低消（例如每筆 $1 或電匯分攤），小額每月投入會被吃掉較高比例。")
    size_rows = []
    for amt in [500, 1000, 3000, 10000, 100000]:
        pct_fee = amt * 0.0010
        fixed_5_legs = 5.0
        eff_drag = (pct_fee + fixed_5_legs) / amt * 100.0
        size_rows.append({
            "單次投入規模 (USD)": f"${amt:,.0f}",
            "比例成本 (0.10%)": f"${pct_fee:,.2f}",
            "假設 5 腿低消 ($5)": f"${fixed_5_legs:,.2f}",
            "單次成本占本金": f"{eff_drag:.2f}%",
            "整股限制提醒": "需零股／碎股支援，否則現金殘留偏高" if amt < 3000 else "可較貼近目標權重",
        })
    st.dataframe(pd.DataFrame(size_rows), use_container_width=True, hide_index=True)

# ==================== Tab 6: 自訂投資組合 ====================
with tab_custom:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>自行調整五檔資產權重，試算歷史報酬／風險並與 Robo 基準及快照 A/B 對照。</div>', unsafe_allow_html=True)
    st.subheader("自訂投資組合（權重試算與快照對照）")

    pending_w = st.session_state.get("pending_custom_weights")
    if pending_w is not None and len(pending_w) == 5:
        st.session_state["cw_spy"] = pending_w[0]
        st.session_state["cw_vxus"] = pending_w[1]
        st.session_state["cw_ief"] = pending_w[2]
        st.session_state["cw_gld"] = pending_w[3]
        st.session_state["cw_shv"] = pending_w[4]
        st.session_state["pending_custom_weights"] = None

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    if p_col1.button("套用保守範本", use_container_width=True):
        queue_custom_weights([15, 10, 35, 15, 25], "已套用保守範本")
        st.rerun()
    if p_col2.button("套用穩健範本", use_container_width=True):
        queue_custom_weights([35, 15, 25, 10, 15], "已套用穩健範本")
        st.rerun()
    if p_col3.button("套用積極範本", use_container_width=True):
        queue_custom_weights([50, 25, 10, 10, 5], "已套用積極範本")
        st.rerun()
    if p_col4.button("按比例正規化為 100%", use_container_width=True):
        vals = [
            st.session_state.get("cw_spy", 40),
            st.session_state.get("cw_vxus", 20),
            st.session_state.get("cw_ief", 20),
            st.session_state.get("cw_gld", 10),
            st.session_state.get("cw_shv", 10),
        ]
        s_val = sum(vals)
        if s_val > 0:
            scaled = [int(round(v * 100.0 / s_val)) for v in vals]
            scaled[0] += 100 - sum(scaled)
            queue_custom_weights(scaled, "已按比例正規化為 100%")
            st.rerun()

    col_w1, col_w2, col_w3, col_w4, col_w5 = st.columns(5)
    w_spy = col_w1.slider("SPY 股票 (%)", 0, 100, 40, 5, key="cw_spy")
    w_vxus = col_w2.slider("VXUS 國際股 (%)", 0, 100, 20, 5, key="cw_vxus")
    w_ief = col_w3.slider("IEF 美國公債 (%)", 0, 100, 20, 5, key="cw_ief")
    w_gld = col_w4.slider("GLD 黃金 (%)", 0, 100, 10, 5, key="cw_gld")
    w_shv = col_w5.slider("SHV 短債 (%)", 0, 100, 10, 5, key="cw_shv")

    total_w = w_spy + w_vxus + w_ief + w_gld + w_shv
    if total_w != 100:
        diff = 100 - total_w
        st.error(f"配置總計為 {total_w}%（差額 {diff:+d}%）。")
        new_shv = max(0, min(100, w_shv + diff))
        if st.button(f"將差額補至 SHV（改為 {new_shv}%）"):
            queue_custom_weights([w_spy, w_vxus, w_ief, w_gld, new_shv], f"已調整 SHV 為 {new_shv}%")
            st.rerun()
    else:
        st.success("配置總計 100%，比例正確。")
        cur_weights = [w_spy, w_vxus, w_ief, w_gld, w_shv]
        m_custom = calc_custom_weights_metrics(cur_weights)
        st.caption(
            "已採用 `asset_returns.csv` 歷史日報酬加權回測計算（非共變數最佳化）。"
            if m_custom["exact"]
            else "未偵測到 `asset_returns.csv`，目前以基準報酬與波動度作簡化近似試算。"
        )

        d_cagr = clean_zero((m_custom["cagr"] - raw_robo["cagr"]) * 100.0)
        d_vol = clean_zero((m_custom["vol"] - raw_robo["vol"]) * 100.0)
        d_sh = clean_zero(m_custom["sharpe"] - raw_robo["sharpe"])
        d_mdd = clean_zero((m_custom["mdd"] - raw_robo["mdd"]) * 100.0)

        m_a, m_b, m_c, m_d = st.columns(4)
        m_a.metric("年化報酬 (CAGR)", f"{m_custom['cagr']:.2%}", f"{d_cagr:+.2f}% vs Robo")
        m_b.metric("年化波動度", f"{m_custom['vol']:.2%}", f"{d_vol:+.2f}% vs Robo")
        m_c.metric("夏普比率", f"{m_custom['sharpe']:.2f}", f"{d_sh:+.2f} vs Robo")
        m_d.metric("最大回撤 (MDD)", f"{m_custom['mdd']:.2%}", f"{d_mdd:+.2f}% vs Robo")

        s_col1, s_col2, s_col3, s_col4, s_col5 = st.columns(5)
        if s_col1.button("存為快照 A", use_container_width=True):
            st.session_state["custom_snapshots"]["A"] = cur_weights
            st.toast("已存為快照 A")
            st.rerun()
        if s_col2.button("存為快照 B", use_container_width=True):
            st.session_state["custom_snapshots"]["B"] = cur_weights
            st.toast("已存為快照 B")
            st.rerun()
        if s_col3.button("載入快照 A", disabled="A" not in st.session_state["custom_snapshots"], use_container_width=True):
            queue_custom_weights(st.session_state["custom_snapshots"]["A"], "已載入快照 A")
            st.rerun()
        if s_col4.button("載入快照 B", disabled="B" not in st.session_state["custom_snapshots"], use_container_width=True):
            queue_custom_weights(st.session_state["custom_snapshots"]["B"], "已載入快照 B")
            st.rerun()
        if s_col5.button("清除快照", disabled=not st.session_state["custom_snapshots"], use_container_width=True):
            st.session_state["custom_snapshots"] = {}
            st.toast("已清除所有快照")
            st.rerun()

        if st.session_state["custom_snapshots"]:
            snap_rows = []
            for label, w_list in st.session_state["custom_snapshots"].items():
                ms = calc_custom_weights_metrics(w_list)
                snap_rows.append({
                    "快照": label,
                    "SPY/VXUS/IEF/GLD/SHV": "/".join(map(str, w_list)),
                    "CAGR": f"{ms['cagr']:.2%}",
                    "波動度": f"{ms['vol']:.2%}",
                    "夏普": f"{ms['sharpe']:.2f}",
                    "MDD": f"{ms['mdd']:.2%}",
                })
            st.dataframe(pd.DataFrame(snap_rows), use_container_width=True, hide_index=True)

# ==================== Tab 7: 稽核、合規與報告 ====================
with tab_audit:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>查看方法論與合規邊界、商業產品定位對照、匯出報告，並稽核逐筆交易與成本。</div>', unsafe_allow_html=True)
    st.subheader("商業產品正面對照（定位說明）")
    bench_prod_df = pd.DataFrame([
        {
            "維度": "核心機制",
            "Betterment（海外商用）": "風險分型目標配置 + 自動再平衡／稅損收割",
            "阿爾發投顧（台灣商用）": "目標導向配置 + 定期再平衡與在地化服務",
            "本專案（IVP + 120MA）": "逆波動率加權 + 120 日均線濾網 + SHV 30% 上限",
        },
        {
            "維度": "收費與透明度",
            "Betterment（海外商用）": "年費制（依方案約 0.25% 起）",
            "阿爾發投顧（台灣商用）": "平台／顧問費制（依合約揭露）",
            "本專案（IVP + 120MA）": "回測模擬手續費＋滑價各 0.05%，逐筆可稽核",
        },
        {
            "維度": "主要限制",
            "Betterment（海外商用）": "跨境稅務與法規門檻",
            "阿爾發投顧（台灣商用）": "策略規則較封閉、自訂彈性有限",
            "本專案（IVP + 120MA）": "趨勢濾網換手較高，尚無實盤與投顧牌照",
        },
    ])
    st.dataframe(bench_prod_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("方法論、假設與客戶保護")
    wf_note = (
        "已載入滾動 Walk-Forward 輸出表並於回測分頁呈現。"
        if has_walk_forward
        else "目前僅提供單一切分點（2017–2021 vs 2022–2026）對照，尚未納入滾動 Walk-Forward 驗證輸出。"
    )
    ml_note = (
        "已載入離線 `ml_regime_overlay.csv`，可於回測分頁疊加 `Robo_ML_Regime` 對照。"
        if has_ml_overlay
        else "未偵測到離線 `ml_regime_overlay.csv`；目前維持純規則式 IVP + 120MA。"
    )
    st.markdown(
        f"- **價格資料：** 採用 `yfinance` 提供之還原股息與分割後的調整後收盤價（Adjusted Close），回測區間截至 `{DATA_CUTOFF}`。\n"
        "- **年化口徑：** 績效指標統一採交易日曆年化（252 天，CAGR 5.44%）；若以日曆年／起訖日反推約 5.41% 為不同年化口徑。\n"
        "- **執行時點：** 訊號依當日收盤價計算、次一交易日執行（`signal_date < exec_date`），避免前視偏誤。\n"
        "- **再平衡門檻：** 依設定之偏離門檻（`±5%`，含等號）檢視是否調整，控制換手率。\n"
        "- **現金部位：** 短債／現金部位以 `SHV` 代理，未另外疊加外部活存利率。\n"
        "- **交易成本與稅務：** 手續費與滑價各設 `0.05%`（交易稽核總額已含滑價）；模擬器提供簡化股息預扣稅與 USD/TWD 換算估算，非實際個人稅務結果。\n"
        f"- **驗證範圍：** {wf_note}\n"
        f"- **ML 擴充狀態：** {ml_note}"
    )

    st.divider()
    st.subheader("客戶保護與系統邊界聲明")
    st.markdown(
        "- **風險與適合度前置：** 進入系統後先引導 10 題風險評估並標註「適合誰／不適合誰」，降低誤用風險。\n"
        "- **成本與不利結果透明揭露：** 公開交易成本（含滑價）、樣本外表現、拆解分析與同波動度基準對照，不隱藏弱勢區間。\n"
        "- **防過度交易與二次確認：** 採用 `±5%` 再平衡門檻（含等號）控制換手；模擬委託清單需勾選確認才可產生，且**不連線任何真實券商**。\n"
        "- **資安與法規限制：** 本 Demo 不蒐集姓名、身分證字號或券商帳號密碼；尚未通過實務投顧／券商法規認證，僅供課程研究與展示，非投資建議。"
    )

    rcp = st.session_state.get("dry_run_receipt")
    rcp_line = (
        f"{rcp['order_id']}（{rcp['profile']}，${rcp['amount_usd']:,.0f}，預估成本 ${rcp['est_cost_usd']:,.2f}）"
        if rcp
        else "尚未產生"
    )
    report_md = (
        f"# 跨資產動態風險理財機器人 — 報告摘要（{APP_VERSION}）\n\n"
        f"- 資料截至：{DATA_CUTOFF}\n"
        f"- 目前風險分型：{st.session_state.get('risk_profile') or '未完成（預設穩健型）'}\n"
        f"- Dry-run 模擬單：{rcp_line}\n"
        f"- Robo_IVP_Trend：期末淨值 ${raw_robo['final']:,.2f}｜CAGR {raw_robo['cagr']:.2%}（252日年化）｜波動度 {raw_robo['vol']:.2%}｜夏普 {raw_robo['sharpe']:.2f}｜MDD {raw_robo['mdd']:.2%}\n"
        f"- Fixed_60_40：期末淨值 ${raw_6040['final']:,.2f}｜CAGR {raw_6040['cagr']:.2%}｜波動度 {raw_6040['vol']:.2%}｜夏普 {raw_6040['sharpe']:.2f}｜MDD {raw_6040['mdd']:.2%}\n"
        f"- SPY_Buy_Hold：期末淨值 ${raw_spy['final']:,.2f}｜CAGR {raw_spy['cagr']:.2%}｜波動度 {raw_spy['vol']:.2%}｜夏普 {raw_spy['sharpe']:.2f}｜MDD {raw_spy['mdd']:.2%}\n"
    )
    report_json = json.dumps(
        {
            "version": APP_VERSION,
            "data_cutoff": DATA_CUTOFF,
            "risk_profile": st.session_state.get("risk_profile") or "穩健型（預設）",
            "dry_run_receipt": rcp,
            "config": clean_cfg,
            "metrics": {
                "Robo_IVP_Trend": raw_robo,
                "Fixed_60_40": raw_6040,
                "SPY_Buy_Hold": raw_spy,
            },
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    ex1, ex2 = st.columns(2)
    ex1.download_button(
        "下載簡報與報告摘要包 (Markdown)",
        report_md.encode("utf-8"),
        file_name="robo_advisor_summary.md",
        mime="text/markdown",
        use_container_width=True,
    )
    ex2.download_button(
        "下載參數與績效快照 (JSON)",
        report_json.encode("utf-8"),
        file_name="robo_advisor_snapshot.json",
        mime="application/json",
        use_container_width=True,
    )

    with st.expander(f"交易紀錄稽核（Trades Audit｜Robo 成本總計 ${total_robo_fee:,.0f}）", expanded=True):
        src = st.radio(
            "選擇策略交易明細",
            [f"Robo_IVP_Trend ({len(trades_df):,} 筆)", f"Fixed_60_40 ({len(fixed_trades_df):,} 筆)"],
            horizontal=True,
        )
        t_df = trades_df.copy() if "Robo" in src else fixed_trades_df.copy()
        t_df["_exec_dt"] = pd.to_datetime(t_df["exec_date"], errors="coerce")

        q_side = st.radio("快捷方向篩選", ["全部", "僅 BUY", "僅 SELL"], horizontal=True)
        col_a, col_b, col_c = st.columns(3)
        tickers_avail = sorted(t_df["ticker"].unique().tolist())
        sel_tickers = col_a.multiselect("篩選標的", tickers_avail, default=tickers_avail)
        default_sides = ["BUY", "SELL"] if q_side == "全部" else (["BUY"] if q_side == "僅 BUY" else ["SELL"])
        sel_side = col_b.multiselect("篩選買賣方向", ["BUY", "SELL"], default=default_sides)
        years_avail = sorted(t_df["exec_date"].astype(str).str[:4].unique().tolist())
        sel_years = col_c.multiselect("篩選年份", years_avail, default=years_avail)

        valid_dts = t_df["_exec_dt"].dropna()
        d_min = valid_dts.min().date() if not valid_dts.empty else date(2017, 1, 1)
        d_max = valid_dts.max().date() if not valid_dts.empty else date(2026, 11, 23)
        if d_max < d_min:
            d_max = d_min
        date_bounds = st.date_input("起訖日期篩選", value=(d_min, d_max), min_value=d_min, max_value=d_max)
        st.caption(
            f"日期說明：預設迄日為交易紀錄最後交易日（{d_max.isoformat()}），"
            f"與淨值資料截至日（{DATA_CUTOFF}）差約一週屬正常現象（最後一週未觸發再平衡）。"
        )
        reason_kw = st.text_input("搜尋交易原因關鍵字（選填）", "")

        filtered = t_df[
            t_df["ticker"].isin(sel_tickers)
            & t_df["side"].isin(sel_side)
            & t_df["exec_date"].astype(str).str[:4].isin(sel_years)
        ]
        if isinstance(date_bounds, (tuple, list)) and len(date_bounds) == 2:
            ds, de = date_bounds
            filtered = filtered[
                (filtered["_exec_dt"] >= pd.Timestamp(ds)) & (filtered["_exec_dt"] <= pd.Timestamp(de))
            ]
        if reason_kw.strip():
            filtered = filtered[filtered["reason"].astype(str).str.contains(reason_kw.strip(), case=False, na=False)]

        filtered_out = filtered.drop(columns=["_exec_dt"], errors="ignore")
        fee_sum = float(filtered_out["fee_tax"].sum()) if "fee_tax" in filtered_out.columns else 0.0
        st.write(
            f"目前顯示：**{len(filtered_out):,}** 筆交易 ｜ "
            f"區間交易成本（手續費＋滑價）總計：**${fee_sum:,.0f}**"
        )
        st.caption("成本口徑說明：`fee_tax` 欄位為手續費（0.05%）與滑價（0.05%）合計估算，已包含滑價。")
        st.dataframe(filtered_out, use_container_width=True, hide_index=True, height=400)
        st.download_button(
            "下載篩選後的交易紀錄 CSV",
            filtered_out.to_csv(index=False).encode("utf-8-sig"),
            file_name="filtered_trades.csv",
            mime="text/csv",
        )

    with st.expander("執行參數快照（已過濾本機路徑、快取與隨機種子）", expanded=False):
        view_mode = st.radio("檢視方式", ["JSON 結構", "表格摘要"], horizontal=True)
        if view_mode == "JSON 結構":
            st.json(clean_cfg)
        else:
            cfg_rows = [{"參數名稱": k, "設定值": str(v)} for k, v in clean_cfg.items()]
            st.dataframe(pd.DataFrame(cfg_rows), use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "風險揭露：過去績效不代表未來表現；回測與簡化估算未涵蓋所有個人稅務與匯率因素；"
    "本頁僅供課程研究與策略邏輯展示，非投資建議。"
)
