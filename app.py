from __future__ import annotations

from datetime import date, datetime
import json
from pathlib import Path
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

APP_VERSION = "v3.5-full-preserved"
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
}

st.set_page_config(
    page_title="跨資產智能投資顧問｜Robo-Advisor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp { background: #F4F7FB; color: #0F172A; }
    .block-container { padding-top: 1.25rem; padding-bottom: 2.6rem; max-width: 1380px; }
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 55%, #0369A1 100%);
        color: #FFFFFF; padding: 1.45rem 1.8rem; border-radius: 18px;
        margin-bottom: 1rem; box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; flex-wrap: wrap; }
    .hero-banner h1 { margin: 0 0 0.35rem 0; font-size: 1.72rem; font-weight: 700; letter-spacing: -0.02em; color: #FFFFFF; }
    .hero-banner p { margin: 0; font-size: 0.93rem; color: rgba(255, 255, 255, 0.88); }
    .status-pill {
        display: inline-block; padding: 0.24rem 0.72rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.22); color: #FFFFFF;
        margin-right: 0.45rem; margin-top: 0.6rem;
    }
    .tab-purpose {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #1D4ED8;
        padding: 0.65rem 0.95rem; border-radius: 10px; color: #334155;
        font-size: 0.91rem; margin-bottom: 1rem; box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .formula-box {
        background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 12px;
        padding: 0.8rem 1rem; font-size: 0.88rem; color: #1E293B; margin-top: 0.5rem;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: 0.9rem 1.1rem; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] > div { font-weight: 600; color: #475569; }
    div[data-testid="stMetricValue"] > div { font-size: clamp(1.18rem, 1.45vw, 1.52rem); color: #0F172A; }
    .kpi-sub { margin-top: -0.45rem; margin-bottom: 0.8rem; font-size: 0.77rem; color: #64748B; text-align: center; }
    div[data-baseweb="tab-list"] { gap: 0.35rem; background: #E2E8F0; padding: 0.3rem; border-radius: 12px; margin-bottom: 0.85rem; }
    button[data-baseweb="tab"] { border-radius: 9px; padding: 0.52rem 0.9rem; font-weight: 600; color: #334155; border: none; }
    button[data-baseweb="tab"][aria-selected="true"] { background: #FFFFFF; color: #1D4ED8; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08); }
    </style>
    """,
    unsafe_allow_html=True,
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
        "ml_regime_overlay.csv",
        "iteration_roadmap.csv",
    ]
    paths = {name: find_file(name) for name in optional_names}
    status = {name: (p is not None) for name, p in paths.items()}

    nav_df = pd.read_csv(nav_path, index_col=0, parse_dates=True).sort_index()
    weights_df = pd.read_csv(paths["weights_history.csv"], index_col=0, parse_dates=True).sort_index() if paths["weights_history.csv"] else None
    wf_nav_df = pd.read_csv(paths["walk_forward_nav.csv"], index_col=0, parse_dates=True).sort_index() if paths["walk_forward_nav.csv"] else None
    asset_ret_df = pd.read_csv(paths["asset_returns.csv"], index_col=0, parse_dates=True).sort_index() if paths["asset_returns.csv"] else None
    ml_overlay_df = pd.read_csv(paths["ml_regime_overlay.csv"], index_col=0, parse_dates=True).sort_index() if paths["ml_regime_overlay.csv"] else None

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
        "wf_summary_df": pd.read_csv(paths["walk_forward_summary.csv"]) if paths["walk_forward_summary.csv"] else None,
        "wf_nav_df": wf_nav_df,
        "asset_ret_df": asset_ret_df,
        "ml_overlay_df": ml_overlay_df,
        "roadmap_df": pd.read_csv(paths["iteration_roadmap.csv"]) if paths["iteration_roadmap.csv"] else None,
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
roadmap_df = artifacts["roadmap_df"]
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
            if isinstance(v, str) and (v.startswith("/Users/") or v.startswith("/mount/") or ".yf_cache" in v or "outputs/" in v):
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
    recovered = s.loc[trough_date:][s.loc[trough_date:] >= peak_before_trough]
    if not recovered.empty:
        months = round((recovered.index[0] - trough_date).days / 30.4375, 1)
        return months, f"{months:.1f} 個月"
    return None, "未完全修復"


def calc_metrics_raw(s: pd.Series) -> dict:
    s = s.dropna()
    if len(s) < 2:
        return {"final": float(s.iloc[-1]) if len(s) == 1 else 0.0, "cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "mdd": 0.0, "calmar": 0.0, "recovery_months": None, "recovery_text": "資料不足", "worst_yr": 0.0, "best_yr": 0.0, "worst_3y": 0.0}
    dr = s.pct_change().dropna()
    yrs = max(len(s) / 252.0, 1e-6)
    base, final = float(s.iloc[0]), float(s.iloc[-1])
    cagr = (final / base) ** (1.0 / yrs) - 1.0 if base > 0 else 0.0
    vol = float(dr.std() * (252.0 ** 0.5)) if len(dr) > 1 else 0.0
    sharpe = float((dr.mean() * 252.0) / vol) if vol > 0 else 0.0
    mdd = float((s / s.cummax() - 1.0).min())
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0
    rec_num, rec_text = calc_recovery_months(s)
    annual_ret = s.resample("YE").last().pct_change().dropna()
    roll_3y = (s.resample("ME").last().pct_change(36)).dropna()
    return {
        "final": final, "cagr": float(cagr), "vol": vol, "sharpe": sharpe, "mdd": mdd, "calmar": calmar,
        "recovery_months": rec_num, "recovery_text": rec_text,
        "worst_yr": float(annual_ret.min()) if not annual_ret.empty else 0.0,
        "best_yr": float(annual_ret.max()) if not annual_ret.empty else 0.0,
        "worst_3y": float(roll_3y.min()) if not roll_3y.empty else 0.0,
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
    aligned = pd.DataFrame({"t": target_s.dropna(), "b": bench_s.dropna()}).dropna()
    if len(aligned) < 2:
        return bench_s.dropna()
    dr_t, dr_b = aligned["t"].pct_change().dropna(), aligned["b"].pct_change().dropna()
    scale = (dr_t.std() / dr_b.std()) if dr_b.std() > 0 else 1.0
    nav = (1.0 + dr_b * scale).cumprod() * float(aligned["b"].iloc[0])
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
    idx = {"保守型": 0, "穩健型": 2, "積極型": 3}[profile]
    for i in range(1, len(QUESTIONS) + 1):
        st.session_state[f"quiz_q_{i}"] = QUESTIONS[i - 1][1][idx]
    set_profile_state(profile, {"保守型": 15, "穩健型": 25, "積極型": 36}[profile], True)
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


def render_allocation_chart(weight_dict: dict, title: str, style: str = "bar"):
    labels = [TICKER_NAMES.get(k, k) for k in weight_dict.keys()]
    values = list(weight_dict.values())
    colors = [ASSET_COLORS.get(k, "#1D4ED8") for k in weight_dict.keys()]
    if not HAS_PLOTLY:
        st.bar_chart(pd.Series(values, index=labels, name="權重 (%)"))
        return
    if style == "donut":
        fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.62, marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)), textinfo="percent", hovertemplate="%{label}<br>權重：%{value}%<extra></extra>")])
        fig.update_layout(title=dict(text=title, x=0.5, font=dict(size=14, color="#0F172A")), height=275, margin=dict(l=8, r=8, t=38, b=8), showlegend=True, legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5), paper_bgcolor="rgba(0,0,0,0)")
    else:
        fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color=colors, text=[f"{v}%" for v in values], textposition="outside")])
        fig.update_layout(title=dict(text=title, x=0.5, font=dict(size=14, color="#0F172A")), height=275, yaxis=dict(title="權重 (%)", range=[0, 60]), margin=dict(l=12, r=12, t=38, b=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, use_container_width=True)


def render_annual_returns_chart(df: pd.DataFrame, label_map: dict):
    yr_ends = df.resample("YE").last().dropna(how="all")
    if len(yr_ends) < 2:
        return
    annual = yr_ends.pct_change().dropna(how="all") * 100.0
    annual.index = ["2026 (至11月底)" if ts.year == 2026 else str(ts.year) for ts in annual.index]
    if not HAS_PLOTLY:
        st.bar_chart(annual, height=300)
        return
    palette = {"Robo_IVP_Trend": "#1D4ED8", "Fixed_60_40": "#0D9488", "SPY_Buy_Hold": "#D97706", "Robo_ML_Regime": "#7C3AED"}
    fig = go.Figure()
    for col in annual.columns:
        fig.add_trace(go.Bar(x=annual.index, y=annual[col], name=label_map.get(col, col), marker_color=palette.get(col), text=[f"{v:+.2f}%" if lbl.startswith("2026") else f"{v:+.1f}%" for lbl, v in zip(annual.index, annual[col])], textposition="outside"))
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="#64748B")
    fig.update_layout(barmode="group", height=320, margin=dict(l=12, r=12, t=24, b=12), yaxis_title="年度報酬 (%)", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, use_container_width=True)


def render_plotly_perf(df: pd.DataFrame, mode: str, label_map: dict):
    fig = go.Figure()
    palette = {"Robo_IVP_Trend": "#1D4ED8", "Fixed_60_40": "#0D9488", "SPY_Buy_Hold": "#D97706", "Robo_ML_Regime": "#7C3AED"}
    y_title = "帳戶淨值 (USD)"
    for col in df.columns:
        s = df[col].dropna()
        if s.empty:
            continue
        if mode == "回撤幅度 (%)":
            y_vals, y_title = (s / s.cummax() - 1.0) * 100.0, "回撤幅度 (%)"
        elif mode == "起點歸一化 (=100)":
            y_vals, y_title = (s / s.iloc[0]) * 100.0, "區間指數（起日 = 100）"
        else:
            y_vals, y_title = s, "帳戶淨值 (USD)"
        fig.add_trace(go.Scatter(x=s.index, y=y_vals, mode="lines", name=label_map.get(col, col), line=dict(width=2.8 if col == "Robo_IVP_Trend" else 1.8, dash="dash" if col == "Robo_ML_Regime" else "solid", color=palette.get(col)), fill="tozeroy" if mode == "回撤幅度 (%)" and col == "Robo_IVP_Trend" else None))
    for start_d, end_d, fill_c, txt in [
        ("2020-02-19", "2020-04-30", "rgba(239, 68, 68, 0.10)", "2020 疫情"),
        ("2022-01-03", "2022-10-31", "rgba(245, 158, 11, 0.10)", "2022 升息"),
    ]:
        if df.index.min() <= pd.Timestamp(end_d) and df.index.max() >= pd.Timestamp(start_d):
            fig.add_vrect(x0=start_d, x1=end_d, fillcolor=fill_c, layer="below", line_width=0, annotation_text=txt, annotation_position="top left")
    fig.update_layout(height=400, hovermode="x unified", margin=dict(l=12, r=12, t=28, b=12), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), yaxis_title=y_title, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, use_container_width=True)


def render_plotly_weights(w_df: pd.DataFrame):
    w_df = w_df.copy()
    if "SHV" not in w_df.columns:
        w_df["SHV"] = (100.0 - w_df.sum(axis=1)).clip(lower=0.0)
    fig = go.Figure()
    for col in w_df.columns:
        fig.add_trace(go.Scatter(x=w_df.index, y=w_df[col], mode="lines", name=col, stackgroup="one"))
    fig.update_layout(height=310, hovermode="x unified", margin=dict(l=12, r=12, t=20, b=12), yaxis=dict(title="權重 (%)", range=[0, 100]), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, use_container_width=True)


def build_roadmap_table(roadmap: pd.DataFrame | None, base_cost_fallback: float) -> pd.DataFrame:
    if roadmap is not None and not roadmap.empty:
        base = roadmap.iloc[0]
        p_pct = lambda x: float(str(x).replace("%", ""))
        b_cagr, b_mdd, b_sh, b_oos, b_wf = p_pct(base["net_cagr"]), p_pct(base["max_dd"]), float(base["sharpe"]), float(base["oos_sharpe"]), p_pct(base["wf_8win_pass"])
        out = []
        for i, r in roadmap.iterrows():
            cagr, mdd, sh, oos, wf = p_pct(r["net_cagr"]), p_pct(r["max_dd"]), float(r["sharpe"]), float(r["oos_sharpe"]), p_pct(r["wf_8win_pass"])
            c1, c2, c3, c4 = (cagr > b_cagr) or (sh > b_sh), mdd >= (b_mdd - 1.0), oos >= b_oos, wf >= b_wf
            ok = c1 and c2 and c3 and c4
            if i == 0:
                verdict = "主線錨點"
            elif "Ablation" in str(r["candidate"]):
                verdict = "拆解對照（不直接升主線）"
            elif ok:
                verdict = "四項全過 → 建議採用"
            else:
                fails = [k for k, cond in [("淨報酬/夏普", c1), ("回撤", c2), ("OOS", c3), ("WF", c4)] if not cond]
                verdict = f"未過關（缺：{','.join(fails)}）"
            out.append({
                "候選方案": r["candidate"], "交易筆數": int(r["trades_count"]), "年化換手": r["ann_turnover"],
                "累計成本": f"${float(r['total_cost_usd']):,.0f}", "淨 CAGR": r["net_cagr"], "MDD": r["max_dd"],
                "夏普": r["sharpe"], "OOS 夏普": r["oos_sharpe"], "WF 8窗": r["wf_8win_pass"],
                "四項全過": "—" if i == 0 else ("✅" if ok else "❌"), "判定": verdict,
            })
        return pd.DataFrame(out)
    return pd.DataFrame([{"候選方案": "Baseline v3.3", "交易筆數": "待匯入", "年化換手": "待匯入", "累計成本": f"${base_cost_fallback:,.0f}", "淨 CAGR": "—", "MDD": "—", "夏普": "—", "OOS 夏普": "—", "WF 8窗": "—", "四項全過": "—", "判定": "請放入 iteration_roadmap.csv"}])


clean_cfg = sanitize_config(cfg)
for i, (_, opts, default_idx) in enumerate(QUESTIONS, start=1):
    if f"quiz_q_{i}" not in st.session_state:
        st.session_state[f"quiz_q_{i}"] = opts[default_idx]
st.session_state.setdefault("risk_profile", None)
st.session_state.setdefault("risk_score", None)
st.session_state.setdefault("quiz_preset_used", False)
st.session_state.setdefault("show_quiz_tip", False)
st.session_state.setdefault("dry_run_receipt", None)
st.session_state.setdefault("custom_snapshots", {})
st.session_state.setdefault("pending_custom_weights", None)
st.session_state.setdefault("pending_drift_weights", None)
st.session_state.setdefault("alloc_chart_style", "bar")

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

with st.sidebar:
    st.header("策略設定與可重現性")
    st.caption(f"版本：{APP_VERSION} ｜ 資料截至：{DATA_CUTOFF}")
    st.write(f"**標的池：** {', '.join(clean_cfg.get('tickers', []))}")
    st.write(f"**回測起日：** `{clean_cfg.get('backtest_start', '')}`")
    st.write(f"**初始本金：** `${float(clean_cfg.get('initial_capital', 100000)):,.0f}`")
    st.write(f"**波動度窗期：** `{clean_cfg.get('vol_window', 60)}` 日")
    st.write(f"**均線濾網：** `{clean_cfg.get('ma_window', 120)}` 日（跌破減半轉 SHV）")
    st.write(f"**SHV 上限：** `{float(clean_cfg.get('max_shv_weight', 0.30)):.0%}`")
    st.write(f"**再平衡門檻：** `±{float(clean_cfg.get('drift_threshold', 0.05)):.0%}`（含等號）")
    st.write(f"**手續費 / 滑價：** 各 `{float(clean_cfg.get('fee_rate', 0.0005)):.2%}`")
    if st.button("清除快取並重新載入資料", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.link_button("查看 GitHub 原始碼", REPO_URL, use_container_width=True)

raw_robo = calc_metrics_raw(nav_df["Robo_IVP_Trend"])
raw_6040 = calc_metrics_raw(nav_df["Fixed_60_40"])
raw_spy = calc_metrics_raw(nav_df["SPY_Buy_Hold"])
vm_6040 = calc_metrics_raw(vol_match_series(nav_df["Robo_IVP_Trend"], nav_df["Fixed_60_40"]))
vm_spy = calc_metrics_raw(vol_match_series(nav_df["Robo_IVP_Trend"], nav_df["SPY_Buy_Hold"]))
total_robo_fee = float(trades_df["fee_tax"].sum()) if "fee_tax" in trades_df.columns else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Robo 期末淨值", f"${raw_robo['final']:,.2f}")
c1.markdown('<div class="kpi-sub">截至 2026-11-30</div>', unsafe_allow_html=True)
c2.metric("夏普比率", f"{raw_robo['sharpe']:.2f}")
c2.markdown(f'<div class="kpi-sub">CAGR {raw_robo["cagr"]:.2%}</div>', unsafe_allow_html=True)
c3.metric("最大回撤 (MDD)", f"{raw_robo['mdd']:.2%}")
c3.markdown('<div class="kpi-sub">抗跌優先</div>', unsafe_allow_html=True)
c4.metric("MDD 修復時間", raw_robo["recovery_text"])
c4.markdown('<div class="kpi-sub">谷底回前高</div>', unsafe_allow_html=True)
c5.metric("總交易筆數", f"{len(trades_df):,} 筆")
c5.markdown(f'<div class="kpi-sub">成本 ${total_robo_fee:,.0f}</div>', unsafe_allow_html=True)

with st.container(border=True):
    col_sum, col_chart, col_cta = st.columns([2.7, 1.8, 1.15], gap="medium")
    with col_sum:
        st.markdown(
            f"**帳戶策略摘要：** 同波動度縮放基準下 Robo 波動度 **{raw_robo['vol']:.2%}**、CAGR **{raw_robo['cagr']:.2%}**、夏普 **{raw_robo['sharpe']:.2f}**。\n"
            "- **適合誰：** 重視回撤控管、能接受報酬低於大盤、希望降低震盪期間情緒干擾的投資人。\n"
            "- **不適合誰：** 追求極大化長期總報酬、且能承受 -25% 以上最大回撤的投資人。"
        )
    with col_chart:
        st.radio("配置圖表", ["bar", "donut"], format_func=lambda x: "比例長條圖（0–60%）" if x == "bar" else "甜甜圈圖", horizontal=True, key="alloc_chart_style")
        render_allocation_chart(REC_MAP[active_profile], f"目標配置：{active_profile}", style=st.session_state["alloc_chart_style"])
    with col_cta:
        st.info("完成 10 題風險評估，更新您的個人化配置。")
        if st.button("開始投資評估", use_container_width=True):
            st.session_state["show_quiz_tip"] = True
        if st.session_state["show_quiz_tip"]:
            st.caption("請點選下方「風險評估」分頁作答。")

tab_quiz, tab_rec, tab_perf, tab_stress, tab_sim, tab_custom, tab_audit = st.tabs([
    "風險評估", "配置、再平衡與下單", "回測績效與年度表現",
    "壓力區間與拆解", "複利與蒙地卡羅", "自訂投資組合", "稽核、合規與報告",
])

with tab_quiz:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>透過 10 題風險問卷計算客戶承受度並對應目標配置。</div>', unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("保守型示範", use_container_width=True): apply_quiz_preset("保守型"); st.rerun()
    if b2.button("穩健型示範", use_container_width=True): apply_quiz_preset("穩健型"); st.rerun()
    if b3.button("積極型示範", use_container_width=True): apply_quiz_preset("積極型"); st.rerun()
    if b4.button("重設預設值", use_container_width=True): reset_quiz_defaults(); st.rerun()
    live_score = sum(opts.index(st.session_state[f"quiz_q_{i}"]) + 1 for i, (_, opts, _) in enumerate(QUESTIONS, start=1))
    st.progress(live_score / 40.0, text=f"即時試算：{live_score} / 40 分")
    q_l, q_r = st.columns(2, gap="large")
    with q_l:
        for i in range(1, 6): st.radio(QUESTIONS[i - 1][0], QUESTIONS[i - 1][1], key=f"quiz_q_{i}")
    with q_r:
        for i in range(6, 11): st.radio(QUESTIONS[i - 1][0], QUESTIONS[i - 1][1], key=f"quiz_q_{i}")
    if st.button("完成風險評估並更新配置", type="primary"):
        p = "保守型" if live_score <= 19 else ("穩健型" if live_score <= 30 else "積極型")
        set_profile_state(p, live_score, False); st.rerun()

with tab_rec:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>檢視目標配置、±5%（含等號）偏離監控與模擬下單。</div>', unsafe_allow_html=True)
    rec_w = REC_MAP[active_profile]
    drift_thresh = float(clean_cfg.get("drift_threshold", 0.05)) * 100.0
    st.dataframe(pd.DataFrame([{"標的": k, "名稱": TICKER_NAMES[k], "目標權重 (%)": v} for k, v in rec_w.items()]), use_container_width=True, hide_index=True)
    acct_val = st.number_input("目前帳戶總市值 (USD)", 1000, 10000000, 100000, 5000)
    d_cols = st.columns(5)
    cur_pcts = {t: c.number_input(f"{t} 目前 (%)", 0, 100, int(rec_w[t]), 1, key=f"d_{t}") for c, t in zip(d_cols, ["SPY", "VXUS", "IEF", "GLD", "SHV"])}
    if sum(cur_pcts.values()) == 100:
        rows = [{"標的": t, "目標": f"{rec_w[t]}%", "目前": f"{cur_pcts[t]}%", "偏離": f"{cur_pcts[t]-rec_w[t]:+.1f}%", "觸發": "是" if abs(cur_pcts[t]-rec_w[t]) >= drift_thresh else "否"} for t in rec_w]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab_perf:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>淨值、回撤、年度報酬、權重堆疊（0–100%）與樣本內外切分。</div>', unsafe_allow_html=True)
    all_strats = ["Robo_IVP_Trend", "Fixed_60_40", "SPY_Buy_Hold"] + (["Robo_ML_Regime"] if has_ml_overlay and "Robo_ML_Regime" in ml_overlay_df.columns else [])
    combined_nav = nav_df.join(ml_overlay_df[["Robo_ML_Regime"]], how="left") if has_ml_overlay and "Robo_ML_Regime" in ml_overlay_df.columns else nav_df
    sel_strats = st.multiselect("策略", all_strats, default=all_strats)
    mode = st.radio("圖表模式", ["淨值曲線", "起點歸一化 (=100)", "回撤幅度 (%)"], horizontal=True)
    if sel_strats:
        render_plotly_perf(combined_nav[sel_strats], mode, {"Robo_IVP_Trend": "Robo_IVP_Trend", "Fixed_60_40": "Fixed_60_40", "SPY_Buy_Hold": "SPY_Buy_Hold", "Robo_ML_Regime": "Robo_ML_Regime"})
        render_annual_returns_chart(combined_nav[sel_strats], {"Robo_IVP_Trend": "Robo_IVP_Trend", "Fixed_60_40": "Fixed_60_40", "SPY_Buy_Hold": "SPY_Buy_Hold", "Robo_ML_Regime": "Robo_ML_Regime"})
    if weights_df is not None and not weights_df.empty:
        st.subheader("五檔資產權重變化（堆疊面積圖，0–100%）")
        render_plotly_weights(weights_df.resample("ME").last().fillna(0.0) * 100.0)

with tab_stress:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>策略迭代對照表（含筆數/換手/成本/四項全過）、壓力區間、敏感度與拆解。</div>', unsafe_allow_html=True)
    st.subheader("策略迭代對照表（四項全過才採用）")
    st.dataframe(build_roadmap_table(roadmap_df, total_robo_fee), use_container_width=True, hide_index=True)
    st.caption("紅線：不刷參數、不加槓桿、不換長債衝報酬。P1a（±8%）與 P1b（季頻）已分開檢核。")
    st.divider()
    st.subheader("極端市場壓力區間與參數敏感度")
    st.dataframe(stress_df, use_container_width=True, hide_index=True)
    st.dataframe(sens_df, use_container_width=True, hide_index=True)
    if ablation_df is not None and not ablation_df.empty:
        st.subheader("策略拆解分析（Ablation Study）")
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)

with tab_sim:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>複利與蒙地卡羅模擬（預設本金 $100,000、每月 $3,000 與回測對齊）。</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([1.15, 1.85])
    with col_l:
        init_cap = st.slider("初始本金 ($)", 10000, 1000000, int(float(clean_cfg.get("initial_capital", 100000))), 10000, key="sim_init")
        monthly_add = st.slider("每月投入 ($)", 0, 50000, 3000, 1000, key="sim_add")
        exp_cagr = st.slider("假設年化報酬 (%)", 0.0, 20.0, round(raw_robo["cagr"] * 100, 2), 0.1, key="sim_cagr")
        horizon_yrs = st.slider("投資期間（年）", 1, 30, 10, 1, key="sim_yrs")
    r_m = effective_monthly_rate(exp_cagr)
    yrs_arr = list(range(0, horizon_yrs + 1))
    vals = [init_cap if y == 0 else init_cap * ((1 + r_m) ** (y * 12)) + monthly_add * (((1 + r_m) ** (y * 12) - 1) / r_m) for y in yrs_arr]
    with col_r:
        st.line_chart(pd.DataFrame({"投資年數": yrs_arr, "預估淨值": vals}).set_index("投資年數"), height=300)

with tab_custom:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>自訂權重與快照 A/B 對照。</div>', unsafe_allow_html=True)
    c_cols = st.columns(5)
    ws = [col.slider(f"{t} (%)", 0, 100, v, 5, key=f"cw_{t}") for col, (t, v) in zip(c_cols, REC_MAP[active_profile].items())]
    st.info(f"目前總計：{sum(ws)}%（目標 100%）")

with tab_audit:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>方法論、合規邊界、報告匯出與逐筆交易稽核。</div>', unsafe_allow_html=True)
    st.download_button("下載報告摘要 (Markdown)", f"# 報告摘要 ({APP_VERSION})\n- CAGR: {raw_robo['cagr']:.2%}\n- MDD: {raw_robo['mdd']:.2%}\n".encode("utf-8"), file_name="robo_advisor_summary.md")
    st.dataframe(trades_df, use_container_width=True, hide_index=True, height=360)
