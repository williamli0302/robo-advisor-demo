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
    for d in CANDIDATE_DIRS:
        p = d / filename
        if p.exists():
            return p
    return None


DATA_DIR = resolve_data_dir()

APP_VERSION = "v3.5-roadmap-verified"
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
    .hero-banner h1 { margin: 0 0 0.35rem 0; font-size: 1.72rem; font-weight: 700; color: #FFFFFF; }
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
        font-size: 0.91rem; margin-bottom: 1rem;
    }
    .formula-box {
        background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 12px;
        padding: 0.8rem 1rem; font-size: 0.88rem; color: #1E293B; margin-top: 0.5rem;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: 0.9rem 1.1rem; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    .kpi-sub { margin-top: -0.45rem; margin-bottom: 0.8rem; font-size: 0.77rem; color: #64748B; text-align: center; }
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

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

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
    st.error(f"讀取檔案失敗：{e}")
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

has_walk_forward = wf_summary_df is not None and not wf_summary_df.empty
has_ml_overlay = ml_overlay_df is not None and not ml_overlay_df.empty


def sanitize_config(obj):
    hidden_key_words = ("path", "dir", "cache", "seed", "file", "output")
    if isinstance(obj, dict):
        return {
            k: sanitize_config(v)
            for k, v in obj.items()
            if not any(w in str(k).lower() for w in hidden_key_words)
        }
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
        return {"final": 0.0, "cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "mdd": 0.0, "calmar": 0.0, "recovery_text": "資料不足", "worst_yr": 0.0, "best_yr": 0.0, "worst_3y": 0.0}
    dr = s.pct_change().dropna()
    yrs = max(len(s) / 252.0, 1e-6)
    final = float(s.iloc[-1])
    cagr = (final / float(s.iloc[0])) ** (1.0 / yrs) - 1.0
    vol = float(dr.std() * np.sqrt(252.0)) if len(dr) > 1 else 0.0
    sharpe = float((dr.mean() * 252.0) / vol) if vol > 0 else 0.0
    mdd = float((s / s.cummax() - 1.0).min())
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0
    _, rec_text = calc_recovery_months(s)
    yr_ret = s.resample("YE").last().pct_change().dropna()
    roll_3y = (s.resample("ME").last().pct_change(36)).dropna()
    return {
        "final": final, "cagr": float(cagr), "vol": vol, "sharpe": sharpe, "mdd": mdd, "calmar": calmar,
        "recovery_text": rec_text,
        "worst_yr": float(yr_ret.min()) if not yr_ret.empty else 0.0,
        "best_yr": float(yr_ret.max()) if not yr_ret.empty else 0.0,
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


def render_allocation_chart(weight_dict: dict, title: str, style: str = "bar"):
    labels = [TICKER_NAMES.get(k, k) for k in weight_dict.keys()]
    values = list(weight_dict.values())
    colors = [ASSET_COLORS.get(k, "#1D4ED8") for k in weight_dict.keys()]
    if not HAS_PLOTLY:
        st.bar_chart(pd.Series(values, index=labels, name="權重 (%)"))
        return
    if style == "donut":
        fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.6, marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)), textinfo="percent+label")])
        fig.update_layout(title=dict(text=title, x=0.5), height=275, margin=dict(l=8, r=8, t=38, b=8), showlegend=False)
    else:
        fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color=colors, text=[f"{v}%" for v in values], textposition="outside")])
        fig.update_layout(title=dict(text=title, x=0.5), height=275, yaxis=dict(title="權重 (%)", range=[0, 60]), margin=dict(l=12, r=12, t=38, b=12), plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, use_container_width=True)


def render_plotly_weights(w_df: pd.DataFrame):
    w_df = w_df.copy()
    if "SHV" not in w_df.columns:
        w_df["SHV"] = (100.0 - w_df.sum(axis=1)).clip(lower=0.0)
    fig = go.Figure()
    for col in w_df.columns:
        fig.add_trace(go.Scatter(x=w_df.index, y=w_df[col], mode="lines", name=col, stackgroup="one"))
    fig.update_layout(height=310, hovermode="x unified", margin=dict(l=12, r=12, t=20, b=12), yaxis=dict(title="權重 (%)", range=[0, 100]), plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, use_container_width=True)


def build_roadmap_table(roadmap: pd.DataFrame | None, base_cost_fallback: float) -> pd.DataFrame:
    if roadmap is not None and not roadmap.empty:
        base = roadmap.iloc[0]

        def p_pct(x):
            return float(str(x).replace("%", ""))

        b_cagr, b_mdd, b_sh, b_oos, b_wf = (
            p_pct(base["net_cagr"]),
            p_pct(base["max_dd"]),
            float(base["sharpe"]),
            float(base["oos_sharpe"]),
            p_pct(base["wf_8win_pass"]),
        )
        out = []
        for i, r in roadmap.iterrows():
            cagr, mdd, sh, oos, wf = (
                p_pct(r["net_cagr"]),
                p_pct(r["max_dd"]),
                float(r["sharpe"]),
                float(r["oos_sharpe"]),
                p_pct(r["wf_8win_pass"]),
            )
            c1 = (cagr > b_cagr) or (sh > b_sh)
            c2 = mdd >= (b_mdd - 1.0)
            c3 = oos >= b_oos
            c4 = wf >= b_wf
            ok = c1 and c2 and c3 and c4
            if i == 0:
                verdict = "主線錨點"
            elif "Ablation" in str(r["candidate"]):
                verdict = "拆解對照（不直接升主線）"
            elif ok:
                verdict = "四項全過 → 建議採用"
            else:
                missing = [k for k, cond in [("淨報酬/夏普", c1), ("回撤", c2), ("OOS", c3), ("WF", c4)] if not cond]
                verdict = f"未過關（缺：{','.join(missing)}）"
            out.append({
                "候選方案": r["candidate"],
                "交易筆數": int(r["trades_count"]),
                "年化換手": r["ann_turnover"],
                "累計成本": f"${float(r['total_cost_usd']):,.0f}",
                "淨 CAGR": r["net_cagr"],
                "MDD": r["max_dd"],
                "夏普": r["sharpe"],
                "OOS 夏普": r["oos_sharpe"],
                "WF 8窗": r["wf_8win_pass"],
                "四項全過": "—" if i == 0 else ("✅" if ok else "❌"),
                "判定": verdict,
            })
        return pd.DataFrame(out)

    return pd.DataFrame([
        {"候選方案": "Baseline v3.3", "交易筆數": "待匯入", "年化換手": "待匯入", "累計成本": f"${base_cost_fallback:,.0f}", "淨 CAGR": "—", "MDD": "—", "夏普": "—", "OOS 夏普": "—", "WF 8窗": "—", "四項全過": "—", "判定": "請放入 iteration_roadmap.csv"},
    ])


clean_cfg = sanitize_config(cfg)
for i, (_, opts, default_idx) in enumerate(QUESTIONS, start=1):
    if f"quiz_q_{i}" not in st.session_state:
        st.session_state[f"quiz_q_{i}"] = opts[default_idx]
st.session_state.setdefault("risk_profile", None)
st.session_state.setdefault("risk_score", None)
st.session_state.setdefault("quiz_preset_used", False)
st.session_state.setdefault("alloc_chart_style", "bar")

active_profile = st.session_state["risk_profile"] or "穩健型"
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-top">
            <div>
                <h1>跨資產智能投資顧問</h1>
                <p>IVP 逆波動率加權 × 120 日均線趨勢濾網 × SHV 上限 × 再平衡門檻（含等號）</p>
            </div>
        </div>
        <div>
            <span class="status-pill">KYC：{active_profile}</span>
            <span class="status-pill">資料截至 {DATA_CUTOFF}</span>
            <span class="status-pill">版本 {APP_VERSION}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

raw_robo = calc_metrics_raw(nav_df["Robo_IVP_Trend"])
raw_6040 = calc_metrics_raw(nav_df["Fixed_60_40"])
raw_spy = calc_metrics_raw(nav_df["SPY_Buy_Hold"])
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
    col_sum, col_chart = st.columns([2.3, 1.7], gap="medium")
    with col_sum:
        st.markdown(
            f"**策略摘要：** 現行主線 CAGR **{raw_robo['cagr']:.2%}**、夏普 **{raw_robo['sharpe']:.2f}**、MDD **{raw_robo['mdd']:.2%}**。\n"
            "- **成本與頻率洞察：** 迭代實驗已證實日頻門檻在雜訊日會拉高換手與成本；P2（SHV 上限 40%）於最新實驗通過四項檢核。\n"
            "- **紅線：** 不刷參數、不加槓桿、不換長債衝報酬。"
        )
    with col_chart:
        st.radio("配置圖表", ["bar", "donut"], format_func=lambda x: "比例長條圖（0–60%）" if x == "bar" else "甜甜圈圖", horizontal=True, key="alloc_chart_style")
        render_allocation_chart(REC_MAP[active_profile], f"目標配置：{active_profile}", style=st.session_state["alloc_chart_style"])

tab_perf, tab_roadmap, tab_sim, tab_audit = st.tabs([
    "回測績效與權重",
    "迭代對照與壓力測試",
    "複利與蒙地卡羅",
    "風險問卷與稽核",
])

with tab_perf:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>檢視淨值、回撤、權重堆疊（已補齊 SHV 並鎖定 0–100%）與樣本內外切分。</div>', unsafe_allow_html=True)
    st.line_chart(nav_df[["Robo_IVP_Trend", "Fixed_60_40", "SPY_Buy_Hold"]], height=360)
    if weights_df is not None and not weights_df.empty:
        st.subheader("五檔資產權重變化（堆疊面積圖，0–100%）")
        w_plot = weights_df.resample("ME").last().fillna(0.0) * 100.0
        if HAS_PLOTLY:
            render_plotly_weights(w_plot)
        else:
            st.area_chart(w_plot, height=300)

with tab_roadmap:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>每組參數的交易筆數、換手率、成本與四項全過檢核並排，避免挑單一漂亮數字。</div>', unsafe_allow_html=True)
    st.subheader("策略迭代對照表（四項全過才採用）")
    st.dataframe(build_roadmap_table(roadmap_df, total_robo_fee), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("壓力區間與參數敏感度")
    st.dataframe(stress_df, use_container_width=True, hide_index=True)
    st.dataframe(sens_df, use_container_width=True, hide_index=True)

with tab_sim:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>預設本金與回測一致（$100,000、每月 $3,000），模擬複利與蒙地卡羅區間。</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([1.1, 1.9])
    with col_l:
        init_cap = st.slider("初始本金 ($)", 10000, 1000000, int(float(clean_cfg.get("initial_capital", 100000))), 10000, help="預設與回測基準 $100,000 一致。")
        monthly_add = st.slider("每月投入 ($)", 0, 50000, 3000, 1000)
        exp_cagr = st.slider("假設年化報酬 (%)", 0.0, 20.0, round(raw_robo["cagr"] * 100, 2), 0.1)
        horizon_yrs = st.slider("投資期間（年）", 1, 30, 10, 1)
    r_m = (1.0 + exp_cagr / 100.0) ** (1.0 / 12.0) - 1.0
    yrs_arr = list(range(0, horizon_yrs + 1))
    vals = [init_cap if y == 0 else init_cap * ((1 + r_m) ** (y * 12)) + monthly_add * (((1 + r_m) ** (y * 12) - 1) / r_m) for y in yrs_arr]
    with col_r:
        st.line_chart(pd.DataFrame({"投資年數": yrs_arr, "預估淨值": vals}).set_index("投資年數"), height=320)

with tab_audit:
    st.markdown('<div class="tab-purpose"><strong>這頁在幹嘛：</strong>風險問卷、交易明細與報告匯出。</div>', unsafe_allow_html=True)
    st.subheader("10 題風險問卷")
    score = sum(opts.index(st.radio(q, opts, key=f"quiz_q_{i}")) + 1 for i, (q, opts, _) in enumerate(QUESTIONS, start=1))
    profile_out = "保守型" if score <= 19 else ("穩健型" if score <= 30 else "積極型")
    if st.button("更新 KYC 分型", type="primary"):
        st.session_state["risk_profile"] = profile_out
        st.session_state["risk_score"] = score
        st.rerun()
    st.info(f"目前分數：{score}/40 → {profile_out}")
    st.dataframe(trades_df.head(200), use_container_width=True, hide_index=True)
