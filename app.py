from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs" if (BASE_DIR / "outputs" / "run_config.json").exists() else BASE_DIR

st.set_page_config(
    page_title="跨資產理財機器人 Demo",
    layout="wide",
)

st.title("跨資產動態風險理財機器人")
st.caption("IVP 逆波動率加權 × 120 日均線趨勢濾網 × SHV 30% 上限 × ±5% 門檻再平衡（2017-06-01 ~ 2026-11-30）")

@st.cache_data
def load_artifacts():
    with open(OUT_DIR / "run_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    nav_df = pd.read_csv(OUT_DIR / "nav_comparison.csv", index_col=0, parse_dates=True)
    trades_df = pd.read_csv(OUT_DIR / "trades.csv")
    fixed_trades_df = pd.read_csv(OUT_DIR / "fixed_60_40_trades.csv")
    stress_df = pd.read_csv(OUT_DIR / "stress_periods.csv")
    sens_df = pd.read_csv(OUT_DIR / "sensitivity_grid.csv")
    return cfg, nav_df, trades_df, fixed_trades_df, stress_df, sens_df

try:
    cfg, nav_df, trades_df, fixed_trades_df, stress_df, sens_df = load_artifacts()
except Exception as e:
    st.error(f"讀取檔案失敗，請確認所有資料檔已上傳至 GitHub。錯誤訊息：{e}")
    st.stop()

def calc_metrics_raw(s: pd.Series) -> dict:
    dr = s.pct_change().dropna()
    yrs = max(len(s) / 252.0, 1e-6)
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0
    vol = dr.std() * (252.0 ** 0.5)
    sharpe = (dr.mean() * 252.0) / vol if vol > 0 else 0.0
    mdd = (s / s.cummax() - 1.0).min()
    return {
        "final": float(s.iloc[-1]),
        "cagr": float(cagr),
        "vol": float(vol),
        "sharpe": float(sharpe),
        "mdd": float(mdd),
    }

def format_metrics(m: dict) -> dict:
    return {
        "期末淨值": f"${m['final']:,.2f}",
        "年化報酬 (CAGR)": f"{m['cagr']:.2%}",
        "年化波動度": f"{m['vol']:.2%}",
        "夏普比率": f"{m['sharpe']:.2f}",
        "最大回撤 (MDD)": f"{m['mdd']:.2%}",
    }

# 側邊欄：策略與可重現性摘要
with st.sidebar:
    st.header("策略設定與可重現性")
    st.write(f"**標的池：** {', '.join(cfg['tickers'])}")
    st.write(f"**回測起日：** `{cfg['backtest_start']}`")
    st.write(f"**初始本金：** `${cfg['initial_capital']:,.0f}`")
    st.write(f"**波動度窗期：** `{cfg['vol_window']}` 日")
    st.write(f"**均線濾網：** `{cfg['ma_window']}` 日（跌破減半轉 SHV）")
    st.write(f"**SHV 上限：** `{cfg['max_shv_weight']:.0%}`")
    st.write(f"**再平衡門檻：** `±{cfg['drift_threshold']:.0%}`")
    st.write(f"**手續費 / 滑價：** 各 `{cfg['fee_rate']:.2%}`")
    st.write(f"**隨機種子 (Seed)：** `{cfg['seed']}`")

# 動態計算三組策略基準數值，避免手填常數與表格不一致
raw_robo = calc_metrics_raw(nav_df["Robo_IVP_Trend"])
raw_6040 = calc_metrics_raw(nav_df["Fixed_60_40"])
raw_spy = calc_metrics_raw(nav_df["SPY_Buy_Hold"])

# 頂部關鍵指標卡
c1, c2, c3, c4 = st.columns(4)
c1.metric("Robo 期末淨值", f"${raw_robo['final']:,.2f}")
c2.metric("夏普比率", f"{raw_robo['sharpe']:.2f}")
c3.metric("最大回撤 (MDD)", f"{raw_robo['mdd']:.2%}")
c4.metric("總交易筆數", f"{len(trades_df)} 筆")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "回測績效與曲線",
    "壓力區間與敏感度",
    "交易紀錄稽核",
    "參數快照 (JSON)",
    "互動參數模擬",
])

# ==================== Tab 1: 回測績效與曲線 ====================
with tab1:
    st.subheader("互動式淨值 / 回撤曲線")
    col_t1, col_t2, col_t3 = st.columns([2, 1, 2])
    all_strats = ["Robo_IVP_Trend", "Fixed_60_40", "SPY_Buy_Hold"]
    sel_strats = col_t1.multiselect("選擇要顯示的策略", all_strats, default=all_strats)
    chart_mode = col_t2.radio("圖表類型", ["淨值曲線", "回撤幅度 (%)"], horizontal=True)
    min_date, max_date = nav_df.index.min().date(), nav_df.index.max().date()
    date_range = col_t3.slider("選擇檢視期間", min_value=min_date, max_value=max_date, value=(min_date, max_date))

    if sel_strats:
        sub_nav = nav_df.loc[str(date_range[0]):str(date_range[1]), sel_strats]
        if chart_mode == "淨值曲線":
            st.line_chart(sub_nav, height=380)
        else:
            dd_df = (sub_nav / sub_nav.cummax() - 1.0) * 100.0
            st.area_chart(dd_df, height=380)

        st.subheader("所選區間三組策略績效比較表")
        comp_rows = []
        label_map = {
            "Robo_IVP_Trend": "Robo_IVP_Trend（本專案策略）",
            "Fixed_60_40": "Fixed_60_40（固定股債再平衡）",
            "SPY_Buy_Hold": "SPY_Buy_Hold（大盤買入持有）",
        }
        for name in sel_strats:
            row = {"策略名稱": label_map[name]}
            row.update(format_metrics(calc_metrics_raw(sub_nav[name])))
            comp_rows.append(row)
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
    else:
        st.warning("請至少勾選一項策略。")

    st.subheader("靜態回測與回撤雙面板圖")
    chart_file = OUT_DIR / "performance_overview.png"
    if chart_file.exists():
        st.image(str(chart_file), use_container_width=True)

# ==================== Tab 2: 壓力區間與敏感度 ====================
with tab2:
    st.subheader("極端市場壓力區間拆解")
    periods = stress_df["Period"].unique().tolist()
    sel_period = st.radio("選擇壓力區間", ["全部"] + periods, horizontal=True)
    show_stress = stress_df if sel_period == "全部" else stress_df[stress_df["Period"] == sel_period]
    st.dataframe(show_stress, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("參數敏感度互動查詢")
    col_s1, col_s2 = st.columns(2)
    ma_opts = sorted(sens_df["MA_Window"].unique().tolist())
    drift_opts = sens_df["Drift_Threshold"].unique().tolist()

    default_ma = cfg.get("ma_window", 120)
    default_drift = f"{int(round(cfg.get('drift_threshold', 0.05) * 100))}%"

    sel_ma = col_s1.radio("均線天數 (MA_Window)", ma_opts, index=ma_opts.index(default_ma) if default_ma in ma_opts else 0, horizontal=True)
    sel_drift = col_s2.radio("再平衡偏離門檻 (Drift_Threshold)", drift_opts, index=drift_opts.index(default_drift) if default_drift in drift_opts else 0, horizontal=True)

    hit = sens_df[(sens_df["MA_Window"] == sel_ma) & (sens_df["Drift_Threshold"] == sel_drift)]
    if not hit.empty:
        r = hit.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("年化報酬 (CAGR)", r["CAGR"])
        m2.metric("夏普比率 (Sharpe)", r["Sharpe"])
        m3.metric("最大回撤 (Max_DD)", r["Max_DD"])

    st.write("完整 9 組參數敏感度對照表：")
    st.dataframe(sens_df, use_container_width=True, hide_index=True)

# ==================== Tab 3: 交易紀錄稽核 ====================
with tab3:
    st.subheader("交易紀錄查詢與稽核（Trades Audit）")
    src = st.radio("選擇策略交易明細", [f"Robo_IVP_Trend ({len(trades_df)} 筆)", f"Fixed_60_40 ({len(fixed_trades_df)} 筆)"], horizontal=True)
    t_df = trades_df.copy() if "Robo" in src else fixed_trades_df.copy()

    col_a, col_b, col_c = st.columns(3)
    tickers_avail = sorted(t_df["ticker"].unique().tolist())
    sel_tickers = col_a.multiselect("篩選標的", tickers_avail, default=tickers_avail)
    sel_side = col_b.multiselect("篩選買賣方向", ["BUY", "SELL"], default=["BUY", "SELL"])
    years_avail = sorted(t_df["exec_date"].astype(str).str[:4].unique().tolist())
    sel_years = col_c.multiselect("篩選年份", years_avail, default=years_avail)

    reason_kw = st.text_input("搜尋交易原因關鍵字（選填，例如：rebalance、initial）", "")

    filtered = t_df[
        t_df["ticker"].isin(sel_tickers)
        & t_df["side"].isin(sel_side)
        & t_df["exec_date"].astype(str).str[:4].isin(sel_years)
    ]
    if reason_kw.strip():
        filtered = filtered[filtered["reason"].astype(str).str.contains(reason_kw.strip(), case=False, na=False)]

    st.write(f"目前顯示：**{len(filtered)}** 筆交易 ｜ 區間手續費總計：**${filtered['fee_tax'].sum():,.2f}**")
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=400)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8-sig")
    st.download_button("下載篩選後的交易紀錄 CSV", csv_bytes, file_name="filtered_trades.csv", mime="text/csv")

# ==================== Tab 4: 參數快照 ====================
with tab4:
    st.subheader("執行參數快照（run_config.json）")
    view_mode = st.radio("檢視方式", ["JSON 結構", "表格摘要"], horizontal=True)
    if view_mode == "JSON 結構":
        st.json(cfg)
    else:
        cfg_rows = [{"參數名稱": k, "設定值": str(v)} for k, v in cfg.items()]
        st.dataframe(pd.DataFrame(cfg_rows), use_container_width=True, hide_index=True)

# ==================== Tab 5: 互動參數模擬器 ====================
with tab5:
    st.subheader("互動式假設參數模擬器")
    st.caption("此區塊提供即時複利試算，與上方歷史回測快照分開。")

    robo_cagr_pct = round(raw_robo["cagr"] * 100.0, 2)
    f6040_cagr_pct = round(raw_6040["cagr"] * 100.0, 2)
    spy_cagr_pct = round(raw_spy["cagr"] * 100.0, 2)

    preset_labels = [
        f"Robo 實測 ({robo_cagr_pct:.2f}%)",
        f"60/40 實測 ({f6040_cagr_pct:.2f}%)",
        f"SPY 實測 ({spy_cagr_pct:.2f}%)",
        "自訂",
    ]
    rate_map = {
        preset_labels[0]: robo_cagr_pct,
        preset_labels[1]: f6040_cagr_pct,
        preset_labels[2]: spy_cagr_pct,
    }

    col_ctrl, col_chart = st.columns([1, 2])
    with col_ctrl:
        preset = st.radio("一鍵套用策略報酬假設", preset_labels, horizontal=False)
        default_rate = rate_map.get(preset, robo_cagr_pct)

        init_cap = st.slider("初始本金 ($)", min_value=10000, max_value=1000000, value=int(cfg["initial_capital"]), step=10000)
        monthly_add = st.slider("每月投入金額 ($)", min_value=0, max_value=50000, value=3000, step=1000)
        exp_cagr = st.slider("策略假設年化報酬率 (%)", min_value=0.0, max_value=20.0, value=float(default_rate), step=0.01)
        bench_cagr = st.slider("基準假設年化報酬率 (%)", min_value=0.0, max_value=20.0, value=float(f6040_cagr_pct), step=0.01)
        horizon_yrs = st.slider("投資期間（年）", min_value=1, max_value=30, value=10, step=1)

    years_arr = list(range(0, horizon_yrs + 1))
    r_s = exp_cagr / 100.0 / 12.0
    r_b = bench_cagr / 100.0 / 12.0

    strat_vals, bench_vals = [], []
    for y in years_arr:
        m = y * 12
        if m == 0:
            strat_vals.append(float(init_cap))
            bench_vals.append(float(init_cap))
        else:
            s_val = init_cap * ((1 + r_s) ** m) + (monthly_add * (((1 + r_s) ** m - 1) / r_s) if r_s > 0 else monthly_add * m)
            b_val = init_cap * ((1 + r_b) ** m) + (monthly_add * (((1 + r_b) ** m - 1) / r_b) if r_b > 0 else monthly_add * m)
            strat_vals.append(round(s_val, 2))
            bench_vals.append(round(b_val, 2))

    sim_df = pd.DataFrame({
        "投資年數": years_arr,
        "策略預估淨值": strat_vals,
        "基準預估淨值": bench_vals,
    }).set_index("投資年數")

    with col_chart:
        st.line_chart(sim_df, height=340)
        k1, k2, k3 = st.columns(3)
        k1.metric("期末策略預估淨值", f"${strat_vals[-1]:,.2f}")
        k2.metric("期末基準預估淨值", f"${bench_vals[-1]:,.2f}")
        k3.metric("期末差距", f"${strat_vals[-1] - bench_vals[-1]:+,.2f}")

# 風險揭露與方法論邊界
st.divider()
st.caption(
    "風險揭露與研究限制：本系統僅供課程研究與策略邏輯展示，不構成投資建議或未來報酬保證。"
    "歷史回測結果未涵蓋個別投資人稅負、股息再投資細則差異與真實帳戶資金滑價；"
    "目前採全區間回測與參數敏感度檢視，尚未納入滾動樣本外（walk-forward）驗證。"
    "較適合風險承受度保守、重視回撤控管或接近退休提領階段的投資人作為配置參考。"
)
