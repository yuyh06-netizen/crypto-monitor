import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Crypto HL Band Monitor", layout="wide")
st.title("Crypto HL Band Monitor")

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT",
    "ADAUSDT", "DOGEUSDT", "TRXUSDT", "AVAXUSDT", "LINKUSDT",
    "DOTUSDT", "LTCUSDT", "BCHUSDT", "ATOMUSDT", "ETCUSDT",
    "XLMUSDT", "UNIUSDT", "APTUSDT", "ARBUSDT", "OPUSDT",
    "SUIUSDT", "NEARUSDT", "AAVEUSDT", "MKRUSDT", "INJUSDT",
    "FILUSDT", "ICPUSDT", "HBARUSDT", "VETUSDT", "ALGOUSDT",
    "FTMUSDT", "RUNEUSDT", "GRTUSDT", "EGLDUSDT", "THETAUSDT",
    "SANDUSDT", "MANAUSDT", "AXSUSDT", "FLOWUSDT", "KASUSDT",
    "TIAUSDT", "SEIUSDT", "JUPUSDT", "WIFUSDT", "PEPEUSDT",
    "SHIBUSDT", "ONDOUSDT", "FETUSDT", "RNDRUSDT", "ENAUSDT"
]

CORE_PERIODS = [20, 56, 140, 360, 840, 1440, 2160, 2880]

def parse_symbols(text: str) -> list[str]:
    raw = text.replace("\n", ",").split(",")
    symbols = []
    for s in raw:
        s = s.strip().upper()
        if s:
            symbols.append(s)
    return list(dict.fromkeys(symbols))

def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")

    for col in ["open", "high", "low", "close", "volume"]:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["datetime", "open", "high", "low", "close"])
    out = out.sort_values("datetime").reset_index(drop=True)
    return out

@st.cache_data(ttl=300, show_spinner=False)
def fetch_binance_klines(symbol: str, interval: str = "5m", limit: int = 1500) -> pd.DataFrame:
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()

    rows = []
    for x in data:
        rows.append(
            {
                "datetime": pd.to_datetime(x[0], unit="ms"),
                "open": float(x[1]),
                "high": float(x[2]),
                "low": float(x[3]),
                "close": float(x[4]),
                "volume": float(x[5]),
            }
        )

    return normalize_ohlcv(pd.DataFrame(rows))

def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    temp = df.copy().set_index("datetime")
    out = temp.resample(rule).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    ).dropna().reset_index()
    return out

def calc_hl_band(df: pd.DataFrame, period: int) -> pd.DataFrame:
    h = df["high"].rolling(period, min_periods=period).max()
    l = df["low"].rolling(period, min_periods=period).min()

    out = pd.DataFrame(index=df.index)
    out[f"mid_{period}"] = (h + l) / 2.0
    out[f"up_{period}"] = (3.0 * h + l) / 4.0
    out[f"lo_{period}"] = (h + 3.0 * l) / 4.0
    out[f"width_{period}"] = out[f"up_{period}"] - out[f"lo_{period}"]
    return out

def add_hl_bands(df: pd.DataFrame, periods: list[int]) -> pd.DataFrame:
    out = df.copy()
    for p in periods:
        band = calc_hl_band(out, p)
        out = pd.concat([out, band], axis=1)
    return out

def add_all_time_range(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["high_all"] = out["high"].cummax()
    out["low_all"] = out["low"].cummin()

    r = out["high_all"] - out["low_all"]
    out["q125"] = out["low_all"] + r * 0.125
    out["q25"] = out["low_all"] + r * 0.25
    out["q375"] = out["low_all"] + r * 0.375
    out["q50"] = out["low_all"] + r * 0.50
    out["q625"] = out["low_all"] + r * 0.625
    out["q75"] = out["low_all"] + r * 0.75
    out["q875"] = out["low_all"] + r * 0.875
    return out

def add_year_anchor(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    key = out["datetime"].dt.year
    out["_g"] = key
    out["year_high"] = out.groupby("_g")["high"].cummax()
    out["year_low"] = out.groupby("_g")["low"].cummin()
    out["year_mid"] = (out["year_high"] + out["year_low"]) / 2.0
    out["year_up"] = (3.0 * out["year_high"] + out["year_low"]) / 4.0
    out["year_lo"] = (out["year_high"] + 3.0 * out["year_low"]) / 4.0
    return out.drop(columns=["_g"])

def has_band(df: pd.DataFrame, p: int) -> bool:
    return all(col in df.columns for col in [f"mid_{p}", f"up_{p}", f"lo_{p}"])

def pos_in_band(close, lo, mid, up):
    if pd.isna(close) or pd.isna(lo) or pd.isna(mid) or pd.isna(up):
        return 0
    if close > up:
        return 2
    if close > mid:
        return 1
    if close < lo:
        return -2
    if close < mid:
        return -1
    return 0

def range_zone_label(x):
    if pd.isna(x):
        return "N/A"
    if x < 0.125:
        return "극저점권"
    if x < 0.250:
        return "저점권"
    if x < 0.375:
        return "하단중립"
    if x < 0.625:
        return "중앙권"
    if x < 0.750:
        return "상단중립"
    if x < 0.875:
        return "고점권"
    return "극고점권"

def build_pattern_engine(
    df: pd.DataFrame,
    periods: list[int],
    slope_lookback: int = 10,
    compress_len: int = 50,
    cluster_pct: float = 0.003,
) -> pd.DataFrame:
    out = df.copy()

    bull_short = pd.Series(False, index=out.index)
    bear_short = pd.Series(False, index=out.index)
    if all(has_band(out, p) for p in [20, 56, 140]):
        bull_short = (out["mid_20"] > out["mid_56"]) & (out["mid_56"] > out["mid_140"])
        bear_short = (out["mid_20"] < out["mid_56"]) & (out["mid_56"] < out["mid_140"])

    bull_mid = pd.Series(False, index=out.index)
    bear_mid = pd.Series(False, index=out.index)
    if all(has_band(out, p) for p in [140, 360, 840, 1440]):
        bull_mid = (
            (out["mid_140"] > out["mid_360"]) &
            (out["mid_360"] > out["mid_840"]) &
            (out["mid_840"] > out["mid_1440"])
        )
        bear_mid = (
            (out["mid_140"] < out["mid_360"]) &
            (out["mid_360"] < out["mid_840"]) &
            (out["mid_840"] < out["mid_1440"])
        )

    bull_long = pd.Series(False, index=out.index)
    bear_long = pd.Series(False, index=out.index)
    if all(has_band(out, p) for p in [1440, 2160, 2880]):
        bull_long = (out["mid_1440"] > out["mid_2160"]) & (out["mid_2160"] > out["mid_2880"])
        bear_long = (out["mid_1440"] < out["mid_2160"]) & (out["mid_2160"] < out["mid_2880"])

    out["trend_score"] = (
        np.where(bull_short, 1, np.where(bear_short, -1, 0)) +
        np.where(bull_mid, 1, np.where(bear_mid, -1, 0)) +
        np.where(bull_long, 1, np.where(bear_long, -1, 0))
    )

    band_sets = []
    for p in [140, 360, 840, 1440, 2160, 2880]:
        if has_band(out, p):
            band_sets.append((f"lo_{p}", f"mid_{p}", f"up_{p}"))
    band_sets.append(("year_lo", "year_mid", "year_up"))

    pos_scores = []
    for _, row in out.iterrows():
        s = 0
        for lo, mid, up in band_sets:
            s += pos_in_band(row["close"], row[lo], row[mid], row[up])
        pos_scores.append(s)
    out["position_score"] = pos_scores

    out["slope_score"] = 0
    slope_periods = [p for p in [140, 360, 840, 1440, 2160, 2880] if has_band(out, p)]
    for p in slope_periods:
        out[f"slope_{p}"] = out[f"mid_{p}"] - out[f"mid_{p}"].shift(slope_lookback)
        out["slope_score"] += np.where(out[f"slope_{p}"] > 0, 1, -1)

    out["compression_score"] = 0
    out["expansion_score"] = 0

    for p, ratio in [(56, 0.80), (140, 0.80), (360, 0.85)]:
        if f"width_{p}" in out.columns:
            ma = out[f"width_{p}"].rolling(compress_len).mean()
            out[f"compress_{p}"] = out[f"width_{p}"] < ma * ratio
            out["compression_score"] += out[f"compress_{p}"].fillna(False).astype(int)

    for p, ratio in [(56, 1.20), (140, 1.20), (360, 1.15)]:
        if f"width_{p}" in out.columns:
            ma = out[f"width_{p}"].rolling(compress_len).mean()
            out[f"expand_{p}"] = out[f"width_{p}"] > ma * ratio
            out["expansion_score"] += out[f"expand_{p}"].fillna(False).astype(int)

    out["range_pos"] = np.where(
        (out["high_all"] - out["low_all"]) > 0,
        (out["close"] - out["low_all"]) / (out["high_all"] - out["low_all"]),
        np.nan,
    )
    out["range_zone"] = out["range_pos"].apply(range_zone_label)

    refs_available = []
    for p in [140, 360, 840, 1440, 2160, 2880]:
        if f"mid_{p}" in out.columns:
            refs_available.append(f"mid_{p}")
    refs_available += ["year_mid", "q25", "q50", "q75"]

    cluster_counts = []
    for _, row in out.iterrows():
        tol = row["close"] * cluster_pct
        cnt = 0
        for ref in refs_available:
            v = row[ref]
            if not pd.isna(v) and abs(row["close"] - v) <= tol:
                cnt += 1
        cluster_counts.append(cnt)
    out["cluster_count"] = cluster_counts

    out["cluster_state"] = np.select(
        [
            out["cluster_count"] >= 5,
            out["cluster_count"] >= 3,
            out["cluster_count"] >= 2,
        ],
        ["매우강함", "강함", "보통"],
        default="약함",
    )

    cond_above_140 = out["close"] > out["mid_140"] if "mid_140" in out.columns else False
    cond_above_360 = out["close"] > out["mid_360"] if "mid_360" in out.columns else False
    cond_below_140 = out["close"] < out["mid_140"] if "mid_140" in out.columns else False
    cond_below_360 = out["close"] < out["mid_360"] if "mid_360" in out.columns else False
    cond_up_140 = out["close"] > out["up_140"] if "up_140" in out.columns else False
    cond_lo_140 = out["close"] < out["lo_140"] if "lo_140" in out.columns else False

    out["bull_reversal"] = (
        (out["position_score"] > 0) &
        (out["trend_score"] >= 1) &
        (out["slope_score"] > 0) &
        cond_above_140 &
        cond_above_360
    )

    out["bear_reversal"] = (
        (out["position_score"] < 0) &
        (out["trend_score"] <= -1) &
        (out["slope_score"] < 0) &
        cond_below_140 &
        cond_below_360
    )

    out["squeeze_break_up"] = (
        (out["compression_score"] >= 2) &
        (out["expansion_score"] >= 1) &
        cond_up_140
    )

    out["squeeze_break_down"] = (
        (out["compression_score"] >= 2) &
        (out["expansion_score"] >= 1) &
        cond_lo_140
    )

    return out

def summarize_latest(symbol: str, df: pd.DataFrame, available_periods: list[int]) -> dict:
    row = df.iloc[-1]

    signal = (
        "상방 확장" if row["squeeze_break_up"] else
        "하방 확장" if row["squeeze_break_down"] else
        "상승 구조" if row["bull_reversal"] else
        "하락 구조" if row["bear_reversal"] else
        "대기"
    )

    return {
        "symbol": symbol,
        "datetime": row["datetime"],
        "close": row["close"],
        "trend_score": row["trend_score"],
        "position_score": row["position_score"],
        "slope_score": row["slope_score"],
        "compression_score": row["compression_score"],
        "expansion_score": row["expansion_score"],
        "cluster_count": row["cluster_count"],
        "range_zone": row["range_zone"],
        "signal": signal,
        "status": "OK",
        "available_periods": ",".join(map(str, available_periods)),
        "reason": "",
    }

@st.cache_data(ttl=300, show_spinner=False)
def process_symbol(
    symbol: str,
    base_interval: str,
    analysis_tf: str,
    slope_lookback: int,
    compress_len: int,
    cluster_pct: float,
    min_bars: int,
):
    limit_map = {"5m": 1500, "15m": 1500, "1h": 1500}

    raw = fetch_binance_klines(symbol, interval=base_interval, limit=limit_map.get(base_interval, 1500))
    if raw.empty:
        return {"status": "SKIP", "reason": "원본 데이터 없음", "df": None, "summary": None, "periods": []}

    df = resample_ohlcv(raw, analysis_tf)
    if len(df) < min_bars:
        return {
            "status": "SKIP",
            "reason": f"리샘플 후 데이터 부족: {len(df)} bars",
            "df": None,
            "summary": None,
            "periods": [],
        }

    available_periods = [p for p in CORE_PERIODS if len(df) >= p]
    if len(available_periods) < 3:
        return {
            "status": "SKIP",
            "reason": f"계산 가능한 period 부족: {available_periods}",
            "df": None,
            "summary": None,
            "periods": [],
        }

    df = add_hl_bands(df, available_periods)
    df = add_all_time_range(df)
    df = add_year_anchor(df)
    df = build_pattern_engine(
        df,
        periods=available_periods,
        slope_lookback=slope_lookback,
        compress_len=compress_len,
        cluster_pct=cluster_pct,
    )

    summary = summarize_latest(symbol, df, available_periods)

    return {
        "status": "OK",
        "reason": "",
        "df": df,
        "summary": summary,
        "periods": available_periods,
    }

def latest_status_dict(df: pd.DataFrame) -> dict:
    row = df.iloc[-1]

    trend_score = row["trend_score"]
    position_score = row["position_score"]
    slope_score = row["slope_score"]
    compression_score = row["compression_score"]
    expansion_score = row["expansion_score"]

    trend_text = (
        "강상승" if trend_score >= 2 else
        "약상승" if trend_score == 1 else
        "중립" if trend_score == 0 else
        "약하락" if trend_score == -1 else
        "강하락"
    )

    pos_text = (
        "상단 과열" if position_score >= 8 else
        "강세 영역" if position_score >= 3 else
        "중립 영역" if position_score > -3 else
        "약세 영역" if position_score > -8 else
        "하단 침체"
    )

    slope_text = (
        "상승 가속" if slope_score >= 4 else
        "상승 우위" if slope_score >= 1 else
        "혼조" if slope_score > -1 else
        "하락 우위" if slope_score > -4 else
        "하락 가속"
    )

    vol_text = (
        "확장" if expansion_score >= 2 else
        "수축" if compression_score >= 2 else
        "보통"
    )

    signal_text = (
        "상방 확장" if row["squeeze_break_up"] else
        "하방 확장" if row["squeeze_break_down"] else
        "상승 구조" if row["bull_reversal"] else
        "하락 구조" if row["bear_reversal"] else
        "대기"
    )

    return {
        "추세구조": trend_text,
        "가격위치": pos_text,
        "기울기": slope_text,
        "변동성": vol_text,
        "범위위치": row["range_zone"],
        "밀집도": row["cluster_state"],
        "신호": signal_text,
        "점수": f"T:{int(trend_score)} P:{int(position_score)} S:{int(slope_score)}",
    }

with st.sidebar:
    st.header("설정")

    symbols_text = st.text_area(
        "감시 종목",
        value=", ".join(DEFAULT_SYMBOLS),
        height=180,
    )

    base_interval = st.selectbox("원본 데이터 간격", ["5m", "15m", "1h"], index=0)
    analysis_tf = st.selectbox("분석 리샘플 간격", ["120min", "240min", "1D"], index=0)

    slope_lookback = st.slider("기울기 비교 바 수", 1, 50, 10)
    compress_len = st.slider("수축/확장 평균 길이", 10, 200, 50)
    cluster_pct = st.slider("군집 허용 오차 (%)", 0.1, 2.0, 0.3) / 100.0
    min_bars = st.slider("최소 분석 바 수", 100, 3000, 300)
    chart_bars = st.slider("상세 차트 표시 바 수", 200, 5000, 1000, 100)

    show_q_lines = st.checkbox("전체 range 8등분 표시", value=True)
    show_year_anchor = st.checkbox("연간 anchor 표시", value=True)
    show_signals = st.checkbox("신호 마커 표시", value=True)

symbols = parse_symbols(symbols_text)
if len(symbols) == 0:
    st.error("감시 종목이 비어 있습니다.")
    st.stop()

st.write(f"감시 대상: {len(symbols)}개")

results = {}
summary_rows = []

progress = st.progress(0)
status_box = st.empty()

for i, symbol in enumerate(symbols, start=1):
    status_box.write(f"로딩 중: {symbol}")
    try:
        pack = process_symbol(
            symbol=symbol,
            base_interval=base_interval,
            analysis_tf=analysis_tf,
            slope_lookback=slope_lookback,
            compress_len=compress_len,
            cluster_pct=cluster_pct,
            min_bars=min_bars,
        )

        if pack["status"] == "OK":
            results[symbol] = pack
            summary_rows.append(pack["summary"])
        else:
            summary_rows.append(
                {
                    "symbol": symbol,
                    "datetime": None,
                    "close": None,
                    "trend_score": None,
                    "position_score": None,
                    "slope_score": None,
                    "compression_score": None,
                    "expansion_score": None,
                    "cluster_count": None,
                    "range_zone": "SKIP",
                    "signal": "SKIP",
                    "status": "SKIP",
                    "available_periods": "",
                    "reason": pack["reason"],
                }
            )
    except Exception as e:
        summary_rows.append(
            {
                "symbol": symbol,
                "datetime": None,
                "close": None,
                "trend_score": None,
                "position_score": None,
                "slope_score": None,
                "compression_score": None,
                "expansion_score": None,
                "cluster_count": None,
                "range_zone": "ERROR",
                "signal": "ERROR",
                "status": "ERROR",
                "available_periods": "",
                "reason": str(e)[:120],
            }
        )

    progress.progress(i / len(symbols))

status_box.write("로드 완료")

summary_df = pd.DataFrame(summary_rows)

st.subheader("전체 종목 요약")

f1, f2, f3 = st.columns(3)

with f1:
    status_filter = st.multiselect(
        "상태 필터",
        options=sorted(summary_df["status"].dropna().unique().tolist()),
        default=["OK"] if "OK" in summary_df["status"].values else [],
    )

with f2:
    signal_filter = st.multiselect(
        "신호 필터",
        options=sorted(summary_df["signal"].dropna().unique().tolist()),
        default=[],
    )

with f3:
    sort_col = st.selectbox(
        "정렬 기준",
        options=["trend_score", "position_score", "slope_score", "cluster_count", "close"],
        index=0,
    )

filtered = summary_df.copy()

if status_filter:
    filtered = filtered[filtered["status"].isin(status_filter)]

if signal_filter:
    filtered = filtered[filtered["signal"].isin(signal_filter)]

filtered = filtered.sort_values(sort_col, ascending=False, na_position="last")

st.dataframe(
    filtered[
        [
            "symbol",
            "close",
            "trend_score",
            "position_score",
            "slope_score",
            "compression_score",
            "expansion_score",
            "cluster_count",
            "range_zone",
            "signal",
            "status",
            "available_periods",
            "reason",
        ]
    ],
    use_container_width=True,
)

st.subheader("신호 종목")
signal_only = summary_df[(summary_df["signal"] != "대기") & (summary_df["status"] == "OK")].copy()

if len(signal_only) > 0:
    st.dataframe(
        signal_only[
            [
                "symbol",
                "close",
                "trend_score",
                "position_score",
                "slope_score",
                "cluster_count",
                "range_zone",
                "signal",
                "available_periods",
            ]
        ].sort_values(["signal", "trend_score"], ascending=[True, False]),
        use_container_width=True,
    )
else:
    st.info("현재 신호 종목이 없습니다.")

st.subheader("상세 차트")

ok_symbols = list(results.keys())
if len(ok_symbols) == 0:
    st.warning("표시 가능한 종목이 없습니다.")
    st.stop()

selected_symbol = st.selectbox("종목 선택", ok_symbols)
pack = results[selected_symbol]
df = pack["df"].copy().tail(chart_bars)
periods = pack["periods"]

fig = go.Figure()

fig.add_trace(
    go.Candlestick(
        x=df["datetime"],
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="Price",
    )
)

palette = {
    20: "#00ffcc",
    56: "#0088ff",
    140: "#ff00aa",
    360: "#884488",
    840: "#ffaa00",
    1440: "#ffff00",
    2160: "#ffffff",
    2880: "#ff8800",
}

for p in periods:
    color = palette.get(p, "#999999")
    fig.add_trace(
        go.Scatter(
            x=df["datetime"],
            y=df[f"mid_{p}"],
            mode="lines",
            name=f"mid-{p}",
            line=dict(color=color, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["datetime"],
            y=df[f"up_{p}"],
            mode="lines",
            name=f"up-{p}",
            line=dict(color=color, width=1, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["datetime"],
            y=df[f"lo_{p}"],
            mode="lines",
            name=f"lo-{p}",
            line=dict(color=color, width=1, dash="dot"),
        )
    )

if show_q_lines:
    for col, name, dash in [
        ("q125", "12.5%", "dot"),
        ("q25", "25%", "dash"),
        ("q375", "37.5%", "dot"),
        ("q50", "50%", "solid"),
        ("q625", "62.5%", "dot"),
        ("q75", "75%", "dash"),
        ("q875", "87.5%", "dot"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=df["datetime"],
                y=df[col],
                mode="lines",
                name=name,
                line=dict(color="#15ff00", width=1, dash=dash),
                opacity=0.6,
            )
        )

if show_year_anchor:
    for col, name, dash in [
        ("year_mid", "Year Mid", "solid"),
        ("year_up", "Year Up", "dot"),
        ("year_lo", "Year Lo", "dot"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=df["datetime"],
                y=df[col],
                mode="lines",
                name=name,
                line=dict(color="#FFD700", width=2 if col == "year_mid" else 1, dash=dash),
            )
        )

if show_signals:
    bull_df = df[df["bull_reversal"]]
    bear_df = df[df["bear_reversal"]]
    up_df = df[df["squeeze_break_up"]]
    down_df = df[df["squeeze_break_down"]]

    fig.add_trace(
        go.Scatter(
            x=bull_df["datetime"],
            y=bull_df["low"] * 0.995,
            mode="markers",
            name="BULL",
            marker=dict(color="lime", size=8, symbol="triangle-up"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bear_df["datetime"],
            y=bear_df["high"] * 1.005,
            mode="markers",
            name="BEAR",
            marker=dict(color="red", size=8, symbol="triangle-down"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=up_df["datetime"],
            y=up_df["low"] * 0.997,
            mode="markers",
            name="EXP+",
            marker=dict(color="aqua", size=7, symbol="circle"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=down_df["datetime"],
            y=down_df["high"] * 1.003,
            mode="markers",
            name="EXP-",
            marker=dict(color="orange", size=7, symbol="circle"),
        )
    )

fig.update_layout(
    height=900,
    template="plotly_dark",
    xaxis_rangeslider_visible=False,
    legend=dict(orientation="h"),
    title=f"{selected_symbol} | 분석 TF: {analysis_tf}",
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("선택 종목 상태판")
status = latest_status_dict(pack["df"])
c1, c2, c3, c4 = st.columns(4)
items = list(status.items())

for i, (k, v) in enumerate(items):
    [c1, c2, c3, c4][i % 4].metric(k, v)

st.subheader("선택 종목 최신 상태 상세")
latest = pack["df"].iloc[-1]
detail_df = pd.DataFrame(
    {
        "항목": [
            "close",
            "trend_score",
            "position_score",
            "slope_score",
            "compression_score",
            "expansion_score",
            "cluster_count",
            "range_zone",
            "year_mid",
            "q50",
            "available_periods",
        ],
        "값": [
            latest["close"],
            latest["trend_score"],
            latest["position_score"],
            latest["slope_score"],
            latest["compression_score"],
            latest["expansion_score"],
            latest["cluster_count"],
            latest["range_zone"],
            latest["year_mid"],
            latest["q50"],
            ",".join(map(str, periods)),
        ],
    }
)
st.dataframe(detail_df, use_container_width=True)

with st.expander("선택 종목 원시 계산 데이터 보기"):
    preview_cols = [
        "datetime", "open", "high", "low", "close",
        "trend_score", "position_score", "slope_score",
        "compression_score", "expansion_score",
        "cluster_count", "cluster_state", "range_zone",
        "bull_reversal", "bear_reversal",
        "squeeze_break_up", "squeeze_break_down",
    ]
    extra_cols = [c for c in pack["df"].columns if c.startswith("mid_")][:10]
    st.dataframe(pack["df"][preview_cols + extra_cols].tail(200), use_container_width=True)
