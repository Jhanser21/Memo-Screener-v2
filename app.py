from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import sys
import io
import re
import math

import fitz
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ===== Embedded module: scoring.py =====

WEIGHTS = {
    "fcf_yield_pct": 25,
    "revenue_growth_pct": 20,
    "fcf_growth_pct": 20,
    "ev_fcf": 15,
    "debt_fcf": 10,
    "cash_flow_b": 5,
    "dividend_yield_pct": 5,
}


def _pct_rank(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    numeric = pd.to_numeric(s, errors="coerce")
    rank = numeric.rank(pct=True, method="average")
    if not higher_is_better:
        rank = 1 - rank + (1 / max(numeric.notna().sum(), 1))
    return rank.clip(0, 1)


def score_stocks(df: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    out = df.copy()
    w = WEIGHTS.copy()
    if weights:
        w.update(weights)
    total = sum(w.values()) or 1
    w = {k: v / total for k, v in w.items()}

    components = {
        "FCF Yield": _pct_rank(out["fcf_yield_pct"], True) * w["fcf_yield_pct"],
        "Revenue Growth": _pct_rank(out["revenue_growth_pct"], True) * w["revenue_growth_pct"],
        "FCF Growth": _pct_rank(out["fcf_growth_pct"], True) * w["fcf_growth_pct"],
        "Valuation": _pct_rank(out["ev_fcf"], False) * w["ev_fcf"],
        "Balance Sheet": _pct_rank(out["debt_fcf"], False) * w["debt_fcf"],
        "Cash Generation": _pct_rank(out["cash_flow_b"], True) * w["cash_flow_b"],
        "Dividend": _pct_rank(out["dividend_yield_pct"], True) * w["dividend_yield_pct"],
    }
    comp_df = pd.DataFrame(components)
    available_weight = pd.DataFrame({
        name: out[col].notna() * weight for name, col, weight in [
            ("FCF Yield", "fcf_yield_pct", w["fcf_yield_pct"]),
            ("Revenue Growth", "revenue_growth_pct", w["revenue_growth_pct"]),
            ("FCF Growth", "fcf_growth_pct", w["fcf_growth_pct"]),
            ("Valuation", "ev_fcf", w["ev_fcf"]),
            ("Balance Sheet", "debt_fcf", w["debt_fcf"]),
            ("Cash Generation", "cash_flow_b", w["cash_flow_b"]),
            ("Dividend", "dividend_yield_pct", w["dividend_yield_pct"]),
        ]
    }).sum(axis=1)
    raw = comp_df.sum(axis=1) / available_weight.replace(0, np.nan)

    penalty = pd.Series(0.0, index=out.index)
    penalty += np.where(pd.to_numeric(out["fcf_b"], errors="coerce") < 0, 0.12, 0)
    penalty += np.where(pd.to_numeric(out["cash_flow_b"], errors="coerce") < 0, 0.05, 0)
    penalty += np.where(pd.to_numeric(out["debt_fcf"], errors="coerce") > 8, 0.07, 0)
    out["score"] = ((raw - penalty).clip(0, 1) * 100).round(1)
    out["data_coverage_pct"] = (available_weight * 100).round(0)
    for c in comp_df:
        out[f"score_{c.lower().replace(' ', '_')}"] = (comp_df[c] / available_weight.replace(0, np.nan) * 100).round(1)
    out["rank"] = out["score"].rank(method="min", ascending=False).astype("Int64")
    out["rating"] = pd.cut(out["score"], [-1, 40, 55, 70, 85, 101], labels=["Weak", "Below Average", "Watch", "Strong", "Elite"])
    return out.sort_values(["score", "ticker"], ascending=[False, True])


def analyst_summary(row: pd.Series) -> str:
    positives, risks = [], []
    def val(k):
        v = row.get(k)
        return None if pd.isna(v) else float(v)
    fy, rg, fg, mult, lev, cf = map(val, ["fcf_yield_pct","revenue_growth_pct","fcf_growth_pct","ev_fcf","debt_fcf","cash_flow_b"])
    if fy is not None:
        (positives if fy >= 6 else risks if fy < 2 else positives).append(f"FCF yield is {fy:.1f}%")
    if rg is not None:
        (positives if rg >= 15 else risks if rg <= 2 else positives).append(f"revenue growth is {rg:.0f}%")
    if fg is not None:
        (positives if fg >= 15 else risks if fg <= 0 else positives).append(f"FCF growth is {fg:.0f}%")
    if mult is not None:
        (positives if mult <= 18 else risks if mult >= 40 else positives).append(f"EV/FCF is {mult:.0f}x")
    if lev is not None:
        (positives if lev <= 2 else risks if lev >= 6 else positives).append(f"debt/FCF is {lev:.1f}x")
    if cf is not None and cf < 0: risks.append(f"cash flow is negative at ${cf:.1f}B")
    p = ", ".join(positives[:3]) or "the memo shows no major quantitative advantage"
    r = ", ".join(risks[:3]) or "no major red flag appears in the available memo fields"
    return f"{row['ticker']} ranks #{int(row['rank'])} with a {row['score']:.1f}/100 score. Strengths: {p}. Main risks: {r}. This is a memo-based quantitative ranking, not a buy or sell signal."

# ===== Embedded module: market_data.py =====


def _safe(v):
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return np.nan
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def fetch_symbol(symbol: str) -> tuple[dict, pd.DataFrame]:
    symbol = symbol.upper().strip().replace(" ", "")
    if not symbol:
        raise ValueError("Enter a ticker symbol.")
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="1y", interval="1d", auto_adjust=False)
    if hist.empty:
        raise ValueError(f"No public market data was found for {symbol}.")

    try:
        info = ticker.info or {}
    except Exception:
        info = {}
    try:
        fast = ticker.fast_info
    except Exception:
        fast = {}

    price = _safe(info.get("currentPrice"))
    if pd.isna(price):
        price = _safe(getattr(fast, "last_price", np.nan))
    if pd.isna(price):
        price = _safe(hist["Close"].iloc[-1])

    market_cap = _safe(info.get("marketCap"))
    revenue = _safe(info.get("totalRevenue"))
    fcf = _safe(info.get("freeCashflow"))
    cash = _safe(info.get("totalCash"))
    debt = _safe(info.get("totalDebt"))
    enterprise_value = _safe(info.get("enterpriseValue"))
    revenue_growth = _safe(info.get("revenueGrowth"))
    earnings_growth = _safe(info.get("earningsGrowth"))
    dividend_yield = _safe(info.get("dividendYield"))

    ev_fcf = enterprise_value / fcf if fcf and fcf > 0 and not pd.isna(enterprise_value) else np.nan
    fcf_yield = (fcf / enterprise_value * 100) if fcf and enterprise_value and fcf > 0 else np.nan
    debt_fcf = debt / fcf if fcf and fcf > 0 and not pd.isna(debt) else np.nan

    close = hist["Close"].astype(float)
    volume = hist["Volume"].astype(float)
    ret = close.pct_change()
    hist = hist.copy()
    hist["EMA20"] = close.ewm(span=20, adjust=False).mean()
    hist["EMA50"] = close.ewm(span=50, adjust=False).mean()
    hist["EMA200"] = close.ewm(span=200, adjust=False).mean()
    hist["AvgVolume20"] = volume.rolling(20).mean()

    high = hist["High"].astype(float)
    low = hist["Low"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([(high-low).abs(), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean().iloc[-1]
    atr_pct = atr14 / price * 100 if price else np.nan
    vol20 = ret.rolling(20).std().iloc[-1] * np.sqrt(252) * 100
    avg_volume = volume.tail(20).mean()
    dollar_volume = avg_volume * price
    momentum_20 = (close.iloc[-1] / close.iloc[-21] - 1) * 100 if len(close) > 21 else np.nan
    momentum_60 = (close.iloc[-1] / close.iloc[-61] - 1) * 100 if len(close) > 61 else np.nan

    rec = {
        "ticker": symbol,
        "company": info.get("longName") or info.get("shortName") or symbol,
        "sector": info.get("sector") or "External Search",
        "industry": info.get("industry") or "—",
        "price": price,
        "market_cap_b": market_cap / 1e9 if not pd.isna(market_cap) else np.nan,
        "revenue_b": revenue / 1e9 if not pd.isna(revenue) else np.nan,
        "fcf_b": fcf / 1e9 if not pd.isna(fcf) else np.nan,
        "cash_b": cash / 1e9 if not pd.isna(cash) else np.nan,
        "debt_b": debt / 1e9 if not pd.isna(debt) else np.nan,
        "ev_b": enterprise_value / 1e9 if not pd.isna(enterprise_value) else np.nan,
        "fcf_yield_pct": fcf_yield,
        "ev_fcf": ev_fcf,
        "debt_fcf": debt_fcf,
        "revenue_growth_pct": revenue_growth * 100 if not pd.isna(revenue_growth) else np.nan,
        "fcf_growth_pct": earnings_growth * 100 if not pd.isna(earnings_growth) else np.nan,
        "dividend_yield_pct": dividend_yield * 100 if not pd.isna(dividend_yield) else np.nan,
        "cash_flow_b": fcf / 1e9 if not pd.isna(fcf) else np.nan,
        "avg_volume_20": avg_volume,
        "dollar_volume_m": dollar_volume / 1e6,
        "atr_pct": atr_pct,
        "volatility_20_pct": vol20,
        "momentum_20_pct": momentum_20,
        "momentum_60_pct": momentum_60,
        "above_ema20": bool(price > hist["EMA20"].iloc[-1]),
        "above_ema50": bool(price > hist["EMA50"].iloc[-1]),
        "above_ema200": bool(price > hist["EMA200"].iloc[-1]),
        "source": "Yahoo Finance public data",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    return rec, hist.reset_index()

# ===== Embedded module: upload_parser.py =====

TICKER_RE = re.compile(r"\b[A-Z]{1,5}(?:\.[A-Z])?\b")
KNOWN_LABELS = {
    "price":"price", "stock price":"price", "revenue":"revenue_b", "revenues":"revenue_b",
    "fcf":"fcf_b", "cash flow":"cash_flow_b", "fcf yield":"fcf_yield_pct",
    "ev x fcf":"ev_fcf", "e v x fcf":"ev_fcf", "debt x fcf":"debt_fcf",
    "dividend yield":"dividend_yield_pct", "debt":"debt_b", "debt net":"debt_b",
    "cash":"cash_b", "equity":"equity_b", "ev":"ev_b", "e v":"ev_b",
}

def _clean_label(s):
    s=s.lower().replace("–"," ").replace("—"," ").replace("-"," ").replace(".","")
    return re.sub(r"\s+"," ",s).strip()

def _num(s):
    s=s.strip().replace(",","").replace("−","-")
    if not s or s in {"---","--","NA","N/A"}: return np.nan
    neg=s.startswith("(") and s.endswith(")")
    s=re.sub(r"\([^)]*\)","",s).replace("%","").replace("x","").replace(">","").replace("<","")
    m=re.search(r"-?\d+(?:\.\d+)?",s)
    if not m:return np.nan
    val=float(m.group())
    return -val if neg else val

def parse_uploaded_memo(file_bytes: bytes) -> pd.DataFrame:
    doc=fitz.open(stream=file_bytes,filetype="pdf")
    records=[]
    for pageno,page in enumerate(doc):
        words=page.get_text("words")
        text=page.get_text("text")
        lines=[x.strip() for x in text.splitlines() if x.strip()]
        ticker_line=[]
        for line in lines[:12]:
            candidates=TICKER_RE.findall(line.replace("/"," "))
            candidates=[x for x in candidates if x not in {"MM","ADR","FCF","EV","R&D","SG&A","NA","PAGE","DRAFT"}]
            if len(candidates)>=2:
                ticker_line=candidates
                break
        if not ticker_line: continue
        # De-duplicate while preserving order and cap to plausible table width.
        tickers=list(dict.fromkeys(ticker_line))[:8]
        if len(tickers)<2: continue

        numeric_words=[w for w in words if w[0]>150 and re.search(r"\d",w[4])]
        by_y={}
        for w in numeric_words: by_y.setdefault(round(w[1],1),[]).append(w)
        center_candidates=[]
        for ws in by_y.values():
            if len(ws)==len(tickers):
                center_candidates.append(sorted((w[0]+w[2])/2 for w in ws))
        if not center_candidates: continue
        centers=center_candidates[0]
        rows=[]
        all_y={}
        for w in words: all_y.setdefault(round(w[1],1),[]).append(w)
        for y,ws in sorted(all_y.items()):
            ws=sorted(ws,key=lambda z:z[0])
            label=" ".join(w[4] for w in ws if w[0]<150)
            if not label: continue
            vals=["" for _ in tickers]
            for w in ws:
                cx=(w[0]+w[2])/2
                if cx<150: continue
                j=min(range(len(centers)),key=lambda k:abs(cx-centers[k]))
                if abs(cx-centers[j])<55: vals[j]=(vals[j]+" "+w[4]).strip()
            rows.append((_clean_label(label),vals))

        page_records=[{"ticker":t,"company":t,"sector":f"Uploaded Memo – Page {pageno+1}","source_page":pageno+1,"source":"Uploaded PDF"} for t in tickers]
        growth_mode=False
        for label,vals in rows:
            if label=="growth": growth_mode=True; continue
            key=None
            if growth_mode and label in {"revenue","sales"}: key="revenue_growth_pct"
            elif growth_mode and label=="fcf": key="fcf_growth_pct"
            elif not growth_mode:
                for known,mapped in KNOWN_LABELS.items():
                    if label==known or label.startswith(known+" "):
                        key=mapped; break
            if key:
                for i,v in enumerate(vals):
                    n=_num(v)
                    if not pd.isna(n) and key not in page_records[i]: page_records[i][key]=n
        records.extend(page_records)
    if not records:
        raise ValueError("No memo-style stock tables were detected. Use a PDF with ticker columns and labeled financial rows.")
    df=pd.DataFrame(records)
    # Merge duplicates and preserve first non-null value.
    df=df.groupby("ticker",as_index=False).first()
    for col in ["price","revenue_b","fcf_b","cash_flow_b","fcf_yield_pct","ev_fcf","debt_fcf","revenue_growth_pct","fcf_growth_pct","dividend_yield_pct"]:
        if col not in df: df[col]=np.nan
    return df

# ===== Embedded module: qualifications.py =====


def _v(row, key):
    try:
        x = row.get(key, np.nan)
        return np.nan if pd.isna(x) else float(x)
    except Exception:
        return np.nan


def _clamp(x): return round(max(0, min(100, x)), 0)

def _label(score):
    if score >= 80: return "Excellent Fit"
    if score >= 65: return "Good Fit"
    if score >= 50: return "Conditional"
    if score >= 35: return "Weak Fit"
    return "Avoid / Insufficient"


def qualification_scores(row) -> dict:
    fy, rg, fg = _v(row,"fcf_yield_pct"), _v(row,"revenue_growth_pct"), _v(row,"fcf_growth_pct")
    ev, lev, mc = _v(row,"ev_fcf"), _v(row,"debt_fcf"), _v(row,"market_cap_b")
    dv, atr, dol = _v(row,"dividend_yield_pct"), _v(row,"atr_pct"), _v(row,"dollar_volume_m")
    mom20, mom60 = _v(row,"momentum_20_pct"), _v(row,"momentum_60_pct")

    long_term = 50
    if not pd.isna(fy): long_term += np.interp(fy, [-2,2,5,10,15], [-25,-8,10,22,28])
    if not pd.isna(rg): long_term += np.interp(rg, [-20,0,10,25,60], [-22,-8,5,15,22])
    if not pd.isna(fg): long_term += np.interp(fg, [-30,0,15,50,100], [-16,-5,4,12,17])
    if not pd.isna(ev): long_term += np.interp(ev, [8,15,25,45,80], [14,10,2,-10,-20])
    if not pd.isna(lev): long_term += np.interp(lev, [0,2,5,8,15], [10,7,0,-10,-20])
    if not pd.isna(dv): long_term += min(dv, 6) * .6

    leaps = 45
    if not pd.isna(rg): leaps += np.interp(rg, [-20,0,12,30,70], [-20,-8,5,16,22])
    if not pd.isna(fg): leaps += np.interp(fg, [-30,0,15,50,100], [-15,-5,4,12,17])
    if not pd.isna(mc): leaps += np.interp(mc, [1,5,20,100,500], [-12,-4,4,10,14])
    if not pd.isna(dol): leaps += np.interp(dol, [5,20,100,500,2000], [-18,-8,2,10,16])
    if bool(row.get("above_ema200", False)): leaps += 8
    if not pd.isna(mom60): leaps += np.interp(mom60, [-30,-10,10,30,70], [-14,-6,3,9,14])
    if not pd.isna(ev) and ev > 60: leaps -= 8

    day = 35
    if not pd.isna(dol): day += np.interp(dol, [2,10,50,250,1000], [-22,-10,3,15,25])
    if not pd.isna(atr): day += np.interp(atr, [.5,1,2,4,8], [-15,-6,4,14,20])
    if not pd.isna(mom20): day += np.interp(abs(mom20), [0,3,8,15,30], [-4,1,7,13,18])
    if bool(row.get("above_ema20", False)) == bool(row.get("above_ema50", False)): day += 5
    if not pd.isna(mc) and mc < .3: day -= 12

    result = {}
    for k,s in {"long_term":long_term,"leaps_options":leaps,"day_trading":day}.items():
        score = _clamp(s)
        result[k] = {"score":score,"label":_label(score)}
    return result


def qualification_summary(row, quals: dict) -> str:
    best = max(quals, key=lambda k: quals[k]["score"])
    names = {"long_term":"long-term investing", "leaps_options":"LEAPS/options", "day_trading":"day trading"}
    fy, rg, lev = _v(row,"fcf_yield_pct"), _v(row,"revenue_growth_pct"), _v(row,"debt_fcf")
    reasons=[]
    if not pd.isna(fy): reasons.append(f"FCF yield {fy:.1f}%")
    if not pd.isna(rg): reasons.append(f"revenue growth {rg:.1f}%")
    if not pd.isna(lev): reasons.append(f"debt/FCF {lev:.1f}x")
    if not pd.isna(_v(row,"dollar_volume_m")): reasons.append(f"${_v(row,'dollar_volume_m'):.0f}M average daily dollar volume")
    basis = ", ".join(reasons[:3]) or "the available financial and market fields"
    return f"The strongest current fit is **{names[best]}** at **{quals[best]['score']:.0f}/100 ({quals[best]['label']})**, based on {basis}. Treat each score as a research filter, not a trade signal."

# ===== Streamlit application =====

# Ensure local project modules work on Streamlit Cloud and GitHub deployments.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


st.set_page_config(page_title="Memo Screener",page_icon="📈",layout="wide",initial_sidebar_state="expanded")

st.markdown("""
<style>
:root{--bg:#040b13;--panel:#081522;--line:#173047;--muted:#8ea0b5;--blue:#2e7df6;--green:#32d583;--red:#ff6262}
html,body,[class*="css"]{font-family:Inter,system-ui,sans-serif}.stApp{background:radial-gradient(circle at 55% -20%,#10263a 0,#06111d 35%,#030a12 78%);color:#eaf1fa}
.block-container{max-width:1800px;padding:1rem 1.5rem 2rem}.stSidebar{border-right:1px solid var(--line)}[data-testid="stSidebar"]{background:linear-gradient(180deg,#06101a,#050d16)}
.ms-title{font-size:clamp(1.7rem,2.2vw,2.5rem);font-weight:750;letter-spacing:-.03em}.ms-sub{color:var(--muted);margin-top:-.25rem}.panel{background:linear-gradient(145deg,rgba(10,25,39,.94),rgba(5,15,25,.96));border:1px solid var(--line);border-radius:14px;padding:1rem;box-shadow:0 16px 44px rgba(0,0,0,.22)}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(12,28,43,.95),rgba(6,18,29,.96));border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-height:112px}[data-testid="stMetricLabel"]{color:#c4cfdd}[data-testid="stMetricValue"]{font-size:1.75rem}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}.stTabs [data-baseweb="tab-list"]{gap:.35rem}.stTabs [data-baseweb="tab"]{background:#07131f;border:1px solid #142a3e;border-radius:9px;padding:.55rem .9rem}.stTabs [aria-selected="true"]{background:#0d3b86!important;border-color:#2675ef!important}
.badge{display:inline-block;padding:.25rem .55rem;border-radius:7px;background:#0b3228;color:#49e49c;font-weight:700}.muted{color:var(--muted);font-size:.86rem}.section{font-size:1.05rem;font-weight:700;margin:.4rem 0 .8rem}.stButton button{border-radius:9px;border:1px solid #23558c;background:#0b2f58}.stTextInput input,.stSelectbox div[data-baseweb="select"]>div,.stMultiSelect div[data-baseweb="select"]>div{background:#071521;border-color:#19334b}
@media(max-width:900px){.block-container{padding:.7rem}.ms-title{font-size:1.65rem}[data-testid="stMetric"]{min-height:90px}.stTabs [data-baseweb="tab"]{padding:.4rem .55rem;font-size:.8rem}}
</style>""",unsafe_allow_html=True)

DATA=Path(__file__).parent/"data"/"memo_stocks.csv"
@st.cache_data
def load_default(): return pd.read_csv(DATA)
@st.cache_data(ttl=900,show_spinner=False)
def cached_symbol(symbol): return fetch_symbol(symbol)

for key,val in {"dataset":load_default(),"dataset_name":"Built-in memo","watchlist":[]}.items():
    if key not in st.session_state: st.session_state[key]=val

with st.sidebar:
    st.markdown("## 📈 Memo Screener")
    page=st.radio("Navigation",["Overview","All Stocks","Stock Analyzer","Upload Memo","Scoring","AI Insights","Settings"],label_visibility="collapsed")
    st.divider()
    st.markdown("### Search any symbol")
    symbol=st.text_input("Ticker",placeholder="AAPL, NVDA, UPS...",label_visibility="collapsed").upper().strip()
    search_clicked=st.button("Analyze Symbol",use_container_width=True)
    st.markdown("### Filters")
    min_score=st.slider("Minimum memo score",0,100,0)
    groups=sorted(st.session_state.dataset.get("sector",pd.Series(dtype=str)).dropna().unique())
    selected_groups=st.multiselect("Sector / group",groups)
    st.divider()
    st.caption(f"Data source: {st.session_state.dataset_name}")
    st.caption("Public ticker search: Yahoo Finance")

if search_clicked and symbol:
    st.session_state["analyze_symbol"]=symbol
    page="Stock Analyzer"

base=st.session_state.dataset.copy()
ranked=score_stocks(base)
view=ranked[ranked.score>=min_score]
if selected_groups: view=view[view.sector.isin(selected_groups)]

st.markdown('<div class="ms-title">Stock Screener</div><div class="ms-sub">Analyzing value. Ranking opportunities. Powered by memo data and public market data.</div>',unsafe_allow_html=True)
st.write("")

if page in {"Overview","All Stocks","AI Insights"}:
    top_score=ranked.score.max() if len(ranked) else 0
    c1,c2,c3,c4,c5=st.columns(5)
    c1.metric("Total Stocks",len(ranked),"In dataset")
    c2.metric("Top Score",f"{top_score:.0f}/100","Highest score")
    c3.metric("Avg Score",f"{ranked.score.mean():.0f}/100","Average score")
    c4.metric("Above 70",int((ranked.score>=70).sum()),"High potential")
    c5.metric("Below 40",int((ranked.score<40).sum()),"Lower opportunity")
    st.write("")

if page=="Overview":
    left,right=st.columns([3.2,1],gap="large")
    with left:
        st.markdown('<div class="section">Stock Rankings</div>',unsafe_allow_html=True)
        table=view.head(30).copy()
        for kind in ["long_term","leaps_options","day_trading"]:
            table[kind]=[qualification_scores(r)[kind]["score"] for _,r in table.iterrows()]
        cols=["rank","ticker","sector","score","rating","fcf_yield_pct","revenue_growth_pct","ev_fcf","long_term","leaps_options","day_trading"]
        st.dataframe(table[cols],use_container_width=True,hide_index=True,height=650,column_config={
            "score":st.column_config.ProgressColumn("Memo Score",0,100,format="%.0f"),
            "long_term":st.column_config.ProgressColumn("Long Term",0,100,format="%.0f"),
            "leaps_options":st.column_config.ProgressColumn("LEAPS",0,100,format="%.0f"),
            "day_trading":st.column_config.ProgressColumn("Day Trade",0,100,format="%.0f"),
            "fcf_yield_pct":st.column_config.NumberColumn("FCF Yield",format="%.1f%%"),
            "revenue_growth_pct":st.column_config.NumberColumn("Revenue Growth",format="%.1f%%"),
            "ev_fcf":st.column_config.NumberColumn("EV/FCF",format="%.1fx")})
    with right:
        st.markdown('<div class="panel"><div class="section">✦ AI Summary</div>',unsafe_allow_html=True)
        if len(ranked):
            leaders=", ".join(ranked.head(4).ticker)
            st.write(f"**{leaders}** currently lead this memo-based ranking. The model favors stronger free-cash-flow yield, sustainable growth, reasonable valuation, and manageable leverage.")
        st.markdown('</div>',unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="panel"><div class="section">Top Strengths</div>✅ Free cash flow<br>✅ Revenue growth<br>✅ Lower leverage<br>✅ Valuation discipline<br>✅ Data coverage</div>',unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="panel"><div class="section">Metrics Overview</div>',unsafe_allow_html=True)
        a,b=st.columns(2);a.metric("Avg FCF Yield",f"{ranked.fcf_yield_pct.mean():.1f}%");b.metric("Avg Growth",f"{ranked.revenue_growth_pct.mean():.1f}%")
        a,b=st.columns(2);a.metric("Profitable",f"{(ranked.fcf_b>0).mean()*100:.0f}%");b.metric("Coverage",f"{ranked.data_coverage_pct.mean():.0f}%")
        st.markdown('</div>',unsafe_allow_html=True)

elif page=="All Stocks":
    st.dataframe(view,use_container_width=True,hide_index=True,height=760,column_config={"score":st.column_config.ProgressColumn("Score",0,100,format="%.1f"),"data_coverage_pct":st.column_config.ProgressColumn("Coverage",0,100,format="%.0f%%")})

elif page=="Upload Memo":
    st.markdown('<div class="panel"><div class="section">Upload a financial memo</div><div class="muted">Upload a PDF using the same column-based format as the original memo. The app extracts ticker tables and immediately rebuilds the ranking.</div></div>',unsafe_allow_html=True)
    uploaded=st.file_uploader("PDF memo",type=["pdf"])
    col1,col2=st.columns([1,1])
    if uploaded and col1.button("Analyze Uploaded Memo",type="primary",use_container_width=True):
        try:
            with st.spinner("Reading financial tables..."):
                parsed=parse_uploaded_memo(uploaded.getvalue())
            st.session_state.dataset=parsed
            st.session_state.dataset_name=uploaded.name
            st.success(f"Extracted {len(parsed)} unique tickers from {uploaded.name}.")
            st.rerun()
        except Exception as exc: st.error(str(exc))
    if col2.button("Restore Built-in Memo",use_container_width=True):
        st.session_state.dataset=load_default();st.session_state.dataset_name="Built-in memo";st.rerun()
    st.dataframe(st.session_state.dataset.head(25),use_container_width=True,hide_index=True)

elif page=="Stock Analyzer":
    target=st.session_state.get("analyze_symbol") or (ranked.iloc[0].ticker if len(ranked) else "AAPL")
    target=st.text_input("Search any ticker / symbol",value=target).upper().strip()
    use_live=st.toggle("Use current public market data",value=True)
    row=None;hist=pd.DataFrame();error=None
    if use_live:
        try:
            with st.spinner(f"Loading {target}..."):
                rec,hist=cached_symbol(target);row=pd.Series(rec)
        except Exception as exc: error=str(exc)
    if row is None and target in set(ranked.ticker): row=ranked[ranked.ticker==target].iloc[0]
    if row is None:
        st.error(error or "Ticker not found in the memo or public source.")
    else:
        if "rank" not in row or pd.isna(row.get("rank",np.nan)):
            one=pd.DataFrame([row]); one=score_stocks(pd.concat([base,one],ignore_index=True)).query("ticker == @target")
            if len(one): row=one.iloc[0]
        quals=qualification_scores(row)
        st.markdown(f"### {row.get('company',target)} · `{target}`")
        q1,q2,q3,q4=st.columns(4)
        q1.metric("Fundamental Score",f"{row.get('score',np.nan):.0f}/100" if not pd.isna(row.get('score',np.nan)) else "N/A")
        q2.metric("Long-Term",f"{quals['long_term']['score']:.0f}/100",quals['long_term']['label'])
        q3.metric("LEAPS / Options",f"{quals['leaps_options']['score']:.0f}/100",quals['leaps_options']['label'])
        q4.metric("Day Trading",f"{quals['day_trading']['score']:.0f}/100",quals['day_trading']['label'])
        st.info(qualification_summary(row,quals))
        if not hist.empty:
            fig=go.Figure();fig.add_trace(go.Candlestick(x=hist["Date"],open=hist["Open"],high=hist["High"],low=hist["Low"],close=hist["Close"],name=target))
            for ema in ["EMA20","EMA50","EMA200"]:
                fig.add_trace(go.Scatter(x=hist["Date"],y=hist[ema],name=ema,line=dict(width=1)))
            fig.update_layout(height=520,xaxis_rangeslider_visible=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=10,r=10,t=30,b=10),legend_orientation="h")
            st.plotly_chart(fig,use_container_width=True,config={"responsive":True,"displayModeBar":True})
        left,right=st.columns([1.4,1])
        with left:
            st.markdown("#### AI analysis")
            st.write(analyst_summary(row) if "rank" in row and not pd.isna(row.get("rank",np.nan)) else qualification_summary(row,quals))
            st.markdown("#### Style qualification")
            qdf=pd.DataFrame([{"Style":"Long-Term Investment",**quals["long_term"]},{"Style":"LEAPS / Options",**quals["leaps_options"]},{"Style":"Day Trading",**quals["day_trading"]}])
            st.dataframe(qdf,use_container_width=True,hide_index=True,column_config={"score":st.column_config.ProgressColumn("Score",0,100,format="%.0f")})
        with right:
            keys=["price","market_cap_b","fcf_yield_pct","ev_fcf","debt_fcf","revenue_growth_pct","fcf_growth_pct","dividend_yield_pct","dollar_volume_m","atr_pct","momentum_20_pct"]
            st.dataframe(pd.DataFrame({"Metric":keys,"Value":[row.get(k,np.nan) for k in keys]}),use_container_width=True,hide_index=True)

elif page=="Scoring":
    st.markdown("### Scoring model")
    weights={k:st.slider(k.replace("_pct","").replace("_"," ").title(),0,40,int(v)) for k,v in WEIGHTS.items()}
    custom=score_stocks(base,weights)
    st.dataframe(custom[["rank","ticker","score","rating","data_coverage_pct"]],use_container_width=True,hide_index=True)
    st.caption("Weights are normalized automatically. Missing fields are excluded from each stock’s available denominator.")

elif page=="AI Insights":
    top=ranked.head(15).sort_values("score")
    fig=px.bar(top,x="score",y="ticker",orientation="h",text="score",hover_data=["sector","fcf_yield_pct","revenue_growth_pct","ev_fcf"])
    fig.update_layout(height=620,xaxis_range=[0,100],paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True)
    for _,r in ranked.head(5).iterrows():
        with st.expander(f"#{int(r['rank'])} {r.ticker} · {r.score:.0f}/100"):
            st.write(analyst_summary(r));st.write(qualification_summary(r,qualification_scores(r)))

else:
    st.markdown("### Settings")
    st.write("This build uses a dark responsive layout, memo PDF uploads, public symbol search, and separate suitability models for long-term investing, LEAPS/options, and day trading.")
    st.warning("Public financial data can be delayed, incomplete, or inconsistent. Options suitability is a liquidity and trend screen; it does not inspect a live options chain or guarantee favorable contracts.")