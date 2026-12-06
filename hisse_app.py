"""Canlı hisse takip + çoklu zaman dilimi al/sat analizi.
Kurulum:  pip install streamlit yfinance plotly pandas
Çalıştır: streamlit run hisse_app.py
BIST hisseleri için kod yazmanız yeterli (THYAO -> THYAO.IS). Veri Yahoo Finance, BIST'te ~15 dk gecikmeli.
"""
import time
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Hisse Analiz", layout="centered")

TF = {  # ad: (interval, period, ağırlık)
    "Günlük": ("1d", "1y", 1.0),
    "Haftalık": ("1wk", "5y", 1.5),
    "Aylık": ("1mo", "10y", 1.0),
}
YEARLY_W = 1.0


@st.cache_data(ttl=60)
def fetch(ticker, interval, period):
    df = yf.download(ticker, interval=interval, period=period,
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def add_ind(df):
    c = df["Close"]
    df["SMA20"] = c.rolling(20).mean()
    df["SMA50"] = c.rolling(50).mean()
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI"] = 100 - 100 / (1 + up / dn)
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["MACDH"] = m - m.ewm(span=9, adjust=False).mean()
    sd = c.rolling(20).std()
    df["BBU"] = df["SMA20"] + 2 * sd
    df["BBL"] = df["SMA20"] - 2 * sd
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - c.shift()).abs(),
                    (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return df


def score(df):
    """-5..+5 arası skor ve gerekçeler."""
    r, p, why, s = df.iloc[-1], df["Close"].iloc[-1], [], 0
    if pd.notna(r.RSI):
        if r.RSI < 30: s += 2; why.append(f"RSI {r.RSI:.0f} aşırı satım")
        elif r.RSI < 40: s += 1; why.append(f"RSI {r.RSI:.0f} zayıf")
        elif r.RSI > 70: s -= 2; why.append(f"RSI {r.RSI:.0f} aşırı alım")
        elif r.RSI > 62: s -= 1; why.append(f"RSI {r.RSI:.0f} ısınıyor")
    if pd.notna(r.MACDH):
        s += 1 if r.MACDH > 0 else -1
        why.append("MACD pozitif" if r.MACDH > 0 else "MACD negatif")
        prev = df["MACDH"].iloc[-2]
        if r.MACDH > 0 >= prev: s += 1; why.append("MACD al kesişimi")
        if r.MACDH < 0 <= prev: s -= 1; why.append("MACD sat kesişimi")
    if pd.notna(r.SMA50):
        s += 1 if r.SMA20 > r.SMA50 else -1
        why.append("SMA20 > SMA50 (trend yukarı)" if r.SMA20 > r.SMA50 else "SMA20 < SMA50 (trend aşağı)")
    if pd.notna(r.BBL):
        if p < r.BBL: s += 1; why.append("Fiyat alt bandın altında")
        elif p > r.BBU: s -= 1; why.append("Fiyat üst bandın üstünde")
    return max(-5, min(5, s)), why


def yearly_score(monthly):
    c = monthly["Close"]
    if len(c) < 37:
        return 0, ["Yıllık analiz için veri yetersiz"]
    s, why = 0, []
    s += 1 if c.iloc[-1] > c.rolling(12).mean().iloc[-1] else -1
    why.append("Fiyat 12 aylık ortalamanın " + ("üstünde" if s > 0 else "altında"))
    ret = c.iloc[-1] / c.iloc[-13] - 1
    s += 2 if ret > 0.15 else 1 if ret > 0 else -1 if ret > -0.15 else -2
    why.append(f"12 aylık getiri %{ret * 100:.1f}")
    return s, why


def label(x):
    if x >= 0.4: return "GÜÇLÜ AL", "green"
    if x >= 0.15: return "AL", "green"
    if x <= -0.4: return "GÜÇLÜ SAT", "red"
    if x <= -0.15: return "SAT", "red"
    return "BEKLE", "orange"


def chart(df, name):
    d = df.tail(150)
    f = go.Figure([go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low,
                                  close=d.Close, name="Fiyat")])
    for col in ("SMA20", "SMA50", "BBU", "BBL"):
        f.add_scatter(x=d.index, y=d[col], name=col, line=dict(width=1))
    f.update_layout(height=320, margin=dict(l=0, r=0, t=20, b=0),
                    xaxis_rangeslider_visible=False, title=name)
    return f


# ---------------- Arayüz ----------------
st.title("📈 Canlı Hisse Analiz Asistanı")
with st.expander("⚙️ Ayarlar", expanded=True):
    raw = st.text_input("Hisseler (virgülle)", "THYAO, ASELS")
    refresh = st.slider("Yenileme (sn)", 30, 300, 60)
    live = st.toggle("Otomatik yenile", True)
    st.caption("Yatırım tavsiyesi değildir. Sinyaller yalnızca teknik göstergelere dayanır.")

for t in [x.strip().upper() for x in raw.split(",") if x.strip()]:
    tk = t if "." in t else t + ".IS"
    try:
        data = {n: add_ind(fetch(tk, i, p)) for n, (i, p, _) in TF.items()}
        if any(len(d) < 30 for d in data.values()):
            st.warning(f"{t}: veri bulunamadı veya yetersiz. Kodu kontrol edin (yeni halka arzlarda geçmiş az olabilir)."); continue
        res = {n: score(d) for n, d in data.items()}
        res["Yıllık"] = yearly_score(data["Aylık"])
        w = {**{n: v[2] for n, v in TF.items()}, "Yıllık": YEARLY_W}
        total = sum(w[n] * res[n][0] / 5 for n in res) / sum(w.values())
        sig, color = label(total)
        # Zaman dilimleri çelişiyorsa temkinli ol
        signs = [1 if res[n][0] > 0 else -1 if res[n][0] < 0 else 0 for n in res]
        pos, neg = signs.count(1), signs.count(-1)
        agree = max(pos, neg) / len(signs)
        if pos >= 2 and neg >= 2 and sig != "BEKLE":
            sig, color = "BEKLE (zaman dilimleri çelişiyor)", "orange"
        elif sig == "BEKLE":
            sig += (" (hafif yükseliş eğilimi)" if total > 0.05 else
                    " (hafif düşüş eğilimi)" if total < -0.05 else " (net yön yok)")
        d = data["Günlük"]
        p, atr = d["Close"].iloc[-1], d["ATR"].iloc[-1]

        st.subheader(t)
        c1, c2 = st.columns(2)
        c1.metric("Son fiyat", f"{p:.2f} ₺", f"{(p / d['Close'].iloc[-2] - 1) * 100:.2f}%")
        c2.markdown(f"### :{color}[{sig}]")
        c3, c4 = st.columns(2)
        c3.metric("Uyum / Bileşik skor", f"%{agree * 100:.0f} / {total:+.2f}")
        c4.metric("Stop / Hedef", f"{p - 2 * atr:.2f} / {p + 3 * atr:.2f}")
        st.dataframe(pd.DataFrame({n: {"Skor (-5..5)": res[n][0],
                                       "Gerekçe": "; ".join(res[n][1])} for n in res}).T,
                     use_container_width=True)
        tabs = st.tabs(list(TF))
        for tab, n in zip(tabs, TF):
            tab.plotly_chart(chart(data[n], f"{t} {n}"), use_container_width=True)
    except Exception as e:
        st.error(f"{t}: veri alınamadı ({e})")

if live:
    time.sleep(refresh)
    st.rerun()
