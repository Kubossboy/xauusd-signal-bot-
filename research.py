"""Backtest více strategií na XAU/USD. In-sample (70 %) / out-of-sample (30 %).
Náklady: spread+slippage SPREAD $ na obchod. Když SL i TP padnou ve stejné svíčce -> počítá se SL.
"""
import itertools
import sys
import numpy as np
import pandas as pd

SPREAD = 0.40
d15 = pd.read_csv("data/xau_15min.csv", parse_dates=["datetime"]).rename(columns={"datetime": "time"})
d1h = pd.read_csv("data/xau_1h.csv", parse_dates=["datetime"]).rename(columns={"datetime": "time"})


def _closed(t):  # víkend + svátky: feed posílá svíčky, ale obchodovat nejde
    return (t.weekday() == 5 or (t.weekday() == 4 and t.hour >= 22) or (t.weekday() == 6 and t.hour < 22)
            or (t.month, t.day) in {(12, 25), (1, 1)})


d15 = d15[~d15["time"].map(_closed)].reset_index(drop=True)
d1h = d1h[~d1h["time"].map(_closed)].reset_index(drop=True)
SPLIT = d15["time"].iloc[int(len(d15) * 0.7)]


def rma(s, n): return s.ewm(alpha=1 / n, adjust=False).mean()
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)
def rsi(s, n):
    d = s.diff(); up, dn = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, 1e-12))


def simulate(df, entries, max_bars=None, trail=None):
    """entries: list (i, side, sl, tp|None, exit_fn|None). Vrací list R a časů. Jeden obchod naráz."""
    h, l, c, t = df.high.values, df.low.values, df.close.values, df.time.values
    res, busy_until = [], -1
    for i, side, sl, tp, exit_fn in entries:
        if i <= busy_until or i + 1 >= len(df): continue
        e = c[i]; risk = abs(e - sl)
        if risk <= 0: continue
        sgn = 1 if side == "BUY" else -1
        out, j = None, i
        for j in range(i + 1, len(df)):
            if (sgn == 1 and l[j] <= sl) or (sgn == -1 and h[j] >= sl):
                out = sl; break
            if tp is not None and ((sgn == 1 and h[j] >= tp) or (sgn == -1 and l[j] <= tp)):
                out = tp; break
            if exit_fn is not None and exit_fn(j, sgn):
                out = c[j]; break
            if trail is not None:
                nsl = trail(j, sgn)
                if nsl is not None: sl = max(sl, nsl) if sgn == 1 else min(sl, nsl)
            if max_bars and j - i >= max_bars:
                out = c[j]; break
        if out is None: break
        r = (sgn * (out - e) - SPREAD) / risk
        res.append((t[i], r)); busy_until = j
    return res


def stats(res, label):
    def s(rs):
        if not rs: return "   0 obch."
        r = np.array(rs); eq = np.cumsum(r); dd = (np.maximum.accumulate(eq) - eq).max()
        return f"{len(r):4d} obch. win {np.mean(r > 0)*100:4.0f}%  avg {r.mean():+.3f}R  tot {r.sum():+6.1f}R  maxDD {dd:5.1f}R"
    ins = [r for t, r in res if t < np.datetime64(SPLIT)]
    oos = [r for t, r in res if t >= np.datetime64(SPLIT)]
    return dict(label=label, ins=ins, oos=oos, txt=f"{label:<44} IS: {s(ins)} | OOS: {s(oos)}")


# ───────────────── STRATEGIE ─────────────────
def htf_trend_15(df15, df1h, n=50):
    """Pro každou 15m svíčku: trend z předchozí uzavřené 1H svíčky (+1/-1)."""
    h = df1h.copy(); h["tr"] = np.where(h.close > ema(h.close, n), 1, -1)
    h["key"] = h.time + pd.Timedelta(hours=1)       # platné až po uzavření
    m = pd.merge_asof(df15[["time"]], h[["key", "tr"]], left_on="time", right_on="key", direction="backward")
    return m["tr"].fillna(0).values


def s_and_d(df, htf, imp=1.5, base=0.5, first_touch=False, need_htf=False, session=False, rr=2.0, rej=True):
    o, h, l, c = df.open.values, df.high.values, df.low.values, df.close.values
    a = atr(df).values; hours = df.time.dt.hour.values
    zones, ent = [], []
    for i in range(1, len(df)):
        rng, body = h[i] - l[i], abs(c[i] - o[i]); r1, b1 = h[i-1] - l[i-1], abs(c[i-1] - o[i-1])
        if r1 > 0 and b1 <= base * r1 and rng >= imp * a[i] and body >= 0.6 * rng:
            zones.append(dict(t=h[i-1], b=l[i-1], left=i-1, kind=1 if c[i] > o[i] else -1, touched=False))
            zones = zones[-16:]
        sig = None
        for z in list(zones):
            if z["left"] >= i - 1: continue
            if z["kind"] == 1:
                if c[i] < z["b"]: zones.remove(z); continue
                if l[i] <= z["t"] and c[i] >= z["b"]:
                    ok = not (first_touch and z["touched"]); z["touched"] = True
                    if ok and sig is None: sig = (1, z)
            else:
                if c[i] > z["t"]: zones.remove(z); continue
                if h[i] >= z["b"] and c[i] <= z["t"]:
                    ok = not (first_touch and z["touched"]); z["touched"] = True
                    if ok and sig is None: sig = (-1, z)
        if not sig: continue
        sgn, z = sig
        if need_htf and htf[i] != sgn: continue
        if session and not (7 <= hours[i] < 20): continue
        if rej:
            lw, uw = min(o[i], c[i]) - l[i], h[i] - max(o[i], c[i])
            if sgn == 1 and not (c[i] > o[i] and lw > body): continue
            if sgn == -1 and not (c[i] < o[i] and uw > body): continue
        sl = (min(z["b"], l[i]) - 0.2 * a[i]) if sgn == 1 else (max(z["t"], h[i]) + 0.2 * a[i])
        tp = c[i] + sgn * abs(c[i] - sl) * rr
        ent.append((i, "BUY" if sgn == 1 else "SELL", sl, tp, None))
    return simulate(df, ent)


def london_breakout(df, rr=2.0, sl_mode="range", need_htf=False, htf=None, end_hour=20):
    df = df.copy(); df["date"] = df.time.dt.date; hrs = df.time.dt.hour.values
    h, l, c = df.high.values, df.low.values, df.close.values
    ent = []
    for date, g in df.groupby("date"):
        asia = g[g.time.dt.hour < 7]
        if len(asia) < 20: continue
        hi, lo = asia.high.max(), asia.low.min(); mid = (hi + lo) / 2
        sess = g[(g.time.dt.hour >= 7) & (g.time.dt.hour < 12)]
        for i in sess.index:
            sgn = 1 if c[i] > hi else -1 if c[i] < lo else 0
            if not sgn: continue
            if need_htf and htf[i] != sgn: break
            sl = (lo if sgn == 1 else hi) if sl_mode == "range" else mid
            tp = c[i] + sgn * abs(c[i] - sl) * rr
            ent.append((i, "BUY" if sgn == 1 else "SELL", sl, tp, lambda j, s, eh=end_hour: hrs[j] >= eh))
            break
    return simulate(df, ent)


def trend_pullback(df, htf, rr=2.0, rsi_th=40, look=10):
    e20 = ema(df.close, 20).values; r = rsi(df.close, 14).values; a = atr(df).values
    l, h, c = df.low.values, df.high.values, df.close.values
    ent = []
    for i in range(look, len(df)):
        if htf[i] == 1 and min(r[i-3:i]) < rsi_th and c[i] > e20[i] and c[i-1] <= e20[i-1]:
            sl = l[i-look:i+1].min() - 0.1 * a[i]; ent.append((i, "BUY", sl, c[i] + (c[i]-sl)*rr, None))
        if htf[i] == -1 and max(r[i-3:i]) > 100 - rsi_th and c[i] < e20[i] and c[i-1] >= e20[i-1]:
            sl = h[i-look:i+1].max() + 0.1 * a[i]; ent.append((i, "SELL", sl, c[i] - (sl-c[i])*rr, None))
    return simulate(df, ent)


def donchian(df, n_in=20, n_out=10, atr_mult=2.0):
    hh = df.high.rolling(n_in).max().shift().values; ll = df.low.rolling(n_in).min().shift().values
    xh = df.high.rolling(n_out).max().values; xl = df.low.rolling(n_out).min().values
    a = atr(df).values; c = df.close.values
    ent = []
    for i in range(n_in + 1, len(df)):
        if c[i] > hh[i]: ent.append((i, "BUY", c[i] - atr_mult * a[i], None, None))
        elif c[i] < ll[i]: ent.append((i, "SELL", c[i] + atr_mult * a[i], None, None))
    trail = lambda j, s: xl[j] if s == 1 else xh[j]
    return simulate(df, ent, trail=trail)


def rsi2_mr(df, th=10, trend_n=200, max_bars=None):
    r2 = rsi(df.close, 2).values; tr = ema(df.close, trend_n).values; e5 = ema(df.close, 5).values
    a = atr(df).values; c = df.close.values
    ent = []
    for i in range(trend_n, len(df)):
        if c[i] > tr[i] and r2[i] < th:
            ent.append((i, "BUY", c[i] - 3 * a[i], None, lambda j, s: c[j] > e5[j]))
        elif c[i] < tr[i] and r2[i] > 100 - th:
            ent.append((i, "SELL", c[i] + 3 * a[i], None, lambda j, s: c[j] < e5[j]))
    return simulate(df, ent, max_bars=max_bars)


if __name__ == "__main__":
    print(f"Data 15m {d15.time.iloc[0]} → {d15.time.iloc[-1]} | split {SPLIT} | spread {SPREAD}$\n")
    htf = htf_trend_15(d15, d1h)
    rows = []
    for imp, ft, nh, se, rr in itertools.product([1.2, 1.5], [False, True], [False, True], [False, True], [1.5, 2.5]):
        rows.append(stats(s_and_d(d15, htf, imp=imp, first_touch=ft, need_htf=nh, session=se, rr=rr),
                          f"S&D imp{imp} ft{int(ft)} htf{int(nh)} ses{int(se)} rr{rr}"))
    for rr, slm, nh in itertools.product([1.0, 1.5, 2.0], ["range", "mid"], [False, True]):
        rows.append(stats(london_breakout(d15, rr=rr, sl_mode=slm, need_htf=nh, htf=htf), f"LondonBO rr{rr} sl={slm} htf{int(nh)}"))
    for rr, th in itertools.product([1.5, 2.0, 3.0], [35, 40]):
        rows.append(stats(trend_pullback(d15, htf, rr=rr, rsi_th=th), f"TrendPB15 rr{rr} rsi{th}"))
    for ni, no, am in itertools.product([20, 55], [10, 20], [2.0, 3.0]):
        rows.append(stats(donchian(d1h, ni, no, am), f"Donchian1H in{ni} out{no} atr{am}"))
    for th, tn in itertools.product([5, 10], [100, 200]):
        rows.append(stats(rsi2_mr(d1h, th, tn), f"RSI2-MR 1H th{th} ema{tn}"))
    for r in rows: print(r["txt"])
    pd.to_pickle(rows, "/tmp/rows.pkl")
