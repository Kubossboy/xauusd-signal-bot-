"""Vylepšení RSI(2) 1H. Výběr jen podle IS (do SPLIT), OOS = kontrola."""
import itertools
import numpy as np
import pandas as pd
import research as R

h = R.d1h.copy()
SPLIT = R.SPLIT
c, hi, lo = h.close.values, h.high.values, h.low.values
hrs = h.time.dt.hour.values
wd = h.time.dt.weekday.values
A = R.atr(h).values
RSI2 = R.rsi(h.close, 2).values
E = {n: R.ema(h.close, n).values for n in (5, 10, 50, 100, 200)}
# 4H trend (předchozí uzavřená 4H svíčka)
h4 = h.set_index("time").resample("4h").agg(dict(open="first", high="max", low="min", close="last")).dropna().reset_index()
h4["tr"] = np.where(h4.close > R.ema(h4.close, 50), 1, -1); h4["key"] = h4.time + pd.Timedelta(hours=4)
TR4 = pd.merge_asof(h[["time"]], h4[["key", "tr"]], left_on="time", right_on="key").tr.fillna(0).values
ATRP = pd.Series(A).rolling(500, min_periods=100).rank(pct=True).values   # percentil volatility
SLOPE = np.sign(E[200] - np.roll(E[200], 20))


def run(th=5, trend=200, sl=2.0, exit="e5", tstop=None, session=None, vol=None, tf4=False, slope=False, cum=False, skip_fri=False):
    ent = []
    r2 = RSI2 + np.roll(RSI2, 1) if cum else RSI2
    t_hi, t_lo = (th * 2, 200 - th * 2) if cum else (th, 100 - th)
    for i in range(250, len(h)):
        up = c[i] > E[trend][i]
        sgn = 1 if (up and r2[i] < t_hi) else -1 if (not up and r2[i] > t_lo) else 0
        if not sgn: continue
        if tf4 and TR4[i] != sgn: continue
        if slope and SLOPE[i] != sgn: continue
        if session and not (session[0] <= hrs[i] < session[1]): continue
        if vol == "lo" and not (ATRP[i] < 0.8): continue
        if vol == "hi" and not (ATRP[i] > 0.2): continue
        if skip_fri and wd[i] == 4 and hrs[i] >= 15: continue
        if exit == "e5":   ex = lambda j, s: (c[j] > E[5][j]) if s == 1 else (c[j] < E[5][j])
        elif exit == "e10": ex = lambda j, s: (c[j] > E[10][j]) if s == 1 else (c[j] < E[10][j])
        elif exit == "phi": ex = lambda j, s: (c[j] > hi[j-1]) if s == 1 else (c[j] < lo[j-1])
        elif exit == "rsi": ex = lambda j, s: (RSI2[j] > 70) if s == 1 else (RSI2[j] < 30)
        stop = c[i] - sgn * sl * A[i]
        ent.append((i, "BUY" if sgn == 1 else "SELL", stop, None, ex))
    return R.simulate(h, ent, max_bars=tstop)


def summ(res):
    out = {}
    for k, sel in (("IS", lambda t: t < np.datetime64(SPLIT)), ("OOS", lambda t: t >= np.datetime64(SPLIT))):
        r = np.array([x for t, x in res if sel(t)])
        if len(r) == 0: out[k] = (0, 0, 0, 0, 0); continue
        eq = np.cumsum(r); dd = (np.maximum.accumulate(eq) - eq).max()
        out[k] = (len(r), r.sum(), r.mean(), (r > 0).mean() * 100, dd)
    return out


def line(name, s):
    f = lambda x: f"{x[0]:4d} {x[1]:+6.1f}R avg{x[2]:+.3f} w{x[3]:3.0f}% dd{x[4]:4.1f}"
    return f"{name:<46} IS {f(s['IS'])} | OOS {f(s['OOS'])}"


if __name__ == "__main__":
    base = dict(th=5, trend=200, sl=2.0, exit="e5")
    print(line("BASE th5 ema200 sl2 exitEMA5", summ(run(**base))))
    print("\n-- jednotlivé změny --")
    tests = {
        "exit EMA10": dict(exit="e10"), "exit close>prev high": dict(exit="phi"), "exit RSI2>70": dict(exit="rsi"),
        "SL 1.5 ATR": dict(sl=1.5), "SL 3 ATR": dict(sl=3.0),
        "time stop 10h": dict(tstop=10), "time stop 24h": dict(tstop=24),
        "seance 7-20 UTC": dict(session=(7, 20)), "seance 12-20 UTC (NY)": dict(session=(12, 20)),
        "bez extrémní vola (<80 pct)": dict(vol="lo"), "bez mrtvého trhu (>20 pct)": dict(vol="hi"),
        "4H trend souhlasí": dict(tf4=True), "EMA200 sklon souhlasí": dict(slope=True),
        "kumulativní RSI2 (2 svíčky)": dict(cum=True), "bez pátku po 15h": dict(skip_fri=True),
        "trend EMA100": dict(trend=100), "th 3": dict(th=3), "th 8": dict(th=8),
    }
    rows = []
    for n, kw in tests.items():
        s = summ(run(**{**base, **kw})); rows.append((n, kw, s)); print(line(n, s))
    pd.to_pickle(rows, "/tmp/imp_rows.pkl")
