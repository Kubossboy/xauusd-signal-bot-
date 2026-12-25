"""Porovnání více strategií na XAU/USD, čistá data 2020-2026.
Vstup = open další svíčky, spread SPREAD $, swap na longy, při gapu plnění na open, SL má přednost před TP.
Výběr: TRAIN + VALID. HOLDOUT se při výběru nepoužívá."""
import numpy as np, pandas as pd
SPREAD, SWAP_LONG = 0.50, 0.06 / 365      # $ na obchod; swap longu ~6 % ročně
T1, T2 = np.datetime64("2024-01-01"), np.datetime64("2025-07-01")

def load():
    d = pd.read_csv("data/xau_1h.csv", parse_dates=["datetime"]).rename(columns={"datetime": "time"})
    ny = d.time.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    wd, hr = ny.dt.weekday, ny.dt.hour
    closed = (wd == 5) | ((wd == 4) & (hr >= 17)) | ((wd == 6) & (hr < 18)) | (hr == 17)
    closed |= ((ny.dt.month == 12) & (ny.dt.day == 25)) | ((ny.dt.month == 1) & (ny.dt.day == 1))
    d["ny"] = hr; d["nywd"] = wd
    # obchodní den začíná 18:00 NY
    d["day"] = (ny + pd.Timedelta(hours=6)).dt.date
    return d[~closed].reset_index(drop=True)

def rs(d, n):
    """n=4/8 hodin nebo 'D', zarovnáno na obchodní den (18:00 NY). time = začátek POSLEDNÍ 1H svíčky."""
    k = ((d.ny - 18) % 24) // n if n != "D" else 0
    g = d.assign(k=k).groupby(["day", "k"], sort=True)
    o = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), time=("time", "last"), n=("open", "size"), ny=("ny", "last"))
    return o.sort_values("time").reset_index()

rma = lambda s, n: s.ewm(alpha=1/n, adjust=False).mean()
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
def atr(d, n=14):
    p = d.close.shift(); return rma(pd.concat([d.high-d.low, (d.high-p).abs(), (d.low-p).abs()], axis=1).max(axis=1), n)
def rsi(s, n):
    x = s.diff(); return 100 - 100/(1 + rma(x.clip(lower=0), n)/rma(-x.clip(upper=0), n).replace(0, 1e-12))

def sim(d, sig, sl_atr=2., tp_r=None, exL=None, exS=None, trail=None, maxb=None, sl_px=None):
    """sig +1/-1/0 na close; exL/exS = bool výstup na close; trail = násobek ATR (chandelier)."""
    o, h, l, c, t = (d[k].values for k in ("open", "high", "low", "close", "time"))
    a = atr(d).values; sig = np.asarray(sig); N = len(d); out = []; nxt = 0
    for i in np.flatnonzero(sig):
        if i < nxt or i < 250 or i + 1 >= N: continue
        s = sig[i]; e = o[i+1]; sl = sl_px[i] if sl_px is not None else e - s*sl_atr*a[i]
        R = (e - sl)*s
        if not R > 0.3*a[i]: continue
        tp = e + s*tp_r*R if tp_r else None; best = e; x = None
        for j in range(i+1, N):
            if (l[j] <= sl if s > 0 else h[j] >= sl):
                x = (min(sl, o[j]) if s > 0 else max(sl, o[j])) if j > i+1 else sl; break
            if tp is not None and (h[j] >= tp if s > 0 else l[j] <= tp): x = tp; break
            ex = exL if s > 0 else exS
            if (ex is not None and ex[j]) or (maxb and j - i >= maxb): x = c[j]; break
            if trail:
                best = max(best, h[j]) if s > 0 else min(best, l[j])
                n = best - s*trail*a[j]; sl = max(sl, n) if s > 0 else min(sl, n)
        if x is None: break
        nights = (t[j] - t[i]) / np.timedelta64(1, "D")
        sw = e*SWAP_LONG*nights if s > 0 and nights > .5 else 0
        out.append((t[i], (s*(x-e) - SPREAD - sw)/R, s)); nxt = j
    return out

def strategies(H):
    D = {"1H": H, "4H": rs(H, 4), "D": rs(H, "D")}
    sg = lambda b, s: np.where(b, 1, np.where(s, -1, 0))
    for tf, d in D.items():
        c, h, l = d.close, d.high, d.low; A = atr(d); r2 = rsi(c, 2); e5 = ema(c, 5)
        for tr in (100, 200):
            up = c > ema(c, tr)
            for th in (3, 5, 10):
                yield f"RSI2 {tf} th{th} ema{tr}", d, dict(sig=sg(up & (r2 < th), ~up & (r2 > 100-th)), exL=(c > e5).values, exS=(c < e5).values, maxb=24)
        m, sd = c.rolling(20).mean(), c.rolling(20).std(); up = c > ema(c, 200)
        for k in (2, 2.5):
            yield f"Bollinger MR {tf} {k}", d, dict(sig=sg(up & (c < m-k*sd), ~up & (c > m+k*sd)), exL=(c > m).values, exS=(c < m).values, maxb=48)
        ibs = (c-l)/(h-l).replace(0, np.nan)
        yield f"IBS {tf}", d, dict(sig=sg(up & (ibs < .15), ~up & (ibs > .85)), exL=(ibs > .6).values, exS=(ibs < .4).values, maxb=10)
        for n in (20, 55, 100):
            hh, ll = h.rolling(n).max().shift(), l.rolling(n).min().shift()
            for tl in (3, 5):
                yield f"Donchian {tf} {n} trail{tl}", d, dict(sig=sg(c > hh, c < ll), sl_atr=2.5, trail=tl)
        for f, s in ((10, 30), (20, 100), (50, 200)):
            x = np.sign(ema(c, f)-ema(c, s)); cr = x.where(x != x.shift(), 0)
            yield f"EMA cross {tf} {f}/{s}", d, dict(sig=cr.fillna(0).values.astype(int), sl_atr=3, exL=(x < 0).values, exS=(x > 0).values)
        mc = ema(c, 12)-ema(c, 26); hs = mc-ema(mc, 9); up = c > ema(c, 200)
        yield f"MACD trend {tf}", d, dict(sig=sg(up & (hs > 0) & (hs.shift() <= 0), ~up & (hs < 0) & (hs.shift() >= 0)), exL=(hs < 0).values, exS=(hs > 0).values)
        kc = ema(c, 20)
        for k in (1.5, 2.5):
            U, L = c > kc+k*A, c < kc-k*A
            yield f"Keltner breakout {tf} {k}", d, dict(sig=sg(U & ~U.shift(fill_value=False), L & ~L.shift(fill_value=False)), exL=(c < kc).values, exS=(c > kc).values)
        nr = (h-l) == (h-l).rolling(7).min()
        yield f"NR7 breakout {tf}", d, dict(sig=sg(nr.shift(fill_value=False) & (c > h.shift()), nr.shift(fill_value=False) & (c < l.shift())), sl_atr=1.5, tp_r=2)
        for rr in (2, 3):   # S&D první dotek + trend + rejection
            o = d.open.values; C, Hh, Ll, a = c.values, h.values, l.values, A.values; upv = (c > ema(c, 200)).values
            z = []; sig = np.zeros(len(d), int); sp = np.full(len(d), np.nan)
            for i in range(1, len(d)):
                b = abs(C[i]-o[i]); q = 0
                for w in list(z):
                    if (w[2] > 0 and C[i] < w[1]) or (w[2] < 0 and C[i] > w[0]): z.remove(w); continue
                    if w[3] < i-1 and Ll[i] <= w[0] and Hh[i] >= w[1]: q = w[2]; wz = w; z.remove(w)
                if q > 0 and upv[i] and C[i] > o[i] and min(o[i], C[i])-Ll[i] > b: sig[i] = 1; sp[i] = min(wz[1], Ll[i])-.2*a[i]
                if q < 0 and not upv[i] and C[i] < o[i] and Hh[i]-max(o[i], C[i]) > b: sig[i] = -1; sp[i] = max(wz[0], Hh[i])+.2*a[i]
                r1 = Hh[i-1]-Ll[i-1]; rg = Hh[i]-Ll[i]
                if abs(C[i-1]-o[i-1]) <= .5*r1 and rg >= 1.2*a[i] and b >= .6*rg: z.append((Hh[i-1], Ll[i-1], 1 if C[i] > o[i] else -1, i-1)); z = z[-16:]
            yield f"S&D {tf} rr{rr}", d, dict(sig=sig, sl_px=sp, tp_r=rr)
    d = D["D"]; c = d.close
    for n in (20, 60, 120):
        s = np.sign(c-c.shift(n)).fillna(0)
        yield f"Momentum D {n}", d, dict(sig=s.values.astype(int), sl_atr=3, exL=(s < 0).values, exS=(s > 0).values)
    # seance (1H, NY čas)
    d = H; c = d.close; ny = d.ny; g = d.groupby("day")
    up = (c > ema(c, 200))
    for nm, start, end, cut in (("Asie->Londýn", 18, 3, 7), ("Londýn->NY", 3, 8, 12)):
        inn = ((ny >= start) | (ny < end)) if start > end else ((ny >= start) & (ny < end))
        hi = d.high.where(inn).groupby(d.day).transform("max"); lo = d.low.where(inn).groupby(d.day).transform("min")
        w = (ny >= end) & (ny < cut)
        B, S = w & (c > hi), w & (c < lo); first = (B | S).groupby(d.day).cumsum() == 1
        for flt in (0, 1):
            b, s = B & first, S & first
            if flt: b, s = b & up, s & ~up
            for rr in (1.5, 3):
                yield f"Breakout {nm} trend{flt} rr{rr}", d, dict(sig=sg(b, s), sl_px=np.where(b, lo, hi), tp_r=rr, exL=(ny == 16).values, exS=(ny == 16).values)
    for a_, b_ in ((18, 2), (19, 8), (2, 8), (8, 11), (11, 16)):
        for s in (1, -1):
            yield f"Hodiny {a_}-{b_}NY {'long' if s > 0 else 'short'}", d, dict(sig=np.where(ny == a_-1 if a_ != 18 else ny == 16, s, 0), sl_atr=3, exL=(ny == b_-1).values, exS=(ny == b_-1).values, maxb=20)

def st(r):
    r = np.array(r); n = len(r)
    return (n, r.mean(), r.mean()/r.std(ddof=1)*n**.5, r.sum()) if n > 4 else (n, 0, 0, 0)

if __name__ == "__main__":
    H = load(); print("1H svíček", len(H), H.time.iloc[0], H.time.iloc[-1], "den median range So/Ne:", len(H[H.nywd == 5]))
    rows = []
    for name, d, kw in strategies(H):
        r = sim(d, **kw); f = lambda a, b: st([x for t, x, _ in r if a <= t < b])
        z, y = np.datetime64("2000"), np.datetime64("2100")
        rows.append(dict(name=name, sel=f(z, T2), tr=f(z, T1), va=f(T1, T2), ho=f(T2, y), L=st([x for _, x, s in r if s > 0]), S=st([x for _, x, s in r if s < 0]), res=r))
    pd.to_pickle(rows, "/tmp/lab.pkl"); print("variant", len(rows))
    rows.sort(key=lambda x: -x["sel"][2])
    F = lambda s: f"{s[0]:4d} {s[1]:+.3f} t{s[2]:+.1f}"
    print(f"{'':36} {'TRAIN 20-23':18} {'VALID 24-6/25':18} {'HOLDOUT 7/25+':18} {'LONG':18} SHORT")
    for x in rows[:22] + [None] + [q for q in rows[22:] if q["name"].startswith(("S&D", "RSI2 1H"))]:
        print("--" if x is None else f"{x['name']:36} {F(x['tr'])} | {F(x['va'])} | {F(x['ho'])} | {F(x['L'])} | {F(x['S'])}")
