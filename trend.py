"""Trend 4H, jen BUY: close nad maximem 40 předchozích 4H svíček, SL 2.5 ATR, pak posuvný SL 3 ATR pod maximem.
Výsledky a výběr: lab.py (2020-2026, čistá data)."""
import csv, json
import pandas as pd
import bot as B

N_IN, SL_ATR, TRAIL = 40, 2.5, 3.0
LAST_H = {21, 1, 5, 9, 13, 16}          # poslední 1H svíčka každého 4H bloku (čas New York)


def bar_closed(t):
    """Je 1H svíčka začínající v t mimo obchodní hodiny? (NY čas, řeší letní/zimní posun)"""
    n = pd.Timestamp(t).tz_convert("America/New_York")
    wd, h = n.weekday(), n.hour
    return (wd == 5 or (wd == 4 and h >= 17) or (wd == 6 and h < 18) or h == 17
            or (n.month, n.day) in {(12, 25), (1, 1)})


def frames(df1h):
    h = df1h[~df1h["time"].map(bar_closed)].reset_index(drop=True)
    ny = h["time"].dt.tz_convert("America/New_York")
    h["day"], h["k"], h["nyh"] = (ny + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d"), ((ny.dt.hour - 18) % 24) // 4, ny.dt.hour
    d = h.groupby(["day", "k"]).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                                    time=("time", "last"), nyh=("nyh", "last")).sort_values("time").reset_index(drop=True)
    d["atr"] = B.atr(d, 14)
    d["hh"] = d["high"].rolling(N_IN).max().shift()
    # hotový blok = má poslední hodinu, nebo už po něm začal další
    d["done"] = d["nyh"].isin(LAST_H) | (d.index < len(d) - 1)
    return h, d


def cz(t): return f"{pd.Timestamp(t).tz_convert('Europe/Prague'):%d.%m. %H:%M}"


def load(): return json.loads(B.STATE.read_text()) if B.STATE.exists() else {}


def step(df1h, now):
    st = load(); h, d = frames(df1h); msgs = 0
    if st.pop("r2_pos", None):
        B.send("ℹ️ Bot přešel na novou strategii (trend 4H). Starý signál RSI2 už nesleduje – <b>ignoruj ho</b>."); msgs += 1
    pos = st.get("t4_pos")
    last = pd.Timestamp(st["t4_last"]) if st.get("t4_last") else h["time"].iloc[-2]
    blocks = {r.time: r for r in d[d["done"]].itertuples()}
    for b in h[h["time"] > last].itertuples():
        if pos and b.low <= pos["sl"]:
            px = min(pos["sl"], b.open); r = (px - pos["entry"]) / pos["risk"]
            B.send(f"🛑 <b>KONEC BUY XAUUSD</b> – zasažen SL {px:.2f}\nVstup {pos['entry']:.2f} → {px - pos['entry']:+.2f} $/oz, <b>{r:+.2f} R</b>\nJestli pozice ještě běží, zavři ji."); msgs += 1
            with B.LOG.open("a", newline="") as f:
                csv.writer(f).writerow([pos["time"], "BUY", f"{pos['entry']:.2f}", f"{pos['sl0']:.2f}", "", "trend4h", pos["lot"], "", f"{r:+.2f}R"])
            pos = None
        q = blocks.get(b.time)
        if q is None: continue
        if pos:
            pos["best"] = max(pos["best"], q.high)
            new = pos["best"] - TRAIL * q.atr
            if new > pos["sl"]:
                pos["sl"] = float(new)
                if new - pos["told"] >= 0.25 * q.atr:      # drobné posuny neposílat
                    pos["told"] = float(new)
                    B.send(f"🔧 <b>Posuň SL</b> na <code>{new:.2f}</code>\nBUY z {pos['entry']:.2f}, teď {q.close:.2f}, zajištěno {(new - pos['entry']) / pos['risk']:+.2f} R"); msgs += 1
        elif q.close > q.hh:
            e, sl = float(q.close), float(q.close - SL_ATR * q.atr)
            lot, risk = B.calc_lot(e, sl); mn = (e - sl) * B.CONTRACT_SIZE * 0.01
            age = (pd.Timestamp(now) - q.time).total_seconds() / 3600 - 1
            B.send(f"🟢 <b>BUY XAUUSD</b> (trend 4H, {cz(q.time + pd.Timedelta(hours=1))})\nEntry: <code>{e:.2f}</code>\nSL: <code>{sl:.2f}</code> (−{e - sl:.2f} $)\n"
                   f"TP: žádné – bot píše, kam posouvat SL\n"
                   + (f"Lot: <b>{lot}</b> → riziko {risk} $" if lot else
                      f"⚠️ I nejmenší lot 0.01 = riziko {mn:.0f} $ ({mn / B.BALANCE * 100:.1f} % účtu {B.BALANCE:.0f} $), tvůj limit je {B.RISK_PCT} %. <b>Jen demo.</b>")
                   + (f"\n⏰ Signál je {age:.0f} h starý, ověř cenu." if age > 2 else "")); msgs += 1
            pos = dict(entry=e, sl=sl, sl0=sl, told=sl, risk=e - sl, best=e, time=q.time.isoformat(), lot=lot)
    st.update(t4_pos=pos, t4_last=h["time"].iloc[-1].isoformat(), last_run=now.isoformat(timespec="seconds"))
    B.STATE.write_text(json.dumps(st, indent=2))
    x = d[d["done"]].iloc[-1]
    print(f"{now:%Y-%m-%d %H:%M} UTC | trend4H close {x.close:.2f} / průraz nad {d['high'].iloc[-N_IN:].max():.2f} | pozice: {'BUY' if pos else '-'} | zpráv: {msgs}")


def test(df1h):
    _, d = frames(df1h); x = d[d["done"]].iloc[-1]; lvl = d[d["done"]]["high"].iloc[-N_IN:].max(); p = load().get("t4_pos")
    B.send(f"🧪 <b>TEST OK</b> – strategie trend 4H (jen BUY)\nPoslední 4H close {x.close:.2f}\nBUY přijde, až 4H svíčka zavře nad <code>{lvl:.2f}</code> (chybí {lvl - x.close:.2f} $)\n"
           f"Otevřená pozice: {'BUY @ %.2f, SL %.2f' % (p['entry'], p['sl']) if p else 'žádná'}")
    print("TEST: posláno")
