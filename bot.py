"""S&D + konfluence signální bot pro XAU/USD 15m.
Běží v GitHub Actions každých 15 min, posílá signály na Telegram.
Logika = kopie Pine indikátoru "Supply & Demand + Confluence [15m]".
"""
import csv
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

# ───────── NASTAVENÍ ─────────
CFG = dict(
    symbol="XAU/USD",
    atr_len=14, imp_mult=1.5, imp_body_pct=0.6, base_ratio=0.5, max_zones=8,
    ema_fast=50, ema_slow=200, htf_ema=50,
    rsi_len=14, rsi_buy_max=45, rsi_sell_min=55,
    vol_len=20, vol_mult=1.3,
    min_score=int(os.getenv("MIN_SCORE") or 2),
    cooldown=4, sl_buf_atr=0.2, rr=2.0,
)
BALANCE       = float(os.getenv("ACCOUNT_BALANCE") or 1000)
RISK_PCT      = float(os.getenv("RISK_PCT") or 1.0)
CONTRACT_SIZE = float(os.getenv("CONTRACT_SIZE") or 100)
MIN_LOT, LOT_STEP, MAX_LOT = 0.01, 0.01, float(os.getenv("MAX_LOT") or 1.0)

TD_KEY   = os.getenv("TWELVEDATA_KEY", "").strip()
TG_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip().removeprefix("bot")
TG_CHAT  = os.getenv("TELEGRAM_CHAT_ID", "").strip()
STATE    = Path("state.json")
LOG      = Path("signals.csv")


# ───────── DATA ─────────
def fetch(interval: str, n: int) -> pd.DataFrame:
    r = requests.get("https://api.twelvedata.com/time_series", timeout=20, params=dict(
        symbol=CFG["symbol"], interval=interval, outputsize=n, timezone="UTC", apikey=TD_KEY))
    j = r.json()
    if j.get("status") != "ok":
        raise RuntimeError(f"Twelve Data: {j.get('message', j)}")
    df = pd.DataFrame(j["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else float("nan")
    return df.sort_values("time").reset_index(drop=True)[["time", "open", "high", "low", "close", "volume"]]


def drop_open_bar(df: pd.DataFrame, minutes: int, now: datetime) -> pd.DataFrame:
    """Nech jen uzavřené svíčky."""
    return df[df["time"] + timedelta(minutes=minutes) <= now].reset_index(drop=True)


# ───────── INDIKÁTORY ─────────
def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def atr(df, n):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)

def rsi(s, n):
    d = s.diff()
    up, dn = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, 1e-12))


# ───────── SIGNÁLY ─────────
def find_signals(df: pd.DataFrame, htf: pd.DataFrame) -> list[dict]:
    c = CFG
    o, h, l, cl, v = (df[k].values for k in ("open", "high", "low", "close", "volume"))
    a = atr(df, c["atr_len"]).values
    ef, es = ema(df["close"], c["ema_fast"]).values, ema(df["close"], c["ema_slow"]).values
    rs = rsi(df["close"], c["rsi_len"]).values
    has_vol = df["volume"].notna().any() and df["volume"].fillna(0).sum() > 0
    vma = df["volume"].rolling(c["vol_len"]).mean().values

    # HTF trend: předchozí UZAVŘENÁ 1H svíčka (bez repaintu, jako Pine)
    htf = htf.copy()
    htf["bull"] = htf["close"] > ema(htf["close"], c["htf_ema"])
    htf_map = dict(zip(htf["time"], htf["bull"]))

    dz, sz, out, last_sig = [], [], [], None
    for i in range(1, len(df)):
        rng, body = h[i] - l[i], abs(cl[i] - o[i])
        rng1, body1 = h[i-1] - l[i-1], abs(cl[i-1] - o[i-1])
        base_ok = rng1 > 0 and body1 <= c["base_ratio"] * rng1
        imp = rng >= c["imp_mult"] * a[i] and body >= c["imp_body_pct"] * rng
        if base_ok and imp and cl[i] > o[i]:
            dz.append(dict(top=h[i-1], bot=l[i-1], left=i-1))
            if len(dz) > c["max_zones"]: dz.pop(0)
        if base_ok and imp and cl[i] < o[i]:
            sz.append(dict(top=h[i-1], bot=l[i-1], left=i-1))
            if len(sz) > c["max_zones"]: sz.pop(0)

        in_d = in_s = False
        d_bot = s_top = None
        for z in list(dz):
            if z["left"] < i - 1:
                if cl[i] < z["bot"]: dz.remove(z)
                elif l[i] <= z["top"] and cl[i] >= z["bot"]:
                    in_d, d_bot = True, z["bot"] if d_bot is None else min(d_bot, z["bot"])
        for z in list(sz):
            if z["left"] < i - 1:
                if cl[i] > z["top"]: sz.remove(z)
                elif h[i] >= z["bot"] and cl[i] <= z["top"]:
                    in_s, s_top = True, z["top"] if s_top is None else max(s_top, z["top"])

        t = df["time"].iloc[i]
        hb = htf_map.get(t.floor("h") - timedelta(hours=1))
        if hb is None:
            continue
        vol_spike = has_vol and not math.isnan(vma[i]) and v[i] > vma[i] * c["vol_mult"]
        lw, uw = min(o[i], cl[i]) - l[i], h[i] - max(o[i], cl[i])
        bull_eng = cl[i] > o[i] and cl[i-1] < o[i-1] and cl[i] >= o[i-1] and o[i] <= cl[i-1]
        bear_eng = cl[i] < o[i] and cl[i-1] > o[i-1] and cl[i] <= o[i-1] and o[i] >= cl[i-1]
        bull_rej = (cl[i] > o[i] and lw > body) or bull_eng
        bear_rej = (cl[i] < o[i] and uw > body) or bear_eng

        bs = int(bool(ef[i] > es[i])) + int(bool(hb)) + int(bool(rs[i] <= c["rsi_buy_max"] or rs[i-1] <= c["rsi_buy_max"])) + int(bool(vol_spike))
        ss = int(bool(ef[i] < es[i])) + int(not hb) + int(bool(rs[i] >= c["rsi_sell_min"] or rs[i-1] >= c["rsi_sell_min"])) + int(bool(vol_spike))
        cd_ok = last_sig is None or i - last_sig > c["cooldown"]

        sig = None
        if cd_ok and in_d and bull_rej and bs >= c["min_score"]:
            sl = min(d_bot, l[i]) - c["sl_buf_atr"] * a[i]
            sig = dict(side="BUY", sl=sl, tp=cl[i] + (cl[i] - sl) * c["rr"], score=int(bs))
        elif cd_ok and in_s and bear_rej and ss >= c["min_score"]:
            sl = max(s_top, h[i]) + c["sl_buf_atr"] * a[i]
            sig = dict(side="SELL", sl=sl, tp=cl[i] - (sl - cl[i]) * c["rr"], score=int(ss))
        if sig:
            last_sig = i
            sig.update(time=t.isoformat(), entry=cl[i])
            out.append(sig)
    return out


# ───────── RISK + TELEGRAM ─────────
def calc_lot(entry, sl):
    dist = abs(entry - sl)
    raw = BALANCE * RISK_PCT / 100 / (dist * CONTRACT_SIZE)
    lot = round(min(math.floor(raw / LOT_STEP + 1e-9) * LOT_STEP, MAX_LOT), 2)
    return (lot, round(lot * dist * CONTRACT_SIZE, 2)) if lot >= MIN_LOT else (0.0, 0.0)


def message(s, lot, risk):
    icon = "🟢" if s["side"] == "BUY" else "🔴"
    e, sl, tp = s["entry"], s["sl"], s["tp"]
    t = datetime.fromisoformat(s["time"]).astimezone(timezone(timedelta(hours=1)))
    msg = [f"{icon} <b>{s['side']} XAUUSD</b> (15m, svíčka {t:%H:%M})",
           f"Entry: <code>{e:.2f}</code>",
           f"SL: <code>{sl:.2f}</code> (−{abs(e-sl):.2f} $)",
           f"TP: <code>{tp:.2f}</code> (+{abs(tp-e):.2f} $)",
           f"R:R 1:{CFG['rr']} | Skóre {s['score']}/4"]
    msg.append(f"Lot: <b>{lot}</b> → riziko {risk} $ ({RISK_PCT}% z {BALANCE:.0f} $)" if lot
               else f"⚠️ SL moc daleko – i {MIN_LOT} lot je nad {RISK_PCT} % rizika.")
    msg.append("Ceny jsou z datového feedu – ověř v MT.")
    return "\n".join(msg)


def discover_chat():
    """Najde chat ID z posledních zpráv botovi (uživatel musí botovi napsat /start)."""
    r = requests.get(f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates", timeout=15).json()
    for u in reversed(r.get("result", [])):
        chat = (u.get("message") or u.get("my_chat_member") or {}).get("chat")
        if chat:
            return str(chat["id"])
    return None


def send(text):
    global TG_CHAT
    if not TG_TOKEN:
        print("[TG vypnutý]\n" + text + "\n")
        return
    r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", timeout=15,
                      json=dict(chat_id=TG_CHAT, text=text, parse_mode="HTML"))
    if not r.ok and "chat not found" in r.text:
        found = discover_chat()
        if not found:
            raise RuntimeError("Chat ID nesedí a bot nemá žádnou zprávu – napiš botovi /start a spusť test znovu.")
        TG_CHAT = found
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", timeout=15, json=dict(
            chat_id=found, parse_mode="HTML",
            text=f"⚠️ Secret TELEGRAM_CHAT_ID je špatně. Tvoje správné chat ID:\n<code>{found}</code>\nVlož ho do GitHub Secrets."))
        r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", timeout=15,
                          json=dict(chat_id=found, text=text, parse_mode="HTML"))
    if not r.ok:
        raise RuntimeError(f"Telegram {r.status_code}: {r.text}")


def log(s, lot, risk):
    new = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "side", "entry", "sl", "tp", "score", "lot", "risk_usd", "result"])
        w.writerow([s["time"], s["side"], f"{s['entry']:.2f}", f"{s['sl']:.2f}", f"{s['tp']:.2f}", s["score"], lot, risk, ""])


HOLIDAYS = {(12, 25), (1, 1)}   # trh se zlatem zavřený / mrtvý


def is_holiday(t):
    return (t.month, t.day) in HOLIDAYS


def market_closed(now):
    # Zlato: neděle ~22:00 UTC → pátek ~22:00 UTC + svátky
    wd = now.weekday()
    if is_holiday(now):
        return True
    return wd == 5 or (wd == 4 and now.hour >= 22) or (wd == 6 and now.hour < 22)


def outcome(df, s):
    """W/L/open: co se trefilo dřív – TP nebo SL."""
    i0 = df.index[df["time"] == pd.Timestamp(s["time"])][0]
    for _, r in df.iloc[i0 + 1:].iterrows():
        if s["side"] == "BUY":
            if r["low"] <= s["sl"]: return "L"
            if r["high"] >= s["tp"]: return "W"
        else:
            if r["high"] >= s["sl"]: return "L"
            if r["low"] <= s["tp"]: return "W"
    return "open"


def sweep(df15, df1h):
    import itertools
    base = dict(CFG)
    print(f"Data: {df15['time'].iloc[0]} → {df15['time'].iloc[-1]}, {len(df15)} svíček, volume: {df15['volume'].notna().sum()}")
    print("imp  base score rr | sig  W  L open  winrate  R_total")
    for imp, br, ms, rr in itertools.product([1.0, 1.2, 1.5], [0.5, 0.7], [0, 1, 2, 3], [1.5, 2.0]):
        CFG.update(imp_mult=imp, base_ratio=br, min_score=ms, rr=rr)
        sig = find_signals(df15, df1h)
        res = [outcome(df15, s) for s in sig]
        w, l = res.count("W"), res.count("L")
        wr = w / (w + l) * 100 if w + l else 0
        print(f"imp={imp:<4} base={br:<4} score={ms} rr={rr:<3}| {len(sig):<4} {w:<2} {l:<2} {res.count('open'):<4} {wr:6.0f}%  {w*rr - l:+.1f}R")
    CFG.update(base)


# ───────── RSI(2) MEAN REVERSION 1H (hlavní strategie) ─────────
# POZOR: starší backtesty (v1/v2) byly nafouklé obchody z víkendových svíček. Na čistých datech je výhoda malá a neprokázaná.
R2 = dict(th=3, trend=100, exit_ema=5, sl_atr=2.0, tstop_h=24)  # v3: práh 3, svíčky zavřeného trhu se vyhazují

def rsi2_frame(df1h):
    # feed posílá svíčky i o víkendu/svátku -> pryč, jinak kazí RSI/EMA/ATR a dělají falešné signály
    d = df1h[~df1h["time"].map(market_closed)].reset_index(drop=True)
    d["r2"] = rsi(d["close"], 2)
    d["trend"] = ema(d["close"], R2["trend"])
    d["e5"] = ema(d["close"], R2["exit_ema"])
    d["atr"] = atr(d, 14)
    d["atr_med"] = d["atr"].rolling(200, min_periods=50).median()
    return d


def run_rsi2(df1h, now, test=False):
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    d = rsi2_frame(df1h)
    last_t = state.get("r2_last_bar")
    start = d.index[d["time"] > pd.Timestamp(last_t)] if last_t else d.index[-1:]
    pos = state.get("r2_pos")
    msgs = 0
    # pozice otevřená ve svátek = falešný signál z mrtvého trhu -> zrušit
    if pos and is_holiday(pd.Timestamp(pos["time"])):
        send(f"ℹ️ Signál {pos['side']} z {pd.Timestamp(pos['time']).tz_convert('Europe/Prague'):%d.%m. %H:%M} byl ve svátek (mrtvý trh) – <b>ignoruj ho</b>. Bot ho přestal sledovat.")
        pos = None
    for i in start:
        b = d.loc[i]; t = b["time"]
        if pos:  # řízení otevřené pozice
            sgn = 1 if pos["side"] == "BUY" else -1
            hit_sl = (sgn == 1 and b["low"] <= pos["sl"]) or (sgn == -1 and b["high"] >= pos["sl"])
            exit_ok = (sgn == 1 and b["close"] > b["e5"]) or (sgn == -1 and b["close"] < b["e5"])
            tstop = (t - pd.Timestamp(pos["time"])) >= pd.Timedelta(hours=R2["tstop_h"])
            if hit_sl or exit_ok or tstop:
                px = pos["sl"] if hit_sl else b["close"]
                pnl = sgn * (px - pos["entry"])
                send(("🛑 <b>SL zasažen</b>" if hit_sl else "✅ <b>ZAVŘI pozici</b> (close přes EMA5)" if exit_ok else "⏱ <b>ZAVŘI pozici</b> (časový stop 24h)") +
                     f" {pos['side']} XAUUSD\nVstup {pos['entry']:.2f} → {px:.2f} ({pnl:+.2f} $/oz, {pnl/abs(pos['entry']-pos['sl']):+.2f} R)")
                with LOG.open("a", newline="") as f:
                    csv.writer(f).writerow([pos["time"], pos["side"], f"{pos['entry']:.2f}", f"{pos['sl']:.2f}", "", "rsi2",
                                            pos.get("lot", ""), "", f"{pnl/abs(pos['entry']-pos['sl']):+.2f}R"])
                pos = None; msgs += 1
            continue
        if is_holiday(t):   # svátek = mrtvý trh, falešné signály
            continue
        sgn = 1 if (b["close"] > b["trend"] and b["r2"] < R2["th"]) else -1 if (b["close"] < b["trend"] and b["r2"] > 100 - R2["th"]) else 0
        if sgn:
            sl = b["close"] - sgn * R2["sl_atr"] * b["atr"]
            lot, risk = calc_lot(b["close"], sl)
            side = "BUY" if sgn == 1 else "SELL"
            icon = "🟢" if sgn == 1 else "🔴"
            send(f"{icon} <b>{side} XAUUSD</b> (RSI2, 1H svíčka {t.tz_convert('Europe/Prague'):%H:%M})\n"
                 f"Entry: <code>{b['close']:.2f}</code>\nSL: <code>{sl:.2f}</code> (−{abs(b['close']-sl):.2f} $)\n"
                 f"TP: žádné pevné – bot napíše <b>ZAVŘI</b>, až cena překročí EMA5 (≈ {b['e5']:.2f})\n"
                 + (f"Lot: <b>{lot}</b> → riziko {risk} $ ({RISK_PCT}% z {BALANCE:.0f} $)" if lot else
                    f"⚠️ Min. lot 0.01 = riziko {abs(b['close']-sl)*CONTRACT_SIZE*0.01:.2f} $ ({abs(b['close']-sl)*CONTRACT_SIZE*0.01/BALANCE*100:.1f} % účtu) – nad tvým limitem {RISK_PCT} %.") +
                 f"\nRSI(2) {b['r2']:.1f} | ověř cenu v MT")
            pos = dict(side=side, entry=float(b["close"]), sl=float(sl), time=t.isoformat(), lot=lot)
            msgs += 1
    if len(start):
        state["r2_last_bar"] = d["time"].iloc[-1].isoformat()
    state["r2_pos"] = pos
    state["last_run"] = now.isoformat(timespec="seconds")
    if not test:
        STATE.write_text(json.dumps(state, indent=2))
    b = d.iloc[-1]
    print(f"{now:%Y-%m-%d %H:%M} UTC | RSI2 {b['r2']:.1f} | pozice: {pos['side'] if pos else '-'} | zpráv: {msgs}")
    return b, pos


# ───────── MAIN ─────────
def run(df15, df1h, now):
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    last = state.get("last_signal_time")
    # první spuštění: nespamuj historií, jen poslední ~30 min
    cutoff = datetime.fromisoformat(last) if last else now - timedelta(minutes=30)

    sigs = [s for s in find_signals(df15, df1h) if datetime.fromisoformat(s["time"]) > cutoff]
    for s in sigs:
        lot, risk = calc_lot(s["entry"], s["sl"])
        send(message(s, lot, risk))
        log(s, lot, risk)
        state["last_signal_time"] = s["time"]
    state["last_run"] = now.isoformat(timespec="seconds")
    STATE.write_text(json.dumps(state, indent=2))
    print(f"{now:%Y-%m-%d %H:%M} UTC | nových signálů: {len(sigs)}")


if __name__ == "__main__":
    now = datetime.now(timezone.utc)
    if market_closed(now) and "--force" not in sys.argv:
        st = json.loads(STATE.read_text()) if STATE.exists() else {}
        p = st.get("r2_pos")
        if p and is_holiday(pd.Timestamp(p["time"])):
            send(f"ℹ️ Signál {p['side']} z {pd.Timestamp(p['time']).tz_convert('Europe/Prague'):%d.%m. %H:%M} byl ve svátek (mrtvý trh) – <b>ignoruj ho</b>. Bot ho přestal sledovat.")
            st["r2_pos"] = None
            STATE.write_text(json.dumps(st, indent=2))
        print("Trh zavřený, konec."); sys.exit(0)
    if not TD_KEY:
        sys.exit("Chybí TWELVEDATA_KEY")
    big = "--sweep" in sys.argv
    df15 = drop_open_bar(fetch("15min", 5000 if big else 600), 15, now)
    df1h = drop_open_bar(fetch("1h", 1500 if big else 800), 60, now)
    if "--sweep" in sys.argv:
        sweep(df15, df1h); sys.exit(0)
    if "--test" in sys.argv:
        d = rsi2_frame(df1h); b = d.iloc[-1]
        st = json.loads(STATE.read_text()) if STATE.exists() else {}
        pos = st.get("r2_pos")
        send(f"🧪 <b>TEST OK</b> – strategie RSI(2) 1H\nPoslední 1H svíčka {b['time'].tz_convert('Europe/Prague'):%H:%M}, close {b['close']:.2f}\n"
             f"RSI(2): {b['r2']:.1f} (BUY &lt; {R2['th']}, SELL &gt; {100-R2['th']})\nTrend: {'nad' if b['close']>b['trend'] else 'pod'} EMA100 → hledám {'BUY' if b['close']>b['trend'] else 'SELL'}\n"
             f"Otevřená pozice: {pos['side']+' @ '+format(pos['entry'],'.2f') if pos else 'žádná'}")
        print("TEST: posláno"); sys.exit(0)
    if os.getenv("STRATEGY", "rsi2") == "sd":
        run(df15, df1h, now)
    else:
        run_rsi2(df1h, now)
