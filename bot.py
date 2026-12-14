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


def market_closed(now):
    # Zlato: neděle ~22:00 UTC → pátek ~22:00 UTC
    wd = now.weekday()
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
        print("Trh zavřený, konec."); sys.exit(0)
    if not TD_KEY:
        sys.exit("Chybí TWELVEDATA_KEY")
    big = "--sweep" in sys.argv
    df15 = drop_open_bar(fetch("15min", 5000 if big else 600), 15, now)
    df1h = drop_open_bar(fetch("1h", 1500 if big else 300), 60, now)
    if "--sweep" in sys.argv:
        sweep(df15, df1h); sys.exit(0)
    if "--test" in sys.argv:
        sigs = find_signals(df15, df1h)
        last = df15.iloc[-1]
        send(f"🧪 <b>TEST OK</b> – bot běží\nPoslední svíčka {last['time']:%H:%M} UTC, close {last['close']:.2f}\n"
             f"Signálů v historii (~6 dní): {len(sigs)}\nNíže poslední z nich (ukázka, ne nový signál):")
        if sigs:
            s = sigs[-1]; lot, risk = calc_lot(s["entry"], s["sl"])
            send(message(s, lot, risk))
        print(f"TEST: posláno, signálů v historii {len(sigs)}")
        sys.exit(0)
    run(df15, df1h, now)
