"""Stáhne dlouhou historii XAU/USD z Twelve Data (stránkování) do data/*.csv."""
import os, time
import pandas as pd, requests
KEY = os.getenv("TWELVEDATA_KEY", "").strip()

def page(interval, end=None):
    p = dict(symbol="XAU/USD", interval=interval, outputsize=5000, timezone="UTC", apikey=KEY, order="asc")
    if end: p["end_date"] = end
    j = requests.get("https://api.twelvedata.com/time_series", params=p, timeout=30).json()
    if j.get("status") != "ok":
        print("stop:", j.get("message")); return None
    return pd.DataFrame(j["values"])

def history(interval, pages):
    frames, end = [], None
    for _ in range(pages):
        df = page(interval, end)
        if df is None or df.empty: break
        frames.append(df)
        end = df["datetime"].iloc[0]          # nejstarší svíčka -> další stránka končí tady
        print(interval, df["datetime"].iloc[0], "→", df["datetime"].iloc[-1]); time.sleep(9)
    out = pd.concat(frames).drop_duplicates("datetime").sort_values("datetime")
    out[["datetime", "open", "high", "low", "close"]].to_csv(f"data/xau_{interval}.csv", index=False)
    print(interval, len(out), "svíček")

os.makedirs("data", exist_ok=True)
history("1h", 14)
history("1day", 1)
