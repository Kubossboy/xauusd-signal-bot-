# XAU Signal Bot (GitHub Actions, zdarma)

Každých 15 min stáhne XAU/USD, najde S&D setup + konfluenci → pošle na Telegram entry / SL / TP / lot.

## Setup (~10 min)

### 1. Telegram
1. **@BotFather** → `/newbot` → zkopíruj **token**.
2. Napiš svému botovi `/start`.
3. Otevři `https://api.telegram.org/bot<TOKEN>/getUpdates` → `"chat":{"id": ...}` = **chat ID**.

### 2. Twelve Data (data)
Registrace na twelvedata.com (free) → zkopíruj **API key**.

### 3. GitHub
1. Nový repozitář → **Public** (u public repa jsou Actions minuty neomezené; u private by free limit nestačil).
   Secrets zůstanou skryté i u public repa.
2. Nahraj obsah této složky (včetně `.github/workflows/`).
3. Settings → Secrets and variables → Actions:
   - **Secrets:** `TWELVEDATA_KEY`, `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`
   - **Variables:** `ACCOUNT_BALANCE` (např. 1000), `RISK_PCT` (1), `CONTRACT_SIZE` (100), `MIN_SCORE` (2–3)
4. Actions → *XAU signals* → **Run workflow** → zkontroluj log (měl by vypsat „nových signálů: 0“ nebo poslat signál).

Hotovo – dál to jede samo.

## Jak to funguje
- Cron `1,16,31,46` = 1 min po uzavření 15m svíčky. GitHub cron se občas zpozdí o pár minut – bot si to pohlídá
  (vyhodnotí všechny svíčky od posledního signálu, nic nezmešká ani nepošle 2×).
- Víkend (pá 22:00 → ne 22:00 UTC) přeskočí.
- `state.json` = poslední odeslaný signál, `signals.csv` = deník. Bot je commituje zpět do repa.
- Do sloupce `result` v `signals.csv` dopiš W / L / BE → později statistika.

## Úpravy
Parametry strategie: `CFG` nahoře v `bot.py` (ATR, EMA, RSI, R:R, cooldown…).

## Omezení
- Ceny z Twelve Data ≠ přesně tvůj broker → SL/TP ověř v MT.
- Spot zlato většinou nemá volume → bod „volume spike“ se nezapočítá, max reálné skóre 3/4. Proto MIN_SCORE 2–3.
- **Ověř contract size u brokera** (XAUUSD.s) – jinak bude lot špatně.
- GitHub vypne naplánované workflow po 60 dnech bez aktivity v repu – bot ale commituje deník, takže při signálech zůstane aktivní.
