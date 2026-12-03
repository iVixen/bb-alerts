#!/usr/bin/env python3
"""
BB breakout > pullback > reclaim watcher (GitHub Actions edition).

Same idea as the TradingView indicator:
  1. A candle closes outside the Bollinger Band  -> setup armed (long for upper band, short for lower band).
  2. Price pulls back to one or more of the retrace levels enabled below.
  3. Price crosses back toward the breakout direction through the DEEPEST level the pullback reached
     -> "ENTRY OPPORTUNITY" push notification naming that level. One alert per setup.

It keeps no memory between runs: every run downloads the latest candles and replays the logic from
scratch (including the candle that is still forming), then alerts on anything new.

Usage:
  python3 watcher.py             normal run (what the schedule does)
  python3 watcher.py --test      send a test notification and report whether MEXC / Kraken data is reachable
  python3 watcher.py --history   print every signal found in the downloaded candles (no notifications)

Notifications go to ntfy and/or Telegram, depending on which secrets/env vars are set:
  NTFY_TOPIC                         (optional NTFY_SERVER, default https://ntfy.sh)
  TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID
"""
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

# ================================ SETTINGS ================================
TIMEFRAMES = ["15m", "30m", "1h"]      # any of: 15m, 1h, 4h

BB_LEN = 20                           # Bollinger length
BB_MULT = 2.0                         # Bollinger multiplier (stdev)

# Retrace levels to watch (True = on). Order matters, do not reorder.
LEVELS = {
    "Middle band": True,
    "1 StDev band": True,
    "Fib 38.2%": True,
    "Fib 50%": True,
    "Fib 61.8%": True,
    "Breakout candle midpoint": False,
    "Broken band retest": False,
    "ATR pullback": False,
}
ATR_LEN = 14                          # only used by "ATR pullback"
ATR_PB_MULT = 1.5                     # ATR pullback: ATRs back from the extreme

WICK_REACH = True                     # pullback counts when a wick touches the level (False = needs a close)
MAX_PB_FIB = 0.786                    # setup cancelled if a close retraces beyond this fraction of the impulse
MAX_BARS = 30                         # setup expires this many bars after the breakout

ALERT_ON_CLOSE = False                # False = alert as soon as a run sees the cross (even on a forming candle)
ALERT_TITLE = "ENTRY OPPORTUNITY"
LOOKBACK_BARS = 1                     # also alert for a signal on the most recent closed candle if a run missed it

DATA_SOURCE = "auto"                  # "auto" = MEXC futures, then Kraken spot if MEXC is unreachable; or "mexc" / "kraken"
CANDLES = 500                         # candles downloaded per timeframe (warm-up for the replay)
# ==========================================================================

# timeframe -> (seconds, MEXC interval name, Kraken interval in minutes)
TF = {"15m": (900, "Min15", 15), "1h": (3600, "Min60", 60), "4h": (14400, "Hour4", 240)}
NAMES = list(LEVELS.keys())
STATE_FILE = Path(__file__).with_name("state.json")
SOURCE_LABEL = {"mexc": "MEXC", "kraken": "Kraken spot BTC/USDT (MEXC unreachable)"}


def log(*a):
    print(*a, flush=True)


# ------------------------------- networking -------------------------------
def http(url, data=None, headers=None, method=None, timeout=20, retries=1):
    hdrs = {"User-Agent": "bb-bpr-watcher/1.0"}
    if headers:
        hdrs.update(headers)
    host = urllib.parse.urlparse(url).netloc          # never log the full URL (Telegram token lives in it)
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            last = RuntimeError(f"HTTP {e.code} from {host}")
            if e.code in (400, 403, 404, 451):        # retrying will not help
                break
        except Exception as e:
            last = RuntimeError(f"{type(e).__name__} from {host}")
        if attempt < retries:
            time.sleep(2)
    raise last


def clean(rows):
    out = {}
    for t, o, h, l, c in rows:
        t, o, h, l, c = int(t), float(o), float(h), float(l), float(c)
        if any(math.isnan(v) for v in (o, h, l, c)):
            continue
        out[t] = (t, o, h, l, c)
    return [out[k] for k in sorted(out)]


def fetch_mexc(tf):
    secs, iv, _ = TF[tf]
    end = int(time.time())
    start = end - (CANDLES + 5) * secs
    url = f"https://contract.mexc.com/api/v1/contract/kline/BTC_USDT?interval={iv}&start={start}&end={end}"
    j = json.loads(http(url))
    if not j.get("success", True) or "data" not in j:
        raise RuntimeError(f"MEXC error: {str(j)[:120]}")
    d = j["data"]
    return clean(zip(d["time"], d["open"], d["high"], d["low"], d["close"]))


def fetch_kraken(tf):
    _, _, km = TF[tf]
    j = json.loads(http(f"https://api.kraken.com/0/public/OHLC?pair=XBTUSDT&interval={km}"))
    if j.get("error"):
        raise RuntimeError(f"Kraken error: {j['error']}")
    key = next(k for k in j["result"] if k != "last")
    rows = [(r[0], r[1], r[2], r[3], r[4]) for r in j["result"][key]]
    return clean(rows[-(CANDLES + 5):])


FETCHERS = {"mexc": fetch_mexc, "kraken": fetch_kraken}


def fetch_candles(tf):
    order = ["mexc", "kraken"] if DATA_SOURCE == "auto" else [DATA_SOURCE]
    errs = []
    for name in order:
        try:
            cs = FETCHERS[name](tf)
            if len(cs) < BB_LEN + 5:
                raise RuntimeError("too few candles returned")
            return cs, name
        except Exception as e:
            errs.append(f"{name}: {e}")
            log(f"[{tf}] data source {name} failed: {e}")
    raise RuntimeError("; ".join(errs))


# ------------------------------- indicators -------------------------------
def rolling_sma_sd(vals, n):
    basis = [None] * len(vals)
    sd = [None] * len(vals)
    for i in range(n - 1, len(vals)):
        w = vals[i - n + 1:i + 1]
        m = sum(w) / n
        basis[i] = m
        sd[i] = math.sqrt(sum((x - m) ** 2 for x in w) / n)   # population stdev, like Pine's ta.bb / ta.stdev
    return basis, sd


def atr_series(candles, n):
    tr = []
    for i, (_, _, h, l, c) in enumerate(candles):
        if i == 0:
            tr.append(h - l)
        else:
            pc = candles[i - 1][4]
            tr.append(max(h - l, abs(h - pc), abs(l - pc)))
    out = [None] * len(candles)
    if len(candles) >= n:
        a = sum(tr[:n]) / n
        out[n - 1] = a
        for i in range(n, len(candles)):
            a = (a * (n - 1) + tr[i]) / n                      # Wilder RMA, like Pine's ta.atr
            out[i] = a
    return out


def levels_for(is_long, ext, leg, mid, x):
    dist = abs(ext - leg)
    sgn = 1.0 if is_long else -1.0
    return [
        x["basis"],
        x["basis"] + sgn * x["sd"],
        ext - sgn * 0.382 * dist,
        ext - sgn * 0.5 * dist,
        ext - sgn * 0.618 * dist,
        mid,
        x["up"] if is_long else x["lo"],
        None if x["atr"] is None else ext - sgn * ATR_PB_MULT * x["atr"],
    ]


# ------------------------------- the setup logic -------------------------------
def new_side(sgn):
    return {"sgn": sgn, "state": 0, "ext": None, "leg": None, "mid": None, "brk": None, "pb": None, "moved": False}


def track(s, x):
    """Follow the pullback of an armed setup; cancel it if it retraces too deep or takes too long."""
    s["moved"] = False
    if s["state"] != 1:
        return
    sgn = s["sgn"]
    if WICK_REACH:
        ref = x["l"] if sgn > 0 else x["h"]
    else:
        ref = x["c"]
    cand = x["h"] if sgn > 0 else x["l"]
    if (cand - s["ext"]) * sgn > 0:                            # new impulse extreme: pullback restarts
        s["ext"], s["pb"], s["moved"] = cand, None, True
    elif s["pb"] is None:
        s["pb"] = ref
    else:
        s["pb"] = min(s["pb"], ref) if sgn > 0 else max(s["pb"], ref)
    dist = abs(s["ext"] - s["leg"])
    limit = s["ext"] - sgn * MAX_PB_FIB * dist
    if (x["c"] - limit) * sgn < 0 or x["i"] - s["brk"] > MAX_BARS:
        s["state"] = 0


def fire(s, x, is_break, candles, events):
    """Price has pulled back to a level (pb reached it) and is now back through it (close beyond it)."""
    if s["state"] != 1 or s["pb"] is None or s["moved"] or is_break:
        return
    sgn = s["sgn"]
    lv = levels_for(sgn > 0, s["ext"], s["leg"], s["mid"], x)
    best, bi = None, -1
    for k, name in enumerate(NAMES):
        v = lv[k]
        if not LEVELS[name] or v is None:
            continue
        if sgn * (v - s["pb"]) >= 0 and sgn * (x["c"] - v) > 0:
            if best is None or sgn * v < sgn * best:            # deepest level = lowest for longs, highest for shorts
                best, bi = v, k
    if bi >= 0:
        dist = abs(s["ext"] - s["leg"])
        depth = sgn * (s["ext"] - s["pb"]) / dist * 100 if dist > 0 else None
        events.append({
            "i": x["i"], "t": candles[x["i"]][0], "side": "LONG" if sgn > 0 else "SHORT",
            "level": NAMES[bi], "px": best, "pb": s["pb"], "depth": depth,
        })
        s["state"] = 0


def arm(s, x, leg):
    s["state"] = 1
    s["ext"] = x["h"] if s["sgn"] > 0 else x["l"]
    s["leg"] = leg
    s["mid"] = (x["h"] + x["l"]) / 2
    s["brk"] = x["i"]
    s["pb"] = None


def replay(candles):
    n = len(candles)
    closes = [c[4] for c in candles]
    highs = [c[2] for c in candles]
    lows = [c[3] for c in candles]
    basis, sd = rolling_sma_sd(closes, BB_LEN)
    atr = atr_series(candles, ATR_LEN)
    L, S = new_side(+1), new_side(-1)
    events = []
    last_below = last_above = None
    for i in range(n):
        if basis[i] is None:
            continue
        c, h, l = closes[i], highs[i], lows[i]
        up = basis[i] + BB_MULT * sd[i]
        lo = basis[i] - BB_MULT * sd[i]
        if c < basis[i]:
            last_below = i
        if c > basis[i]:
            last_above = i
        nb = (i - last_below) if last_below is not None else BB_LEN
        nab = (i - last_above) if last_above is not None else BB_LEN
        leg_low = min(lows[max(0, i - min(nb, 200)):i + 1])     # start of an up-impulse
        leg_high = max(highs[max(0, i - min(nab, 200)):i + 1])  # start of a down-impulse
        long_break, short_break = c > up, c < lo
        x = {"i": i, "c": c, "h": h, "l": l, "basis": basis[i], "sd": sd[i], "up": up, "lo": lo, "atr": atr[i]}

        track(L, x)
        track(S, x)
        fire(L, x, long_break, candles, events)
        fire(S, x, short_break, candles, events)

        if long_break:
            if L["state"] == 0:
                arm(L, x, leg_low)
            elif L["state"] == 1:
                L["mid"], L["brk"], L["pb"] = (h + l) / 2, i, None
            S["state"] = 0
        if short_break:
            if S["state"] == 0:
                arm(S, x, leg_high)
            elif S["state"] == 1:
                S["mid"], S["brk"], S["pb"] = (h + l) / 2, i, None
            L["state"] = 0
    return events


# ------------------------------- notifications -------------------------------
def channels():
    ntfy = os.environ.get("NTFY_TOPIC", "").strip()
    tg_tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    return ntfy, (tg_tok, tg_chat) if tg_tok and tg_chat else None


def notify(title, body, tag):
    ntfy, tg = channels()
    if not ntfy and not tg:
        raise RuntimeError("No notification channel configured: add the NTFY_TOPIC secret "
                           "(or TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID).")
    sent, errs = False, []
    if ntfy:
        try:
            server = os.environ.get("NTFY_SERVER", "https://ntfy.sh").strip().rstrip("/")
            http(f"{server}/{urllib.parse.quote(ntfy)}", data=body.encode("utf-8"), method="POST",
                 headers={"Title": title, "Priority": "high", "Tags": tag})
            sent = True
        except Exception as e:
            errs.append(f"ntfy: {e}")
    if tg:
        try:
            payload = json.dumps({"chat_id": tg[1], "text": f"{title}\n{body}"}).encode("utf-8")
            http(f"https://api.telegram.org/bot{tg[0]}/sendMessage", data=payload, method="POST",
                 headers={"Content-Type": "application/json"})
            sent = True
        except Exception as e:
            errs.append(f"telegram: {e}")
    if not sent:
        raise RuntimeError("; ".join(errs))
    if errs:
        log("Warning: " + "; ".join(errs))


# ------------------------------- state -------------------------------
def load_state():
    try:
        s = json.loads(STATE_FILE.read_text())
    except Exception:
        s = {}
    s.setdefault("sent", {})
    return s


def save_state(state):
    new = json.dumps(state, indent=1, sort_keys=True) + "\n"
    old = STATE_FILE.read_text() if STATE_FILE.exists() else ""
    if new != old:                       # only touch the file when something changed (it gets committed)
        STATE_FILE.write_text(new)


# ------------------------------- helpers -------------------------------
def fmt_px(v):
    return f"{v:,.1f}".replace(",", "")


def fmt_time(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%d %b %H:%M UTC")


def build_message(ev, tf, source, forming_bar):
    is_long = ev["side"] == "LONG"
    parts = [
        f"BTCUSDT perp {tf}",
        f"Price crossed back {'above' if is_long else 'below'} {ev['level']} ({fmt_px(ev['px'])})",
        f"Pullback {'low' if is_long else 'high'} {fmt_px(ev['pb'])}",
    ]
    if ev["depth"] is not None:
        parts.append(f"Depth {ev['depth']:.0f}% of impulse")
    parts.append(f"Candle {fmt_time(ev['t'])}" + (" (still forming)" if forming_bar else " (closed)"))
    if source != "mexc":
        parts.append(f"Data: {SOURCE_LABEL[source]}")
    title = f"{ALERT_TITLE} {ev['side']} {tf}"
    return title, " | ".join(parts)


def scan(tf, now):
    candles, source = fetch_candles(tf)
    secs = TF[tf][0]
    n = len(candles)
    forming = candles[-1][0] + secs > now
    events = replay(candles)
    return candles, source, forming, n, events


# ------------------------------- commands -------------------------------
def run_normal():
    notify_ok = channels()
    if not notify_ok[0] and not notify_ok[1]:
        raise SystemExit("No notification channel configured: add the NTFY_TOPIC secret "
                         "(or TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID).")
    state = load_state()
    now = time.time()
    failures = 0
    send_errors = []
    for tf in TIMEFRAMES:
        try:
            candles, source, forming, n, events = scan(tf, now)
        except Exception as e:
            log(f"[{tf}] skipped: {e}")
            failures += 1
            continue
        log(f"[{tf}] {n} candles from {source}, last candle {'forming' if forming else 'closed'}, "
            f"{len(events)} signal(s) in the downloaded history")
        for ev in events:
            if ev["i"] < n - 1 - LOOKBACK_BARS:
                continue
            is_forming_bar = forming and ev["i"] == n - 1
            if ALERT_ON_CLOSE and is_forming_bar:
                continue
            key = f"{tf}|{ev['side']}|{ev['t']}"
            if key in state["sent"]:
                continue
            title, body = build_message(ev, tf, source, is_forming_bar)
            log(f"ALERT: {title} :: {body}")
            try:
                notify(title, body, "chart_with_upwards_trend" if ev["side"] == "LONG" else "chart_with_downwards_trend")
                state["sent"][key] = int(now)
            except Exception as e:
                log(f"Could not send notification: {e}")
                send_errors.append(str(e))
    # housekeeping: forget old dedupe keys; refresh a heartbeat every 2 weeks so GitHub never sees the repo as idle
    state["sent"] = {k: v for k, v in state["sent"].items() if now - v < 3 * 86400}
    today = date.today()
    hb = state.get("heartbeat")
    try:
        stale = hb is None or (today - date.fromisoformat(hb)).days >= 14
    except Exception:
        stale = True
    if stale:
        state["heartbeat"] = today.isoformat()
    save_state(state)
    if send_errors:
        raise SystemExit(1)
    if failures == len(TIMEFRAMES):
        log("All timeframes failed (see messages above).")
        raise SystemExit(1)


def run_test():
    lines = []
    for name, fn in (("MEXC", fetch_mexc), ("Kraken", fetch_kraken)):
        try:
            cs = fn("15m")
            lines.append(f"{name}: OK (BTC {fmt_px(cs[-1][4])})")
        except Exception as e:
            lines.append(f"{name}: FAILED ({e})")
    body = "Test from your BB watcher. Data check: " + " | ".join(lines)
    log(body)
    notify("TEST bb-alerts", body, "white_check_mark")
    log("Test notification sent.")


def run_history():
    now = time.time()
    for tf in TIMEFRAMES:
        try:
            candles, source, forming, n, events = scan(tf, now)
        except Exception as e:
            log(f"[{tf}] failed: {e}")
            continue
        log(f"\n[{tf}] {n} candles from {source}; {len(events)} signal(s):")
        for ev in events:
            d = "n/a" if ev["depth"] is None else f"{ev['depth']:.0f}%"
            log(f"  {fmt_time(ev['t'])}  {ev['side']:5}  crossed back over {ev['level']} "
                f"({fmt_px(ev['px'])})  pullback extreme {fmt_px(ev['pb'])}  depth {d}")


if __name__ == "__main__":
    bad = [t for t in TIMEFRAMES if t not in TF]
    if bad:
        raise SystemExit(f"Unsupported timeframe(s): {bad}. Use any of {list(TF)}.")
    if "--test" in sys.argv:
        run_test()
    elif "--history" in sys.argv:
        run_history()
    else:
        run_normal()
