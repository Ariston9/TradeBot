# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 5) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# PATCH v7 — строгий движок сигналов + IMPULSE_FADE + тренд M30 (вставить НОВОЙ ЯЧЕЙКОЙ перед
# ячейкой «СТАБИЛЬНЫЙ ЗАПУСК ДЛЯ COLAB»; ячейки 0,1,3,5 уже должны быть
# выполнены). Ничего из старого кода удалять не нужно: эта ячейка
# переопределяет нужные функции, а все хендлеры/запуск подхватят новые.
# ======================================================================
import os, time, json, math, threading, asyncio, collections
import numpy as np
import pandas as pd
import warnings
from datetime import datetime, timezone, timedelta

# ---------------------------- НАСТРОЙКИ -------------------------------
SESSION_UTC        = (7, 23)     # торгуем только 07:00–23:00 UTC (Лондон + Нью-Йорк), пн–пт
MIN_ATR_PCT        = 0.006       # ATR(M1)/цена*100 ниже этого = рынок «мёртвый», сигналов нет
MAX_SPIKE_ATR      = 2.5         # сигнальная свеча крупнее 2.5 ATR = всплеск (новости), пропуск
M30_ENABLED        = True          # тренд M30 (собирается из M15) как дополнительное подтверждение
M30_POINTS         = 1             # +1 очко, если M30 по направлению сигнала, −1 — если против
M30_SKIP_SETUPS    = ("IMPULSE_FADE", "BREAKOUT_FADE")   # контртрендовые сетапы — M30 не учитывается
SIGNAL_MAX_AGE_SEC = 75          # сигнал живёт N сек после закрытия свечи, потом «устарел»
COOLDOWN_MIN       = 3           # не повторять сигнал по той же паре чаще, чем раз в N минут
MIN_POINTS         = 6           # минимум очков по умолчанию (макс. 9). Выше = строже и реже

# Включение/выключение сетапов. Начните со всех включённых, через 1–2 недели посмотрите
# stats_by_setup() и отключите те, что показывают результат хуже остальных.
ENABLED_SETUPS = {"PULLBACK": False, "REJECTION": False, "RANGE": False, "BREAKOUT": False,
                  "BREAKOUT_RETEST": False, "REVERSAL": True, "LIQUIDITY_SWEEP": False,   # RETEST выкл.: 3 из 26 побед
                  "BREAKOUT_FADE": False, "IMPULSE_FADE": True}   # против пробоя: выключен до проверки на архиве Pocket Option
# Свой порог очков для каждого сетапа (пробой и разворот против тренда — самые «шумные», порог выше)
MIN_POINTS_BY_SETUP = {"PULLBACK": 5, "REJECTION": 4, "RANGE": 5, "BREAKOUT": 7,
                       "BREAKOUT_RETEST": 5, "REVERSAL": 5, "LIQUIDITY_SWEEP": 4, "BREAKOUT_FADE": 4,
                       "IMPULSE_FADE": 4}
EXPIRY_MIN = {"PULLBACK": 4, "REJECTION": 2, "RANGE": 2, "BREAKOUT": 3,
              "BREAKOUT_RETEST": 2, "REVERSAL": 1, "LIQUIDITY_SWEEP": 1,
              "BREAKOUT_FADE": 4, "IMPULSE_FADE": 2}   # экспирация по типу сетапа (FADE работает на 5 мин, на 1 мин слабее)
SCAN_OFFSET_SEC    = 3           # автосканер стартует через N сек после начала минуты
SCAN_PAIRS = ["EUR/USD", "EUR/CHF", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD",
              "AUD/USD", "AUD/CAD", "AUD/CHF", "EUR/JPY", "GBP/JPY", "GBP/CHF", "GBP/AUD",
              "EUR/GBP", "AUD/JPY", "CAD/JPY", "CAD/CHF", "CHF/JPY"]   # быстрый скан = ликвидные пары

# Новый лог (чтобы не мешать статистику старой стратегии с новой)
LOG_FILE = LOG_FILE.replace("signals.csv", "signals_v7.csv")
_LOG_COLS = ["timestamp_utc", "pair", "direction", "probability", "expiry_min", "entry_price",
             "evaluated", "result", "price_at_expiry", "setup", "points", "atr_pct",
             "trend_m5", "trend_m15", "agree", "reasons"]
if not os.path.exists(LOG_FILE):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    pd.DataFrame(columns=_LOG_COLS).to_csv(LOG_FILE, index=False)

_PAIR_LOCKS, _PAIR_LOCKS_GUARD = {}, threading.Lock()
FETCH_SLOW_SEC = 5                # 13.12: запрос свечей дольше этого — строка «⏱» в консоли
_FETCH_T = collections.deque(maxlen=2000)   # время запросов свечей: fetch_timing()
CSV_LOCK = threading.RLock()      # защита CSV от гонки (запись сигнала vs оценка результата)
_DECISION_LOCK = threading.Lock()
_HTF_CACHE, _LAST_LOGGED = {}, {}
_TF_MIN = {"1min": 1, "5min": 5, "15min": 15}


# ------------------------- ДАННЫЕ: только закрытые свечи ---------------
def _err_text(err):
    return err.get("error", str(err)) if isinstance(err, dict) else str(err)


def _fmt_px(x):
    """Цена с нужным числом знаков (14.12): 156.123, 1.08512, 0.63450, 0.000017215 (LBP/USD).
    Раньше везде было 5 знаков после запятой — у LBP/USD цена 0.0000172 показывалась как 0.00002."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    a = abs(x)
    if not math.isfinite(a) or a == 0 or 1 <= a < 100:
        d = 5
    elif a >= 100:
        d = 3
    else:
        d = max(5, 4 - math.floor(math.log10(a)))           # ≥ 5 значащих цифр
    return f"{x:.{d}f}"


def _data_lock(pair):
    """13.12: своя очередь на каждую пару (ожидание потока одной пары не держит другие)."""
    with _PAIR_LOCKS_GUARD:
        return _PAIR_LOCKS.setdefault(pair, threading.RLock())


def _fetch_note(pair, interval, n, wait, load):
    """Запоминает, сколько запрос ждал очереди и сколько грузился; медленные печатает."""
    _FETCH_T.append((time.time(), threading.current_thread().name, pair, interval, n, wait, load))
    if wait + load > FETCH_SLOW_SEC:
        print(f"⏱ {pair} {interval} ({n} св.): очередь {wait:.1f} с, загрузка {load:.1f} с")


def _fetch(pair, interval, n):
    t0 = time.monotonic()
    with _data_lock(pair):
        t1 = time.monotonic()
        df, err = get_series(pair, interval, n)
    _fetch_note(pair, interval, n, t1 - t0, time.monotonic() - t1)
    return df, err


def fetch_timing(minutes=60):
    """print(fetch_timing()) — сколько запросы свечей ждали очереди и грузились за последние N минут."""
    rows = [r for r in list(_FETCH_T) if r[0] >= time.time() - minutes * 60]
    if not rows:
        return f"За {minutes} мин запросов свечей не было."
    d = pd.DataFrame(rows, columns=["t", "thread", "pair", "tf", "n", "wait", "load"])
    d["total"] = d["wait"] + d["load"]
    d["kind"] = np.where(d["n"] > 300, "архив/история", "анализ")
    lines = [f"Запросов свечей за {minutes} мин: {len(d)}; дольше {FETCH_SLOW_SEC} с: {int((d['total'] > FETCH_SLOW_SEC).sum())}"]
    for k, g in d.groupby("kind"):
        lines.append(f"  {k}: n={len(g)} | очередь медиана {g['wait'].median():.1f} с, макс {g['wait'].max():.1f} с"
                     f" | загрузка медиана {g['load'].median():.1f} с, макс {g['load'].max():.1f} с")
    slow = d.sort_values("total", ascending=False).head(5)
    for r in slow.itertuples():
        lines.append(f"  ⏱ {time.strftime('%H:%M:%S', time.gmtime(r.t))} UTC {r.pair} {r.tf} ({r.n} св.): "
                     f"очередь {r.wait:.1f} с + загрузка {r.load:.1f} с")
    opens = [r for r in list(getattr(globals().get("PO"), "open_log", [])) if r[0] >= time.time() - minutes * 60]
    if opens:                                                   # шаги открытия новых потоков Pocket Option
        lines.append(f"Новых потоков Pocket Option: {len(opens)}; самые долгие:")
        for t, asset, total, marks in sorted(opens, key=lambda r: -r[2])[:5]:
            lines.append(f"  {time.strftime('%H:%M:%S', time.gmtime(t))} UTC {asset}: {total:.1f} с = "
                         + " + ".join(f"{k} {v:.1f}" for k, v in marks))
    return "\n".join(lines)


def _closed_only(df, tf_min, now=None):
    """Убирает формирующуюся свечу: бар открылся меньше tf_min минут назад."""
    if df is None or df.empty:
        return df
    now = now or datetime.now(timezone.utc)
    if (now - df["dt_utc"].iloc[-1]).total_seconds() < tf_min * 60:
        df = df.iloc[:-1]
    return df.reset_index(drop=True)


def _upto_bar(df, bar_close):
    """24.12: свечи M1 не новее сигнальной: за время анализа могла закрыться следующая минута, а все расчёты сигнала — по одной свече."""
    if df is None or df.empty:
        return df
    bc = pd.Timestamp(bar_close)
    bc = bc.tz_localize("UTC") if bc.tzinfo is None else bc
    return df[df["dt_utc"] + pd.Timedelta(minutes=1) <= bc].reset_index(drop=True)


HTF_CACHE_INCOMPLETE_SEC = 0    # 19.12: последняя закрытая свеча ТФ ещё не пришла (или неполная) — без кэша, запрос каждый раз


def _get_closed(pair, interval, n, ttl=0):
    """Закрытые свечи ТФ. ttl > 0 — кэш, но только в пределах текущей свечи ТФ (18.12): на закрытии M5/M15
    кэш сбрасывается, и анализ сразу видит новую закрытую свечу (раньше M5 жил 120 с, M15 — 240 с от загрузки)."""
    key, now_m = (pair, interval), time.monotonic()
    sec = _TF_MIN[interval] * 60
    bucket = int(time.time() // sec)                        # номер текущей (формирующейся) свечи ТФ
    hit = _HTF_CACHE.get(key)
    if ttl and hit and hit[2] == bucket and now_m - hit[0] < (ttl if hit[3] else min(ttl, HTF_CACHE_INCOMPLETE_SEC)):
        return hit[1], None
    df, err = _fetch(pair, interval, n)
    if df is None:
        return None, _err_text(err)
    df = _closed_only(df, _TF_MIN[interval])
    if ttl:
        last = df["dt_utc"].iloc[-1] if df is not None and not df.empty else None
        full = last is not None and int(pd.Timestamp(last).timestamp()) // sec == bucket - 1   # последняя закрытая уже есть
        _HTF_CACHE[key] = (now_m, df, bucket, full)
    return df, None


def _to_m30(raw15):
    """M30 из закрытых свечей M15: только полные свечи (две M15 подряд, начало в :00 или :30)."""
    if raw15 is None or len(raw15) < 2:
        return raw15.iloc[0:0] if raw15 is not None else None
    d = raw15.set_index(pd.to_datetime(raw15["dt_utc"], utc=True))
    agg = d.resample("30min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "dt_utc": "count"})
    agg = agg[agg["dt_utc"] == 2].drop(columns="dt_utc")
    agg = agg.reset_index().rename(columns={agg.index.name or "index": "dt_utc"})
    agg["datetime"] = agg["dt_utc"]
    return agg


def _m30_adjust(r, t30):
    """Подтверждение старшим трендом M30: ±M30_POINTS очков к сетапу."""
    if not r or not M30_ENABLED or not t30 or r.get("setup") in M30_SKIP_SETUPS:
        return r
    sg = 1 if r["dir"] == "BUY" else -1
    r["points"] += M30_POINTS if t30 == sg else -M30_POINTS
    r["reasons"] = list(r.get("reasons", [])) + ["M30_WITH" if t30 == sg else "M30_AGAINST"]
    return r


# ------------------------- ИНДИКАТОРЫ ---------------------------------
_atr, _rsi = _ind.atr, _ind.rsi             # 19.12: общие ATR / RSI (wog/indicators.py, подключён в c04)


def _prep(df):
    d = df[["dt_utc", "open", "high", "low", "close"]].copy().reset_index(drop=True)
    c = d["close"]
    d["ema9"], d["ema21"], d["ema50"] = _ind.ema(c, 9), _ind.ema(c, 21), _ind.ema(c, 50)
    d["atr"] = _atr(d)
    d["rsi"] = _rsi(c)
    return d


def _htf_trend(d):
    """(+1 вверх / -1 вниз / 0 нет тренда, наклон EMA21 за 5 свечей в ATR). Только закрытые свечи."""
    if len(d) < 60:
        return 0, 0.0
    l = d.iloc[-1]
    slope = float((d["ema21"].iloc[-1] - d["ema21"].iloc[-6]) / max(float(l["atr"]), 1e-12))
    if l["ema9"] > l["ema21"] > l["ema50"] and l["close"] > l["ema21"] and slope > 0.15:
        return 1, slope
    if l["ema9"] < l["ema21"] < l["ema50"] and l["close"] < l["ema21"] and slope < -0.15:
        return -1, slope
    return 0, slope


def _candle(c):
    rng = max(float(c["high"] - c["low"]), 1e-12)
    top, bot = max(c["open"], c["close"]), min(c["open"], c["close"])
    return {"body": abs(c["close"] - c["open"]) / rng, "lw": (bot - c["low"]) / rng,
            "uw": (c["high"] - top) / rng, "pos": (c["close"] - c["low"]) / rng}


# ------------------------- СЕТАП 1: ОТКАТ ПО ТРЕНДУ -------------------
def _setup_pullback(d1, t5, t15, s15):
    """Тренд M15 → откат М1 к EMA21 (без слома EMA50) → свеча продолжения, закрытая за экстремумом предыдущей."""
    if t15 == 0:
        return None
    dr = t15
    c, p = d1.iloc[-1], d1.iloc[-2]
    atr, k = float(c["atr"]), _candle(c)
    win = d1.iloc[-7:-1]
    ext = abs(c["close"] - c["ema21"]) / atr
    if dr == 1:
        touched = bool((win["low"] <= win["ema21"] + 0.25 * atr).any())
        broken = bool((win["close"] < win["ema50"]).any())
        trigger = c["close"] > p["high"] and c["close"] > c["open"] and c["close"] > c["ema9"] and c["close"] > c["ema21"]
        rsi_ok = c["rsi"] > p["rsi"] and 40 <= c["rsi"] <= 68
        strong = k["pos"] >= 0.7 and k["body"] >= 0.5
        rsi_mid = 45 <= c["rsi"] <= 62
    else:
        touched = bool((win["high"] >= win["ema21"] - 0.25 * atr).any())
        broken = bool((win["close"] > win["ema50"]).any())
        trigger = c["close"] < p["low"] and c["close"] < c["open"] and c["close"] < c["ema9"] and c["close"] < c["ema21"]
        rsi_ok = c["rsi"] < p["rsi"] and 32 <= c["rsi"] <= 60
        strong = k["pos"] <= 0.3 and k["body"] >= 0.5
        rsi_mid = 38 <= c["rsi"] <= 55
    if not (touched and not broken and trigger and rsi_ok and ext <= 1.5):
        return None
    name = "BUY" if dr == 1 else "SELL"
    pts, reasons = 4, ["PULLBACK_" + name, "M15_TREND"]
    if t5 == dr:
        pts += 2; reasons.append("M5_ALIGNED")
    if strong:
        pts += 1; reasons.append("STRONG_CANDLE")
    if rsi_mid:
        pts += 1; reasons.append("RSI_HEALTHY")
    if abs(s15) > 0.4:
        pts += 1; reasons.append("STRONG_TREND")
    return {"dir": name, "points": pts, "reasons": reasons, "setup": "PULLBACK"}


# ------------------------- СЕТАП 2: ОТБОЙ ОТ УРОВНЯ M5 -----------------
def _setup_rejection(d1, d5, t15):
    """Экстремум последних 60 свечей M5 (≈5 ч) → прокол/касание → свеча с длинным хвостом + RSI из зоны экстремума."""
    c, p = d1.iloc[-1], d1.iloc[-2]
    a5 = float(d5["atr"].iloc[-1])
    tol = 0.25 * a5
    seg = d5.iloc[-60:]
    hi, lo = float(seg["high"].max()), float(seg["low"].min())
    if hi - lo < 3 * a5:                      # слишком узкий диапазон — уровней нет
        return None
    k = _candle(c)
    rmin = float(d1["rsi"].iloc[-6:-1].min())
    rmax = float(d1["rsi"].iloc[-6:-1].max())
    rsi5 = float(d5["rsi"].iloc[-1])
    if (c["low"] <= lo + tol and c["close"] > lo and c["close"] > c["open"] and k["lw"] >= 0.5
            and rmin <= 35 and c["rsi"] > p["rsi"] and t15 != -1):
        dr, touches, wick, extreme = 1, int((seg["low"] <= lo + tol).sum()), k["lw"], rsi5 <= 35
    elif (c["high"] >= hi - tol and c["close"] < hi and c["close"] < c["open"] and k["uw"] >= 0.5
            and rmax >= 65 and c["rsi"] < p["rsi"] and t15 != 1):
        dr, touches, wick, extreme = -1, int((seg["high"] >= hi - tol).sum()), k["uw"], rsi5 >= 65
    else:
        return None
    name = "BUY" if dr == 1 else "SELL"
    pts, reasons = 4, ["REJECTION_" + name]
    if touches >= 2:
        pts += 1; reasons.append("LEVEL_TESTED")
    if wick >= 0.6:
        pts += 1; reasons.append("LONG_WICK")
    if t15 == dr:
        pts += 2; reasons.append("M15_TREND")
    if extreme:
        pts += 1; reasons.append("M5_EXTREME")
    return {"dir": name, "points": pts, "reasons": reasons, "setup": "REJECTION"}


# ------------------------- СЕТАП 3: ДИАПАЗОН M1 + ПОДТВЕРЖДЕНИЕ M5 -----
def _setup_range(d1, d5, t1, t5, t15):
    """Диапазон M1 за 45 минут (ширина 3–10 ATR), флэт на M5. Вход от границы, которую уже
    тестировали ≥2 раза, к середине: свеча-отскок с хвостом + RSI разворачивается.
    M5: граница совпадает с экстремумом M5 → +1 очко. M1 по тренду в сторону сделки → +1.
    M15 не должен быть против."""
    if t5 != 0:
        return None
    seg = d1.iloc[-46:-1]                                   # 45 закрытых свечей ДО сигнальной
    a1 = float(d1["atr"].iloc[-2])
    tol = 0.4 * a1
    hi, lo = float(seg["high"].max()), float(seg["low"].min())
    width = hi - lo
    if not (3 * a1 <= width <= 10 * a1):                     # узко = шум, широко = это уже не флэт
        return None

    def touches(mask):                                       # отдельные подходы к уровню, а не свечи подряд
        m = mask.values
        return int(m[0]) + int(((~m[:-1]) & m[1:]).sum())

    top_t, bot_t = touches(seg["high"] >= hi - tol), touches(seg["low"] <= lo + tol)
    c, p, k, mid = d1.iloc[-1], d1.iloc[-2], _candle(d1.iloc[-1]), (hi + lo) / 2
    rmin, rmax = float(d1["rsi"].iloc[-6:-1].min()), float(d1["rsi"].iloc[-6:-1].max())
    if (c["low"] <= lo + tol and c["close"] > lo and c["close"] > c["open"] and k["lw"] >= 0.35
            and c["rsi"] > p["rsi"] and rmin <= 40 and (mid - c["close"]) >= a1 and t15 != -1 and bot_t >= 2):
        dr, wick, extreme, n_t, level = 1, k["lw"], rmin <= 30, bot_t, lo
    elif (c["high"] >= hi - tol and c["close"] < hi and c["close"] < c["open"] and k["uw"] >= 0.35
            and c["rsi"] < p["rsi"] and rmax >= 60 and (c["close"] - mid) >= a1 and t15 != 1 and top_t >= 2):
        dr, wick, extreme, n_t, level = -1, k["uw"], rmax >= 70, top_t, hi
    else:
        return None
    seg5 = d5.iloc[-36:]                                     # ≈ 3 часа на M5
    a5 = float(d5["atr"].iloc[-1])
    lvl5 = float(seg5["low"].min()) if dr == 1 else float(seg5["high"].max())
    name = "BUY" if dr == 1 else "SELL"
    pts, reasons = 5, ["RANGE_" + name]
    if wick >= 0.5:
        pts += 1; reasons.append("LONG_WICK")
    if extreme:
        pts += 1; reasons.append("RSI_EXTREME")
    if n_t >= 3:
        pts += 1; reasons.append("LEVEL_TESTED")
    if abs(level - lvl5) <= 0.5 * a5:
        pts += 1; reasons.append("HTF_LEVEL")
    if t1 == dr:
        pts += 1; reasons.append("M1_TREND")
    return {"dir": name, "points": pts, "reasons": reasons, "setup": "RANGE"}


# ------------------------- СЕТАП 4: ПРОБОЙ ----------------------------
def _setup_breakout(d1, t5, t15):
    """Первая свеча, закрывшаяся за границей 30-минутной консолидации, импульсная
    (тело ≥60%, закрытие у экстремума), не против тренда M15."""
    c, p = d1.iloc[-1], d1.iloc[-2]
    atr, k = float(p["atr"]), _candle(c)
    W = d1.iloc[-31:-1]
    hi, lo = float(W["high"].max()), float(W["low"].min())
    if not (3 * atr <= hi - lo <= 12 * atr):             # нужна именно консолидация, а не затяжной тренд
        return None
    if (c["high"] - c["low"]) < 1.2 * atr:
        return None
    if (c["close"] > hi + 0.2 * atr and k["body"] >= 0.6 and k["pos"] >= 0.75
            and c["close"] > c["open"] and 55 <= c["rsi"] <= 80 and t15 != -1):
        dr, touches = 1, int((W["high"] >= hi - 0.15 * atr).sum())
    elif (c["close"] < lo - 0.2 * atr and k["body"] >= 0.6 and k["pos"] <= 0.25
            and c["close"] < c["open"] and 20 <= c["rsi"] <= 45 and t15 != 1):
        dr, touches = -1, int((W["low"] <= lo + 0.15 * atr).sum())
    else:
        return None
    name = "BUY" if dr == 1 else "SELL"
    pts, reasons = 4, ["BREAKOUT_" + name]
    if t15 == dr:
        pts += 2; reasons.append("M15_TREND")
    if t5 == dr:
        pts += 1; reasons.append("M5_ALIGNED")
    if k["body"] >= 0.75:
        pts += 1; reasons.append("STRONG_CANDLE")
    if touches >= 2:
        pts += 1; reasons.append("LEVEL_TESTED")
    return {"dir": name, "points": pts, "reasons": reasons, "setup": "BREAKOUT"}


# ------------------------- СЕТАП 5: РЕТЕСТ ПРОБОЯ ---------------------
def _setup_breakout_retest(d1, t5, t15):
    """Пробой уровня был 2–13 свечей назад, цена удержалась за уровнем, вернулась к нему
    (касание в последних 3 свечах) и сигнальная свеча подтверждает отскок от уровня.
    Параметры подобраны 30.11 на архиве OTC 27–28.11 (лучшие на 1-й половине: 69%, на проверке 41%)."""
    n = len(d1)
    if n < 90:
        return None
    c, p = d1.iloc[-1], d1.iloc[-2]
    atr, k = float(d1["atr"].iloc[-2]), _candle(c)
    base = d1.iloc[-76:-14]                               # диапазон ДО окна пробоя
    hi, lo = float(base["high"].max()), float(base["low"].min())
    if not (3 * atr <= hi - lo <= 14 * atr):
        return None
    closes, lows, highs = d1["close"].values, d1["low"].values, d1["high"].values
    for dr in (1, -1):
        if t15 != dr or t5 != dr:                         # тренды M15 и M5 строго по направлению
            continue
        lvl = hi if dr == 1 else lo
        if dr == 1:
            b = next((i for i in range(n - 14, n - 2) if closes[i] > lvl + 0.6 * atr), None)
        else:
            b = next((i for i in range(n - 14, n - 2) if closes[i] < lvl - 0.6 * atr), None)
        if b is None:
            continue
        if dr == 1:
            held = bool((closes[b:n - 1] >= lvl - 0.1 * atr).all())
            touch = any(lows[i] <= lvl + 0.15 * atr for i in range(max(b + 1, n - 4), n))
            confirm = c["close"] > lvl and c["close"] > c["open"] and k["pos"] >= 0.8
            wick = k["lw"]
        else:
            held = bool((closes[b:n - 1] <= lvl + 0.1 * atr).all())
            touch = any(highs[i] >= lvl - 0.15 * atr for i in range(max(b + 1, n - 4), n))
            confirm = c["close"] < lvl and c["close"] < c["open"] and k["pos"] <= 0.2
            wick = k["uw"]
        if not (held and touch and confirm and wick >= 0.4):
            continue
        kb = _candle(d1.iloc[b])
        name = "BUY" if dr == 1 else "SELL"
        pts, reasons = 4, ["BREAKOUT_RETEST_" + name]
        if t15 == dr:
            pts += 2; reasons.append("M15_TREND")
        if t5 == dr:
            pts += 1; reasons.append("M5_ALIGNED")
        if kb["body"] >= 0.6:
            pts += 1; reasons.append("IMPULSE_BREAK")
        if wick >= 0.4:
            pts += 1; reasons.append("LONG_WICK")
        return {"dir": name, "points": pts, "reasons": reasons, "setup": "BREAKOUT_RETEST"}
    return None


# ------------------------- СЕТАП 6: РАЗВОРОТ ПОСЛЕ ИСТОЩЕНИЯ ----------
# Чувствительность REVERSAL: меньше значения отрыва/RSI и короче тени — срабатывает раньше и чаще
REV_EXT_ATR   = 2.0    # отрыв цены от EMA21, ATR (было 2.5)
REV_RSI_HI    = 70     # RSI M1 за 5 свечей для продажи (было 75); для покупки = 100 − это значение
REV_RSI5_HI   = 60     # RSI M5 для продажи (было 65); для покупки = 100 − это значение
REV_WICK      = 0.5    # доля тени пин-бара (было 0.6)
REV_BODY      = 0.4    # доля тела поглощения (было 0.5)
REV_M15_BLOCK = 0.7    # не против тренда M15 с наклоном сильнее этого (больше = мягче)


def _setup_reversal(d1, d5, t15, s15):
    """Растянутое движение + RSI в экстремуме (M1 и M5) + разворотная свеча. Пороги — в REV_* выше."""
    c, p, k = d1.iloc[-1], d1.iloc[-2], _candle(d1.iloc[-1])
    atr, a5 = float(c["atr"]), float(d5["atr"].iloc[-1])
    rsi5 = float(d5["rsi"].iloc[-1])
    ext = float((c["close"] - c["ema21"]) / atr)
    rmax, rmin = float(d1["rsi"].iloc[-6:-1].max()), float(d1["rsi"].iloc[-6:-1].min())
    seg = d5.iloc[-60:]
    hi, lo = float(seg["high"].max()), float(seg["low"].min())
    engulf_dn = c["open"] >= p["close"] and c["close"] < p["open"] and c["close"] < c["open"] and k["body"] >= REV_BODY
    engulf_up = c["open"] <= p["close"] and c["close"] > p["open"] and c["close"] > c["open"] and k["body"] >= REV_BODY
    star = k["uw"] >= REV_WICK and c["close"] < c["open"]
    hammer = k["lw"] >= REV_WICK and c["close"] > c["open"]
    if (ext >= REV_EXT_ATR and rmax >= REV_RSI_HI and (engulf_dn or star) and c["rsi"] < p["rsi"]
            and rsi5 >= REV_RSI5_HI and not (t15 == 1 and s15 > REV_M15_BLOCK)):
        dr, both, rsi_htf, at_level = -1, (engulf_dn and star), rsi5 >= REV_RSI5_HI + 5, (hi - c["high"]) <= 0.5 * a5
    elif (ext <= -REV_EXT_ATR and rmin <= 100 - REV_RSI_HI and (engulf_up or hammer) and c["rsi"] > p["rsi"]
            and rsi5 <= 100 - REV_RSI5_HI and not (t15 == -1 and s15 < -REV_M15_BLOCK)):
        dr, both, rsi_htf, at_level = 1, (engulf_up and hammer), rsi5 <= 95 - REV_RSI5_HI, (c["low"] - lo) <= 0.5 * a5
    else:
        return None
    name = "BUY" if dr == 1 else "SELL"
    pts, reasons = 4, ["REVERSAL_" + name]
    if both:
        pts += 1; reasons.append("STRONG_CANDLE")
    if rsi_htf:
        pts += 1; reasons.append("M5_EXTREME")
    if at_level:
        pts += 1; reasons.append("AT_LEVEL")
    if t15 == dr:
        pts += 2; reasons.append("M15_TREND")
    elif t15 == 0:
        pts += 1
    return {"dir": name, "points": pts, "reasons": reasons, "setup": "REVERSAL"}


# ------------------------- СЕТАП 7: СЪЁМ ЛИКВИДНОСТИ ------------------
def _setup_sweep(d1, d5, t15):
    """Предыдущая свеча проколола экстремум последних 30 минут (стопы), но закрылась обратно
    внутри; ТЕКУЩАЯ свеча подтверждает разворот (закрытие за закрытием свечи-прокола)."""
    n = len(d1)
    if n < 45:
        return None
    s, c = d1.iloc[-2], d1.iloc[-1]
    atr, ks = float(d1["atr"].iloc[-3]), _candle(d1.iloc[-2])
    a5 = float(d5["atr"].iloc[-1])
    W = d1.iloc[-32:-2]
    Lh, Ll = float(W["high"].max()), float(W["low"].min())
    seg = d5.iloc[-60:]
    hi5, lo5 = float(seg["high"].max()), float(seg["low"].min())
    if (s["high"] > Lh + 0.05 * atr and s["high"] - Lh <= 1.5 * atr and s["close"] < Lh and ks["uw"] >= 0.5
            and c["close"] < c["open"] and c["close"] < s["close"] and t15 != 1):
        dr, wick = -1, ks["uw"]
        pool = int((W["high"] >= Lh - 0.15 * atr).sum()) >= 2
        htf = abs(hi5 - Lh) <= 0.5 * a5
    elif (s["low"] < Ll - 0.05 * atr and Ll - s["low"] <= 1.5 * atr and s["close"] > Ll and ks["lw"] >= 0.5
            and c["close"] > c["open"] and c["close"] > s["close"] and t15 != -1):
        dr, wick = 1, ks["lw"]
        pool = int((W["low"] <= Ll + 0.15 * atr).sum()) >= 2
        htf = abs(lo5 - Ll) <= 0.5 * a5
    else:
        return None
    name = "BUY" if dr == 1 else "SELL"
    pts, reasons = 4, ["SWEEP_" + name]
    if pool:
        pts += 1; reasons.append("LIQUIDITY_POOL")
    if wick >= 0.65:
        pts += 1; reasons.append("LONG_WICK")
    if t15 == dr:
        pts += 2; reasons.append("M15_TREND")
    if htf:
        pts += 1; reasons.append("HTF_LEVEL")
    return {"dir": name, "points": pts, "reasons": reasons, "setup": "LIQUIDITY_SWEEP"}


# ------------------------- СЕТАП 8: ПРОТИВ ПРОБОЯ ---------------------
def _setup_breakout_fade(d1, t5, t15):
    """Импульсный пробой 30-минутной консолидации (условия BREAKOUT), который НЕ поддержан трендом
    ни M5, ни M15, чаще откатывает — входим против пробоя.
    Тест на EUR/USD M1 май–ноябрь 2025, 07–19 UTC, очки ≥5: 1 мин 54%, 2 мин 54%, 3 мин 56%, 5 мин 58% (n≈530).
    Перед включением проверьте на архиве Pocket Option: backtest_setups("REAL") / ("OTC")."""
    r = _setup_breakout(d1, t5, t15)
    if not r:
        return None
    dr = 1 if r["dir"] == "BUY" else -1
    if t5 == dr or t15 == dr:                             # пробой поддержан старшим трендом — не наш случай
        return None
    name = "SELL" if dr == 1 else "BUY"
    reasons = ["FADE_" + name, "NO_HTF_SUPPORT"] + [x for x in r["reasons"] if x in ("STRONG_CANDLE", "LEVEL_TESTED")]
    return {"dir": name, "points": r["points"], "reasons": reasons, "setup": "BREAKOUT_FADE"}


# ------------------------- СЕТАП 9: ПРОТИВ ИМПУЛЬСА (IMPULSE FADE) ----
IMPULSE_FADE_ATR  = 2.5   # тело сигнальной свечи ≥ 3 ATR (ATR до этой свечи)
IMPULSE_FADE_BODY = 0.2   # тело ≥ 20% всей свечи


def _setup_impulse_fade(d1):
    """Импульсная свеча M1 (тело ≥ IMPULSE_FADE_ATR × ATR и ≥ IMPULSE_FADE_BODY диапазона) → вход ПРОТИВ неё.
    Архив PO 26.11–01.12, вход на открытии следующей свечи: 56,2% (n=571), реальные пары 62,4% (n=210), OTC 52,6%."""
    c = d1.iloc[-1]
    atr = float(d1["atr"].iloc[-2])
    body, rng = float(c["close"] - c["open"]), float(c["high"] - c["low"])
    if not (atr > 0 and rng > 0 and abs(body) >= IMPULSE_FADE_ATR * atr and abs(body) / rng >= IMPULSE_FADE_BODY):
        return None
    name = "SELL" if body > 0 else "BUY"
    return {"dir": name, "points": 7, "reasons": ["IMPULSE_FADE_" + name, f"IMPULSE_{abs(body) / atr:.1f}ATR"],
            "setup": "IMPULSE_FADE"}


REASON_TRANSLATE_RU.update({
    "IMPULSE_FADE_BUY": "Против импульсной свечи вниз — ждём отката",      # 13.12: порог задаёт IMPULSE_FADE_ATR
    "IMPULSE_FADE_SELL": "Против импульсной свечи вверх — ждём отката",
    "M30_WITH": "Тренд M30 по направлению сигнала",
    "M30_AGAINST": "Тренд M30 против сигнала",
})


_SETUP_FUNCS = {
    "PULLBACK":        lambda x: _setup_pullback(x["d1"], x["t5"], x["t15"], x["s15"]),
    "REJECTION":       lambda x: _setup_rejection(x["d1"], x["d5"], x["t15"]),
    "RANGE":           lambda x: _setup_range(x["d1"], x["d5"], x["t1"], x["t5"], x["t15"]),
    "BREAKOUT":        lambda x: _setup_breakout(x["d1"], x["t5"], x["t15"]),
    "BREAKOUT_RETEST": lambda x: _setup_breakout_retest(x["d1"], x["t5"], x["t15"]),
    "REVERSAL":        lambda x: _setup_reversal(x["d1"], x["d5"], x["t15"], x["s15"]),
    "LIQUIDITY_SWEEP": lambda x: _setup_sweep(x["d1"], x["d5"], x["t15"]),
    "BREAKOUT_FADE":   lambda x: _setup_breakout_fade(x["d1"], x["t5"], x["t15"]),
    "IMPULSE_FADE":    lambda x: _setup_impulse_fade(x["d1"]),
}


# ------------------------- ЯДРО РЕШЕНИЯ -------------------------------
def _decide(pair, raw1, raw5, raw15, now=None, enforce_fresh=True, ignore_session=False):
    """Принимает ТОЛЬКО закрытые свечи. Возвращает dict с решением (без ввода-вывода)."""
    now = now or datetime.now(timezone.utc)
    res = {"pair": pair, "dir": "NONE", "prob": 50.0, "expiry": None, "entry_price": None,
           "reasons": [], "setup": None, "points": 0, "atr_pct": None,
           "trend_m1": 0, "trend_m5": 0, "trend_m15": 0, "trend_m30": 0, "bar_close": None, "age_sec": None,
           "is_new": False, "agree": 0}
    if min(len(raw1), len(raw5), len(raw15)) < 60:
        res["reasons"] = ["NO_DATA"]
        return res
    d1, d5, d15 = _prep(raw1), _prep(raw5), _prep(raw15)
    c = d1.iloc[-1]
    bar_close = c["dt_utc"] + pd.Timedelta(minutes=1)          # момент закрытия сигнальной свечи
    age = (now - bar_close).total_seconds()
    atr_pct = float(c["atr"] / c["close"] * 100)
    t1, s1 = _htf_trend(d1)
    t5, _ = _htf_trend(d5)
    t15, s15 = _htf_trend(d15)
    t30, s30 = _htf_trend(_prep(_to_m30(raw15))) if M30_ENABLED else (0, 0.0)
    res.update(bar_close=bar_close, age_sec=age, entry_price=float(c["close"]),
               atr_pct=round(atr_pct, 4), trend_m1=t1, trend_m5=t5, trend_m15=t15, trend_m30=t30)

    blockers = []
    if enforce_fresh and age > SIGNAL_MAX_AGE_SEC:
        blockers.append("STALE_SIGNAL")
    if not ignore_session and not (bar_close.weekday() < 5 and SESSION_UTC[0] <= bar_close.hour < SESSION_UTC[1]):
        blockers.append("OUT_OF_SESSION")
    if atr_pct < MIN_ATR_PCT:
        blockers.append("LOW_VOLATILITY")
    spike = (c["high"] - c["low"]) > MAX_SPIKE_ATR * float(d1["atr"].iloc[-2])
    impulse = bool(ENABLED_SETUPS.get("IMPULSE_FADE")) and _setup_impulse_fade(d1) is not None
    if spike and not impulse:                      # всплеск — пропуск, кроме входа против импульса
        blockers.append("SPIKE")
    if blockers:
        res["reasons"] = blockers
        return res

    ctx = {"d1": d1, "d5": d5, "d15": d15, "t1": t1, "s1": s1, "t5": t5, "t15": t15, "s15": s15,
           "t30": t30, "s30": s30}
    cands = []
    for name, fn in _SETUP_FUNCS.items():
        if not ENABLED_SETUPS.get(name, False):
            continue
        if spike and name != "IMPULSE_FADE":       # на свече-всплеске остальные сетапы не работают
            continue
        try:
            r = fn(ctx)
        except Exception as e:                      # ошибка в одном сетапе не должна ронять остальные
            print(f"⚠️ setup {name} error: {e}")
            continue
        if r:
            cands.append(_m30_adjust(r, t30))
    if not cands:
        res["reasons"] = ["NO_SETUP"]
        return res
    valid = [r for r in cands if r["points"] >= MIN_POINTS_BY_SETUP.get(r["setup"], MIN_POINTS)]
    if not valid:
        top = max(cands, key=lambda r: r["points"])
        res["reasons"] = ["WEAK_SETUP"] + top["reasons"]
        res["points"] = top["points"]
        return res
    # Конфликт направлений: берём сторону, только если она сильнее противоположной минимум на 2 очка
    best_by_dir = {}
    for r in valid:
        if r["dir"] not in best_by_dir or r["points"] > best_by_dir[r["dir"]]["points"]:
            best_by_dir[r["dir"]] = r
    if len(best_by_dir) > 1:
        a, b = sorted(best_by_dir.values(), key=lambda r: -r["points"])
        if a["points"] - b["points"] < 2:
            res["reasons"] = ["CONFLICT"]
            return res
        best = a
    else:
        best = next(iter(best_by_dir.values()))
    # Согласованность: сколько ещё сетапов дали ТО ЖЕ направление (бонус к рейтингу, не к решению)
    res["agree"] = sum(1 for r in valid if r["dir"] == best["dir"])
    res.update(dir=best["dir"], setup=best["setup"], points=best["points"], reasons=best["reasons"],
               expiry=EXPIRY_MIN[best["setup"]],
               prob=float(min(90, 50 + 4 * best["points"] + 3 * (res["agree"] - 1))))
    return res


# ------------------------- ЛОГ И ОЦЕНКА РЕЗУЛЬТАТА --------------------
# 23.12: запись журнала не задерживает сигнал. log_signal кладёт строку в очередь, фоновый поток пишет накопленное
# одним разом. _read_log сначала дописывает очередь, поэтому любой читатель видит журнал целиком.
CALC_LOCK = globals().get("CALC_LOCK") or threading.Lock()      # тяжёлый расчёт признаков — по одной паре: 8 потоков сразу считают вдвое дольше
LOG_WRITE_IDLE_SEC = 1.0      # писать журнал, когда новых строк нет N сек …
LOG_WRITE_MAX_SEC  = 5.0      # … но не позже N сек после первой
if "_LOG_ROWS" not in globals():
    from collections import deque
    _LOG_ROWS, _LOG_JOBS, _LOG_Q_LOCK = deque(), deque(), threading.Lock()
    _LOG_STATE = {"running": False, "last": 0.0}


def _log_flush():
    """Дописывает очередь строк в CSV. При ошибке записи строки остаются в очереди до следующей попытки."""
    if not _LOG_ROWS:
        return True
    with CSV_LOCK:
        rows = list(_LOG_ROWS)
        if not rows:
            return True
        try:
            df = _read_log_file()
            with warnings.catch_warnings():                      # пустые колонки (уровни и т.п.) — не ошибка
                warnings.simplefilter("ignore", FutureWarning)
                for row in rows:
                    new = pd.DataFrame([row])
                    df = new if df.empty else pd.concat([df, new], ignore_index=True)
            df["evaluated"] = df["evaluated"].map(lambda v: str(v) == "True")
            df.to_csv(LOG_FILE, index=False)
        except Exception as e:
            print(f"⚠️ Журнал: строки ({len(rows)}) пока не записаны, повторю:", type(e).__name__, e)
            return False
        for _ in rows:
            _LOG_ROWS.popleft()
    return True


def _log_worker():
    first = time.time()
    while True:
        while time.time() - _LOG_STATE["last"] < LOG_WRITE_IDLE_SEC and time.time() - first < LOG_WRITE_MAX_SEC:
            time.sleep(0.1)
        ok = _log_flush()
        while _LOG_JOBS:
            fn, args = _LOG_JOBS.popleft()
            try:
                fn(*args)
            except Exception as e:
                print("⚠️ Фоновая запись:", type(e).__name__, e)
        if not ok:
            time.sleep(5)
        with _LOG_Q_LOCK:
            if not _LOG_ROWS and not _LOG_JOBS:
                _LOG_STATE["running"] = False
                return
        first = time.time()


def _log_later(row=None, job=None):
    """Строка журнала (row) или другая медленная запись (job = (функция, аргументы)) — в фоновую очередь."""
    with _LOG_Q_LOCK:
        if row is not None:
            _LOG_ROWS.append(row)
        if job is not None:
            _LOG_JOBS.append(job)
        _LOG_STATE["last"] = time.time()
        if _LOG_STATE["running"]:
            return
        _LOG_STATE["running"] = True
    threading.Thread(target=_log_worker, daemon=True, name="wog-log").start()


def _read_log():
    _log_flush()
    return _read_log_file()


def _read_log_file():
    try:
        df = pd.read_csv(LOG_FILE, dtype={"result": "string"})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=_LOG_COLS)
    if "evaluated" in df.columns:
        df["evaluated"] = df["evaluated"].map(lambda v: str(v) == "True")
    return df


def _stats_log():
    """23.12: журнал для отчётов — текущий файл + signals_archive (c16), чтобы после переноса журнала в архив все отчёты
    считали одни и те же сделки. Только для чтения: в файл пишется то, что вернул _read_log()."""
    return (globals().get("_read_log_all") or _read_log)()


def log_signal(pair, direction, probability, expiry_min, entry_price, indicators=None, ts=None):
    """ts = момент закрытия сигнальной свечи (от него считается экспирация)."""
    ts = ts or datetime.now(timezone.utc)
    row = {"timestamp_utc": ts.isoformat(), "pair": pair, "direction": direction,
           "probability": probability, "expiry_min": expiry_min, "entry_price": entry_price,
           "evaluated": False, "result": ""}
    row.update({k: v for k, v in (indicators or {}).items() if k != "memory_features"})  # признаки только в SQLite
    _log_later(row=row)


def evaluate_signal_entry(entry_row, df1=None):
    """Результат = close свечи, которая закрывается ровно в момент экспирации (без сдвига на +1 мин)."""
    t0 = pd.to_datetime(entry_row["timestamp_utc"], utc=True)
    target = t0 + pd.Timedelta(minutes=int(entry_row["expiry_min"]))
    if datetime.now(timezone.utc) < target + pd.Timedelta(seconds=3):
        return "PENDING", None, "expiry not reached"
    if df1 is None:
        df1, err = _fetch(entry_row["pair"], "1min", 300)
    else:
        err = None
    if df1 is None or df1.empty:
        return "ERROR", None, err
    hit = df1[df1["dt_utc"] == target - pd.Timedelta(minutes=1)]
    if hit.empty:
        if df1["dt_utc"].iloc[0] > target - pd.Timedelta(minutes=1) or df1["dt_utc"].iloc[-1] > target:
            return "VOID", None, "нет свечи (выходной/пропуск данных)"
        return "PENDING", None, "no bar yet"
    price_at = float(hit["close"].iloc[0])
    entry = float(entry_row["entry_price"])
    if abs(price_at - entry) < 1e-9:                     # цена не изменилась = ничья (у брокера — возврат ставки)
        return "DRAW", price_at, None
    win = (entry_row["direction"] == "BUY" and price_at > entry) or (entry_row["direction"] == "SELL" and price_at < entry)
    return ("WIN" if win else "LOSE"), price_at, None


# def _row_key(r):
#     """Уникальный ключ строки лога: время + пара + направление + экспирация + сетап."""
#     return (str(r["timestamp_utc"]), str(r["pair"]), str(r["direction"]),
#             str(int(r["expiry_min"])), str(r.get("setup", "")))


# def evaluate_pending_signals():
#     with CSV_LOCK:
#         df = _read_log()
#     if df.empty:
#         return
#     now = datetime.now(timezone.utc)
#     pending, cache, results = [], {}, {}
#     for i, row in df[~df["evaluated"]].iterrows():
#         ts = pd.to_datetime(row["timestamp_utc"], utc=True, errors="coerce")
#         exp = int(row.get("expiry_min", 0) or 0)
#         if pd.isna(ts) or exp <= 0 or ts + pd.Timedelta(minutes=exp, seconds=3) > now:
#             continue
#         pending.append(i)
#     if not pending:
#         print("ℹ️ Новых завершённых сигналов нет.")
#         return
#     for i in pending:                                   # один запрос на пару, а не на каждый сигнал
#         row = df.loc[i]
#         if row["pair"] not in cache:
#             cache[row["pair"]] = _fetch(row["pair"], "1min", 300)[0]
#         res, price_at, _ = evaluate_signal_entry(row, cache[row["pair"]])
#         if res in ("WIN", "LOSE", "VOID"):
#             results[_row_key(row)] = (res, price_at)
#     if not results:
#         return
#     with CSV_LOCK:                                      # перечитываем свежий файл: могли добавиться новые сигналы
#         cur = _read_log()
#         if "price_at_expiry" not in cur.columns:
#             cur["price_at_expiry"] = np.nan
#         w = l = 0
#         for j in range(len(cur)):
#             key = _row_key(cur.loc[j])
#             if key in results and not cur.at[j, "evaluated"]:
#                 r, pa = results[key]
#                 cur.at[j, "result"], cur.at[j, "evaluated"] = r, True
#                 if pa is not None:
#                     cur.at[j, "price_at_expiry"] = pa
#                 w += r == "WIN"; l += r == "LOSE"
#         cur.to_csv(LOG_FILE, index=False)
#     print(f"✅ Оценено: {len(results)} (WIN: {w}, LOSE: {l})")


# ------------------------- АНАЛИЗ ПАРЫ --------------------------------
def analyze_pair_sync(pair, enforce_fresh=True):
    raw1, err = _get_closed(pair, "1min", 150, ttl=0)
    if raw1 is None:
        return None, f"Нет данных для {pair}: {err}"
    raw5, err = _get_closed(pair, "5min", 120, ttl=120)
    if raw5 is None:
        return None, f"Нет данных M5 для {pair}: {err}"
    raw15, err = _get_closed(pair, "15min", 240, ttl=240)          # 240 M15 = 120 M30 для тренда M30
    if raw15 is None:
        return None, f"Нет данных M15 для {pair}: {err}"
    if raw1.empty:
        return None, f"Нет данных для {pair}."
    now = datetime.now(timezone.utc)
    if (now - (raw1["dt_utc"].iloc[-1] + pd.Timedelta(minutes=1))).total_seconds() > 180:
        return None, "⚠️ Нет свежих котировок (рынок закрыт или задержка данных)."

    res = _decide(pair, raw1, raw5, raw15, now=now, enforce_fresh=enforce_fresh)

    if res["dir"] in ("BUY", "SELL"):
        with _DECISION_LOCK:
            bc, last = res["bar_close"], _LAST_LOGGED.get(pair)
            if last is not None and bc == last:
                pass                                          # тот же сигнал, уже залогирован
            elif last is not None and (bc - last) < pd.Timedelta(minutes=COOLDOWN_MIN):
                res.update(dir="NONE", prob=50.0, expiry=None, reasons=["COOLDOWN"])
            else:
                log_signal(pair, res["dir"], res["prob"], res["expiry"], res["entry_price"],
                           {"setup": res["setup"], "points": res["points"], "atr_pct": res["atr_pct"], "trend_m1": res.get("trend_m1"),
                            "trend_m5": res["trend_m5"], "trend_m15": res["trend_m15"], "agree": res["agree"],
                            "memory_features": _features(raw1, raw5, raw15),
                            "reasons": json.dumps(res["reasons"], ensure_ascii=False)},
                           ts=bc.to_pydatetime())
                _LAST_LOGGED[pair] = bc
                res["is_new"] = True
    return res, None


# ------------------------- ТЕКСТЫ ДЛЯ TELEGRAM ------------------------
REASON_TRANSLATE_RU.update({
    "PULLBACK_BUY": "Откат к EMA в восходящем тренде, свеча продолжения",
    "PULLBACK_SELL": "Откат к EMA в нисходящем тренде, свеча продолжения",
    "REJECTION_BUY": "Отбой от поддержки M5 (хвост / прокол уровня)",
    "REJECTION_SELL": "Отбой от сопротивления M5 (хвост / прокол уровня)",
    "M15_TREND": "Тренд M15 по направлению сделки",
    "M5_ALIGNED": "Тренд M5 совпадает",
    "STRONG_CANDLE": "Сильная сигнальная свеча",
    "RSI_HEALTHY": "RSI в здоровой зоне",
    "STRONG_TREND": "Выраженный тренд M15",
    "LEVEL_TESTED": "Уровень уже тестировался",
    "LONG_WICK": "Длинный хвост свечи",
    "M5_EXTREME": "RSI M5 в экстремуме",
    "OUT_OF_SESSION": "Вне торговой сессии (07–23 UTC)",
    "LOW_VOLATILITY": "Слишком низкая волатильность",
    "SPIKE": "Свеча-всплеск (возможны новости)",
    "STALE_SIGNAL": "Свеча закрылась давно — ждём следующую",
    "COOLDOWN": "Недавно уже был сигнал по этой паре",
    "NO_SETUP": "Подходящего сетапа нет",
    "WEAK_SETUP": "Сетап есть, но подтверждений мало",
    "CONFLICT": "Противоречивые сетапы",
    "NO_DATA": "Недостаточно данных",
    "RANGE_BUY": "Диапазон: отскок от нижней границы",
    "RANGE_SELL": "Диапазон: отскок от верхней границы",
    "BREAKOUT_BUY": "Импульсный пробой вверх из консолидации",
    "BREAKOUT_SELL": "Импульсный пробой вниз из консолидации",
    "BREAKOUT_RETEST_BUY": "Ретест пробитого уровня сверху, отскок подтверждён",
    "BREAKOUT_RETEST_SELL": "Ретест пробитого уровня снизу, отскок подтверждён",
    "REVERSAL_BUY": "Разворот вверх после истощения падения",
    "REVERSAL_SELL": "Разворот вниз после истощения роста",
    "SWEEP_BUY": "Съём ликвидности под минимумом и возврат вверх",
    "SWEEP_SELL": "Съём ликвидности над максимумом и возврат вниз",
    "RSI_EXTREME": "RSI в экстремальной зоне",
    "IMPULSE_BREAK": "Пробой был импульсным",
    "LIQUIDITY_POOL": "Скопление стопов (равные экстремумы)",
    "HTF_LEVEL": "Совпадает с уровнем M5",
    "AT_LEVEL": "У значимого уровня M5",
    "M1_TREND": "Тренд M1 по направлению сделки",
    "FADE_BUY": "Против пробоя вниз: пробой без поддержки тренда, ждём откат вверх",
    "FADE_SELL": "Против пробоя вверх: пробой без поддержки тренда, ждём откат вниз",
    "NO_HTF_SUPPORT": "Тренд M5 и M15 пробой не поддерживает",
})


print("✅ PATCH v7 загружен. Лог:", LOG_FILE)
