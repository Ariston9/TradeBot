"""FABLE RUNTIME (24.12): Claude Fable 5.2 сам анализирует рынок по котировкам. Запуск — ячейка wog/cells/c14b_fable_shadow.py.

Порядок: пользователь нажал пару в Telegram → рыночный снимок (тики последних 2 минут, свечи M1–M30 и величины, посчитанные из них; с 27.12 — ещё дальние уровни,
статистика похожих ситуаций из архива и движение валют по другим парам; голоса и вероятности WOG не передаются) → модель даёт вероятность роста на срок пользователя (1, 2, 3 или 5 мин) и сторону: BUY или SELL, всегда одну из двух
→ код ставит допустимую цену входа и срок сигнала (entry_limits): цена ушла или срок вышел — сделка отклонена без нового запроса
→ код отмечает слабые сигналы (check) → сообщение и журнал fable_runtime.sqlite3 → исход по живой цене → отчёт (report).

На сигналы WOG не влияет. В этом файле — чистый расчёт без потоков и сети (кроме ask), вся работа со временем и ценой — в c14b.
"""
import hashlib
import json
import sqlite3
import threading
import time

import numpy as np
import pandas as pd

try:
    from wog import indicators as _ind, market as _mk
except ImportError:
    import indicators as _ind
    import market as _mk

MODEL = "claude-fable-5-2"
PRICE = {"in": 8.0, "out": 40.0, "cache_w": 16.0, "cache_r": 0.20}     # $ за 1 млн токенов (Fable 5.2, 17.12.2026); cache_w — запись кэша на час
EXPIRIES = (1, 2, 3, 5)
ACTIONS = ("BUY", "SELL")                       # 24.12: «не входить» убрано, слабый сигнал отмечает код
CANDLES_N = {1: 60, 5: 24, 15: 16, 30: 12}     # свечей в снимке: M1 — 1 ч, M5 — 2 ч, M15 — 4 ч, M30 — 6 ч
TICK_SEC, TICK_STEP = 120, 5                    # путь цены по тикам: последние 2 минуты с шагом 5 с
MIN_EXAM = 300                                  # меньше сделок — вывода нет
SHIFT_ATR, VALID_SEC = (0.1, 0.7), (10, 60)     # пределы, которые код ставит модели: допуск цены (ATR) и срок сигнала (с)
CFG = {"min_payout": 70}                        # меняет c14b

SYSTEM = """Ты самостоятельно анализируешь рынок для бинарных опционов (Pocket Option). Тебе дают снимок одной пары на текущий момент:
пользователь входит сейчас и спрашивает, в какую сторону. Чужих сигналов и голосов в снимке нет: вывод делаешь ты сам по котировкам. Срок сделки задан в market.expiry_min.

Снимок (все цены и расстояния — в ATR свечи M1, то есть в «средних свечах M1»):
- market: пара; otc — внебиржевая котировка брокера (true) или реальный рынок (false); expiry_min — срок, минут; payout — выплата
  при выигрыше; breakeven — доля выигрышей, при которой торговля в ноль; utc — время закрытия последней свечи, weekday — день недели (0 — понедельник).
- live: текущая, ещё не закрытая свеча M1. delay_sec — сколько секунд она идёт; move_atr — сдвиг живой цены от её открытия;
  high_atr и low_atr — её максимум и минимум от открытия; level_shift_atr — разрыв
  между уровнем истории и живого потока (в норме около 0; сами свечи при этом верны).
- ticks: движение цены внутри последних 2 минут по тикам, от текущей цены. path — цена каждые 5 секунд, старая → новая (последняя — сейчас, 0;
  null — тиков ещё не было); move — на сколько цена сдвинулась за последние 5, 15, 30 и 60 с; changes60 — сколько раз цена изменилась
  за минуту, up_share60 — доля изменений вверх, max_jump60 — самое большое изменение за один тик; max_gap — самая длинная пауза между
  тиками, секунд (большая — поток прерывался). Всё поле null — тиков нет, смотри только свечи.
- trend: M1, M5, M15, M30: +1 вверх, −1 вниз, 0 нет (порядок EMA 9/21/50, место цены и наклон EMA21).
- volatility: vol_ratio — ATR сейчас к обычному за 6 ч; er60 — прямота движения за час (0 — пила, 1 — прямая линия); range60 — размах часа;
  pos60 — место цены в диапазоне часа (0 — низ, 1 — верх).
- momentum: roc3 — изменение за 3 свечи каждого ТФ; rsi и stoch — от середины (0 = 50); last5 — последние 5 свечей M1:
  сколько растущих, сумма тел, серия (+3 — три растущих подряд).
- swings: расстояние до последнего свинг-максимума (to_high) и свинг-минимума (to_low) каждого ТФ; меньше 0 — уже пробит; null — нет в окне.
- stats: доля растущих свечей за 30 и 60 мин; revert — как часто после свечи с телом больше 1 ATR цена через 2 мин была против неё, и число случаев.
- candles: свечи M1, M5, M15, M30, старая → новая, [open, high, low, close] от закрытия последней свечи M1. Только закрытые.
- levels: дальние уровни, расстояние от закрытия последней свечи M1 (больше 0 — уровень выше цены, меньше 0 — ниже). day — максимум и минимум
  текущих суток UTC, prev_day — прошлого торгового дня; hours — за сколько часов суток есть свечи (мало — уровень неполный).
  m30_above и m30_below — ближайшие непробитые свинги M30 за 5 суток: [расстояние, сколько свингов рядом с этим уровнем]. null — нет.
- similar: что было дальше в похожих ситуациях этой же пары по архиву: такое же движение за 3 минуты и такое же место в диапазоне часа.
  n — случаев, up_share — доля роста через expiry_min минут, err — погрешность этой доли (одно стандартное отклонение), base_up — доля
  роста во всех ситуациях. up_share выше 0.5 — довод за BUY, ниже 0.5 — довод за SELL, даже если отличие небольшое: учитывай его при выборе
  стороны вместе с остальными данными, а когда они равны или противоречат друг другу, выбирай сторону up_share. Чем больше отличие против err,
  тем сильнее довод; p_up из-за малого отличия не завышай. null — случаев мало.
- currency: только реальный рынок — сдвиг каждой валюты пары по ДРУГИМ парам с ней, среднее в ATR этих пар: больше 0 — валюта дорожает.
  m5, m15, m60 — за 5, 15 и 60 минут, pairs — по скольким парам. Рост пары — это рост первой валюты к второй. null — OTC или нет данных.

Что ответить:
1. p_up — вероятность от 0 до 1, что через expiry_min минут цена будет ВЫШЕ текущей. Вероятность падения — это 1 − p_up.
2. action — более вероятная сторона: BUY (рост) или SELL (падение). Ответа «не входить» нет: выбери одну из двух, даже если перевес мал.
   Насколько сторона сильна, показывает p_up.
3. max_shift_atr — допуск цены входа, в ATR (от 0.1 до 0.7): насколько цена может уйти от текущей в сторону прогноза, чтобы вход ещё имел смысл.
   Для BUY это предел вверх, для SELL — вниз. Уход дальше отменяет сделку, поэтому учитывай обычный шум: за 5 с цена уходит против входа
   дальше 0.2 ATR примерно в 15% случаев, за 10 с — в 22%; дальше 0.5 ATR за 20 с — в 10%.
4. valid_sec — сколько секунд от этого момента сигнал действует (целое, от 10 до 60). Твой ответ идёт около 5 с, они входят в срок.
5. reason — по-русски, до 200 символов: что главное в прогнозе.

Правила:
- action не должен противоречить p_up: при p_up выше 0.5 — BUY, при p_up ниже 0.5 — SELL.
- Движение на 1–5 минут близко к случайному. p_up = 0.56 должно сбываться в 56% случаев. Нет явного перевеса — p_up около 0.5
  (0.51, 0.49): это честный ответ, не завышай вероятность ради уверенного вида. Слабые сигналы пользователь увидит с пометкой.
- Признаки одного движения (тренд, RSI, серия свечей) повторяют друг друга: не считай их независимыми подтверждениями.
Ответ — только JSON по схеме."""

SCHEMA = {
    "type": "object",
    "properties": {
        "p_up": {"type": "number", "description": "вероятность, что через expiry_min минут цена выше текущей, 0..1"},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "max_shift_atr": {"type": "number", "description": "допуск цены входа в сторону прогноза, ATR, 0.1..0.7"},
        "valid_sec": {"type": "integer", "description": "сколько секунд действует сигнал, 10..60"},
        "reason": {"type": "string"},
    },
    "required": ["p_up", "action", "max_shift_atr", "valid_sec", "reason"],
    "additionalProperties": False,
}


def version(effort, model=MODEL):
    """Метка условий теста: модель, инструкция, снимок и проверки. Изменилось что-то — счёт в отчёте начинается заново."""
    s = json.dumps([model, effort, SYSTEM, SCHEMA, CANDLES_N, TICK_SEC, TICK_STEP, SHIFT_ATR, VALID_SEC, CFG, SIM_MOVE, SIM_POS, SIM_MIN_N], ensure_ascii=False, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:6]


# ----------------------------- РЫНОЧНЫЙ СНИМОК ---------------------------------------------------
_atr = _ind.atr
_ema = _ind.ema


def _rs(df, tf):
    """Закрытые свечи ТФ tf (мин) из M1; незакрытая последняя отбрасывается."""
    if tf == 1:
        return df
    d = df.resample(f"{tf}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(d) and d.index[-1] + pd.Timedelta(minutes=tf) > df.index[-1] + pd.Timedelta(minutes=1):
        d = d.iloc[:-1]
    return d


def _candles(df, ref, atr):
    return {f"m{tf}": [[round((v - ref) / atr, 2) for v in row] for row in _rs(df, tf).tail(n).to_numpy()]
            for tf, n in CANDLES_N.items()}


def _rsi(c, n=14):
    """Последнее значение RSI (общая формула wog/indicators.py)."""
    return float(_ind.rsi(c, n).iloc[-1]) if len(c) else 50.0


def _stoch(d, n=14, k=3):
    lo, hi = d["low"].rolling(n).min(), d["high"].rolling(n).max()
    st = (100 * (d["close"] - lo) / (hi - lo).replace(0, np.nan)).rolling(k).mean()
    v = st.iloc[-1] if len(st) else np.nan
    return float(v) if v == v else 50.0


def _trend(d):
    """Как _htf_trend бота: +1 / −1 / 0; меньше 60 свечей — 0."""
    if len(d) < 60:
        return 0
    c = d["close"]
    e9, e21, e50 = _ema(c, 9).iloc[-1], _ema(c, 21), _ema(c, 50).iloc[-1]
    sl = (e21.iloc[-1] - e21.iloc[-6]) / max(float(_atr(d).iloc[-1]), 1e-12)
    e21, cl = e21.iloc[-1], c.iloc[-1]
    if e9 > e21 > e50 and cl > e21 and sl > 0.15:
        return 1
    if e9 < e21 < e50 and cl < e21 and sl < -0.15:
        return -1
    return 0


def _swings(d, price, atr, k=2):
    """Последний подтверждённый свинг-максимум / минимум (экстремум выше / ниже k свечей с каждой стороны)."""
    h, l = d["high"].to_numpy(), d["low"].to_numpy()
    out = {"to_high": None, "to_low": None}
    for i in range(len(d) - 1 - k, k - 1, -1):
        if out["to_high"] is None and h[i] == h[i - k:i + k + 1].max() and h[i] > h[i - k:i].max():
            out["to_high"] = round((h[i] - price) / atr, 2)
        if out["to_low"] is None and l[i] == l[i - k:i + k + 1].min() and l[i] < l[i - k:i].min():
            out["to_low"] = round((price - l[i]) / atr, 2)
        if out["to_high"] is not None and out["to_low"] is not None:
            break
    return out


def _context(df, atr):
    """Тренд, волатильность, импульс, свинги и статистика — только из свечей M1."""
    c = df["close"]
    price = float(c.iloc[-1])
    tf = {t: _rs(df, t) for t in CANDLES_N}
    a14 = _atr(df)
    base = float(a14.tail(360).median())
    vr = atr / base if base > 0 else 1.0
    w60 = c.tail(61)
    er = float(abs(w60.iloc[-1] - w60.iloc[0]) / max(w60.diff().abs().sum(), 1e-12))
    hi, lo = float(df["high"].tail(60).max()), float(df["low"].tail(60).min())
    body = (df["close"] - df["open"]).to_numpy()
    last5, streak = body[-5:], 0
    for b in body[::-1]:
        if b == 0 or (streak and np.sign(b) != np.sign(streak)):
            break
        streak += int(np.sign(b))
    w = df.tail(362)                                                # после свечи с телом > 1 ATR за 6 ч: цена через 2 мин против неё?
    bb, cc, aw = (w["close"] - w["open"]).to_numpy(), w["close"].to_numpy(), a14.reindex(w.index).to_numpy()
    rev = [np.sign(cc[i + 2] - cc[i]) == -np.sign(bb[i]) for i in range(len(w) - 2)
           if aw[i] > 0 and abs(bb[i]) > aw[i] and cc[i + 2] != cc[i]]
    roc = lambda d: round(float((d["close"].iloc[-1] - d["close"].iloc[-4]) / atr), 2) if len(d) >= 4 else None
    return {
        "trend": {f"m{t}": _trend(tf[t]) for t in tf},
        "volatility": {"vol_ratio": round(vr, 2), "er60": round(er, 3), "range60": round((hi - lo) / atr, 2),
                       "pos60": round((price - lo) / (hi - lo), 2) if hi > lo else 0.5},
        "momentum": {"roc3": {f"m{t}": roc(tf[t]) for t in tf},
                     "rsi": {f"m{t}": round(_rsi(tf[t]["close"]) - 50, 1) for t in (1, 5, 15)},
                     "stoch": {f"m{t}": round(_stoch(tf[t]) - 50, 1) for t in (1, 5, 15)},
                     "last5": {"up": int((last5 > 0).sum()), "body_sum": round(float(last5.sum() / atr), 2), "streak": streak}},
        "swings": {f"m{t}": _swings(tf[t].tail(300), price, atr) for t in tf},
        "stats": {"up_share30": round(float((body[-30:] > 0).mean()), 2), "up_share60": round(float((body[-60:] > 0).mean()), 2),
                  "revert": {"share": round(float(np.mean(rev)), 2) if rev else None, "n": len(rev)}},
    }


def _stitch(m1):
    """Сшить ступеньки цены в истории (как wog_ai.ai_engine.stitch): всё, что до ступеньки, подтягивается к уровню после."""
    df = m1.copy()
    if "dt_utc" in df.columns:
        df = df.set_index(pd.to_datetime(df["dt_utc"], utc=True))
    df = df[["open", "high", "low", "close"]].astype(float)
    cons = df.index.to_series().diff() == pd.Timedelta(minutes=1)
    med = (df.high - df.low).rolling(30, min_periods=5).median()
    gap = df.open - df.close.shift()
    step = cons & (gap.abs() > 4 * med) & (med > 0)
    seg, g = (~cons).cumsum(), gap.where(step, 0.0)
    sh = g[::-1].groupby(seg[::-1]).cumsum()[::-1] - g
    for k in ("open", "high", "low", "close"):
        df[k] = df[k] + sh
    return df


def tick_block(ticks, now_ms, px, atr):
    """Тики [(время мс, цена)] → движение цены за последние TICK_SEC секунд, в ATR(M1). Берутся только тики не позже now_ms. None — тиков нет."""
    a = np.asarray([t for t in ticks or () if now_ms - TICK_SEC * 2000 <= t[0] <= now_ms], float).reshape(-1, 2)
    a = a[a[:, 0].argsort(kind="stable")]
    if not len(a) or now_ms - a[-1, 0] > 30_000:                   # последнему тику больше 30 с — это уже не текущее движение
        return None
    t, p = a[:, 0], a[:, 1]

    def at(sec):
        """Цена sec секунд назад: последний тик к этому моменту."""
        i = int(np.searchsorted(t, now_ms - sec * 1000, side="right")) - 1
        return None if i < 0 else float(p[i])

    rel = lambda v, sign=1: None if v is None else round(sign * (v - px) / atr, 2)
    path = [rel(at(s)) for s in range(TICK_SEC, 0, -TICK_STEP)] + [0.0]
    i0 = max(int(np.searchsorted(t, now_ms - 60_000, side="right")) - 1, 0)
    d = np.diff(p[i0:])
    d = d[d != 0]
    w = np.append(t[t >= now_ms - TICK_SEC * 1000], now_ms)
    return {"path": path, "move": {f"s{s}": rel(at(s), -1) for s in (5, 15, 30, 60)}, "changes60": len(d),
            "up_share60": round(float((d > 0).mean()), 2) if len(d) else None,
            "max_jump60": round(float(d[np.abs(d).argmax()]) / atr, 2) if len(d) else 0.0, "max_gap": round(float(np.diff(w).max()) / 1000, 1)}


def build_payload(pair, m1, live_px, delay_sec, payout_pct, expiry_min, live=None, ticks=None, now_ms=None):
    """Рыночный снимок → (dict для модели, ATR(M1) в единицах цены). m1 — закрытые свечи M1. Свечи — от закрытия последней из них:
    на OTC уровень истории бывает сдвинут относительно живого потока, поэтому живое движение считается от открытия текущей свечи.
    live — текущая свеча потока (dict open/high/low); ticks — тики [(мс, цена)], now_ms — момент запроса."""
    otc = pair.endswith(" OTC")
    m1 = _stitch(m1)
    ref = float(m1["close"].iloc[-1])
    atr = float(_atr(m1).iloc[-1])
    atr = atr if atr > 0 else max(abs(ref) * 1e-5, 1e-9)
    live = live or {}
    has = live.get("open") is not None
    base = float(live["open"]) if has else ref
    rel = lambda v: None if v is None or not has else round((float(v) - base) / atr, 2)
    close_t = m1.index[-1] + pd.Timedelta(minutes=1)
    pay = _mk.payout(pair, payout_pct)
    return {"market": {"pair": pair, "otc": otc, "expiry_min": int(expiry_min), "payout": round(pay, 2), "breakeven": round(1 / (1 + pay), 3),
                       "utc": f"{close_t:%H:%M}", "weekday": int(close_t.weekday())},
            "live": {"move_atr": round((float(live_px) - base) / atr, 2), "high_atr": rel(live.get("high")), "low_atr": rel(live.get("low")),
                     "level_shift_atr": round((base - ref) / atr, 2) if has else None, "delay_sec": round(float(delay_sec), 1)},
            "ticks": tick_block(ticks, now_ms, float(live_px), atr) if now_ms else None,
            **_context(m1, atr), "candles": _candles(m1, ref, atr)}, atr


# ----------------------------- ДАННЫЕ ИЗ АРХИВА WOG (27.12) ---------------------------------------
# Только факты о цене. Голоса методов, решение и вероятность центра не передаются.
SIM_MOVE, SIM_POS = (-2.0, -0.7, 0.7, 2.0), (1 / 3, 2 / 3)     # границы групп «похожих ситуаций»: движение за 3 мин (ATR) и место в часе
SIM_MIN_N = 200                                 # случаев меньше — статистика не передаётся
JUMP_CUT = 6.0                                  # разрыв архива: скачок больше 6 ATR·√минут — старые цены на другом уровне, не берём


def archive_frame(df):
    """Архив + поток M1 → сшитые свечи с индексом UTC, без части до несопоставимого скачка уровня."""
    d = _stitch(df)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    gap = d.index.to_series().diff().dt.total_seconds().to_numpy() / 60
    rng = (d["high"] - d["low"]).rolling(30, min_periods=5).mean().shift().to_numpy()
    jump = (d["open"] - d["close"].shift()).abs().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        bad = np.flatnonzero((gap > 1) & (rng > 0) & (jump / (rng * np.sqrt(gap)) > JUMP_CUT))
    return d.iloc[bad[-1]:] if len(bad) else d


def levels(d, atr):
    """Максимум и минимум суток и прошлого торгового дня, ближайшие непробитые свинги M30 — от последнего закрытия, в ATR(M1)."""
    price, rel = float(d["close"].iloc[-1]), lambda v: round((float(v) - price) / atr, 1)
    day = d.index.normalize()
    days = day.unique()
    box = lambda x: {"high": rel(x["high"].max()), "low": rel(x["low"].min()), "hours": round(len(x) / 60, 1)}
    m = _rs(d[d.index > d.index[-1] - pd.Timedelta(days=5)], 30)
    h, l = m["high"].to_numpy(), m["low"].to_numpy()
    a30 = float((m["high"] - m["low"]).tail(48).mean()) if len(m) else 0.0
    up, dn = [], []
    top, bot = float(d["high"].iloc[-30:].max()), float(d["low"].iloc[-30:].min())      # после последней целой M30 уровень тоже мог быть пробит
    for i in range(len(m) - 3, 1, -1):
        if h[i] == h[i - 2:i + 3].max() and h[i] >= max(h[i + 1:].max(), top) and h[i] > price:
            up.append(h[i])
        if l[i] == l[i - 2:i + 3].min() and l[i] <= min(l[i + 1:].min(), bot) and l[i] < price:
            dn.append(l[i])
    near = lambda v: [rel(v), int((np.abs((h if v > price else l)[2:-2][_piv(h if v > price else -l)] - v) <= 0.25 * a30).sum())]
    return {"day": box(d[day == days[-1]]), "prev_day": box(d[day == days[-2]]) if len(days) > 1 else None,
            "m30_above": near(min(up)) if up else None, "m30_below": near(max(dn)) if dn else None}


def _piv(x):
    """Маска вершин x[2:-2]: не ниже двух соседей с каждой стороны."""
    return np.array([x[i] == x[i - 2:i + 3].max() for i in range(2, len(x) - 2)], bool)


def similar(d, expiry_min, otc):
    """Доля роста через expiry_min минут после таких же минут в прошлом этой пары. Исход каждой взятой минуты уже известен к концу d."""
    c, t = d["close"].to_numpy(), d.index.values.astype("datetime64[m]").astype("int64")
    a = _atr(d).to_numpy()
    hi, lo = d["high"].rolling(60).max().to_numpy(), d["low"].rolling(60).min().to_numpy()
    n, k = len(c), int(expiry_min)
    if n < 200:
        return None
    ok = np.zeros(n, bool)
    ok[60:] = (t[60:] - t[:-60] <= 64) & (a[60:] > 0) & (hi[60:] > lo[60:])
    ok[3:] &= t[3:] - t[:-3] == 3
    mv, pos = np.zeros(n), np.zeros(n)
    mv[3:] = c[3:] - c[:-3]
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.digitize(mv / a, SIM_MOVE) * 3 + np.digitize((c - lo) / (hi - lo), SIM_POS)
    if not ok[-1]:
        return None
    fut = np.zeros(n)
    fut[:-k] = np.where(t[k:] - t[:-k] == k, c[k:] - c[:-k], 0.0)     # у последних k минут исхода ещё нет: 0 — не берутся
    use = ok & (fut != 0)
    if not otc:                                                      # 21–23 UTC: перенос позиций, цены архива искажены спредом
        hour = d.index.hour.to_numpy()
        use &= (hour < 21) | (hour == 23)
    s = use & (g == g[-1])
    if s.sum() < SIM_MIN_N:
        return None
    p = float((fut[s] > 0).mean())
    return {"n": int(s.sum()), "up_share": round(p, 3), "err": round(float(np.sqrt(p * (1 - p) / s.sum())), 3), "base_up": round(float((fut[use] > 0).mean()), 3)}


def currency(pair, others, bar_close):
    """Сдвиг валют реальной пары по другим парам. others — {пара: закрытые свечи M1, индекс UTC}; bar_close — закрытие сигнальной свечи.
    Пара, отставшая больше чем на 2 мин или с пропуском минут, не берётся."""
    last, out = pd.Timestamp(bar_close) - pd.Timedelta(minutes=1), {}
    for cur in pair.split("/"):
        mv = {5: [], 15: [], 60: []}
        for q, d in others.items():
            legs = q.split("/")
            if q == pair or cur not in legs or d is None:
                continue
            d = d[d.index <= last]
            if len(d) < 61 or last - d.index[-1] > pd.Timedelta(minutes=2) or last - d.index[-61] > pd.Timedelta(minutes=66):
                continue
            a = float(_atr(d).iloc[-1])
            if not a > 0:
                continue
            for k in mv:
                mv[k].append((1 if legs[0] == cur else -1) * float(d["close"].iloc[-1] - d["close"].iloc[-1 - k]) / a)
        if mv[5]:
            out[cur] = {"pairs": len(mv[5]), **{f"m{k}": round(float(np.mean(v)), 2) for k, v in mv.items()}}
    return out or None


def extra_block(pair, hist, atr, expiry_min, others, bar_close):
    """levels, similar, currency для снимка. Не посчиталось — null: запрос из-за этого не отменяется. → (dict, [ошибки])."""
    out, err, otc = {"levels": None, "similar": None, "currency": None}, [], pair.endswith(" OTC")
    try:
        d = archive_frame(hist)
        d = d[d.index < pd.Timestamp(bar_close)]
        if len(d) and d.index[-1] + pd.Timedelta(minutes=1) == pd.Timestamp(bar_close):      # архив кончается той же свечой, что снимок
            out["levels"], out["similar"] = levels(d, atr), similar(d, expiry_min, otc)
        else:
            err.append("архив не дошёл до сигнальной свечи")
    except Exception as e:
        err.append(f"архив: {type(e).__name__}: {e}")
    try:
        out["currency"] = None if otc else currency(pair, others or {}, bar_close)
    except Exception as e:
        err.append(f"валюты: {type(e).__name__}: {e}")
    return out, err


# ----------------------------- ВЫЗОВ МОДЕЛИ ------------------------------------------------------
class FableError(ValueError):
    """Ответ не принят. usage — расход запроса: он оплачен и входит в дневной лимит."""

    def __init__(self, text, usage=None):
        super().__init__(text)
        self.usage = usage


def cost_usd(u):
    """Стоимость запроса по usage ответа."""
    g = lambda k: float(getattr(u, k, 0) or 0)
    return (g("input_tokens") * PRICE["in"] + g("output_tokens") * PRICE["out"]
            + g("cache_creation_input_tokens") * PRICE["cache_w"] + g("cache_read_input_tokens") * PRICE["cache_r"]) / 1e6


def parse(txt):
    """Ответ модели → dict. ValueError — ответ не по правилам: такой прогноз не засчитывается."""
    d = json.loads(txt)
    p, act = float(d["p_up"]), d["action"]
    if act not in ACTIONS or not 0 <= p <= 1:                      # NaN сюда тоже не проходит
        raise ValueError(f"action={act}, p_up={p}")
    if p != 0.5 and act != ("BUY" if p > 0.5 else "SELL"):
        raise ValueError(f"решение {act} противоречит вероятности роста {p}")
    shift, sec = float(d["max_shift_atr"]), int(d["valid_sec"])
    if not (0 < shift < float("inf") and sec > 0):
        raise ValueError(f"max_shift_atr={shift}, valid_sec={sec}")
    return {"p_up": p, "action": act, "side": act, "max_shift_atr": min(max(shift, SHIFT_ATR[0]), SHIFT_ATR[1]), "valid_sec": min(max(sec, VALID_SEC[0]), VALID_SEC[1]),
            "reason": str(d.get("reason", ""))[:300]}


def ask(client, payload, model=MODEL, effort="high", max_tokens=2000):
    """→ (ответ dict, usage, секунд). Отказ, обрыв или ответ не по правилам — FableError. Запасная модель не подключается:
    её ответы смешались бы с ответами Fable и испортили тест."""
    t0 = time.time()
    msg = client.messages.create(
        model=model, max_tokens=max_tokens,
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],     # на час: между нажатиями часто больше 5 минут
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}],
        extra_body={"output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}}})
    lat = time.time() - t0
    if msg.stop_reason != "end_turn":
        raise FableError(f"ответ не завершён (stop_reason={msg.stop_reason})", msg.usage)
    try:
        return parse("".join(b.text for b in msg.content if b.type == "text")), msg.usage, lat
    except (ValueError, KeyError, TypeError) as e:
        raise FableError(f"ответ не по правилам: {e}", msg.usage) from e


# ----------------------------- ПРОВЕРКА СИГНАЛА -----------------------------------------------------
REJECT_RU = {"PRICE_OUT": "цена вышла за допустимый диапазон", "EXPIRED": "срок действия сигнала вышел"}
BLOCK_RU = {"NO_LIVE": "нет живой цены", **REJECT_RU, "LOW_PAYOUT": "низкая выплата", "NO_EDGE": "вероятность не выше безубытка",
            "BY_TICKS": "сторона по тикам, прогноз Fable был обратным"}     # правило отменено 26.12, метка нужна старым строкам журнала


def entry_limits(d, reference_price, atr, t_ref):
    """Условия входа из ответа модели. reference_price — цена, на которой она считала прогноз, t_ref — её время (с).
    Цены считает код, модель даёт допуск в ATR: в пятизначных ценах она легко ошиблась бы в знаке."""
    shift = d["max_shift_atr"] * atr
    return {"reference_price": reference_price, "max_entry_price": reference_price + shift, "min_entry_price": reference_price - shift,
            "valid_until": t_ref + d["valid_sec"]}


def rejected(side, lim, px, now):
    """Почему входить нельзя: PRICE_OUT, EXPIRED или None. Цена лучше исходной (для BUY — ниже, для SELL — выше) вход не запрещает."""
    if now > lim["valid_until"]:
        return "EXPIRED"
    if px > lim["max_entry_price"] if side == "BUY" else px < lim["min_entry_price"]:
        return "PRICE_OUT"
    return None


def check(d, pair, payout_pct):
    """Замечания к сигналу (пусто — сигнал с перевесом)."""
    out = []
    if payout_pct is not None and payout_pct < CFG["min_payout"]:
        out.append("LOW_PAYOUT")
    if max(d["p_up"], 1 - d["p_up"]) <= _mk.breakeven(pair, payout_pct):
        out.append("NO_EDGE")
    return out


def moved_up(entry, exit_price):
    """1 — цена выросла, 0 — упала, None — не изменилась или цены нет."""
    if entry is None or exit_price is None or exit_price == entry:
        return None
    return int(exit_price > entry)


def result(side, entry, exit_price):
    if side is None or entry is None:
        return None
    if exit_price is None:
        return "NO_LIVE"
    up = moved_up(entry, exit_price)
    return "DRAW" if up is None else "WIN" if up == (side == "BUY") else "LOSE"


# ----------------------------- ЖУРНАЛ ------------------------------------------------------------
class FableJournal:
    """fable_runtime.sqlite3: строка — один ответ модели. blocks — замечания проверки (пусто — сигнал с перевесом).
    price — цена, когда ответ получен; exit_price и result — исход в срок по стороне side.
    final: TRADE; REJECTED — к моменту ответа цена вышла из допуска или срок сигнала истёк (сделки нет, исход пишется для проверки);
    BLOCKED — не было живой цены. reference_price, max_entry_price, min_entry_price, valid_until — условия входа. У первых ответов 24.12 бывает NO_TRADE («не входить»)."""
    ADDED = ["reference_price", "max_entry_price", "min_entry_price", "valid_until"]        # столбцы, которых нет в журнале первых дней
    COLS = ["ts", "pair", "otc", "bar_close", "expiry", "model", "version", "p_up", "side", "action", "reason",
            "payout", "atr", "ask_price", "delay_sec", "latency_sec", "price", "price_ts", "final", "blocks", "exit_price", "result",
            "in_tok", "out_tok", "cache_r", "cache_w", "cost_usd", "payload", *ADDED]

    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        with self._con() as c:
            c.execute(f"CREATE TABLE IF NOT EXISTS votes ({', '.join(self.COLS)})")
            have = {r[1] for r in c.execute("PRAGMA table_info(votes)")}
            for k in self.ADDED:
                if k not in have:
                    c.execute(f"ALTER TABLE votes ADD COLUMN {k}")
            c.execute("CREATE TABLE IF NOT EXISTS errors (ts, pair, error, cost_usd)")

    def _con(self):
        return sqlite3.connect(self.path, timeout=30)

    def _run(self, sql, args):
        with self.lock:
            con = self._con()
            try:
                with con:
                    cur = con.execute(sql, args)
                    return cur.lastrowid
            finally:
                con.close()

    def log(self, row):
        return self._run(f"INSERT INTO votes ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))

    def update(self, rowid, **kw):
        self._run(f"UPDATE votes SET {', '.join(f'{k} = ?' for k in kw)} WHERE rowid = ?", [*kw.values(), rowid])

    def log_error(self, pair, error, cost=0.0):
        self._run("INSERT INTO errors VALUES (?, ?, ?, ?)", [pd.Timestamp.now(tz="UTC").isoformat(), pair, str(error)[:300], round(cost, 5)])

    def frame(self, payload=False, table="votes"):
        cols = "*" if payload or table != "votes" else ", ".join(c for c in self.COLS if c != "payload")
        con = self._con()
        try:
            return pd.read_sql(f"SELECT rowid AS id, {cols} FROM {table}", con)
        finally:
            con.close()

    def spent_today(self):
        day = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
        con = self._con()
        try:
            return float(sum(con.execute(f"SELECT COALESCE(SUM(cost_usd), 0) FROM {t} WHERE substr(ts, 1, 10) = ?", (day,)).fetchone()[0]
                             for t in ("votes", "errors")))        # неудачные ответы тоже оплачены
        finally:
            con.close()


# ----------------------------- ОТЧЁТ -------------------------------------------------------------
def _wr(r):
    """Серия WIN/LOSE → (доля, нижняя граница 95%, n)."""
    r = r[r.isin(["WIN", "LOSE"])]
    w, n = int((r == "WIN").sum()), len(r)
    return (w / n if n else float("nan")), _ind.wilson(w, n)[0], n


def _txt(a):
    return f"{a[0] * 100:.1f}% (нижняя граница {a[1] * 100:.1f}%, {a[2]})" if a[2] >= 20 else f"мало данных ({a[2]})"


def report(df, errors=None):
    """Итоги теста по парам, срокам и версиям."""
    if df.empty:
        return "🧠 FABLE RUNTIME: ответов пока нет. Сигнал — кнопка «🧠» в Telegram"
    ts = pd.to_datetime(df.ts, utc=True, format="mixed")
    bad = 0 if errors is None else len(errors)
    cost = df.cost_usd.fillna(0).sum() + (errors.cost_usd.fillna(0).sum() if bad else 0)
    L = [f"🧠 FABLE RUNTIME (сигналы по кнопке): {len(df)} ответов, {ts.min():%d.%m %H:%M} — {ts.max():%d.%m %H:%M} UTC; "
         f"расход ${cost:.2f}, ответ в среднем {df.latency_sec.mean():.1f} с, ошибок {bad}"]
    for (pair, h, ver), g in df.groupby(["pair", "expiry", "version"], sort=False):
        be = float(np.mean([_mk.breakeven(pair, v if v and v > 0 else None) for v in g.payout]))
        n = g.action.value_counts()
        L += ["", f"{pair}, {int(h)} мин, версия {ver} — безубыток {be * 100:.1f}%",
              f"• ответы: покупать {n.get('BUY', 0)}, продавать {n.get('SELL', 0)}" + (f", не входить {n['NO_TRADE']}" if "NO_TRADE" in n else "")]
        tr = g[g.final == "TRADE"]
        t = _wr(tr.result)
        verdict = f"до вывода нужно {MIN_EXAM}" if t[2] < MIN_EXAM else "✅ выше безубытка" if t[1] > be else "❌ преимущества нет"
        L.append(f"• все сигналы: {_txt(t)} — {verdict}")
        L.append(f"• с перевесом: {_txt(_wr(tr[tr.blocks.isna()].result))}; слабые: {_txt(_wr(tr[tr.blocks.notna()].result))}")
        rj = g[g.final == "REJECTED"]
        if len(rj):
            why = ", ".join(f"{REJECT_RU[k]} {v}" for k, v in rj.blocks.str.split(",").str[0].value_counts().items())
            L.append(f"• отклонено: {len(rj)} ({why}); если бы вошли: {_txt(_wr(rj.result))}")
        no = g[g.action == "NO_TRADE"]
        if len(no):
            L.append(f"• «не входить», если бы вошли по p_up: {_txt(_wr(no.result))}" + " (отказ верен, если это не выше безубытка)")
        g = g[g.final != "REJECTED"]
        q = pd.DataFrame({"p": g.p_up, "s": g.side, "r": g.result})
        q = q[q.r.isin(["WIN", "LOSE"])]
        q["p"] = q.p.where(q.s == "BUY", 1 - q.p).astype(float)
        cal = q.groupby(pd.cut(q.p, [0.5, 0.52, 0.55, 0.6, 1]), observed=True).agg(p=("p", "mean"), f=("r", lambda r: (r == "WIN").mean()), n=("r", "size"))
        cal = [f"{r.p * 100:.0f}% → {r.f * 100:.0f}% ({r.n})" for r in cal.itertuples() if r.n >= 20]
        L.append("• обещано → вышло: " + ("; ".join(cal) if cal else "мало данных"))
        lost = int((g.final.eq("TRADE") & (g.result.isna() | g.result.eq("NO_LIVE"))).sum())
        if lost:
            L.append(f"• без исхода (перезапуск, обрыв потока или срок ещё не вышел): {lost}")
    return "\n".join(L)
