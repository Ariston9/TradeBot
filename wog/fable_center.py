"""FABLE — второе мнение для центра решений (17.12, режим SHADOW). Вызывается из ячейки wog/cells/c14b_fable_shadow.py.

На свече анализируемой пары центр решений (wog/ai_center.py) уже посчитал признаки, голоса ~50 методов,
оценки и вероятности 6 модулей и своё решение. Этот модуль собирает из них компактную сводку
(+ свечи M1/M5/M15/M30, тренды ТФ, режим, momentum, свинги M1–M30 и статистика — в единицах ATR) и спрашивает
модель Claude Fable 5.2: прогноз P(рост) на экспирацию, которую задал пользователь (одна, из настроек бота),
и решение BUY / SELL / NO TRADE с учётом выплаты и безубытка, плюс короткая причина (18.12). Ответ — строго по JSON-схеме (структурированный вывод;\nпринудительный вызов инструмента Fable 5.2 не поддерживает).

SHADOW: решение Fable только пишется в fable_votes.sqlite3 с живым исходом; в Telegram и на кнопку пары не идёт.
Исход считается от цены в момент ответа Fable (он отвечает несколько секунд) — так, как было бы в реальной сделке.
"""
import json
import math
import sqlite3
import threading
import time

import numpy as np
import pandas as pd

MODEL = "claude-fable-5-2"
PRICE = {"in": 8.0, "out": 40.0, "cache_w": 10.0, "cache_r": 0.20}     # $ за 1 млн токенов (Fable 5.2, 17.12.2026)
try:                                        # 18.12: выплаты и безубыток — один словарь на проект (wog/market.py)
    from wog import market as _mk
except ImportError:
    import market as _mk
BREAKEVEN = {0: _mk.BREAKEVEN["REAL"], 1: _mk.BREAKEVEN["OTC"]}      # реальные (85%) / OTC (92%) — как в центре

# признаки центра, которые передаются Fable как есть. Только то, чего нет в голосах методов: непрерывные значения
# (голос по ним — лишь «выше/ниже порога») и расстояния до свингов и зон. Признаки −1/0/+1 (структура, BOS, CHoCH,
# side зон, флаги ликвидности, свечные и микропаттерны) не передаются — они совпадают с голосами методов (17.12).
# 18.12: свинги M1–M30, тренды ТФ, momentum, режим и статистика — отдельными блоками сводки (считаются здесь из свечей).
FEATURES = ["adx", "di_diff", "sl21", "sl_ema20", "m5_sl_ema20", "m15_sl_ema20", "m30_sl_ema20",
            "roc3", "q5_roc3", "q30_roc3", "accel", "macd_hist", "rsi14", "stoch_k", "bb_pos", "z_close20", "rz1",
            "pct_rank60", "vol_exp", "ac1_60", "impulse_size", "body", "m30_lv_side", "m1_lv_side",
            "sd5_dem", "sd5_sup", "sd5_dem_str", "sd5_sup_str", "sd5_dem_touch", "sd5_sup_touch",
            "sd15_dem", "sd15_sup", "sd15_dem_str", "sd15_sup_str", "sd15_dem_touch", "sd15_sup_touch"]

SYSTEM = """Ты — аналитик торгового бота бинарных опционов (Pocket Option, пары OTC и реальные). Бот собрал по одной паре
все данные на момент закрытия свечи M1. Экспирацию сделки задал пользователь (market.expiry_min). Твоя задача:
1) прогноз p_buy — вероятность того, что через expiry_min минут от момента твоего ответа цена будет ВЫШЕ, чем сейчас;
2) решение: BUY, SELL или NO_TRADE на эту экспирацию с учётом выплаты и безубытка.

Что в сводке (все цены и расстояния — в ATR(M1), т.е. в «средних свечах M1»):
- market: пара, OTC или реальная, expiry_min — экспирация пользователя (мин), payout — выплата при выигрыше
  (0.92 = +92% к ставке), breakeven — доля выигрышей, при которой торговля в ноль = 1 / (1 + payout).
- live: move_atr — сдвиг живой цены от открытия текущей (формирующейся) свечи M1, это движение уже после закрытия
  последней свечи; delay_sec — секунд с закрытия свечи; level_shift_atr — расхождение уровня истории и живого
  потока (в норме около 0).
- trend: тренд M1, M5, M15, M30: +1 вверх, −1 вниз, 0 нет (EMA9 > EMA21 > EMA50, цена над EMA21 и наклон EMA21).
- regime: mregime — режим рынка (STRONG_TREND, WEAK_TREND, SIDEWAYS, REVERSAL, VOL_CONTRACTION, VOL_EXPANSION);
  vol_ratio — ATR сейчас / обычный ATR за 6 ч (< 0.75 сжатие, > 1.3 расширение); vol_state — то же словом;
  er60 — эффективность движения за 60 мин (0 — пила, 1 — прямая линия); range60 — размах цены за 60 мин.
- momentum: roc3 — изменение цены за 3 свечи на M1/M5/M15/M30; rsi и stoch на M1/M5/M15 (центрированы: 0 = 50,
  +20 = 70); last5 — последние 5 свечей M1: сколько растущих, сумма тел, текущая серия (+3 = три растущих подряд).
- swings: на M1, M5, M15, M30 расстояние от цены до последнего подтверждённого свинг-максимума (to_high, выше цены > 0)
  и свинг-минимума (to_low, ниже цены > 0); отрицательное значение — цена уже за этим свингом (пробила его);
  null — свинга нет в окне.
- stats: доля растущих свечей M1 за 30 и 60 мин; revert — после свечей M1 с телом > 1 ATR за последние 6 ч: доля
  случаев, когда следующие 2 мин цена шла против этой свечи, и их число; forced_lean — перевес индикаторов сетапа
  FORCED (знак — направление, модуль — сила от 1 до 12); forced_ok — FORCED прошёл фильтр тренда.
- features: непрерывные признаки последней закрытой свечи M1: ADX, DI, наклоны EMA, импульс, MACD, RSI, стохастик,
  %b Боллинджера (bb_pos = %b − 0.5), z-оценка цены, ранг цены за час (pct_rank60 = ранг − 0.5), уровни M30 и M1,
  зоны спроса (dem, снизу) / предложения (sup, сверху) M5 и M15: расстояние, сила, число касаний; 20 — зоны нет.
- votes: голоса методов статистического центра по шести модулям (+1 рост, −1 падение; воздержавшиеся не показаны).
- modules: оценка модулей от −1 до +1 и их вероятность роста по истории; center — вероятность роста от центра.
- candles: свечи M1 (60), M5 (24), M15 (16), M30 (12), старая → новая, [open, high, low, close] относительно закрытия
  последней свечи M1. Последняя M1 только что закрылась; незакрытые свечи старших ТФ не включены.

Как отвечать:
- Движение на 1–3 мин почти случайно: на живых данных отдельные методы и центр дают 46–53%. Голоса методов часто
  повторяют друг друга (тренд M1/M5/MACD/DI — почти одно и то же), не складывай их как независимые.
- Будь откалиброван: p_buy 0.55 должна сбываться в 55% случаев. Без явного перевеса держи p_buy в 0.47–0.53.
- Учитывай уже случившееся движение (live.move_atr): после резкого хода за секунды цена на 1–3 мин чаще откатывает.
- Решение: BUY, если p_buy выше breakeven; SELL, если 1 − p_buy выше breakeven; иначе NO_TRADE. Торгуй только при
  явном перевесе — NO_TRADE нормальное полноценное решение. Решение и p_buy не должны противоречить друг другу.
- Если |move_atr| > 3 или delay_sec > 30 — данные ненадёжны: p_buy = 0.5, NO_TRADE.
- reason — по-русски, до 200 символов: что главное в прогнозе.
Ответ — только JSON по заданной схеме."""

SCHEMA = {                                                             # структурированный ответ (output_config.format)
    "type": "object",
    "properties": {
        "p_buy": {"type": "number", "description": "вероятность, что через expiry_min минут цена выше, от 0 до 1"},
        "decision": {"type": "string", "enum": ["BUY", "SELL", "NO_TRADE"]},
        "reason": {"type": "string"},
    },
    "required": ["p_buy", "decision", "reason"],
    "additionalProperties": False,
}


# ----------------------------- сводка для Fable --------------------------------------------------
def _num(v, nd=3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v if isinstance(v, str) else None
    return None if not math.isfinite(f) else round(f, nd)


def _atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def _rs(df, tf):
    """Закрытые свечи ТФ tf (мин) из M1; незакрытая последняя отбрасывается."""
    if tf == 1:
        return df
    d = df.resample(f"{tf}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(d) and d.index[-1] + pd.Timedelta(minutes=tf) > df.index[-1] + pd.Timedelta(minutes=1):
        d = d.iloc[:-1]
    return d


CANDLES_N = {1: 60, 5: 24, 15: 16, 30: 12}     # 18.12: M1 60 (1 ч), M5 24 (2 ч), M15 16 (4 ч), M30 12 (6 ч)


def _candles(df, ref, atr):
    return {f"m{tf}": [[round((v - ref) / atr, 2) for v in row] for row in _rs(df, tf).tail(n).to_numpy()]
            for tf, n in CANDLES_N.items()}


def _ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def _rsi(c, n=14):
    d = c.diff()
    ru = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    rd = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    r = 100 - 100 / (1 + ru / rd.replace(0, np.nan))
    return float(r.fillna(50).iloc[-1]) if len(r) else 50.0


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


def _context(df, x, atr):
    """18.12: тренды ТФ, режим, momentum, свинги M1–M30 и статистика — из свечей M1 (сшитых)."""
    c = df["close"]
    price = float(c.iloc[-1])
    tf = {t: _rs(df, t) for t in (1, 5, 15, 30)}
    a14 = _atr(df)
    base = float(a14.tail(360).median()) if len(a14) else atr
    vr = atr / base if base > 0 else 1.0
    w60 = c.tail(61)
    er = float(abs(w60.iloc[-1] - w60.iloc[0]) / max(w60.diff().abs().sum(), 1e-12)) if len(w60) > 1 else 0.0
    rng = float((df["high"].tail(60).max() - df["low"].tail(60).min()) / atr)
    body = (df["close"] - df["open"]).to_numpy()
    last5 = body[-5:]
    streak = 0
    for b in body[::-1]:
        if b == 0 or (streak and np.sign(b) != np.sign(streak)):
            break
        streak += int(np.sign(b))
    up = lambda n: round(float((body[-n:] > 0).mean()), 2) if len(body) >= n else None
    w = df.tail(362)                                                # откат после сильной свечи (тело > 1 ATR), 6 ч
    bb, cc = (w["close"] - w["open"]).to_numpy(), w["close"].to_numpy()
    aw = a14.reindex(w.index).to_numpy()
    rev = [np.sign(cc[i + 2] - cc[i]) == -np.sign(bb[i]) for i in range(len(w) - 2)
           if aw[i] > 0 and abs(bb[i]) > aw[i] and cc[i + 2] != cc[i]]
    num = lambda v: None if v is None or not (isinstance(v, (int, float)) and math.isfinite(v)) else v
    fl = num(_num(x.get("forced_lean")) if hasattr(x, "get") else None)
    fo = num(_num(x.get("forced_ok")) if hasattr(x, "get") else None)
    return {
        "trend": {f"m{t}": _trend(tf[t]) for t in (1, 5, 15, 30)},
        "regime": {"mregime": x.get("mregime") if isinstance(x.get("mregime"), str) else None,
                   "vol_ratio": round(vr, 2), "vol_state": "сжатие" if vr < 0.75 else "расширение" if vr > 1.3 else "обычная",
                   "er60": round(er, 3), "range60": round(rng, 2)},
        "momentum": {"roc3": {f"m{t}": (round(float((tf[t]["close"].iloc[-1] - tf[t]["close"].iloc[-4]) / atr), 2)
                                        if len(tf[t]) >= 4 else None) for t in (1, 5, 15, 30)},
                     "rsi": {f"m{t}": round(_rsi(tf[t]["close"]) - 50, 1) for t in (1, 5, 15)},
                     "stoch": {f"m{t}": round(_stoch(tf[t]) - 50, 1) for t in (1, 5, 15)},
                     "last5": {"up": int((last5 > 0).sum()), "body_sum": round(float(last5.sum() / atr), 2), "streak": streak}},
        "swings": {f"m{t}": _swings(tf[t].tail(300), price, atr) for t in (1, 5, 15, 30)},
        "stats": {"up_share30": up(30), "up_share60": up(60),
                  "revert": {"share": round(float(np.mean(rev)), 2) if rev else None, "n": len(rev)},
                  "forced_lean": fl, "forced_ok": fo},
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


def build_payload(pair, x, votes, dec, m1, live_px, delay_sec, payout_pct, live_open=None, expiry_min=1):
    """Компактная сводка (dict) по признакам x (Series), голосам методов и решению центра.
    17.12: свечи — от закрытия последней свечи (а не от живой цены): на OTC история потока бывает сдвинута по уровню
    на 2–11 ATR относительно живых тиков, и Fable принимал это за сбой. Живое движение — от открытия формирующейся свечи."""
    otc = int(str(pair).endswith(" OTC"))
    m1 = _stitch(m1)
    atr = float(_atr(m1).iloc[-1])
    last_close = float(m1["close"].iloc[-1])
    atr = atr if atr > 0 else max(abs(last_close) * 1e-5, 1e-9)
    ref = last_close
    lv = {"move_atr": None, "level_shift_atr": None}
    if live_px is not None and live_open is not None:
        lv = {"move_atr": round((float(live_px) - float(live_open)) / atr, 2),
              "level_shift_atr": round((float(live_open) - last_close) / atr, 2)}
    elif live_px is not None:
        lv["move_atr"] = round((float(live_px) - last_close) / atr, 2)
    feats = {k: _num(x.get(k)) for k in FEATURES if k in x.index and _num(x.get(k)) is not None}
    v = {mk: {name: int(a[0]) for name, a in vv.items() if a[0]} for mk, vv in votes.items()}
    pay = (payout_pct or (92 if otc else 85)) / 100.0
    return {                                                       # 18.12: экспирация — пользователя (одна)
        "market": {"pair": pair, "otc": bool(otc), "expiry_min": int(expiry_min), "payout": round(pay, 2),
                   "breakeven": round(1 / (1 + pay), 3)},
        "live": {**lv, "delay_sec": _num(delay_sec, 1)},
        **_context(m1, x, atr),
        "features": feats,
        "votes": {k: vv for k, vv in v.items() if vv},
        "modules": {"score": dec.get("scores", {}), "mod_p": dec.get("mod_p", {})},
        "center": {"p_buy": (dec.get("p") or {}).get(int(expiry_min))},
        "candles": _candles(m1, ref, atr),
    }


# ----------------------------- вызов модели ------------------------------------------------------
def cost_usd(u):
    """Стоимость запроса по usage ответа."""
    g = lambda k: float(getattr(u, k, 0) or 0)
    return (g("input_tokens") * PRICE["in"] + g("output_tokens") * PRICE["out"]
            + g("cache_creation_input_tokens") * PRICE["cache_w"] + g("cache_read_input_tokens") * PRICE["cache_r"]) / 1e6


def ask(client, payload, model=MODEL, max_tokens=400):
    """→ (решение dict, usage, задержка сек). Ошибка API / формата — исключение. 18.12: прогноз и решение — на одну
    экспирацию пользователя (payload.market.expiry_min); в ответе p_buy_<h> заполнен только для неё."""
    t0 = time.time()
    msg = client.messages.create(
        model=model, max_tokens=max_tokens,
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}],
        extra_body={"output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}})
    lat = time.time() - t0
    txt = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text").strip()
    if not txt:
        raise ValueError(f"пустой ответ (stop_reason={getattr(msg, 'stop_reason', '?')})")
    d = json.loads(txt)
    if d.get("decision") not in ("BUY", "SELL", "NO_TRADE"):
        raise ValueError(f"неверное решение: {d.get('decision')}")
    h = int((payload.get("market") or {}).get("expiry_min") or 1)
    p = min(1.0, max(0.0, float(d.get("p_buy", 0.5))))
    d["expiry"], d["p_buy"] = h, p
    for k in (1, 2, 3):
        d[f"p_buy_{k}"] = p if k == h else None
    d["reason"] = str(d.get("reason", ""))[:300]
    return d, msg.usage, lat


# ----------------------------- журнал ------------------------------------------------------------
class FableJournal:
    """fable_votes.sqlite3. Интерфейс set_outcome — как у журнала центра (для model_monitor.track)."""
    COLS = ["ts", "pair", "otc", "bar_close", "model", "decision", "expiry", "direction", "p1", "p2", "p3", "reason",
            "entry_price", "entry_ts", "latency_sec", "delay_sec", "payout",
            "c_decision", "c_expiry", "c_p1", "c_p2", "c_p3",
            "in_tok", "out_tok", "cache_r", "cache_w", "cost_usd", "payload"]

    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        with self._con() as c:
            c.execute(f"CREATE TABLE IF NOT EXISTS votes ({', '.join(self.COLS)}, r1 TEXT, r2 TEXT, r3 TEXT, "
                      "px1 REAL, px2 REAL, px3 REAL, UNIQUE(pair, bar_close))")
            have = {r[1] for r in c.execute("PRAGMA table_info(votes)")}
            for col in self.COLS:
                if col not in have:
                    c.execute(f"ALTER TABLE votes ADD COLUMN {col}")

    def _con(self):
        return sqlite3.connect(self.path, timeout=30)

    def log(self, row):
        with self.lock, self._con() as c:
            cur = c.execute(f"INSERT OR IGNORE INTO votes ({', '.join(self.COLS)}) VALUES ({', '.join('?' * len(self.COLS))})",
                            [row.get(k) for k in self.COLS])
            return cur.lastrowid if cur.rowcount else None

    def set_outcome(self, rowid, h, price, result):
        with self.lock, self._con() as c:
            c.execute(f"UPDATE votes SET r{h} = ?, px{h} = ? WHERE rowid = ?", (result, price, rowid))

    def frame(self, payload=False):
        cols = "*" if payload else ", ".join(["rowid AS id"] + [c for c in self.COLS if c != "payload"]
                                             + ["r1", "r2", "r3", "px1", "px2", "px3"])
        with self._con() as c:
            return pd.read_sql(f"SELECT {'rowid AS id, ' if payload else ''}{cols} FROM votes", c)

    def spent_today(self):
        day = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
        with self._con() as c:
            r = c.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM votes WHERE substr(ts, 1, 10) = ?", (day,)).fetchone()
        return float(r[0] or 0)


# ----------------------------- отчёт -------------------------------------------------------------
def _wilson_lo(w, n, z=1.96):
    if n == 0:
        return 0.0
    p = w / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def _wr(r, min_n=20):
    r = r[r.isin(["WIN", "LOSE"])]
    if len(r) < min_n:
        return f"мало данных ({len(r)})"
    w, n = int((r == "WIN").sum()), len(r)
    return f"{w / n * 100:.1f}% ({n}, нижн. {_wilson_lo(w, n) * 100:.0f}%)"


def report(df, center_df=None):
    """Текстовый отчёт по журналу Fable; center_df — журнал центра (ai_votes) для сравнения на тех же свечах."""
    if df.empty:
        return "🧠 FABLE (тень): записей пока нет."
    ts = pd.to_datetime(df.ts, utc=True)
    lines = [f"🧠 FABLE {df.model.iloc[-1]} (тень): {len(df)} решений, {str(ts.min())[:16]} — {str(ts.max())[:16]} UTC; "
             f"расход ${df.cost_usd.fillna(0).sum():.2f} (сегодня ${df[ts.dt.date == pd.Timestamp.now(tz='UTC').date()].cost_usd.fillna(0).sum():.2f}), "
             f"ответ в среднем {df.latency_sec.mean():.1f} с"]
    if center_df is not None and len(center_df):
        c = center_df[["pair", "bar_close", "r1", "r2", "r3"]].rename(columns={"r1": "cr1", "r2": "cr2", "r3": "cr3"})
        df = df.merge(c, on=["pair", "bar_close"], how="left")
    for otc, g in df.groupby("otc"):
        be = BREAKEVEN[int(otc)] * 100
        lines.append(f"\n{'OTC' if otc else 'Реальные пары'} (безубыток ~{be:.1f}%): {len(g)} свечей, "
                     f"NO TRADE {int((g.decision == 'NO_TRADE').sum())}")
        t = g[g.decision.isin(["BUY", "SELL"])]
        if len(t):
            parts = [f"{h} мин: {_wr(t[t.expiry == h][f'r{h}'])}" for h in (1, 2, 3) if (t.expiry == h).any()]
            lines.append(f"  сделки Fable BUY/SELL: {len(t)} — " + "; ".join(parts))
            if "cr1" in g:                                     # центр на тех же свечах и той же экспирации
                crh = [t[f"cr{int(h)}"].iloc[i] for i, h in enumerate(t.expiry.fillna(1).astype(int).clip(1, 3))]
                lines.append(f"  центр на тех же свечах и экспирации: {_wr(pd.Series(crh, index=t.index))}")
        hh = g.expiry.fillna(1).astype(int).clip(1, 3)             # 18.12: экспирация пользователя на каждой свече
        g = g.assign(rh=[g[f"r{h}"].iloc[i] for i, h in enumerate(hh)], ph=[g[f"p{h}"].iloc[i] for i, h in enumerate(hh)])
        lines.append(f"  направление Fable на всех свечах (по его P(BUY)): {_wr(g.rh)}")
        both = g[g.decision.isin(['BUY', 'SELL']) & g.c_decision.isin(['BUY', 'SELL'])]
        if len(both):
            same = (both.decision == both.c_decision).mean() * 100
            lines.append(f"  Fable и центр оба торговали: {len(both)}, в одну сторону {same:.0f}%")
        q = g[g.ph.notna() & g.rh.isin(["WIN", "LOSE"])].copy()
        if len(q) >= 50:                                       # калибровка: обещанная P(BUY) против факта роста
            q["up"] = ((q.rh == "WIN") == (q.direction == "BUY")).astype(float)
            q["bin"] = pd.cut(q.ph.astype(float), [0, .45, .48, .52, .55, 1])
            tb = q.groupby("bin", observed=True).agg(p=("ph", "mean"), f=("up", "mean"), n=("up", "size"))
            lines.append("  калибровка (P(BUY) → факт роста): " + "; ".join(
                f"{r.p * 100:.1f}% → {r.f * 100:.1f}% (n {r.n})" for r in tb.itertuples() if r.n >= 20))
    lines.append("\nРешение о подключении к кнопке пары — только если сделки Fable выше безубытка по нижней границе.")
    return "\n".join(lines)
