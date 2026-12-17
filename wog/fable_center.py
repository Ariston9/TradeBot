"""FABLE — второе мнение для центра решений (17.12, режим SHADOW). Вызывается из ячейки wog/cells/c14b_fable_shadow.py.

На свече анализируемой пары центр решений (wog/ai_center.py) уже посчитал признаки, голоса ~50 методов,
оценки и вероятности 6 модулей и своё решение. Этот модуль собирает из них компактную сводку
(+ последние свечи M1/M5/M15 в единицах ATR) и спрашивает модель Claude Fable 5.2: BUY / SELL / NO TRADE,
P(BUY) на 1/2/3 мин и короткая причина. Ответ — строго по JSON-схеме (структурированный вывод;\nпринудительный вызов инструмента Fable 5.2 не поддерживает).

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
BREAKEVEN = {0: 1 / 1.85, 1: 1 / 1.92}                                 # реальные (85%) / OTC (92%) — как в центре

# признаки центра, которые передаются Fable как есть. Только то, чего нет в голосах методов: непрерывные значения
# (голос по ним — лишь «выше/ниже порога») и расстояния до свингов и зон. Признаки −1/0/+1 (структура, BOS, CHoCH,
# side зон, флаги ликвидности, свечные и микропаттерны) не передаются — они совпадают с голосами методов (17.12).
FEATURES = ["adx", "di_diff", "sl21", "sl_ema20", "m5_sl_ema20", "m15_sl_ema20", "m30_sl_ema20",
            "roc3", "q5_roc3", "q30_roc3", "accel", "macd_hist", "rsi14", "stoch_k", "bb_pos", "z_close20", "rz1",
            "pct_rank60", "vol_exp", "ac1_60", "impulse_size", "body", "m30_lv_side", "m1_lv_side",
            "ms1_to_sw_h", "ms1_to_sw_l", "ms5_to_sw_h", "ms5_to_sw_l", "ms15_to_sw_h", "ms15_to_sw_l",
            "sd5_dem", "sd5_sup", "sd5_dem_str", "sd5_sup_str", "sd5_dem_touch", "sd5_sup_touch",
            "sd15_dem", "sd15_sup", "sd15_dem_str", "sd15_sup_str", "sd15_dem_touch", "sd15_sup_touch"]

SYSTEM = """Ты — второе мнение для центра решений торгового бота бинарных опционов (Pocket Option, пары OTC и реальные).
Задача: по сводке одной пары решить, куда пойдёт цена от момента твоего ответа: BUY (выше), SELL (ниже) или NO_TRADE,
и дать вероятность роста P(BUY) на 1, 2 и 3 минуты.

Что в сводке:
- market: пара, OTC или реальная, выплата, безубыточная доля выигрышей, режим рынка (mregime).
- features: непрерывные признаки последней закрытой свечи M1 (направленные признаки −1/0/+1 — в votes).
  Наклоны, импульсы и расстояния — в ATR(M1). Центрированы: rsi14 = RSI − 50 и stoch_k = K − 50 (от −50 до +50;
  +20 — это RSI 70), bb_pos = %b − 0,5 (−0,5 нижняя полоса, +0,5 верхняя), pct_rank60 — ранг цены за час − 0,5.
  z_close20 — z-оценка цены. ms{1,5,15}_to_sw_h / _to_sw_l — расстояние от цены до последнего подтверждённого
  свинга вверх / вниз на M1/M5/M15. sd{5,15}_dem / _sup — расстояние до ближней границы зоны спроса (снизу) /
  предложения (сверху), 20 — зоны нет; _str — сила зоны, _touch — сколько раз её уже касались.
- votes: голоса методов шести модулей (+1 BUY, −1 SELL; воздержавшиеся не показаны).
  Модули: state (состояние рынка), structure (структура M1–M30, BOS, CHoCH), momentum (сила движения),
  liquidity (снятие ликвидности, ложные пробои, FVG, уровни, зоны спроса/предложения), candles (свечи и микропаттерны),
  stats (статистические откаты).
- modules: оценка каждого модуля от −1 до +1 и его калиброванная на истории P(BUY) (mod_p).
- center: решение статистического центра (логистическая модель по модулям) и его P(BUY) на 1/2/3 мин.
- candles: последние свечи M1 (30), M5 (12), M15 (8), старая → новая, [open, high, low, close] относительно
  закрытия последней свечи M1 в ATR(M1) (ступеньки цены в истории уже сшиты). Последняя M1 — только что закрылась.
- live: move_atr — сдвиг живой цены от открытия текущей (формирующейся) свечи, в ATR — это реальное движение после
  закрытия последней свечи; delay_sec — сколько секунд прошло с закрытия свечи; level_shift_atr — разница уровня между
  историей свечей и живым потоком Pocket Option. Это известный артефакт данных (история при открытии потока бывает
  сдвинута, живые тики верные), а не движение цены — не считай его сбоем рынка.

Важно:
- Движение на 1–3 мин почти случайно: базовая доля ~50%, на живых данных модули и центр дают 46–53%.
  Голоса методов часто повторяют друг друга (тренд M1/M5/MACD/DI — почти одно и то же), не складывай их как независимые.
- Будь откалиброван: P(BUY) 0.55 должна сбываться в 55% случаев. Без явного перевеса держи P(BUY) в 0.47–0.53.
- BUY/SELL — только если твоя вероятность выигрыша на выбранной экспирации заметно выше безубыточной (breakeven).
  Иначе NO_TRADE. NO_TRADE — нормальное полноценное решение.
- Сбой данных — только если |move_atr| > 3 или delay_sec > 30. Тогда NO_TRADE.
- reason — по-русски, до 200 символов: что решило.
Ответ — только JSON по заданной схеме."""

SCHEMA = {                                                             # структурированный ответ (output_config.format)
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["BUY", "SELL", "NO_TRADE"]},
        "expiry": {"type": "integer", "description": "экспирация в минутах для BUY/SELL: 1, 2 или 3 (для NO_TRADE — 1)"},
        "p_buy_1": {"type": "number", "description": "P(BUY) на 1 мин, от 0 до 1"},
        "p_buy_2": {"type": "number", "description": "P(BUY) на 2 мин, от 0 до 1"},
        "p_buy_3": {"type": "number", "description": "P(BUY) на 3 мин, от 0 до 1"},
        "reason": {"type": "string"},
    },
    "required": ["decision", "expiry", "p_buy_1", "p_buy_2", "p_buy_3", "reason"],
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


def _candles(m1, ref, atr, n1=30, n5=12, n15=8):
    df = m1.copy()
    if "dt_utc" in df.columns:
        df = df.set_index(pd.to_datetime(df["dt_utc"], utc=True))
    df = df[["open", "high", "low", "close"]].astype(float)
    out = {}
    for tf, n in ((1, n1), (5, n5), (15, n15)):
        d = df if tf == 1 else df.resample(f"{tf}min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if tf > 1 and len(d):                                  # незакрытая свеча старшего ТФ отбрасывается
            last_m1 = df.index[-1]
            if d.index[-1] + pd.Timedelta(minutes=tf) > last_m1 + pd.Timedelta(minutes=1):
                d = d.iloc[:-1]
        d = d.tail(n)
        out[f"m{tf}"] = [[round((v - ref) / atr, 2) for v in row] for row in d.to_numpy()]
    return out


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


def build_payload(pair, x, votes, dec, m1, live_px, delay_sec, payout_pct, live_open=None):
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
    return {
        "market": {"pair": pair, "otc": bool(otc), "payout": round(pay, 2), "breakeven": round(1 / (1 + pay), 3),
                   "mregime": x.get("mregime") if isinstance(x.get("mregime"), str) else feats.get("mregime")},
        "features": feats,
        "votes": {k: vv for k, vv in v.items() if vv},
        "modules": {"score": dec.get("scores", {}), "mod_p": dec.get("mod_p", {})},
        "center": {"decision": dec.get("decision"), "expiry": dec.get("expiry"), "reason": dec.get("reason"),
                   "p_buy": {str(h): p for h, p in (dec.get("p") or {}).items()}},
        "candles": _candles(m1, ref, atr),
        "live": {**lv, "delay_sec": _num(delay_sec, 1)},
    }


# ----------------------------- вызов модели ------------------------------------------------------
def cost_usd(u):
    """Стоимость запроса по usage ответа."""
    g = lambda k: float(getattr(u, k, 0) or 0)
    return (g("input_tokens") * PRICE["in"] + g("output_tokens") * PRICE["out"]
            + g("cache_creation_input_tokens") * PRICE["cache_w"] + g("cache_read_input_tokens") * PRICE["cache_r"]) / 1e6


def ask(client, payload, model=MODEL, max_tokens=400):
    """→ (решение dict, usage, задержка сек). Ошибка API / формата — исключение."""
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
    for h in (1, 2, 3):
        d[f"p_buy_{h}"] = min(1.0, max(0.0, float(d.get(f"p_buy_{h}", 0.5))))
    try:
        e = int(d.get("expiry") or 1)
    except (TypeError, ValueError):
        e = 1
    d["expiry"] = e if e in (1, 2, 3) else 1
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
            if "cr1" in g:                                     # центр на тех же свечах (его направление «наклона»)
                lines.append(f"  центр на тех же свечах, 1 мин: {_wr(t.cr1)}")
        lines.append(f"  направление Fable на всех свечах (по P(BUY) 1 мин): {_wr(g.r1)}")
        both = g[g.decision.isin(['BUY', 'SELL']) & g.c_decision.isin(['BUY', 'SELL'])]
        if len(both):
            same = (both.decision == both.c_decision).mean() * 100
            lines.append(f"  Fable и центр оба торговали: {len(both)}, в одну сторону {same:.0f}%")
        q = g[g.p1.notna() & g.r1.isin(["WIN", "LOSE"])].copy()
        if len(q) >= 50:                                       # калибровка: обещанная P(BUY) против факта роста
            q["up"] = ((q.r1 == "WIN") == (q.direction == "BUY")).astype(float)
            q["bin"] = pd.cut(q.p1.astype(float), [0, .45, .48, .52, .55, 1])
            tb = q.groupby("bin", observed=True).agg(p=("p1", "mean"), f=("up", "mean"), n=("up", "size"))
            lines.append("  калибровка 1 мин (P(BUY) → факт роста): " + "; ".join(
                f"{r.p * 100:.1f}% → {r.f * 100:.1f}% (n {r.n})" for r in tb.itertuples() if r.n >= 20))
    lines.append("\nРешение о подключении к кнопке пары — только если сделки Fable выше безубытка по нижней границе.")
    return "\n".join(lines)
