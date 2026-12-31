# ======================================================================
# МЕТАМОДЕЛЬ В ТЕНИ (31.12) — оценка «выиграет ли этот сигнал»: колонка meta_p в журнале. Сигналы не меняет и не блокирует.
# Логистическая регрессия по 48 признакам свечей «по ходу сделки», обучена 29.12 на 5717 сигналах и заморожена на время
# проверки: wog/meta_model.json = [замена пропуска, среднее, масштаб, вес] на признак. База признаков и переобучение не нужны.
# Почему вернули: живая цена, отправленные 29–31.12: meta_p от 50% — 242 / 207 (53,9%), ниже — 209 / 222 (48,5%).
# Отчёт и проверка на первых META_EXAM_N новых сигналах: print(meta_report())
# ======================================================================
import json, math, os
import numpy as np
import pandas as pd

META_ON = True
META_EXAM_FROM = "2026-12-31 16:30"     # UTC: в проверку идут только сигналы, которых не было, когда её условия записаны
META_EXAM_N = 500
META_EXAM_Z = 1.645                     # разница долей WIN (meta_p от 50% и ниже) должна быть больше случайной с запасом 95%
import wog as _wog_pkg
with open(os.path.join(os.path.dirname(_wog_pkg.__file__), "meta_model.json"), encoding="utf-8") as _fh:
    META_MODEL = json.load(_fh)
_META_SETUPS = ["PULLBACK", "REJECTION", "RANGE", "BREAKOUT", "BREAKOUT_RETEST", "REVERSAL", "LIQUIDITY_SWEEP"]


def _meta_features(raw1, raw5, raw15):
    """Признаки по закрытым свечам, без стороны сделки. None, если данных мало."""
    if min(len(raw1), len(raw5), len(raw15)) < 60:
        return None
    d1, d5, d15 = _prep(raw1), _prep(raw5), _prep(raw15)
    c, atr, cl = d1.iloc[-1], float(d1["atr"].iloc[-1]), d1["close"].values
    if not atr > 0:
        return None
    rng, k = max(float(c["high"] - c["low"]), 1e-12), _candle(c)
    col, run = np.sign(d1["close"].values[-8:] - d1["open"].values[-8:]), 0
    for v in col[::-1]:
        if v != col[-1] or v == 0:
            break
        run += 1
    (t1, s1), (t5, s5), (t15, s15) = _htf_trend(d1), _htf_trend(d5), _htf_trend(d15)
    c5, c15 = d5.iloc[-1], d15.iloc[-1]

    def pos(d):
        h, l = float(d["high"].iloc[-60:].max()), float(d["low"].iloc[-60:].min())
        return (float(d["close"].iloc[-1]) - l) / max(h - l, 1e-12) - 0.5

    ts = pd.Timestamp(d1["dt_utc"].iloc[-1])
    hh = 2 * math.pi * (ts.hour + ts.minute / 60) / 24
    f = {f"r{n}": (cl[-1] - cl[-1 - n]) / atr for n in (1, 2, 3, 5, 10)}
    f.update({
        "z1": (cl[-1] - cl[-2]) / (float(np.std(np.diff(cl[-21:]))) + 1e-12), "run": float(run * col[-1]),
        "d_ema9": (c["close"] - c["ema9"]) / atr, "d_ema21": (c["close"] - c["ema21"]) / atr,
        "d_ema50": (c["close"] - c["ema50"]) / atr, "ema_gap": (c["ema9"] - c["ema21"]) / atr,
        "rsi": c["rsi"] - 50, "rsi_chg": c["rsi"] - d1["rsi"].iloc[-2],
        "body": (c["close"] - c["open"]) / rng, "uw": k["uw"], "lw": k["lw"], "cpos": k["pos"] - 0.5, "rng": rng / atr,
        "to_hi30": (float(d1["high"].values[-30:].max()) - c["close"]) / atr,
        "to_lo30": (c["close"] - float(d1["low"].values[-30:].min())) / atr,
        "vol_ratio": atr / max(float(d1["atr"].iloc[-60:].mean()), 1e-12), "atr_pct": atr / float(c["close"]) * 100,
        "t5": t5, "s5": s5, "rsi5": c5["rsi"] - 50, "d5_ema21": (c5["close"] - c5["ema21"]) / max(float(c5["atr"]), 1e-12), "pos5": pos(d5),
        "t15": t15, "s15": s15, "rsi15": c15["rsi"] - 50, "d15_ema21": (c15["close"] - c15["ema21"]) / max(float(c15["atr"]), 1e-12),
        "pos15": pos(d15), "hsin": math.sin(hh), "hcos": math.cos(hh)})
    ctx = {"d1": d1, "d5": d5, "d15": d15, "t1": t1, "s1": s1, "t5": t5, "t15": t15, "s15": s15}
    for name in _META_SETUPS:                                 # очки сетапов со знаком: BUY +, SELL −
        try:
            r = _SETUP_FUNCS[name](ctx)
        except Exception:
            r = None
        f["sp_" + name] = 0.0 if not r else float(r["points"] if r["dir"] == "BUY" else -r["points"])
    return {n: float(v) if np.isfinite(v) else 0.0 for n, v in f.items()}


def _meta_score(f, pair, direction, expiry, setup, model_p=None):
    """meta_p по готовым признакам: всё, что имеет сторону, разворачивается по ходу сделки."""
    buy, off = direction == "BUY", str(setup).endswith("_OFF")
    base = str(setup)[:-4] if off else str(setup)
    x = {n + "_a": v * (1 if buy else -1) for n, v in f.items()}
    x.update({n: f[n] for n in ("rng", "vol_ratio", "atr_pct", "hsin", "hcos")})
    x.update(g_forced=float(base == "FORCED"), g_quant=float(base == "QUANT"), g_round=float(base == "ROUND"), off=float(off),
             expiry=float(expiry), otc=float(pair.endswith(" OTC")),
             conf=None if model_p is None else (model_p if buy else 1.0 - model_p),
             wick_with=f["uw" if buy else "lw"], wick_against=f["lw" if buy else "uw"],
             room=f["to_hi30" if buy else "to_lo30"], back=f["to_lo30" if buy else "to_hi30"])
    z = META_MODEL["intercept"]
    for n, (fill, mean, scale, w) in META_MODEL["features"].items():
        z += w * ((fill if x[n] is None else x[n]) - mean) / scale
    return round(1.0 / (1.0 + math.exp(-z)), 4)


def _meta_p(pair, direction, expiry, setup, raw1, raw5, raw15, model_p=None):
    """Оценка для журнала; ошибка здесь сигнал не задевает."""
    if not META_ON or direction not in ("BUY", "SELL"):
        return None
    try:
        f = _meta_features(raw1, raw5, raw15)
        return None if f is None else _meta_score(f, pair, direction, expiry, setup, model_p)
    except Exception as e:
        print(f"⚠️ meta_p [{pair}]:", type(e).__name__, e)
        return None


def meta_report():
    """print(meta_report()) — WIN / LOSE отправленных сигналов по оценке метамодели и проверка на новых. Только живая цена."""
    d = _with_outcome(_stats_log())
    if d.empty or "meta_p" not in d.columns:
        return "Метамодель: оценок в журнале пока нет."
    d = d.assign(p=pd.to_numeric(d["meta_p"], errors="coerce"), t=pd.to_datetime(d["timestamp_utc"], utc=True, errors="coerce"))
    d = d[d["result"].isin(["WIN", "LOSE"]) & d["p"].notna() & ~_shadow_setup(d["setup"])].sort_values("t")
    if d.empty:
        return "Метамодель: сигналов с итогом пока нет."
    win, otc = d["result"] == "WIN", d["pair"].astype(str).str.endswith(" OTC")

    def row(name, m):
        w, n = int(win[m].sum()), int(m.sum())
        return [name, str(w), str(n - w), f"{w / n * 100:.1f}%" if n else "—", "{:.0f}–{:.0f}%".format(*_ci(w, n)) if n else "—"]

    new = d["t"] >= pd.Timestamp(META_EXAM_FROM, tz="UTC")
    exam = new & (new.cumsum() <= META_EXAM_N)
    hi = d["p"] >= 0.5
    out = [f"Метамодель (тень, на сигналы не влияет), обучена {META_MODEL['trained_at'][:10]}: {len(d)} сигналов с итогом", ""]
    out += _text_table(["Оценка метамодели", "WIN", "LOSE", "WIN %", "95%"],
                       [[row(f"{name}, от 50%", m & hi), row(f"{name}, ниже 50%", m & ~hi)] for name, m in (("REAL", ~otc), ("OTC", otc)) if m.any()]
                       + [[row("Проверка, от 50%", exam & hi), row("Проверка, ниже 50%", exam & ~hi)]])
    n, a, b = int(exam.sum()), win[exam & hi], win[exam & ~hi]
    if n < META_EXAM_N:
        return "\n".join(out + [f"Проверка: {n} из {META_EXAM_N} новых сигналов, выводы рано."])
    p = float(win[exam].mean())
    z = (a.mean() - b.mean()) / max(math.sqrt(p * (1 - p) * (1 / max(len(a), 1) + 1 / max(len(b), 1))), 1e-9) if len(a) and len(b) else 0.0
    return "\n".join(out + ["Проверка сдана: оценка отличает WIN от LOSE, можно пробовать как фильтр." if z >= META_EXAM_Z
                            else "Проверка не сдана: оценка не отличает WIN от LOSE надёжно, как фильтр не годится."])


print("✅ Метамодель в тени: meta_p пишется в журнал, сигналы не меняет. Отчёт: print(meta_report())")
