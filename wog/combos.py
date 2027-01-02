"""Связки условий с M1, M5, M15, M30 и H1 на 1 минуту (02.01, по решению Жени). Список и пороги — combos.json.

Связка — 2–6 условий сразу; для SELL условия зеркальные. Найдены подбором: на нём 80%+, на данных вне подбора в среднем
REAL 50%, OTC 50–51% (у каждой связки: sel и new — WIN и число случаев). Поэтому итог каждой связки считается вживую:
print(combo_report()). Меры считаются только по закрытым свечам, так же, как при подборе (research/otc_trend/combo_build.py)."""
import json
import os
import re

import numpy as np
import pandas as pd

MIN_BARS = 2400                                   # свечей M1 до первого ответа (40 часов: средняя и MACD на H1)
BARS = 6000
RULES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "combos.json"), encoding="utf-8"))
USED = sorted({c[0] for v in RULES.values() for r in v for c in r["if"]} | {"u_hour"})


def _tf(d, n):
    c, o, h, l = d["close"], d["open"], d["high"], d["low"]
    ew = lambda x, k=14: x.ewm(alpha=1 / k).mean()
    pc = c.shift()
    a = ew(pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1))
    m, s, u = c.rolling(20).mean(), c.rolling(20).std(), c.diff()
    up, dn = ew(u.clip(lower=0)), ew((-u).clip(lower=0))
    b = np.sign(c - o)
    hh, ll = h.rolling(20).max(), l.rolling(20).min()
    hi, lo = h - h.shift(), l.shift() - l
    dmp, dmm = hi.where((hi > lo) & (hi > 0), 0), lo.where((lo > hi) & (lo > 0), 0)
    di, ds = ew(dmp - dmm) / a, ew(dmp + dmm) / a
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    return {f"s_z{n}": (c - m) / s, f"s_rsi{n}": 100 * up / (up + dn) - 50, f"s_body{n}": (c - o) / a, f"s_slope{n}": m.diff(3) / a,
            f"s_ema{n}": (c.ewm(span=9).mean() - c.ewm(span=21).mean()) / a, f"s_run{n}": b.groupby((b != b.shift()).cumsum()).cumsum(),
            f"s_pos{n}": (c - ll) / (hh - ll) - .5, f"s_wick{n}": ((np.minimum(c, o) - l) - (h - np.maximum(c, o))) / a,
            f"s_mh{n}": (macd - macd.ewm(span=9).mean()) / a, f"s_di{n}": di, f"s_roc{n}": c.diff(5) / a,
            f"u_vol{n}": a / a.rolling(100, min_periods=30).mean(), f"u_bbw{n}": s / s.rolling(100, min_periods=30).mean(),
            f"u_adx{n}": ew(di.abs() / ds)}


def features(m1):
    """Меры последней закрытой свечи. m1 — индекс UTC (начало свечи), open / high / low / close. None — мало истории."""
    d = m1[["open", "high", "low", "close"]].astype(float).tail(BARS)
    if len(d) < MIN_BARS:
        return None
    t, out = d.index[-1], {"u_hour": float(d.index[-1].hour)}
    for n in (1, 5, 15, 30, 60):
        r = d if n == 1 else d.resample(f"{n}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if n > 1:                                 # только закрытая свеча таймфрейма, не старше своей длины + 5 минут
            r = r[r.index + pd.Timedelta(minutes=n - 1) <= t]
            if r.empty or t - (r.index[-1] + pd.Timedelta(minutes=n - 1)) > pd.Timedelta(minutes=n + 5):
                return None
        out.update({k: float(v.iloc[-1]) for k, v in _tf(r, n).items()})
    if any(np.isnan(out[k]) for k in USED):
        return None
    return {k: out[k] if np.isfinite(out[k]) else 0.0 for k in USED}


def _ok(f, cond, s):
    c, k, t = cond
    x = f[c]
    return s * x > t if k == 1 else s * x < -t if k == -1 else x > t if k == 2 else x < t if k == 3 else t[0] <= x < t[1]


def match(f, mkt):
    """{"dir": BUY / SELL, "ids": связки за эту сторону} или None. REAL — только 07:00–21:00 UTC, как при подборе."""
    if not f or (mkt == "REAL" and not 7 <= f["u_hour"] < 21):
        return None
    hit = {s: [r["id"] for r in RULES[mkt] if all(_ok(f, c, s) for c in r["if"])] for s in (1, -1)}
    if len(hit[1]) == len(hit[-1]):
        return None
    s = 1 if len(hit[1]) > len(hit[-1]) else -1
    return {"dir": "BUY" if s > 0 else "SELL", "ids": hit[s]}


_NAMES = {"z": "отклонение от средней", "rsi": "RSI", "body": "тело свечи", "slope": "наклон средней", "ema": "EMA9−EMA21", "run": "свечей подряд",
          "pos": "место в диапазоне", "wick": "перевес нижней тени", "mh": "MACD", "di": "DI", "roc": "ход за 5 свечей", "vol": "волатильность",
          "bbw": "ширина Боллинджера", "adx": "сила тренда"}


def text(rule):
    """Условия связки для BUY одной строкой."""
    out = []
    for c, k, t in rule["if"]:
        if k == 4:
            out.append(f"{t[0]}–{t[1]} UTC")
            continue
        b, n = re.match(r"._([a-z]+)(\d+)", c).groups()
        v = (-t if k == -1 else t) + (50 if b == "rsi" else 0)
        out.append(f"{'H1' if n == '60' else 'M' + n} {_NAMES[b]} {'>' if k in (1, 2) else '<'} {v:.2f}")
    return "; ".join(out)
