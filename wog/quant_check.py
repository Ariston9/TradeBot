"""QUANT, седьмой модуль (31.12): не голосует BUY / SELL, а проверяет сторону сигнала расчётом. Пока только «в тени» (ячейка c14d).

  1. Вероятность по шести модулям. По архиву посчитано, как часто выигрывала сторона при таком же сочетании голосов (знаки шести
     модулей относительно стороны, режим, REAL и OTC отдельно). Редкое сочетание сжимается к более общему. BUY и SELL зеркальны.
     Таблица заморожена в quant_table.json: свечи до 30.12 09:00 UTC, вход по открытию следующей минуты, срок 1 мин.
  2. Справедливая цена, только REAL. Цена пары сравнивается с расчётной по остальным открытым парам (EUR/JPY = EUR/USD × USD/JPY).
     Отклонение считается от его среднего за час, в обычных минутных ходах пары: «+» — пара дороже соседей, расчёт за SELL.
"""
import json
import math
import os

import numpy as np

MODULES = ("state", "structure", "momentum", "liquidity", "candles", "stats")
REGIMES = ("NEWS_SHOCK", "VOL_EXPANSION", "REVERSAL", "STRONG_TREND", "WEAK_TREND", "VOL_CONTRACTION", "SIDEWAYS")
TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant_table.json")
SHRINK = 10000.0            # сила сжатия к общему — выбрана на истории до экзамена
FAIR_BARS, FAIR_MIN = 60, 40   # среднее отклонение — за столько закрытых минут; меньше FAIR_MIN общих минут — не считаем
_POW = 3 ** np.arange(len(MODULES))
_LEVELS = (13, 13 * (len(REGIMES) + 1), 729, 729 * (len(REGIMES) + 1))   # перевес → перевес × режим → сочетание → сочетание × режим


def codes(signs, regime):
    """signs — матрица знаков модулей относительно стороны (+1 за, −1 против, 0 молчит), regime — номера режимов. → 4 уровня кодов."""
    g = np.asarray(signs, int)
    net, c, r = g.sum(1) + len(MODULES), ((g + 1) * _POW).sum(1), np.asarray(regime, int)
    return net, r * 13 + net, c, r * 729 + c


def build(scores, regime, y):
    """Счётчики одного рынка: scores — оценки модулей, y — +1 рост, −1 падение. Каждая свеча учитывается за BUY и зеркально за SELL."""
    s = np.sign(np.round(np.nan_to_num(np.asarray(scores, float)), 3)).astype(int)
    a, b, w = codes(s, regime), codes(-s, regime), np.asarray(y) > 0
    return [[(np.bincount(x[w], minlength=n) + np.bincount(z[~w], minlength=n)).tolist(),
             (np.bincount(x, minlength=n) + np.bincount(z, minlength=n)).tolist()] for x, z, n in zip(a, b, _LEVELS)]


def load(path=TABLE_FILE):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def p_side(table, scores, regime, otc, direction):
    """Вероятность, что сторона direction выиграет, по голосам шести модулей. None — таблицы или голосов нет."""
    t = (table or {}).get("OTC" if otc else "REAL")
    if not t or not scores:
        return None
    d = 1 if direction == "BUY" else -1
    s = np.sign(np.round([[float(scores.get(m, 0) or 0) * d for m in MODULES]], 3)).astype(int)
    p = 0.5
    for x, (won, n) in zip(codes(s, [REGIMES.index(regime) if regime in REGIMES else len(REGIMES)]), t):
        p = (won[x[0]] + SHRINK * p) / (n[x[0]] + SHRINK)
    return float(p)


_WAY = {}                   # (пара, набор остальных пар) → веса расчётной цены: набор меняется редко


def way(pair, others):
    """Веса, с которыми цена pair складывается из логарифмов цен others; None — через эти пары её не вывести."""
    key = (pair, others)
    if key not in _WAY:
        if len(_WAY) > 5000:
            _WAY.clear()
        cur = sorted({c for p in others for c in p.split("/")})
        a, b = pair.split("/")
        out = None
        if a in cur and b in cur:
            A = np.zeros((len(others), len(cur)))
            for i, p in enumerate(others):
                q = p.split("/")
                A[i, cur.index(q[0])], A[i, cur.index(q[1])] = 1.0, -1.0
            e = np.zeros(len(cur))
            e[cur.index(a)], e[cur.index(b)] = 1.0, -1.0
            w = e @ np.linalg.pinv(A)
            if np.abs(w @ A - e).max() < 1e-6:                    # валюты связаны цепочкой пар
                out = w
        _WAY[key] = out
    return _WAY[key]


def fair(closes, now):
    """closes: {пара: массив последних FAIR_BARS закрытых цен, минуты у всех одни и те же, пропуск — nan}; now: {пара: цена сейчас}.
    → {пара: (отклонение в минутных ходах, сколько пар в расчёте)}. Будущих цен здесь нет."""
    pairs = sorted(p for p in now if p in closes)
    if len(pairs) < 3:
        return {}
    H = np.log(np.array([closes[p] for p in pairs], float))
    x = np.log(np.array([now[p] for p in pairs], float))
    out = {}
    for i, p in enumerate(pairs):
        w = way(p, tuple(q for q in pairs if q != p))
        if w is None:
            continue
        g = -np.insert(w, i, 0.0)
        g[np.abs(g) < 1e-9] = 0.0
        g[i] = 1.0                                                # своя цена минус расчётная
        use = np.nonzero(g)[0]
        past = g[use] @ H[use]
        move = np.abs(np.diff(H[i]))
        move = move[np.isfinite(move)]
        ok = np.isfinite(past)
        if ok.sum() < FAIR_MIN or len(move) < FAIR_MIN or move.mean() <= 0:
            continue
        out[p] = (float((g[use] @ x[use] - past[ok].mean()) / move.mean()), len(use) - 1)
    return out


def ci(w, n, z=1.96):
    """Доля и её 95% границы (Уилсон), в процентах."""
    p = w / n
    c, h = p + z * z / 2 / n, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return 100 * p, 100 * (c - h) / (1 + z * z / n), 100 * (c + h) / (1 + z * z / n)
