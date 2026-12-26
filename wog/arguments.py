"""ДОВОДЫ (24.12): WOG сам учится взвешивать доводы и сам ищет новые сочетания доводов.

Довод — наблюдение, у которого есть сторона: «цена у верха часа», «импульс гаснет», «тренд 60 минут», голос метода WOG.
Источники — признаки Fable (wog/fable_core.py) и голоса методов WOG (wog/ai_center.py), только закрытые свечи M1.
Ситуация — волатильность, прямое или рваное движение, трендовость, время суток. Своей стороны у ситуации нет.
За какую сторону говорит довод (по ходу или против), заранее не задано: это решает история.

  Поиск        — каждый день перебираются все пары доводов в каждой ситуации, лучшие достраиваются до 3 и 4 доводов.
                 Находит ОБУЧЕНИЕ, подтверждает более поздняя ПРОВЕРКА с поправкой на число проверенных сочетаний.
  Экзамен      — подтверждённое сочетание замораживается и сдаёт экзамен только на свечах, которых при поиске ещё не было.
                 Экзамен один: досрочно в результат не смотрим, поэтому ежедневный поиск не может «угадать» со временем.
  Взвешивание  — все доводы вместе: вес каждого, отдельно в каждой ситуации. Веса — по ОБУЧЕНИЮ, сжатие и усиление — по ПРОВЕРКЕ.
                 Каждый новый день сначала проверяет вчерашние веса и только потом учит новые.

REAL и OTC, а также 1/2/3/5 минут — раздельно. Всё зеркально: перекоса в BUY или SELL нет.
Направление сигнала отсюда не берётся: расчёт пишется в журнал (тень). Файлы — <wog_ai>/research/arguments*.
"""
import json
import math
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    from wog import ai_center as _c, fable_core as _f, method_intel as _m, signal_models as _s
except ImportError:
    import ai_center as _c
    import fable_core as _f
    import method_intel as _m
    import signal_models as _s

HORIZONS = _f.HORIZONS
LEVELS = (0.67, 0.90)                  # довод «заметный» и «сильный»: доля свечей обучения, где он слабее
SESSIONS = ((0, 7), (7, 12), (12, 16), (16, 24))      # часы UTC
SPLIT = 0.70                           # доля истории на ОБУЧЕНИЕ, остальное — ПРОВЕРКА
MIN_ROWS = 20000
MIN_N, MIN_LATE = 400, 150             # случаев сочетания на ОБУЧЕНИИ и на ПРОВЕРКЕ
BEAM = (300, 100)                      # сколько лучших пар и троек достраивается
SHORT = 60                             # сколько непохожих сочетаний идёт на ПРОВЕРКУ
SAME = 0.7                             # доля общих сделок, при которой два сочетания — одно и то же
MAX_NEW, MAX_EXAM = 5, 15              # новых кандидатов за один поиск и всего на экзамене — на рынок и срок
EXAM_N, EXAM_HOURS = 1000, 40          # экзамен на новых свечах: случаев и разных часов
EXAM_DAYS = 60                         # не набрал случаев за столько дней — снимается
RULE_COLS = 20                         # сколько найденных сочетаний участвует во взвешивании как отдельные доводы
LAMBDA = (1e2, 1e3, 1e4, 1e5)
STRONG = 0.80                          # «уверенный» прогноз — верхние 20% по модулю на ПРОВЕРКЕ
W_DAYS, W_N, W_Z = 10, 1000, 2.73      # экзамен весов: дней, уверенных прогнозов; граница с поправкой на 8 экзаменов
CHUNK = 50000
MODEL_FILE, STATE_FILE = "arguments.pkl", "arguments_state.json"
VOTES = [f"{mk}: {n}" for mk, n in _m.METHODS]
SIT_RU = {("e_vol", 1): "волатильность высокая", ("e_vol", -1): "волатильность низкая", ("e_er", 1): "движение прямое",
          ("e_er", -1): "рваный рынок", ("e_vr", 1): "рынок трендовый", ("e_vr", -1): "рынок возвратный"}


# ----------------------------- ДОВОДЫ И СИТУАЦИИ ---------------------------------------------------
def catalog(X):
    """Определения доводов и ситуаций по ОБУЧЕНИЮ. Пороги записаны внутрь, поэтому найденное сочетание потом не меняется."""
    A = []
    for c in _f.DIRS:
        x = np.abs(X[c].to_numpy(float))
        last = 0.0
        for q in LEVELS:
            cut = float(np.quantile(x[x > 0], q)) if (x > 0).any() else 0.0
            if cut > last:
                A.append({"x": c, "cut": cut})
                last = cut
    A += [{"v": n} for n in VOTES]
    S = []
    for c in _f.COND:
        lo, hi = np.quantile(X[c].to_numpy(float), (1 / 3, 2 / 3))
        S += [{"s": c, "r": 1, "cut": float(hi)}, {"s": c, "r": -1, "cut": float(lo)}]
    return A, S + [{"h": list(h)} for h in SESSIONS]


def value(a, X, V):
    """Довод на каждой свече: +1 — смотрит вверх, −1 — вниз, 0 — довода нет."""
    if "v" in a:
        return np.sign(V[:, VOTES.index(a["v"])]).astype(np.int8)
    x = X[a["x"]].to_numpy(float)
    return np.where(np.abs(x) >= a["cut"], np.sign(x), 0).astype(np.int8)


def holds(s, X, hour):
    if "h" in s:
        return (hour >= s["h"][0]) & (hour < s["h"][1])
    x = X[s["s"]].to_numpy(float)
    return x >= s["cut"] if s["r"] > 0 else x <= s["cut"]


def matrices(cat, X, V, hour):
    return (np.column_stack([value(a, X, V) for a in cat[0]]).astype(np.int8),
            np.column_stack([holds(s, X, hour) for s in cat[1]]).astype(np.int8))


def arg_name(a):
    if "v" in a:
        return "WOG " + a["v"].split(": ", 1)[1]
    return _f.RU[a["x"]] + (" сильно" if a.get("top") else "")


def sit_name(s):
    return f"{s['h'][0]:02d}–{s['h'][1]:02d} UTC" if "h" in s else SIT_RU[(s["s"], s["r"])]


def make_rule(cat, key, side):
    """key = (первый довод, ((другой довод, +1 — туда же / −1 — навстречу), …), ситуация или −1)."""
    top = {a["x"]: a["cut"] for a in cat[0] if "x" in a}                 # последний порог признака — «сильно»
    part = lambda i, r: dict(cat[0][i], r=int(r), **({"top": 1} if "x" in cat[0][i] and cat[0][i]["cut"] == top[cat[0][i]["x"]] else {}))
    a, rest, s = key
    return {"side": int(side), "parts": [part(a, 1)] + [part(i, r) for i, r in rest], "sit": cat[1][s] if s >= 0 else None}


def fires(rule, X, V, hour):
    """Сделки сочетания: +1 BUY, −1 SELL, 0 — сочетания нет. Для живой свечи и для архива — один и тот же код."""
    d = value(rule["parts"][0], X, V)
    ok = d != 0
    for p in rule["parts"][1:]:
        ok &= value(p, X, V) == p["r"] * d
    if rule["sit"]:
        ok &= holds(rule["sit"], X, hour)
    return np.where(ok, d * rule["side"], 0).astype(np.int8)


def rule_name(rule):
    p = rule["parts"]
    t = arg_name(p[0]) + "".join(f" + {arg_name(q)} {'туда же' if q['r'] > 0 else 'навстречу'}" for q in p[1:])
    return t + (f" [{sit_name(rule['sit'])}]" if rule["sit"] else "") + (" → по первому доводу" if rule["side"] > 0 else " → против первого довода")


def same(d, e):
    """Два сочетания — почти одни и те же сделки (в ту же или в обратную сторону)."""
    d, e = d.astype("float32"), e.astype("float32")
    return abs(float(d @ e)) > SAME * math.sqrt(float(d @ d) * float(e @ e))


def unseen(R, known, X, V, minute, limit):
    """Новые сочетания, непохожие на уже замороженные: провалившее экзамен не может прийти на него ещё раз с чуть другим порогом."""
    hr = minute // 60 % 24
    old, out = [fires(r, X, V, hr) for r in known], []
    for r in R.itertuples():
        if len(out) >= limit:
            break
        d = fires(r.rule, X, V, hr)
        if not any(same(d, e) for e in old):
            out.append(r)
    return out


# ----------------------------- ПОИСК СОЧЕТАНИЙ -----------------------------------------------------
def _fire(A, S, key, side=1):
    a, rest, s = key
    d = A[:, a]
    ok = d != 0
    for i, r in rest:
        ok = ok & (A[:, i] == r * d)
    if s >= 0:
        ok = ok & (S[:, s] > 0)
    return np.where(ok, d * side, 0)


def _acc(d, u, hour):
    """→ (точность, погрешность по часам, случаев, часов)."""
    k = np.nonzero(d)[0]
    if len(k) < 2:
        return 0.5, 0.5, len(k), 0
    hit = d[k] * u[k] > 0
    h = _m._hours_compact(hour[k])
    p, se, _ = _m.cell_stats(hit, h, np.zeros(len(k), np.int64), 1)
    return float(p[0]), float(se[0]), len(k), int(h.max()) + 1


def _canon(key):
    """Одно и то же сочетание, записанное в другом порядке, — один ключ (сторона отсчитывается от первого довода)."""
    a, rest, s = key
    it = sorted([(a, 1), *rest])
    r0 = it[0][1]
    return it[0][0], tuple((i, r * r0) for i, r in it[1:]), s


def search(A, S, u, hour, be, short=SHORT):
    """Перебор на ОБУЧЕНИИ → (лучшие непохожие сочетания [(ключ, сторона, точность, погрешность, n)], сколько проверено)."""
    M, tried, pool = A.shape[1], 0, {}
    i, j = np.triu_indices(M, 1)
    B = np.hstack([A > 0, A < 0]).astype("float32")

    def keep(keys, s, n, top):
        """s — сумма исходов в сторону первого довода, n — случаев. Оставить top лучших выше безубытка."""
        z = np.abs(s) / np.sqrt(np.maximum(n, 1))
        z = np.where((n >= MIN_N) & (0.5 + np.abs(s) / np.maximum(n, 1) / 2 > be), z, -1)
        for k in np.argsort(-z)[:top]:
            if z[k] > 0:
                pool[_canon(keys(k))] = float(z[k])

    for q in range(-1, S.shape[1]):
        rows = slice(None) if q < 0 else np.nonzero(S[:, q])[0]
        b = B[rows]
        s, n = (b * u[rows, None]).T @ b, b.T @ b
        one_s, one_n = np.diag(s)[:M] - np.diag(s)[M:], np.diag(n)[:M] + np.diag(n)[M:]
        keep(lambda k: (int(k), (), q), one_s, one_n, BEAM[0])
        tried += int((one_n >= MIN_N).sum())
        for r, y0 in ((1, 0), (-1, M)):
            ps = s[i, j + y0] - s[i + M, j + (M - y0)]
            pn = n[i, j + y0] + n[i + M, j + (M - y0)]
            keep(lambda k: (int(i[k]), ((int(j[k]), r),), q), ps, pn, BEAM[0])
            tried += int((pn >= MIN_N).sum())
    for depth, width in ((1, BEAM[0]), (2, BEAM[1])):                      # достраиваем лучшие: 2 → 3 → 4 довода
        best = sorted((k for k in pool if len(k[1]) == depth), key=lambda k: -pool[k])[:width]
        for key in best:
            d = _fire(A, S, key)
            k = np.nonzero(d)[0]
            C = A[k] * d[k, None]
            w = (u[k] * d[k]).astype("float32")
            used = {key[0], *(x for x, _ in key[1])}
            for r in (1, -1):
                on = (C == r).astype("float32")
                n = on.sum(0)
                n[list(used)] = 0
                keep(lambda m: (key[0], key[1] + ((int(m), r),), key[2]), w @ on, n, 3)
                tried += int((n >= MIN_N).sum())
    rows = []
    for key in sorted(pool, key=lambda k: -pool[k])[:short * 8]:             # погрешность по часам — только у лучших
        d = _fire(A, S, key)
        side = 1 if (d * u).sum() >= 0 else -1
        a, se, n, _ = _acc(d * side, u, hour)
        rows.append((key, side, a, se, n))
    out, seen = [], []
    for r in sorted(rows, key=lambda r: -(r[2] - 0.5) / r[3]):
        d = _fire(A, S, r[0], r[1])
        if not any(same(d, e) for e in seen):
            out.append(r)
            seen.append(d)
        if len(out) >= short:
            break
    return out, tried


def confirm(found, A, S, u, hour, be):
    """ПРОВЕРКА: сочетания, у которых перевес сохранился на более позднем времени (с поправкой на их число) и выше безубытка."""
    R = pd.DataFrame([(k, s, a, n, *_acc(_fire(A, S, k, s), u, hour)) for k, s, a, _, n in found],
                     columns=["key", "side", "train", "train_n", "valid", "se", "valid_n", "g"])
    if R.empty:
        return R.assign(p=[], ok=[])
    R["p"] = np.where(R.valid_n >= MIN_LATE, _m.p_one(R.valid - 0.5, R.se, R.g), np.nan)
    R["ok"] = _m.bh(R.p.to_numpy()) & (R.valid > be).to_numpy()
    return R


# ----------------------------- ВЗВЕШИВАНИЕ ---------------------------------------------------------
def columns(A, S, R):
    """Доводы, найденные сочетания и доводы внутри каждой ситуации (кроме времени суток). Условие без довода не голосует."""
    n = 2 * len(_f.COND)
    return np.hstack([A, R] + [A * S[:, [q]] for q in range(n)]).astype("float32")


def _blocks(n):
    return [slice(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]


def fit_weights(A, S, R, y, tr, va):
    """Веса доводов. Вероятности здесь у самых 50%, поэтому достаточно одного шага логистической модели (без повторов по данным)."""
    P = A.shape[1] * (1 + 2 * len(_f.COND)) + R.shape[1]
    G, g = np.zeros((P, P)), np.zeros(P)
    for b in _blocks(len(tr)):
        i = tr[b]
        C = columns(A[i], S[i], R[i])
        G += C.T @ C
        g += C.T @ (y[i] - 0.5).astype("float32")
    best = (math.log(2), None, np.zeros(P))
    for lam in LAMBDA:
        w = np.linalg.solve(G / 4 + lam * np.eye(P), g)
        z = predict(A[va], S[va], R[va], w)
        for k in (0.25, 0.5, 0.75, 1.0):                                   # насколько верить самому себе
            ll = _c._logloss(_c._sig(k * z), y[va])
            if ll < best[0]:
                best = (ll, lam, k * w)
    z = np.abs(predict(A[va], S[va], R[va], best[2]))
    return {"w": best[2], "lam": best[1], "thr": float(np.quantile(z, STRONG)) if best[1] else None}


def predict(A, S, R, w):
    """Сумма весов доводов: + за BUY, − за SELL."""
    return np.concatenate([columns(A[b], S[b], R[b]) @ w for b in _blocks(len(A))]) if len(A) else np.zeros(0)


# ----------------------------- ОБУЧЕНИЕ НА ОТРЕЗКЕ -------------------------------------------------
def _part(D, X, V, m, h):
    """Свечи рынка и срока, по времени; исходы сроков больше минуты не перекрываются."""
    y = D[f"y{h}"].to_numpy(float)
    minute = D.t.to_numpy("datetime64[m]").astype(np.int64)
    k = np.nonzero((D.otc.to_numpy() == m) & np.isfinite(y) & (minute % h == 0))[0]
    k = k[np.argsort(minute[k], kind="stable")]
    return X.iloc[k].reset_index(drop=True), V[k], y[k], minute[k]


def learn(X, V, y, minute, h, be):
    """Поиск и веса на отрезке истории: ОБУЧЕНИЕ — раннее, ПРОВЕРКА — позднее, между ними пауза на незакрытые исходы."""
    cut = np.quantile(minute, SPLIT)
    tr, va = np.nonzero(minute < cut - h - _c.PURGE_MIN)[0], np.nonzero(minute >= cut)[0]
    hr, u = minute // 60, (2 * y - 1).astype("float32")
    cat = catalog(X.iloc[tr])
    A, S = matrices(cat, X, V, hr % 24)
    found, tried = search(A[tr], S[tr], u[tr], hr[tr], be)
    R = confirm(found, A[va], S[va], u[va], hr[va], be)
    R["rule"] = [make_rule(cat, k, s) for k, s in zip(R.key, R.side)]
    use = list(R.rule[:RULE_COLS])
    C = np.column_stack([_fire(A, S, k, s) for k, s in zip(R.key[:RULE_COLS], R.side[:RULE_COLS])] or [np.zeros((len(A), 0))])
    W = fit_weights(A, S, C, y, tr, va)
    return {"cat": cat, "rules": use, **W, "found": R, "tried": tried, "upto": int(minute[-1])}


def forecast(f, X, V, minute):
    hr = minute // 60 % 24
    A, S = matrices(f["cat"], X, V, hr)
    R = np.column_stack([fires(r, X, V, hr) for r in f["rules"]] or [np.zeros((len(X), 0), np.int8)])
    return predict(A, S, R, f["w"]), A, S, R


def replay(X, V, y, minute, h, be, folds=(3, 4, 5), n=6):
    """Как бы это работало раньше: на каждом шаге поиск и веса — только по прошлому, проверка — на следующем отрезке."""
    edge = np.quantile(minute, np.arange(1, n) / n)
    blk = np.searchsorted(edge, minute, side="right")
    u, hr, out = 2 * y - 1, minute // 60, []
    for f in folds:
        k, e = np.nonzero((blk < f) & (minute < edge[f - 1] - h - 1))[0], np.nonzero(blk == f)[0]
        L = learn(X.iloc[k].reset_index(drop=True), V[k], y[k], minute[k], h, be)
        Xe, Ve = X.iloc[e].reset_index(drop=True), V[e]
        z, *_ = forecast(L, Xe, Ve, minute[e])
        F, row = L["found"], {"from": int(minute[e][0]), "tried": L["tried"], "short": len(L["found"]), "ok": int(L["found"].ok.sum())}
        for nm, Q in (("best", F.head(10)), ("conf", F[F.ok])):
            d = np.zeros(len(e), int)
            for r in Q.rule:
                d += fires(r, Xe, Ve, hr[e] % 24)
            d = np.sign(d)
            row[nm] = (float(Q.train.mean()) if len(Q) else None, d[d != 0] * u[e][d != 0] > 0, hr[e][d != 0])
        for nm, on in (("all", z != 0), ("strong", (z != 0) & (np.abs(z) >= (L["thr"] or np.inf)))):
            row[nm] = ((np.sign(z) * u[e] > 0)[on], hr[e][on])
        out.append(row)
    return out


# ----------------------------- ЭКЗАМЕН НА НОВЫХ СВЕЧАХ ---------------------------------------------
def load_state(rdir):
    path = os.path.join(rdir, STATE_FILE)
    if not os.path.exists(path):
        return {"rules": [], "weights": {}, "tried": 0, "runs": 0}
    with open(path, encoding="utf-8") as fh:                               # испорченный файл — ошибка, а не чистый лист
        return json.load(fh)


def exam_rules(state, parts):
    """Замороженные сочетания — на свечах после заморозки. Каждое сдаёт один раз; среди сдающих вместе — поправка на их число."""
    due = []
    for r in state["rules"]:
        q = parts.get((r["m"], r["h"]))
        if r["status"] not in ("exam", "passed") or q is None:
            continue
        X, V, y, minute = q
        k = np.nonzero(minute > r["since"] + r["h"])[0]
        if not len(k):
            continue
        hr = minute[k] // 60
        a, se, n, g = _acc(fires(r["rule"], X.iloc[k], V[k], hr % 24), 2 * y[k] - 1, hr)
        if n >= EXAM_N and g >= EXAM_HOURS:
            due.append((r, a, se, n, g, int(minute[-1])))
        else:
            r["n_now"] = n                                                 # точность до конца экзамена не показываем
            if r["status"] == "exam" and minute[-1] - r["since"] > EXAM_DAYS * 1440:
                r["status"] = "rare"
    new = [x for x in due if x[0]["status"] == "exam"]
    ok = _m.bh([_m.p_one(a - _c.BREAKEVEN[r["m"]], se, g) for r, a, se, n, g, _ in new]) if new else []
    for (r, a, se, n, g, last), good in zip(new, ok):
        r.update(status="passed" if good else "failed", exam=[a, a - 1.96 * se, n], since=last, n_now=0)
    for r, a, se, n, g, last in due:
        if r["status"] == "passed" and r["since"] != last:                 # сдавшие проверяются и дальше, каждые EXAM_N случаев
            r.update(status="passed" if a + se > _c.BREAKEVEN[r["m"]] else "revoked", check=[a, a - 1.96 * se, n], since=last, n_now=0)


def exam_weights(state, old, parts):
    """Вчерашние веса — на свечах, которых они не видели. Копятся победы и случаи по часам."""
    for (m, h), f in ((old or {}).get("fit") or {}).items():
        q = parts.get((m, h))
        if q is None or f["lam"] is None:
            continue
        X, V, y, minute = q
        k = np.nonzero(minute > f["upto"] + h)[0]
        if not len(k):
            continue
        z, *_ = forecast(f, X.iloc[k].reset_index(drop=True), V[k], minute[k])
        on = (z != 0) & (np.abs(z) >= f["thr"])
        L = state["weights"].setdefault(f"{m}_{h}", [])
        hr, hit = minute[k][on] // 60, (np.sign(z) * (2 * y[k] - 1) > 0)[on]
        L += [[int(x), int((hr == x).sum()), int(hit[hr == x].sum())] for x in np.unique(hr)]
        del L[:-24 * 60]


def weights_result(L):
    """→ (точность уверенных прогнозов на новых днях, нижняя граница, n, дней, сдан?) или None."""
    if not L:
        return None
    a = np.array(L)
    hour, n, w = a[:, 0], a[:, 1], a[:, 2]
    acc, lo, N = _m.acc_lo(np.concatenate([np.r_[np.ones(x), np.zeros(c - x)] for c, x in zip(n, w)]), np.repeat(hour, n), W_Z)
    return acc, lo, N, len(np.unique(hour // 24))


def weights_ok(L, m):
    r = weights_result(L)
    return bool(r and r[2] >= W_N and r[3] >= W_DAYS and r[1] > _c.BREAKEVEN[m])


# ----------------------------- ЖИВАЯ СВЕЧА ---------------------------------------------------------
def now(model, x, votes, otc, expiry, bar_time, top=3):
    """Доводы на текущей свече. x — строка fable_core.features, votes — ai_center.module_votes(invert=set()), bar_time — открытие свечи.
    → {"p": P(рост), "side", "strong", "for"/"against": [(довод, вес)], "rules": [(сочетание, статус, сторона)]} или None."""
    f = ((model or {}).get("fit") or {}).get((int(otc), int(expiry or 0)))
    if f is None:
        return None
    X = x[list(_f.DIRS + _f.CONDS)].astype(float).to_frame().T.reset_index(drop=True)
    if not np.isfinite(X.to_numpy()).all():
        return None
    V = np.nan_to_num(np.array([[float(np.ravel(votes[mk][n])[0]) for mk, n in _m.METHODS]], "float32"))
    minute = np.array([int(pd.Timestamp(bar_time).value // 60_000_000_000)])
    z, A, S, R = forecast(f, X, V, minute)
    part = (columns(A, S, R) * f["w"])[0]
    M, r = A.shape[1], R.shape[1]
    w = part[:M] + part[M + r:].reshape(-1, M).sum(0)                       # вес довода вместе с поправкой на ситуацию
    names = {}
    for a, v in [*zip(map(arg_name, f["cat"][0]), w), *zip(map(rule_name, f["rules"]), part[M:M + r])]:
        names[a] = names.get(a, 0.0) + float(v)                            # «заметный» и «сильный» — один довод
    z = float(z[0])
    side = "BUY" if z > 0 else "SELL" if z < 0 else None
    s = 1 if z >= 0 else -1
    pick = lambda q: [(a, round(abs(v), 4)) for a, v in sorted(names.items(), key=lambda t: -q * s * t[1]) if q * s * v > 1e-6][:top]
    live = [(rule_name(c["rule"]), c["status"], "BUY" if d > 0 else "SELL") for c in model.get("rules", [])
            if c["m"] == int(otc) and c["h"] == int(expiry) and c["status"] in ("exam", "passed")
            for d in [int(fires(c["rule"], X, V, minute // 60 % 24)[0])] if d]
    return {"p": round(float(_c._sig(z)), 4), "side": side, "strong": bool(f["thr"] and abs(z) >= f["thr"] > 0),
            "for": pick(1), "against": pick(-1), "rules": live}


# ----------------------------- ОТЧЁТ ---------------------------------------------------------------
STATUS_RU = {"exam": "сдаёт экзамен", "passed": "✅ сдано", "failed": "❌ не сдано", "revoked": "❌ снято: перестало работать",
             "rare": "снято: слишком редкое"}


def _day(minute):
    return f"{pd.Timestamp(int(minute) * 60, unit='s'):%d.%m %H:%M}"


def _share(rows, i, j, z=1.96):
    a, lo, n = _m.acc_lo(np.concatenate([r[i] for r in rows]), np.concatenate([r[j] for r in rows]), z)
    return f"{_m._pc(a)} (нижн. {_m._pc(lo)}, n {n})" if n else "нет случаев"


def replay_lines(T):
    """Повтор на прошлом → строки отчёта. В модель пишутся они, а не сами массивы исходов: файл был 20 МБ, а бот читает его с Диска."""
    if isinstance(T[0], str):
        return T
    return [f"- повтор на прошлом, 3 шага с {_day(T[0]['from'])}: подтверждалось {sum(t['ok'] for t in T)} из {sum(t['short'] for t in T)}; "
            f"на следующем отрезке подтверждённые {_share([t['conf'] for t in T], 1, 2)}, "
            f"10 лучших по прошлому {_share([t['best'] for t in T], 1, 2)}",
            f"- веса в том же повторе: все прогнозы {_share([t['all'] for t in T], 0, 1)}, уверенные {_share([t['strong'] for t in T], 0, 1)}"]


def report(model, state):
    pc = _m._pc
    L = [f"# Доводы WOG: веса и новые сочетания — {model['trained_at'][:16].replace('T', ' ')} UTC", "",
         f"Поисков {state['runs']}, проверено сочетаний {state['tried']}. Заморожено {len(state['rules'])}: "
         + (", ".join(f"{STATUS_RU[k]} {sum(r['status'] == k for r in state['rules'])}" for k in STATUS_RU
                      if any(r["status"] == k for r in state["rules"])) or "пока ничего") + ".",
         "На направление сигналов не влияет. Сочетание принимается только после экзамена на свечах, которых при поиске ещё не было."]
    for (m, h), f in model["fit"].items():
        R, be = f["found"], _c.BREAKEVEN[m]
        L += ["", f"## {_m.MARKET_RU[m]}, {h} мин (безубыток {pc(be)})",
              f"- поиск: проверено {f['tried']}, на ПРОВЕРКУ прошло {len(R)}, подтвердилось {int(R.ok.sum()) if len(R) else 0}"]
        if len(R):
            L.append(f"- лучшие по прошлому: обучение {pc(R.train.head(10).mean())}, на ПРОВЕРКЕ {pc(R.valid.head(10).mean())}")
        mine = [r for r in state["rules"] if (r["m"], r["h"]) == (m, h)]
        for status, top in (("passed", 10), ("revoked", 3), ("failed", 3), ("exam", 5)):
            for r in [r for r in mine if r["status"] == status][-top:]:
                L.append(f"  - {STATUS_RU[r['status']]}: {rule_name(r['rule'])}; ПРОВЕРКА {pc(r['valid'][0])} (n {r['valid'][1]})"
                         + (f"; экзамен {pc(r['exam'][0])} (n {r['exam'][2]})" if r.get("exam") else f"; случаев {r.get('n_now', 0)} из {EXAM_N}"))
        if f["lam"] is None:
            L.append("- взвешивание: на ПРОВЕРКЕ не лучше монетки, все веса 0")
        else:
            M, r = len(f["cat"][0]), len(f["rules"])
            w = pd.Series(f["w"][:M], [arg_name(a) for a in f["cat"][0]])
            w = pd.concat([w, pd.Series(f["w"][M:M + r], ["сочетание: " + rule_name(q) for q in f["rules"]], dtype=float)]).groupby(level=0).sum()
            w = w[w.abs().sort_values(ascending=False).index].head(5)
            L.append("- взвешивание: самые весомые доводы: " + ", ".join(f"{a} {'по ходу' if v > 0 else 'против'} {abs(v) * 25:.2f} п." for a, v in w.items()))
        q = weights_result(state["weights"].get(f"{m}_{h}"))
        if q:
            L.append(f"- веса на новых днях: уверенные прогнозы {pc(q[0])} (нижн. {pc(q[1])}, n {q[2]}, дней {q[3]}) "
                     + ("✅" if weights_ok(state["weights"][f"{m}_{h}"], m) else "❔ экзамен идёт" if q[2] < W_N or q[3] < W_DAYS else "❌"))
        if f.get("replay"):
            L += replay_lines(f["replay"])
    return "\n".join(L)


# ----------------------------- ЗАПУСК --------------------------------------------------------------
def load_model(out_dir):
    try:
        with open(os.path.join(out_dir, "research", MODEL_FILE), "rb") as fh:
            return pickle.load(fh)
    except FileNotFoundError:
        return None


def _save(path, data, mode):
    with open(path + ".tmp", mode, **({} if "b" in mode else {"encoding": "utf-8"})) as fh:
        pickle.dump(data, fh) if "b" in mode else json.dump(data, fh, ensure_ascii=False)
    os.replace(path + ".tmp", path)                                        # бот не прочитает недописанный файл


def train(D, X, V, state, old=None, with_replay=False, log=print):
    """Один день: экзамен замороженного и вчерашних весов на новых свечах, затем новый поиск и новые веса."""
    parts = {(m, h): _part(D, X, V, m, h) for m in (0, 1) for h in HORIZONS}
    parts = {k: q for k, q in parts.items() if len(q[2]) >= MIN_ROWS / k[1]}
    exam_rules(state, parts)
    exam_weights(state, old, parts)
    fit = {}
    for (m, h), (Xp, Vp, y, minute) in parts.items():
        t0, be = time.time(), _c.BREAKEVEN[m]
        f = learn(Xp, Vp, y, minute, h, be)
        mine = [r for r in state["rules"] if (r["m"], r["h"]) == (m, h)]
        free = min(MAX_NEW, MAX_EXAM - sum(r["status"] == "exam" for r in mine))
        new = unseen(f["found"][f["found"].ok], [r["rule"] for r in mine], Xp, Vp, minute, free)
        state["rules"] += [{"m": m, "h": h, "rule": r.rule, "status": "exam", "since": f["upto"], "found": f["upto"],
                            "train": [r.train, int(r.train_n)], "valid": [r.valid, int(r.valid_n)], "n_now": 0} for r in new]
        state["tried"] += f["tried"]
        if with_replay:
            f["replay"] = replay_lines(replay(Xp, Vp, y, minute, h, be))
        elif ((old or {}).get("fit") or {}).get((m, h), {}).get("replay"):
            f["replay"] = replay_lines(old["fit"][(m, h)]["replay"])
        fit[(m, h)] = f
        log(f"Доводы — {_m.MARKET_RU[m]} {h} мин: проверено {f['tried']}, подтвердилось {int(f['found'].ok.sum())}, "
            f"новых на экзамен {len(new)} ({time.time() - t0:.0f} с)")
    if not fit:
        raise RuntimeError("Доводы: мало данных в архиве свечей")
    state["runs"] += 1
    return {"version": 1, "trained_at": datetime.now(timezone.utc).isoformat(), "fit": fit,
            "rules": [r for r in state["rules"] if r["status"] in ("exam", "passed")]}


def run(candles_dir, out_dir, with_replay=False, log=print):
    """Файлы: <out_dir>/research/arguments.pkl (веса), arguments_state.json (заморозка и экзамены), arguments_report_*.md."""
    t0, rdir = time.time(), os.path.join(out_dir, "research")
    os.makedirs(rdir, exist_ok=True)
    state, old = load_state(rdir), load_model(out_dir)
    D, X, V = _s.build_data(candles_dir, log=log)
    model = train(D, X, V, state, old, with_replay or old is None, log)
    txt = report(model, state)
    _save(os.path.join(rdir, STATE_FILE), state, "w")
    _save(os.path.join(rdir, MODEL_FILE), model, "wb")
    with open(os.path.join(rdir, f"arguments_report_{datetime.now(timezone.utc):%Y%m%d_%H%M}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    log(f"Доводы готовы за {time.time() - t0:.0f} с")
    return model, txt
