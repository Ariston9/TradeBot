"""QUANT: условная вероятность (22.12, переработан 23.12). Не голосует BUY/SELL, а отвечает по истории: как часто сделка
выигрывала при таком же сочетании условий. Только отчёт, на сигналы не влияет. Запуск в Colab: ai_quant_exam().

Время каждого рынка делится на 10 блоков подряд (границы по целым часам, пауза между блоками 10 мин):
  ОБУЧЕНИЕ (0–4) — статистика; ПРОВЕРКА (5–6) — отбор и сила сжатия; КАЛИБРОВКА (7) — вероятности и порог уверенности;
  СЕЙФ (8–9) — только итог. Прогнозы на обучении, проверке и калибровке наружу не отдаются (NaN): они завышены.

  1. Перебор сочетаний: все пары и тройки методов, пары × режим, пары × актив. Отбор на ОБУЧЕНИИ с поправкой Бенджамини —
     Хохберга на все проверки рынка и экспирации, подтверждение на ПРОВЕРКЕ, затем устойчивость по времени, активам и
     режимам (СЕЙФ в ней не участвует).
  2. Контролёр: вероятность для сочетания знаков шести модулей, силы их перевеса и режима. Редкое сжимается к более общему.
  3. Walk-forward: на каждом шаге всё учится только на прошлом, прогноз — на следующий блок.
  4. Аудит вероятностей: обещанная точность против настоящей.
Погрешность — кластерная по часам (пары ходят вместе), p — по Стьюденту с числом часов; для сверки — bootstrap по часам и дням.
"""
import math
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import t as _student

try:
    from wog import ai_center as _c, method_intel as _m
except ImportError:
    import ai_center as _c
    import method_intel as _m

HORIZONS = _m.HORIZONS
N_BLOCKS = 10
TRAIN, VALID, CALIB, VAULT = (0, 1, 2, 3, 4), (5, 6), (7,), (8, 9)
WF_FROM = 4                 # walk-forward начинается с этого блока: раньше мало прошлого
MIN_N = 300                 # случаев сочетания на ОБУЧЕНИИ — меньше не проверяем
MIN_LATE = 100              # случаев на ПРОВЕРКЕ и СЕЙФЕ
MIN_PART = 30               # случаев в блоке, на активе, в режиме — меньше срез не судим
STABLE_SHARE = 0.75         # доля срезов, где перевес сохранил сторону
MAX_ONE = 0.5               # на один актив или режим — не больше половины случаев
TOP = 100                   # сколько лучших сочетаний показывать для сравнения с доказанными
PRIOR_K = (100.0, 1000.0, 10000.0)      # сила сжатия контролёра, выбирается по ПРОВЕРКЕ
BOOT = 1000


def time_blocks(t):
    """Номер блока времени 0…N_BLOCKS−1 для каждой строки; −1 — пауза перед границей. Границы — целые часы."""
    ns = np.asarray(t, "datetime64[ns]").astype(np.int64)
    hour = 3_600_000_000_000
    cut = np.unique(np.quantile(ns, np.arange(1, N_BLOCKS) / N_BLOCKS).astype(np.int64) // hour * hour)
    if len(cut) < N_BLOCKS - 1:
        raise RuntimeError("Слишком короткая история: блоки времени совпали")
    b = np.searchsorted(cut, ns, side="right")
    gap = np.searchsorted(cut, ns + _c.PURGE_MIN * 60_000_000_000, side="right") != b
    return np.where(gap, -1, b), cut


# ----------------------------- ПОГРЕШНОСТЬ ---------------------------------------------------------
# Для каждого сочетания копятся суммы по часам: s — сумма исходов ±1 за час, c — число случаев за час.
S_, Q_, X_, C_, N_, G_ = range(6)       # Σs, Σs², Σs·c, Σc², Σc, число часов со случаями


def acc_se(T, side=None):
    """T — (6, …) суммы. Точность в сторону side, кластерная погрешность и число часов.

    Остаток часа = s − μ·c, поэтому Σ остатков² = Q − 2μX + μ²C². Прежняя формула Q − S²/H верна, только если случаев
    в каждом часе поровну. G/(G−1) — поправка на малое число часов; погрешность не меньше, чем у независимых случаев."""
    n = np.maximum(T[N_], 1)
    mu = T[S_] / n
    side = np.where(T[S_] < 0, -1, 1) if side is None else side
    r2 = np.maximum(T[Q_] - 2 * mu * T[X_] + mu ** 2 * T[C_], 0)
    g = T[G_]
    se = 0.5 * np.sqrt(r2 * g / np.maximum(g - 1, 1)) / n
    return 0.5 + side * mu / 2, np.maximum(se, 0.5 / np.sqrt(n)), g


def p_above(acc, se, g, bar):
    """Односторонняя вероятность получить такую точность случайно, если настоящая равна планке."""
    return _student.sf((acc - bar) / se, np.maximum(g - 1, 1))


def boot_se(hit, block, n=BOOT, seed=0):
    """Погрешность точности перевыборкой целых блоков (часов или дней)."""
    b = np.unique(block, return_inverse=True)[1]
    c, s = np.bincount(b).astype(float), np.bincount(b, np.asarray(hit, float))
    w = np.random.default_rng(seed).multinomial(len(c), np.full(len(c), 1 / len(c)), size=n)
    return float(np.std((w @ s) / np.maximum(w @ c, 1)))


def error_audit(hit, hour):
    """Одна и та же точность, разные способы посчитать погрешность. hour — номер часа."""
    hit, n = np.asarray(hit, float), len(hit)
    p = hit.mean()

    def cluster(b):
        b = np.unique(b, return_inverse=True)[1]
        r, g = np.bincount(b, hit - p), int(b.max()) + 1
        return math.sqrt((r ** 2).sum() * g / max(g - 1, 1)) / n

    out = {"n": n, "acc": p, "независимые": math.sqrt(p * (1 - p) / n), "по часам": cluster(hour), "по 4 часа": cluster(hour // 4),
           "по дням": cluster(hour // 24), "bootstrap часы": boot_se(hit, hour), "bootstrap дни": boot_se(hit, hour // 24),
           "дней": len(np.unique(hour // 24))}
    worst = max(out["независимые"], out["по часам"])
    out["n_eff"] = p * (1 - p) / worst ** 2 if worst else float("nan")
    return out


# ----------------------------- ПЕРЕБОР СОЧЕТАНИЙ ---------------------------------------------------
KEY = ["kind", "a", "b", "c", "rb", "rc", "cell"]


def keys(M, groups=()):
    """Все сочетания в постоянном порядке: a, b, c — методы, rb, rc: +1 — за a, −1 — против a; cell — режим или актив."""
    i, j = np.triu_indices(M, 1)
    pair = lambda kind, cell: [pd.DataFrame({"kind": kind, "a": i, "b": i, "c": j, "rb": 1, "rc": r, "cell": cell}) for r in (1, -1)]
    out = pair("пара", -1)
    for kind, size in groups:
        for g in range(size):
            out += pair(kind, g)
    for a in range(M - 2):
        ii, jj = np.triu_indices(M - a - 1, 1)
        out += [pd.DataFrame({"kind": "тройка", "a": a, "b": ii + a + 1, "c": jj + a + 1, "rb": r1, "rc": r2, "cell": -1})
                for r1 in (1, -1) for r2 in (1, -1)]
    return pd.concat(out, ignore_index=True)


def _edges(hour):
    return np.r_[0, np.nonzero(np.diff(hour))[0] + 1, len(hour)]


def _add(T, s, c):
    for k, x in ((S_, s), (Q_, s * s), (X_, s * c), (C_, c * c), (N_, c), (G_, c > 0)):
        T[k] += x


def scan(V, y, hour, groups=()):
    """Суммы (6, число сочетаний) в порядке keys(). Сочетание симметрично: случай для SELL — зеркало случая для BUY."""
    o = np.argsort(hour, kind="stable")
    V, u, hour, M = V[o].astype("float32"), (2 * y[o] - 1).astype("float32"), hour[o], V.shape[1]
    iu, out = np.triu_indices(M, 1), []

    def pairs(V, u, hour):
        T = {r: np.zeros((6, M, M)) for r in (1, -1)}
        A = np.hstack([V > 0, V < 0]).astype("float32")
        e = _edges(hour) if len(hour) else []
        for i, j in zip(e[:-1], e[1:]):
            s, c = ((A[i:j] * u[i:j, None]).T @ A[i:j]).astype(float), (A[i:j].T @ A[i:j]).astype(float)
            _add(T[1], s[:M, :M] - s[M:, M:], c[:M, :M] + c[M:, M:])
            _add(T[-1], s[:M, M:] - s[M:, :M], c[:M, M:] + c[M:, :M])
        out.extend(T[r][:, iu[0], iu[1]] for r in (1, -1))

    pairs(V, u, hour)
    for codes, size in groups:
        codes = codes[o]
        for g in range(size):
            k = np.nonzero(codes == g)[0]
            pairs(V[k], u[k], hour[k])
    for a in range(M - 2):
        k, m = np.nonzero(V[:, a])[0], M - a - 1
        T = np.zeros((6, 2 * m, 2 * m))
        U = V[k, a + 1:] * V[k, a][:, None]
        A, w, e = np.hstack([U > 0, U < 0]).astype("float32"), u[k] * V[k, a], _edges(hour[k]) if len(k) else []
        for i, j in zip(e[:-1], e[1:]):
            _add(T, ((A[i:j] * w[i:j, None]).T @ A[i:j]).astype(float), (A[i:j].T @ A[i:j]).astype(float))
        ii, jj = np.triu_indices(m, 1)
        out.extend(T[:, ii + (0 if r1 > 0 else m), jj + (0 if r2 > 0 else m)] for r1 in (1, -1) for r2 in (1, -1))
    return np.concatenate(out, axis=1)


def scan_blocks(V, y, hour, blk, groups=()):
    """Суммы по каждому блоку времени: (N_BLOCKS, 6, сочетания). Любой период — сумма своих блоков."""
    return np.stack([scan(V[blk == b], y[blk == b], hour[blk == b], [(c[blk == b], n) for c, n in groups]) for b in range(N_BLOCKS)])


def fires(V, r, codes=None):
    """Направление сделки по сочетанию r для каждой строки (0 — сочетания нет)."""
    d = V[:, r.a].astype(int)
    if r.kind == "тройка":
        ok = (V[:, r.b] == r.rb * d) & (V[:, r.c] == r.rc * d)
    else:
        ok = V[:, r.c] == r.rc * d
        if r.cell >= 0:
            ok &= codes[r.kind] == r.cell
    return np.where((d != 0) & ok, d * int(r.side), 0)


def select(B, K, be):
    """Отбор на ОБУЧЕНИИ, подтверждение на ПРОВЕРКЕ. B — суммы по блокам. → (таблица, сводка)."""
    T = B[list(TRAIN)].sum(0)
    keep = np.nonzero(T[N_] >= MIN_N)[0]
    T, A = T[:, keep], K.iloc[keep].reset_index(drop=True)
    side = np.where(T[S_] < 0, -1, 1)
    acc, se, g = acc_se(T, side)
    A["row"], A["side"], A["n"], A["acc"], A["se"], A["z"] = keep, side, T[N_], acc, se, (acc - 0.5) / se
    A["proven"] = _m.bh(np.minimum(1, 2 * p_above(acc, se, g, 0.5)))        # ×2: сторона выбрана по этим же данным
    p = {}
    for part, nm in ((VALID, "valid"), (VAULT, "vault")):
        L = B[list(part)].sum(0)[:, keep]
        a, s, g = acc_se(L, side)
        few = L[N_] < MIN_LATE
        A[nm], A[nm + "_se"], A[nm + "_n"] = np.where(few, np.nan, a), s, L[N_]
        p[nm] = {bar: np.where(few, np.nan, p_above(a, s, g, bar)) for bar in (0.5, be)}
    A["confirmed"] = _m.bh(np.where(A.proven, p["valid"][0.5], np.nan))
    A["paying"] = _m.bh(np.where(A.proven & (A.acc > be), p["valid"][be], np.nan))
    A["vault_p"] = p["vault"][be]
    return A, {"tests": len(A), "proven": int(A.proven.sum()), "confirmed": int(A.confirmed.sum()), "paying": int(A.paying.sum())}


def _cut(hit, code, size):
    n, w = np.bincount(code, minlength=size), np.bincount(code, hit, size)
    return n, w / np.maximum(n, 1)


def stability(d, y, blk, ast, reg, sizes):
    """Держится ли перевес по времени, активам и режимам. d — направление сделок сочетания. СЕЙФ не участвует."""
    k = np.nonzero((d != 0) & (blk >= 0) & ~np.isin(blk, VAULT))[0]
    hit = ((d[k] > 0) == (y[k] == 1)).astype(float)
    out = {}
    n, p = _cut(hit, blk[k], N_BLOCKS)
    use = n >= MIN_PART
    late = np.isin(blk[k], VALID + CALIB)
    out["blocks"] = [float(x) if u else float("nan") for x, u in zip(p, use)][:VAULT[0]]
    out["time_share"] = float((p[use] > 0.5).mean()) if use.any() else 0.0
    out["fade"] = float(hit[late].mean() - hit[~late].mean()) if late.any() and (~late).any() else float("nan")
    out["time"] = bool(use.sum() >= 5 and out["time_share"] >= STABLE_SHARE and late.any() and hit[late].mean() > 0.5)
    for nm, code, size in (("asset", ast, sizes[0]), ("regime", reg, sizes[1])):
        n, p = _cut(hit, code[k], size)
        use = n >= MIN_PART
        rest = [(hit.sum() - n[i] * p[i]) / (len(hit) - n[i]) for i in np.nonzero(use)[0] if len(hit) > n[i]]
        out[nm + "_share"] = float((p[use] > 0.5).mean()) if use.any() else 0.0
        out[nm + "_top"] = float(n.max() / max(len(hit), 1))
        out[nm + "_without_best"] = float(min(rest)) if rest else float("nan")      # точность без самого удачного среза
        out[nm] = bool(use.sum() >= 2 and out[nm + "_share"] >= STABLE_SHARE and out[nm + "_top"] <= MAX_ONE
                       and out[nm + "_without_best"] > 0.5)
    return out


def together(rows, V, codes, sel):
    """Сделки набора сочетаний вместе: сторона большинства, 0 — нет ни одного или поровну."""
    d = np.zeros(int(sel.sum()), int)
    v, co = V[sel], {k: c[sel] for k, c in codes.items()}
    for r in rows.itertuples():
        d += fires(v, r, co)
    return np.sign(d)


def walk_forward_scan(B, K, V, y, hour, blk, codes, be):
    """На каждом шаге сочетания отбираются по прошлым блокам и торгуются в следующем. СЕЙФ не трогаем."""
    out = []
    for f in range(WF_FROM, VAULT[0]):
        T = B[:f].sum(0)
        keep = np.nonzero(T[N_] >= MIN_N)[0]
        side = np.where(T[S_][keep] < 0, -1, 1)
        acc, se, g = acc_se(T[:, keep], side)
        A = K.iloc[keep].assign(side=side, acc=acc, z=(acc - 0.5) / se, ok=_m.bh(np.minimum(1, 2 * p_above(acc, se, g, 0.5))))
        sel, row = blk == f, {"блок": f}
        for nm, X in (("доказанные", A[A.ok & (A.acc > be)]), ("лучшие", A[A.acc > be])):
            X = X.sort_values("z", ascending=False).head(TOP)
            d = together(X, V, codes, sel)
            k = d != 0
            row[nm] = (len(X), float(X.acc.mean()) if len(X) else float("nan"), *_m.acc_lo(((y[sel] == 1) == (d > 0))[k], hour[sel][k]))
        out.append(row)
    return out


# ----------------------------- МОДУЛИ: СИЛА И СОГЛАСИЕ ---------------------------------------------
def module_votes(V):
    """По каждой строке и модулю: buy, sell, active (сколько методов голосует), net = buy − sell, agree — доля большинства."""
    G = np.eye(len(_c.MOD_KEYS))[_m._MOD_OF]
    buy, sell = (V > 0) @ G, (V < 0) @ G
    act = buy + sell
    return {"buy": buy, "sell": sell, "active": act, "net": buy - sell, "agree": np.maximum(buy, sell) / np.maximum(act, 1)}


STRENGTH = ("1 метод", "перевес 1, есть спор", "перевес 2+, есть спор", "2+ метода, все согласны")


def strength_code(mv):
    """Сила мнения модуля: индекс STRENGTH или −1, если методы молчат либо голоса поровну."""
    act, net = mv["active"], np.abs(mv["net"])
    c = np.where(act == 1, 0, np.where(act == net, 3, np.where(net >= 2, 2, 1)))
    return np.where(net == 0, -1, c)


def strength_table(V, y, hour, blk):
    """Полезна ли сила согласия: точность каждого модуля по STRENGTH. Доказательство — ОБУЧЕНИЕ, подтверждение — ПРОВЕРКА."""
    mv = module_votes(V)
    code, rows = strength_code(mv), []
    for i, mk in enumerate(_c.MOD_KEYS):
        for s, nm in enumerate(STRENGTH):
            r = {"модуль": _c.MODULES[mk][0], "сила": nm}
            for part, col in ((TRAIN, "train"), (VALID, "valid"), (VAULT, "vault")):
                k = (code[:, i] == s) & np.isin(blk, part)
                if k.sum() < MIN_LATE:
                    r.update({col: float("nan"), col + "_se": float("nan"), col + "_n": int(k.sum())})
                    continue
                hit = (mv["net"][k, i] > 0) == (y[k] == 1)
                a, se, n = _m.cell_stats(hit, _m._hours_compact(hour[k]), np.zeros(len(hit), np.int64), 1)
                r.update({col: float(a[0]), col + "_se": float(se[0]), col + "_n": int(n[0])})
            rows.append(r)
    T = pd.DataFrame(rows)
    z = (T.train - 0.5) / T.train_se
    T["proven"] = _m.bh([_m._p2(x) if np.isfinite(x) else np.nan for x in z])
    T["confirmed"] = T.proven & (np.sign(z) * (T.valid - 0.5) > 1.645 * T.valid_se)
    return T


# ----------------------------- КОНТРОЛЁР -----------------------------------------------------------
def _cells(V, reg, tr):
    """Коды сочетаний от общего к частному и направление d: знаки модулей → + сила перевеса → + режим. Зеркало — тот же код."""
    mv = module_votes(V)
    S = np.sign(mv["net"]).astype(int)
    d = S[np.arange(len(S)), np.argmax(S != 0, axis=1)]             # знак первого голосующего модуля; 0 — все молчат
    code = ((S * d[:, None] + 1) @ (3 ** np.arange(S.shape[1]))).astype(np.int64)
    margin = np.abs(mv["net"].sum(1))                               # общий перевес голосов: 1 метод и 5 методов — разное
    q = np.unique(np.quantile(margin[tr], (1 / 3, 2 / 3)))
    strong = np.searchsorted(q, margin, side="left")
    nr = int(reg.max()) + 1
    return d, {"знаки": [code, code * nr + reg], "знаки и сила": [code, code * 3 + strong, (code * 3 + strong) * nr + reg]}


def _raw(d, levels, hit, tr, k):
    """Вероятность победы направления d по ОБУЧЕНИЮ; каждый уровень сжимается к предыдущему, первый — к 50%."""
    e = np.zeros(len(d))
    for code in levels:
        u, c = np.unique(code, return_inverse=True)
        n, s = np.bincount(c[tr], minlength=len(u)), np.bincount(c[tr], hit[tr], len(u))
        e = (s[c] + k * e) / (n[c] + k)
    return np.clip(0.5 + d * e, 0.01, 0.99)


def fit_checker(V, y, reg, tr, va, ca):
    """P(рост) для всех строк. ОБУЧЕНИЕ tr — статистика; ПРОВЕРКА va — вид и сила сжатия; КАЛИБРОВКА ca — множитель.
    Прогноз на tr, va, ca — внутренний, качество по нему не считать."""
    d, kinds = _cells(V, reg, tr)
    tr = tr & (d != 0)
    hit = np.where(d > 0, y, 1 - y) - 0.5
    best = (math.log(2), None, None, None)
    for kind, levels in kinds.items():
        for k in PRIOR_K:
            p = _raw(d, levels, hit, tr, k)
            ll = _c._logloss(p[va], y[va])
            if ll < best[0]:
                best = (ll, kind, k, p)
    info = {"kind": best[1], "k": best[2], "slope": 0.0}
    if best[3] is None:                                             # на ПРОВЕРКЕ хуже монетки — мнения нет
        return np.full(len(y), 0.5), info
    x = _c._logit(best[3])
    b = float(_m.fit_ridge(x[ca][:, None], y[ca], 10.0)[0])
    info["slope"] = min(max(b, 0.0), 1.5)
    return _c._sig(x * info["slope"]), info


def checker(V, y, reg, blk):
    """→ (p: P(рост) только на СЕЙФЕ, в остальных строках NaN; p_calib — то же на КАЛИБРОВКЕ, для порога; сведения)."""
    part = lambda bs: np.isin(blk, bs)
    p, info = fit_checker(V, y, reg, part(TRAIN), part(VALID), part(CALIB))
    return np.where(part(VAULT), p, np.nan), np.where(part(CALIB), p, np.nan), info


def walk_forward_checker(V, y, reg, blk):
    """Прогнозы блоков WF_FROM…7, каждый — по моделям только из прошлого; остальные строки NaN."""
    p, infos = np.full(len(y), np.nan), []
    for f in range(WF_FROM, VAULT[0]):
        q = (blk >= 0) & (blk <= f)
        tr, va, ca, te = (np.isin(blk[q], x) for x in (tuple(range(f - 2)), (f - 2,), (f - 1,), (f,)))
        pf, info = fit_checker(V[q], y[q], reg[q], tr, va, ca)
        p[np.nonzero(q)[0][te]] = pf[te]
        infos.append({"блок": f, **info})
    return p, infos


def calibration_audit(p, y, hour, bins=5):
    """Обещанная вероятность против настоящей. Строки с NaN не участвуют. slope 1 — вероятности честные, 0 — пустые."""
    k = np.nonzero(np.isfinite(p) & (np.abs(p - 0.5) > 1e-9))[0]
    out = {"n": len(k), "share": len(k) / max(int(np.isfinite(p).sum()), 1), "table": []}
    if len(k) < MIN_LATE:
        return out
    c, hit, hr = np.maximum(p[k], 1 - p[k]), (p[k] > 0.5) == (y[k] == 1), hour[k]
    edge = np.unique(np.quantile(c, np.arange(1, bins) / bins))
    b = np.searchsorted(edge, c, side="right")
    for i in np.unique(b):
        j = b == i
        a, se, n = _m.cell_stats(hit[j], _m._hours_compact(hr[j]), np.zeros(int(j.sum()), np.int64), 1)
        out["table"].append((float(c[j].mean()), float(a[0]), float(se[0]), int(n[0])))
    out["ece"] = sum(n * abs(q - a) for q, a, _, n in out["table"]) / len(k)
    x, yy = _c._logit(p[k]), y[k]
    s = float(_m.fit_ridge(x[:, None], yy, 1e-6)[0])
    q = _c._sig(x * s)
    g = np.bincount(_m._hours_compact(hr), x * (yy - q))
    out["slope"], out["slope_se"] = s, float(np.sqrt((g ** 2).sum()) / (x ** 2 * q * (1 - q)).sum())
    out["gain"] = math.log(2) - _c._logloss(p[k], yy)               # выигрыш логлосса у монетки
    out["brier"] = (float(((p[k] - yy) ** 2).mean()), 0.25)
    return out


# ----------------------------- ЭКЗАМЕН -------------------------------------------------------------
def examine(D, V, log=print, horizons=HORIZONS):
    out = {"bounds": {}, "fit": {}}
    regimes = sorted({str(x) for x in D.mregime})
    reg_all = pd.Categorical(D.mregime.astype(str), categories=regimes).codes.astype(np.int64)
    t_all, otc = D.t.to_numpy("datetime64[ns]"), D.otc.to_numpy()
    minute = t_all.astype("datetime64[m]").astype(np.int64)
    for m in (0, 1):
        mm = np.nonzero(otc == m)[0]
        if len(mm) < 5000:
            continue
        blk_m, cut = time_blocks(t_all[mm])
        out["bounds"][m] = [t_all[mm].min(), *cut.astype("datetime64[ns]"), t_all[mm].max()]
        assets = sorted(D.asset.iloc[mm].unique())
        ast_m = pd.Categorical(D.asset.iloc[mm], categories=assets).codes.astype(np.int64)
        be = _c.BREAKEVEN[m]
        K = keys(V.shape[1], [("пара × режим", len(regimes)), ("пара × актив", len(assets))])
        names = {"пара × режим": regimes, "пара × актив": assets}
        for h in horizons:
            t0 = time.time()
            y_all = D[f"y{h}"].to_numpy(float)[mm]
            k = np.nonzero((blk_m >= 0) & ~np.isnan(y_all) & (minute[mm] % h == 0))[0]     # исходы не перекрываются
            idx, y, blk, ast, reg = mm[k], y_all[k], blk_m[k], ast_m[k], reg_all[mm[k]]
            v, hour = V[idx], minute[idx] // 60
            sizes = (len(assets), len(regimes))
            B = scan_blocks(v, y, hour, blk, [(reg, sizes[1]), (ast, sizes[0])])
            codes = {"пара × режим": reg, "пара × актив": ast}
            A, s = select(B, K, be)
            vt = np.isin(blk, VAULT)
            best = A[A.acc > be].sort_values("z", ascending=False).head(TOP)
            look = pd.concat([A[A.confirmed], best]).drop_duplicates("row")
            st = {}
            for r in look.itertuples():
                x = stability(fires(v, r, codes), y, blk, ast, reg, sizes)
                need = {"пара × режим": ("time", "asset"), "пара × актив": ("time", "regime")}.get(r.kind, ("time", "asset", "regime"))
                x["stable"] = all(x[q] for q in need)
                st[r.row] = x
            A["stable"] = [bool(st[r]["stable"]) if r in st else False for r in A.row]
            final = A.paying & A.stable
            A["approved"] = False
            A.loc[final, "approved"] = _m.bh(A.vault_p[final].to_numpy())
            sets = {"подтверждённые": A[A.confirmed].sort_values("z", ascending=False).head(TOP), "лучшие": best,
                    "лучшие устойчивые": best[best.row.map(lambda r: st[r]["stable"]).astype(bool)] if len(best) else best}
            res = {"be": be, "A": A, "sum": {**s, "stable": int((A.confirmed & A.stable).sum()), "approved": int(A.approved.sum())},
                   "stab": st, "names": names, "sets": {}, "errors": None}
            for nm, X in sets.items():
                d = together(X, v, codes, vt)
                hit = ((y[vt] == 1) == (d > 0))[d != 0]
                res["sets"][nm] = (len(X), *(float(X[c].mean()) if len(X) else float("nan") for c in ("acc", "valid")),
                                   *_m.acc_lo(hit, hour[vt][d != 0]))
                if nm == "лучшие" and len(hit) >= MIN_LATE:
                    res["errors"] = error_audit(hit, hour[vt][d != 0])
            res["wf_scan"] = walk_forward_scan(B, K, v, y, hour, blk, codes, be)
            res["strength"] = strength_table(v, y, hour, blk)
            p, pc, info = checker(v, y, reg, blk)
            res["info"], res["calib"] = info, calibration_audit(p, y, hour)
            res["exam"] = _m._exam(D, idx, np.where(np.isfinite(p), p, np.where(np.isfinite(pc), pc, 0.5)), y, hour, m,
                                   np.isin(blk, CALIB), vt)
            wp, res["wf_info"] = walk_forward_checker(v, y, reg, blk)
            res["wf_calib"], res["wf_blocks"] = calibration_audit(wp, y, hour), []
            for f in range(WF_FROM, VAULT[0]):
                j = (blk == f) & np.isfinite(wp) & (np.abs(wp - 0.5) > 1e-9)
                res["wf_blocks"].append((f, *_m.acc_lo((wp[j] > 0.5) == (y[j] == 1), hour[j])))
            res["parts"] = [int(np.isin(blk, q).sum()) for q in (TRAIN, VALID, CALIB, VAULT)]
            out["fit"][(m, h)] = res
            log(f"{_m.MARKET_RU[m]} {h} мин: сочетаний {s['tests']}, доказано {s['proven']}, подтверждено {s['confirmed']}, "
                f"прошли всё {res['sum']['approved']} ({time.time() - t0:.0f} с)")
    if not out["fit"]:
        raise RuntimeError("Quant: мало данных в архиве свечей")
    return out


# ----------------------------- ОТЧЁТ ---------------------------------------------------------------
def describe(r, cell_names=None):
    nm = lambda i: _m._nm(int(i))
    t = nm(r.a) + "".join(f" + {nm(i)} {'за' if s > 0 else 'против'}" for i, s in
                          ([(r.b, r.rb), (r.c, r.rc)] if r.kind == "тройка" else [(r.c, r.rc)]))
    if r.cell >= 0 and cell_names:
        t += f" [{cell_names[r.kind][int(r.cell)]}]"
    return t + (" → по ходу" if r.side > 0 else " → против")


def _calib_line(c, name):
    if not c["table"]:
        return f"- {name}: мнения нет (вероятность 50% почти везде)"
    if c["table"][-1][0] < 0.505:                                   # обещает меньше 50,5% — проверять нечего
        return f"- {name}: мнения почти нет, самая уверенная пятая часть обещает {c['table'][-1][0] * 100:.1f}%, вышло {c['table'][-1][1] * 100:.1f}%"
    honest = "честные" if abs(c["slope"] - 1) < 1.96 * c["slope_se"] and c["slope"] > 1.96 * c["slope_se"] else \
        "пустые: связи с исходом не видно" if c["slope"] < 1.96 * c["slope_se"] else "завышены" if c["slope"] < 1 else "занижены"
    return (f"- {name}: вероятности {honest} (наклон {c['slope']:.2f} ± {1.96 * c['slope_se']:.2f}, нужен 1), средняя ошибка "
            f"{c['ece'] * 100:.1f} п.; обещано → вышло: "
            + ", ".join(f"{q * 100:.1f} → {a * 100:.1f} ± {1.96 * se * 100:.1f}% (n {n})" for q, a, se, n in c["table"]))


def report(out):
    pc = _m._pc
    start = lambda m, i: f"с {pd.Timestamp(out['bounds'][m][i]):%d.%m %H:%M}"      # блок называем по дате начала
    L = [f"# Quant: условные вероятности — {datetime.now(timezone.utc):%d.%m.%Y %H:%M} UTC", "",
         "На сигналы бота не влияет. Отбор — ОБУЧЕНИЕ, подтверждение и сжатие — ПРОВЕРКА, вероятности — КАЛИБРОВКА, итог — СЕЙФ.", ""]
    for m, b in out["bounds"].items():
        f = lambda i: f"{pd.Timestamp(b[i]):%d.%m %H:%M}"
        L.append(f"{_m.MARKET_RU[m]}: обучение с {f(0)}, проверка с {f(VALID[0])}, калибровка с {f(CALIB[0])}, "
                 f"сейф {f(VAULT[0])} — {f(-1)} UTC")
    for (m, h), r in out["fit"].items():
        s, be, e = r["sum"], r["be"], r["exam"]
        L += ["", f"## {_m.MARKET_RU[m]}, {h} мин — " + (f"✅ прошли всё: {s['approved']}" if s["approved"] else "❌ проверенных сочетаний нет"),
              f"- сочетаний {s['tests']}; доказано выше 50% {s['proven']}; подтверждено на ПРОВЕРКЕ {s['confirmed']}, из них устойчивы "
              f"{s['stable']}; выше безубытка {pc(be)} на ПРОВЕРКЕ {s['paying']}"]
        for x in r["A"][r["A"].approved].itertuples():
            L.append(f"  - {describe(x, r['names'])}: {pc(x.acc)} → {pc(x.valid)} → СЕЙФ {pc(x.vault)} (n {x.vault_n:.0f})")
        for nm, (k, a, v, acc, lo, n) in r["sets"].items():
            if k:
                L.append(f"- {nm} ({k}): обучение {pc(a)}, проверка {pc(v)}, СЕЙФ вместе {pc(acc)} (нижн. {pc(lo)}, n {n})")
        for nm in ("доказанные", "лучшие"):
            L.append(f"- walk-forward, {nm} по прошлому: " + ", ".join(
                f"{start(m, w['блок'])}: " + (f"{pc(w[nm][1])} → {pc(w[nm][2])} (n {w[nm][4]})" if w[nm][0] else "нет") for w in r["wf_scan"]))
        L.append(f"- контролёр: " + (f"{r['info']['kind']}, сжатие {r['info']['k']:.0f}, множитель {r['info']['slope']:.2f}; СЕЙФ {pc(e['all'][0])} "
                                      f"(нижн. {pc(e['all'][1])}, n {e['all'][2]})" if e["all"][2] else "не лучше монетки, ответ 50%")
                 + (f"; с порогом {pc(e['vault'][0])} (нижн. {pc(e['vault'][1])}, n {e['vault'][2]}) " + ("✅" if e["approved"] else "❌") if e["vault"] else ""))
        L.append("- контролёр walk-forward: " + ", ".join(f"{start(m, f)}: {pc(a)} (n {n})" if n else f"{start(m, f)}: нет мнения" for f, a, _, n in r["wf_blocks"]))
        L += [_calib_line(r["calib"], "аудит вероятностей, СЕЙФ"), _calib_line(r["wf_calib"], "аудит вероятностей, walk-forward")]
        T = r["strength"]
        ok = T[T.confirmed]
        L.append(f"- сила согласия модулей: доказано {int(T.proven.sum())} из {int(T.train.notna().sum())}, подтверждено {len(ok)}"
                 + "".join(f"; {x.модуль}, {x.сила}: {pc(x.train)} → {pc(x.valid)} → СЕЙФ {pc(x.vault)}" for x in ok.itertuples()))
        if r["errors"]:
            q = r["errors"]
            L.append("- погрешность «лучших» на СЕЙФЕ, п.: " + ", ".join(
                f"{k} {q[k] * 100:.2f}" for k in ("независимые", "по часам", "по 4 часа", "по дням", "bootstrap часы", "bootstrap дни"))
                + f"; случаев {q['n']}, независимых по часам около {q['n_eff']:.0f}, дней {q['дней']}")
    return "\n".join(L)


def run(candles_dir, out_dir, log=print):
    """Полный расчёт. Файлы в <out_dir>/research/: quant_report_*.md и quant_scores.csv (доказанные и лучшие сочетания)."""
    t0 = time.time()
    D, V = _m.build_method_data(candles_dir, log=log)
    out = examine(D, V, log=log)
    txt, rows = report(out), []
    for (m, h), r in out["fit"].items():
        X = r["A"][r["A"].proven | r["A"].row.isin(list(r["stab"]))]
        rows.append(X.assign(рынок=_m.MARKET_RU[m], мин=h, сочетание=[describe(x, r["names"]) for x in X.itertuples()],
                             **{q: [r["stab"].get(i, {}).get(q) for i in X.row] for q in
                                ("time_share", "fade", "asset_share", "asset_top", "regime_share", "regime_top")}))
    rdir = os.path.join(out_dir, "research")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, f"quant_report_{datetime.now(timezone.utc):%Y%m%d_%H%M}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    pd.concat(rows).drop(columns=["row"]).to_csv(os.path.join(rdir, "quant_scores.csv"), index=False, encoding="utf-8-sig")
    log(f"Quant готов за {time.time() - t0:.0f} с: {rdir}")
    return out, txt
