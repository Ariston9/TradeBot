"""ОЦЕНКА МЕТОДОВ AI-центра (22.12, доработана 23.12): каждый метод оценивается отдельно, центр складывает проверенные оценки, а не голоса.
Только расчёт и отчёт: на сигналы бота не влияет, модель центра не меняет. Запуск в Colab: ai_methods_train().

Уровень 1 — метод. Точность голоса (доля верных среди случаев, когда метод голосовал) на 1/2/3/5 мин: общая, по режимам,
  по активам. Инверсия отдельно не считается: её точность = 100% − точность метода; отрицательная оценка и есть переворот.
Уровень 2 — модуль. Оценка модуля = сумма (голос × оценка метода с учётом режима и актива); шесть оценок объединяет
  логистическая модель. Метод без доказанной пользы получает вес около нуля и не разбавляет сильный.

Защита от самообмана:
  • REAL и OTC — разные модели, данные не смешиваются;
  • оценки методов, дубли и веса — по ОБУЧЕНИЮ; сила регуляризации и порог уверенности — по ПРОВЕРКЕ; точность — по СЕЙФУ;
  • веса модулей учатся на второй половине ОБУЧЕНИЯ по оценкам методов из первой половины: иначе модель верит везению;
  • исходы не перекрываются (на h мин берётся каждая h-я минута), а погрешность считается по часам: пары ходят вместе,
    поэтому 40 пар в одну минуту — не 40 независимых случаев;
  • оценка сжимается к общей тем сильнее, чем меньше разброс между методами (режимами, активами) отличается от случайного;
  • поправка режима или актива — разница двух точностей, и сжимается она по погрешности самой разницы;
  • проверок сотни, поэтому «доказан» (ОБУЧЕНИЕ) и «подтверждён» (ПРОВЕРКА) — только после поправки Бенджамини — Хохберга;
  • «устойчив» — метод держит сторону в большинстве периодов; walk-forward: всё учится на прошлом, прогноз — на следующий период;
  • порогов уверенности мало, и нижняя граница на ПРОВЕРКЕ берётся с поправкой на их число.
"""
import glob
import math
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm as _norm, t as _student

try:
    from wog import ai_center as _c, indicators as _ind
except ImportError:
    import ai_center as _c
    import indicators as _ind

HORIZONS = (1, 2, 3, 5)
DUP_CORR = 0.80             # |корреляция голосов| не ниже — дубль: в сумме остаётся один метод группы
FDR = 0.05                  # доля ложных находок среди «доказанных» методов
MIN_VOTES = 200             # голосов метода на ОБУЧЕНИИ — меньше не оцениваем
MIN_CELL = 50               # голосов в режиме / на активе — меньше поправки нет
RIDGE = (1.0, 10.0, 100.0, 1000.0)
THR_Q = (0.0, 0.5, 0.8, 0.95)         # пороги уверенности (квантили на ПРОВЕРКЕ): сетка задана заранее и не расширяется
THR_Z = float(_norm.isf(0.025 / len(THR_Q)))    # нижняя граница 95% с поправкой на число порогов
WF_BLOCKS, WF_FROM = 8, 4   # периодов до СЕЙФА; walk-forward начинается с этого периода
MIN_PART = 30               # голосов метода в периоде — меньше период не судим
STABLE_SHARE = 0.75         # доля периодов, где метод держит сторону
MIN_CORR = 1000             # свечей в режиме или на активе для корреляции голосов
MIN_AUDIT = 100
MIN_DAYS = 10               # дней меньше — перевыборка по дням ненадёжна
BOOT = 1000
MODEL_FILE = "method_model.pkl"
METHODS = [(mk, name) for mk, (_, mm) in _c.MODULES.items() for name in mm]
MARKET_RU = {0: "реальные", 1: "OTC"}


# ----------------------------- ДАННЫЕ --------------------------------------------------------------
def build_method_data(candles_dir, log=print, min_rows=None):
    """→ (D: t, asset, otc, mregime, y1/y2/y3/y5; V: голоса методов int8, столбцы — METHODS). Признаки те же, что у центра."""
    from wog_ai import research as rs
    from wog_ai.ai_engine import stitch
    from wog_ai.feature_engineering import make_labels
    min_rows = _c.CENTER_MIN_ROWS if min_rows is None else min_rows
    frames, votes = [], []
    for f in sorted(glob.glob(os.path.join(candles_dir, "*_60.csv"))):
        c = pd.read_csv(f, parse_dates=["datetime"], date_format="ISO8601").drop_duplicates("datetime", keep="last")
        c = c.set_index("datetime").sort_index()[["open", "high", "low", "close"]].astype(float)
        if len(c) < min_rows:
            continue
        c, _ = stitch(c)
        F = rs.build_features(c, levels=False).iloc[300:]
        if F.empty:
            continue
        Y = make_labels(c, horizons=list(HORIZONS), entry="next_open").reindex(F.index)
        mv = _c.module_votes(F, invert=set())
        votes.append(np.column_stack([mv[mk][n] for mk, n in METHODS]).astype(np.int8))
        out = pd.DataFrame({"t": F.index, "mregime": F["mregime"].astype(object).to_numpy()})
        for h in HORIZONS:
            out[f"y{h}"] = Y[f"y{h}"].to_numpy("float32")
        out["asset"] = os.path.basename(f)[:-7]
        out["otc"] = int(f.endswith("_otc_60.csv"))
        frames.append(out)
    if not frames:
        raise RuntimeError("В архиве нет пар с достаточной историей")
    D = pd.concat(frames, ignore_index=True)
    log(f"Оценка методов — данные: {D.asset.nunique()} инструментов, {len(D)} свечей, {len(METHODS)} методов")
    return D, np.vstack(votes)


# ----------------------------- СТАТИСТИКА ----------------------------------------------------------
def _hours(t):
    return pd.factorize(np.asarray(t, "datetime64[ns]").astype("datetime64[h]"))[0]


def cell_stats(hit, hour, cell, n_cell):
    """Доля верных, погрешность с группировкой по часам и число случаев для каждой ячейки (режим, актив или одна общая)."""
    hit = np.asarray(hit, float)
    n = np.bincount(cell, minlength=n_cell).astype(float)
    p = np.bincount(cell, hit, n_cell) / np.maximum(n, 1)
    r, g = _by_hour(hit - p[cell], hour, cell, n_cell)
    se = np.sqrt((r ** 2).sum(1) * _few(g)) / np.maximum(n, 1)
    se = np.maximum(se, 0.5 / np.sqrt(np.maximum(n, 1)))        # не меньше, чем у независимых случаев
    return p, np.where(g < 2, 0.5, se), n                       # все случаи в одном часе — это одно наблюдение


def _by_hour(x, hour, cell, n_cell):
    """Суммы x по часам в каждой ячейке (ячейка × час) и число часов со случаями."""
    nh = int(hour.max()) + 1 if len(hour) else 1
    k = cell.astype(np.int64) * nh + hour
    c = np.bincount(k, minlength=n_cell * nh).reshape(n_cell, nh)
    return np.bincount(k, x, n_cell * nh).reshape(n_cell, nh), (c > 0).sum(1)


def _few(g):
    return g / np.maximum(g - 1, 1)                             # поправка на малое число часов


def contrast(hit, hour, cell, n_cell):
    """Точность в ячейке минус общая точность метода и погрешность самой разницы (с группировкой по часам).

    Ячейка входит в общую точность, поэтому две оценки связаны. Вклад случая в разницу: (ошибка в ячейке)/n_ячейки −
    (ошибка от общей)/n; вклады одного часа складываются до возведения в квадрат — ковариация учтена сама собой."""
    hit = np.asarray(hit, float)
    n, N = np.bincount(cell, minlength=n_cell).astype(float), max(len(hit), 1)
    p, mean = np.bincount(cell, hit, n_cell) / np.maximum(n, 1), hit.mean() if len(hit) else 0.5
    r, g = _by_hour(hit - p[cell], hour, cell, n_cell)
    r = r / np.maximum(n, 1)[:, None] - np.bincount(hour, hit - mean, r.shape[1]) / N
    se = np.sqrt((r ** 2).sum(1) * _few(g))
    se = np.maximum(se, 0.5 * np.sqrt(np.maximum(1 / np.maximum(n, 1) - 1 / N, 0)))
    return p - mean, np.where(g < 2, 0.5, se), n


def shrink_contrast(c):
    """Поправки режимов или активов: c — (разница, погрешность, доля случаев метода в ячейке).

    Ячейка с долей f сама тянет общую точность к себе, и разница занижена в (1 − f) раз. Поэтому сравниваются отличия от остальных
    случаев метода, разница / (1 − f), а после сжатия масштаб возвращается. f = 1: сравнивать не с чем, поправки нет."""
    rest = 1 - c[..., 2]
    rest = np.where(rest > 1e-9, rest, np.nan)
    return np.nan_to_num(shrink((c[..., 0] / rest).ravel(), (c[..., 1] / rest).ravel()).reshape(rest.shape) * rest)


def p_one(d, se, g):
    """Односторонняя вероятность увидеть перевес d случайно; g — число часов."""
    return _student.sf(np.asarray(d) / se, np.maximum(np.asarray(g) - 1, 1))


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


def acc_lo(hit, hour, z=1.96):
    """Точность, нижняя граница 95% (Уилсон по эффективному числу случаев) и n."""
    n = len(hit)
    if not n:
        return float("nan"), float("nan"), 0
    p, se, _ = cell_stats(hit, _hours_compact(hour), np.zeros(n, np.int64), 1)
    n_eff = 0.25 / se[0] ** 2
    return float(p[0]), float(_ind.wilson_lo(p[0] * n_eff, n_eff, z)), n


def _hours_compact(hour):
    return np.unique(hour, return_inverse=True)[1]


def shrink(d, se):
    """Эмпирический Байес: оценка × τ²/(τ² + se²). τ² — разброс оценок сверх случайного; нет его — всё сжимается в ноль."""
    ok = np.isfinite(d) & np.isfinite(se)
    out = np.zeros(len(d))
    if ok.sum() < 2:
        return out
    w = 1 / se[ok] ** 2
    tau2 = max(0.0, float((w * (d[ok] ** 2 - se[ok] ** 2)).sum() / w.sum()))
    out[ok] = d[ok] * tau2 / (tau2 + se[ok] ** 2)
    return out


def bh(p, q=FDR):
    """Бенджамини — Хохберг: какие проверки остаются значимыми с поправкой на их число (NaN — не проверялось)."""
    p = np.asarray(p, float)
    ok = np.nonzero(np.isfinite(p))[0]
    out = np.zeros(len(p), bool)
    if len(ok):
        o = ok[np.argsort(p[ok])]
        good = np.nonzero(p[o] <= q * np.arange(1, len(o) + 1) / len(o))[0]
        if len(good):
            out[o[: good[-1] + 1]] = True
    return out


def _p2(z):
    return math.erfc(abs(z) / math.sqrt(2))


# ----------------------------- УРОВЕНЬ 1: МЕТОДЫ ---------------------------------------------------
def fit_methods(V, y, hour, reg, ast, n_reg, n_ast):
    """Оценки методов в логарифме шансов: g — общая, r — поправка режима, a — поправка актива; плюс сырые точности."""
    M = V.shape[1]
    hour = _hours_compact(hour)
    acc, se, n, hrs = np.full(M, np.nan), np.full(M, np.nan), np.zeros(M), np.zeros(M)
    ra, rs_, rn = (np.full((M, n_reg), np.nan) for _ in range(3))
    aa, as_, an = (np.full((M, n_ast), np.nan) for _ in range(3))
    rd, ad = (np.full((M, k, 3), np.nan) for k in (n_reg, n_ast))       # разница с общей точностью, её погрешность, доля случаев
    for i in range(M):
        k = np.nonzero(V[:, i])[0]
        n[i] = len(k)
        if len(k) < MIN_VOTES:
            continue
        hit = (V[k, i] > 0) == (y[k] == 1)
        p_, s_, _ = cell_stats(hit, hour[k], np.zeros(len(k), np.int64), 1)
        acc[i], se[i], hrs[i] = p_[0], s_[0], len(np.unique(hour[k]))
        for cell, nc, A, S, N, C in ((reg, n_reg, ra, rs_, rn, rd), (ast, n_ast, aa, as_, an, ad)):
            p_, s_, n_ = cell_stats(hit, hour[k], cell[k], nc)
            few = n_ < MIN_CELL
            A[i], S[i], N[i] = np.where(few, np.nan, p_), np.where(few, np.nan, s_), n_
            d_, ds, _ = contrast(hit, hour[k], cell[k], nc)
            C[i] = np.where(few[:, None], np.nan, np.column_stack([d_, ds, n_ / len(k)]))
    g = shrink(acc - 0.5, se)
    r, a = shrink_contrast(rd), shrink_contrast(ad)
    return {"g": 4 * g, "r": 4 * r, "a": 4 * a, "acc": acc, "se": se, "n": n, "hours": hrs,      # 4 — доля → логарифм шансов у 50%
            "reg_acc": ra, "reg_se": rs_, "reg_n": rn, "ast_acc": aa, "ast_se": as_, "ast_n": an, "reg_d": rd, "ast_d": ad}


def vote_corr(V):
    X = V.astype("float32")
    X = X - X.mean(0)
    s = np.sqrt((X ** 2).mean(0))
    s[s == 0] = np.inf
    return (X.T @ X) / len(X) / np.outer(s, s)


def duplicates(R, fit):
    """Группы дублей по корреляции голосов; из группы остаётся метод с самой надёжной оценкой. → (оставить, группы)."""
    M = len(R)
    z = np.nan_to_num(np.abs(fit["acc"] - 0.5) / fit["se"])
    keep, groups = np.ones(M, bool), []
    for i in np.argsort(-z, kind="stable"):
        if not keep[i]:
            continue
        dup = [j for j in range(M) if j != i and keep[j] and abs(R[i, j]) >= DUP_CORR and z[j] <= z[i]]
        if dup:
            keep[dup] = False
            groups.append((int(i), [int(j) for j in dup]))
    return keep, groups


def dup_stability(V, reg, ast, regimes, assets):
    """Насколько постоянны дубли: корреляция голосов общая, по режимам и по активам. Только отчёт, на исключение не влияет.
    → пары, где корреляция хоть где-то не ниже DUP_CORR: (i, j, общая, мин., макс. по срезам, срезов, из них дубль, где макс.)."""
    R, cells = vote_corr(V), []
    for kind, code, names in (("режим", reg, regimes), ("актив", ast, assets)):
        for g, nm in enumerate(names):
            k = code == g
            if k.sum() < MIN_CORR:
                continue
            few = (V[k] != 0).sum(0) < MIN_CELL                 # редкий метод: корреляция по нескольким голосам случайна
            r = vote_corr(V[k])
            r[few], r[:, few] = np.nan, np.nan
            cells.append((f"{kind} {nm}", r))
    if not cells:
        return []
    C, out = np.stack([r for _, r in cells]), []
    for i, j in zip(*np.triu_indices(len(R), 1)):
        x = np.abs(C[:, i, j])
        ok = np.isfinite(x)
        top = x[ok].max() if ok.any() else 0.0
        if max(top, abs(R[i, j])) >= DUP_CORR:
            out.append((int(i), int(j), float(R[i, j]), float(x[ok].min()) if ok.any() else float("nan"), float(top), int(ok.sum()),
                        int((x[ok] >= DUP_CORR).sum()), cells[int(np.nanargmax(np.where(ok, x, -1)))][0] if ok.any() else "—"))
    return sorted(out, key=lambda x: -max(abs(x[2]), x[4]))


# ----------------------------- УРОВЕНЬ 2: МОДУЛИ ---------------------------------------------------
_MOD_OF = np.array([_c.MOD_KEYS.index(mk) for mk, _ in METHODS])


def module_evidence(V, fit, keep, reg, ast):
    """Оценка модуля = Σ голос × (общая оценка метода + поправка режима + поправка актива)."""
    S = np.zeros((len(V), len(_c.MOD_KEYS)))
    for i in np.nonzero(keep)[0]:
        w = fit["g"][i] + fit["r"][i][reg] + fit["a"][i][ast]
        S[:, _MOD_OF[i]] += V[:, i] * w
    return S


def fit_ridge(X, y, lam, iters=30):
    """Логистическая модель без свободного члена: без сдвига в BUY или SELL. Штраф тянет веса к нулю (= 50%)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = _c._sig(X @ b)
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p) - lam * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


# ----------------------------- ОБУЧЕНИЕ И ЭКЗАМЕН --------------------------------------------------
def _exam(D, idx, p, y, hour, m, va, vt):
    """Порог уверенности — по ПРОВЕРКЕ (нижняя граница с поправкой на число порогов), точность — по СЕЙФУ. Подряд идущие решения одной пары — одна сделка."""
    be = _c.BREAKEVEN[m]
    d, conf = np.where(p >= 0.5, 1, -1), np.abs(p - 0.5)
    hit = (y == 1) == (d > 0)
    A, T = D.asset.to_numpy()[idx], D.t.to_numpy("datetime64[ns]")[idx]
    says = vt & (conf > 0)                                    # ровно 50% — нет мнения, а не BUY
    acc, lo, n = acc_lo(hit[says], hour[says])
    res = {"all": (acc, lo, n), "be": be, "thr": None, "valid": None, "vault": None, "keep": None, "approved": False}
    if not (conf[va] > 0).any():
        return res
    best = None
    for q in THR_Q:
        thr = float(np.quantile(conf[va], q))
        sel = _c.thin(A, T, d, va & (conf >= thr) & (conf > 0))
        a_, l_, n_ = acc_lo(hit[sel], hour[sel], THR_Z)
        if n_ >= _c.MIN_N_THR and (best is None or l_ > best[2]):
            best = (thr, a_, l_, n_)
    if best is None:
        return res
    res["valid"] = best[1:]
    if best[2] <= be:
        return res                                            # СЕЙФ для непрошедшего порога не смотрим
    sel = _c.thin(A, T, d, vt & (conf >= best[0]) & (conf > 0))
    res["thr"], res["vault"] = best[0], acc_lo(hit[sel], hour[sel])
    res["keep"] = float((conf[vt] >= best[0]).mean())
    res["approved"] = bool(res["vault"][2] >= _c.MIN_N_VAULT and res["vault"][1] > be)
    return res


def _baseline(V, y, reg, regimes, tr, va):
    """Нынешний способ для сравнения: модуль = среднее голосов методов, затем та же модель, что у центра."""
    S = np.column_stack([V[:, _MOD_OF == k].mean(1) for k in range(len(_c.MOD_KEYS))])
    names, zero = np.array(regimes, object)[reg], np.zeros(len(V))
    X, Xm = _c.design(S, names, zero, regimes), _c.design(-S, names, zero, regimes)
    best = None
    for C in _c.C_GRID:
        w, b = _c._fit_lr(*_c.mirror_xy(X[tr], y[tr], Xm[tr]), C)
        p = _c._sig(X @ w + b)
        ll = _c._logloss(p[va], y[va])
        if best is None or ll < best[0]:
            best = (ll, p)
    return best[1]


def calibration_audit(p, y, hour, bins=5):
    """Обещанная вероятность против настоящей. Строки с NaN не участвуют. slope 1 — вероятности честные, 0 — пустые."""
    k = np.nonzero(np.isfinite(p) & (np.abs(p - 0.5) > 1e-9))[0]
    out = {"n": len(k), "share": len(k) / max(int(np.isfinite(p).sum()), 1), "table": []}
    if len(k) < MIN_AUDIT:
        return out
    c, hit, hr = np.maximum(p[k], 1 - p[k]), (p[k] > 0.5) == (y[k] == 1), hour[k]
    edge = np.unique(np.quantile(c, np.arange(1, bins) / bins))
    b = np.searchsorted(edge, c, side="right")
    for i in np.unique(b):
        j = b == i
        a, se, n = cell_stats(hit[j], _hours_compact(hr[j]), np.zeros(int(j.sum()), np.int64), 1)
        out["table"].append((float(c[j].mean()), float(a[0]), float(se[0]), int(n[0])))
    out["ece"] = sum(n * abs(q - a) for q, a, _, n in out["table"]) / len(k)
    x, yy = _c._logit(p[k]), y[k]
    s = float(fit_ridge(x[:, None], yy, 1e-6)[0])
    q = _c._sig(x * s)
    g = np.bincount(_hours_compact(hr), x * (yy - q))
    out["slope"], out["slope_se"] = s, float(np.sqrt((g ** 2).sum()) / (x ** 2 * q * (1 - q)).sum())
    out["gain"] = math.log(2) - _c._logloss(p[k], yy)               # выигрыш логлосса у монетки
    out["brier"] = (float(((p[k] - yy) ** 2).mean()), 0.25)
    return out


def bias(p, y, hour, parts, zero):
    """Есть ли смещение исходов вверх или вниз: доля роста и погрешность по частям; отдельно — где модули молчат (СЕЙФ)."""
    out = {}
    for nm, k in list(parts.items()) + [("нет мнения, СЕЙФ", parts["СЕЙФ"] & zero)]:
        n = int(k.sum())
        if n < MIN_AUDIT:
            out[nm] = (float("nan"), float("nan"), n)
            continue
        up, se, _ = cell_stats(y[k], _hours_compact(hour[k]), np.zeros(n, np.int64), 1)
        out[nm] = (float(up[0]), float(se[0]), n)
    a, b = ((out[k][0] - 0.5) / out[k][1] for k in ("ОБУЧЕНИЕ", "ПРОВЕРКА"))
    say = parts["СЕЙФ"] & (np.abs(p - 0.5) > 1e-9)
    out["says"] = (float((p[say] > 0.5).mean()) if say.any() else float("nan"), 0.0, int(say.sum()))      # перекос ответов самой системы
    out["steady"] = bool(min(abs(a), abs(b)) > 1.96 and a * b > 0)      # свободный член нужен, только если смещение постоянно
    return out


def fit_system(V, y, hour, reg, ast, minute, size, tr, va):
    """Методы, дубли и веса модулей по tr, регуляризация по va. → (P(рост) для всех строк, сведения)."""
    mid = np.median(minute[tr])
    first, second = tr & (minute < mid - _c.PURGE_MIN), tr & (minute >= mid)
    fit_on = lambda k: fit_methods(V[k], y[k], hour[k], reg[k], ast[k], *size)
    half = fit_on(first)
    keep1, _ = duplicates(vote_corr(V[first]), half)
    S2 = module_evidence(V[second], half, keep1, reg[second], ast[second])
    fit, R = fit_on(tr), vote_corr(V[tr])
    keep, groups = duplicates(R, fit)
    S = module_evidence(V, fit, keep, reg, ast)
    sd = S2.std(0)
    used = sd > 1e-9
    sd = np.where(used, sd, 1.0)
    best = (_c._logloss(np.full(int(va.sum()), 0.5), y[va]), None, np.zeros(S.shape[1]))   # монетка — тоже кандидат
    if used.any():
        for lam in RIDGE:
            b = fit_ridge(S2 / sd * used, y[second], lam)
            ll = _c._logloss(_c._sig(S[va] / sd * used @ b), y[va])
            if ll < best[0]:
                best = (ll, lam, b)
    p = _c._sig(S / sd * used @ best[2])
    return p, {"fit": fit, "keep": keep, "groups": groups, "corr": R, "lam": best[1], "w": (best[2] * used / sd).tolist(),
               "zero": ~(np.abs(S) > 1e-9).any(1)}


def periods(t, n=WF_BLOCKS):
    """Номер периода 0…n−1 (поровну свечей, границы — целые часы), −1 — пауза перед границей; и начала периодов."""
    ns, hour = np.asarray(t, "datetime64[ns]").astype(np.int64), 3_600_000_000_000
    cut = np.quantile(ns, np.arange(1, n) / n).astype(np.int64) // hour * hour
    b = np.searchsorted(cut, ns, side="right")
    gap = np.searchsorted(cut, ns + _c.PURGE_MIN * 60_000_000_000, side="right") != b
    return np.where(gap, -1, b), [str(np.datetime64(int(x), "ns"))[:16] for x in np.r_[ns.min(), cut]]


def method_periods(V, y, hour, blk):
    """Каждый метод по периодам. acc — точность в периоде; share — доля периодов на стороне общей точности;
    next_* — сторона (метод или его инверсия) выбрана только по прошлому, точность — в следующем периоде."""
    M = V.shape[1]
    acc, n = np.full((M, WF_BLOCKS), np.nan), np.zeros((M, WF_BLOCKS))
    share, stable, nxt = np.full(M, np.nan), np.zeros(M, bool), np.full((M, 3), np.nan)
    for i in range(M):
        k = np.nonzero((V[:, i] != 0) & (blk >= 0))[0]
        hit, b = ((V[k, i] > 0) == (y[k] == 1)).astype(float), blk[k]
        n[i] = np.bincount(b, minlength=WF_BLOCKS)
        w = np.bincount(b, hit, WF_BLOCKS)
        acc[i] = np.where(n[i] >= MIN_PART, w / np.maximum(n[i], 1), np.nan)
        use = np.isfinite(acc[i])
        if len(k) < MIN_VOTES or use.sum() < WF_BLOCKS // 2 + 1:
            continue
        side = 1 if hit.mean() >= 0.5 else -1
        share[i] = float((side * (acc[i][use] - 0.5) > 0).mean())
        stable[i] = share[i] >= STABLE_SHARE
        past_w, past_n = np.cumsum(w) - w, np.cumsum(n[i]) - n[i]
        s = np.where(past_w >= past_n / 2, 1, -1)                      # сторона для периода f — по периодам до f
        late = b >= WF_FROM
        if late.sum() >= MIN_AUDIT:
            h = np.where(s[b[late]] > 0, hit[late], 1 - hit[late])
            nxt[i] = acc_lo(h, hour[k][late])
    return {"acc": acc, "n": n, "share": share, "stable": stable, "next": nxt}


def walk_forward(V, y, hour, reg, ast, minute, size, blk):
    """Вся система на каждом шаге учится на прошлых периодах и отвечает за следующий. → прогнозы и точность по периодам."""
    p, rows = np.full(len(y), np.nan), []
    for f in range(WF_FROM, WF_BLOCKS):
        q = np.nonzero((blk >= 0) & (blk <= f))[0]
        b = blk[q]
        pf, info = fit_system(V[q], y[q], hour[q], reg[q], ast[q], minute[q], size, b < f - 1, b == f - 1)
        te = b == f
        p[q[te]] = pf[te]
        k = q[te][np.abs(pf[te] - 0.5) > 1e-9]
        rows.append((f, info["lam"] is not None, *acc_lo((p[k] > 0.5) == (y[k] == 1), hour[k])))
    return p, rows


def train(D, V, log=print):
    """→ модель: по каждому рынку и экспирации — оценки методов, дубли, веса модулей, экзамен, устойчивость и сравнение с
    нынешним способом."""
    seg, bounds = _c.split_parts(D)
    regimes = sorted({str(x) for x in D.mregime})
    reg_all = pd.Categorical(D.mregime.astype(str), categories=regimes).codes.astype(np.int64)
    minute = D.t.to_numpy("datetime64[m]").astype(np.int64)
    model = {"version": 2, "trained_at": datetime.now(timezone.utc).isoformat(), "methods": METHODS, "regimes": regimes,
             "bounds": {m: [str(x) for x in b] for m, b in bounds.items()}, "assets": {}, "fit": {}, "dups": {}, "periods": {}}
    for m in sorted(bounds):
        assets = sorted(D.asset[D.otc == m].unique())
        model["assets"][m] = assets
        ast_all = pd.Categorical(D.asset, categories=assets).codes.astype(np.int64)
        early = np.nonzero((D.otc.to_numpy() == m) & ((seg == 0) | (seg == 1)))[0]     # периоды — до СЕЙФА
        blk_all = np.full(len(D), -1)
        blk_all[early], model["periods"][m] = periods(D.t.to_numpy()[early])
        k = (D.otc.to_numpy() == m) & (seg == 0)
        model["dups"][m] = dup_stability(V[k], reg_all[k], ast_all[k], regimes, assets)
        for h in HORIZONS:
            t0 = time.time()
            y_all = D[f"y{h}"].to_numpy(float)
            idx = np.nonzero((D.otc.to_numpy() == m) & (seg >= 0) & ~np.isnan(y_all) & (minute % h == 0))[0]
            sg, y, reg, ast, Vh, mn = seg[idx], y_all[idx], reg_all[idx], ast_all[idx], V[idx], minute[idx]
            hour, blk = _hours(D.t.to_numpy()[idx]), blk_all[idx]
            tr, va, vt = sg == 0, sg == 1, sg == 2
            if tr.sum() < 1000 or va.sum() < 500 or vt.sum() < 300:
                log(f"{MARKET_RU[m]} {h} мин: мало данных")
                continue
            size = (len(regimes), len(assets))
            p, res = fit_system(Vh, y, hour, reg, ast, mn, size, tr, va)
            fit, zero = res["fit"], res.pop("zero")
            p0 = _baseline(Vh, y, reg, regimes, tr, va)
            z = (fit["acc"] - 0.5) / fit["se"]
            chk = fit_methods(Vh[va], y[va], hour[va], reg[va], ast[va], *size)     # подтверждается ли метод на ПРОВЕРКЕ (СЕЙФ не показываем)
            res.update({"p_method": 2 * p_one(np.abs(fit["acc"] - 0.5), fit["se"], fit["hours"]),
                        "valid_acc": chk["acc"], "valid_se": chk["se"], "valid_n": chk["n"],
                        "p_valid": p_one(np.sign(z) * (chk["acc"] - 0.5), chk["se"], chk["hours"]),
                        "ll": (_c._logloss(p[vt], y[vt]), _c._logloss(p0[vt], y[vt])),
                        "new": _exam(D, idx, p, y, hour, m, va, vt), "old": _exam(D, idx, p0, y, hour, m, va, vt),
                        "bias": bias(p, y, hour, {"ОБУЧЕНИЕ": tr, "ПРОВЕРКА": va, "СЕЙФ": vt}, zero),
                        "calib": calibration_audit(np.where(vt, p, np.nan), y, hour),
                        "calib_old": calibration_audit(np.where(vt, p0, np.nan), y, hour),
                        "time": method_periods(Vh, y, hour, blk), "wf": walk_forward(Vh, y, hour, reg, ast, mn, size, blk)[1],
                        "days": len(np.unique(minute[idx][tr] // 1440)), "errors": errors(Vh[tr], y[tr], minute[idx][tr] // 60, fit)})
            dis = vt & (np.abs(p - 0.5) > 1e-9) & ((p >= 0.5) != (p0 >= 0.5))
            res["dis"] = acc_lo(((p >= 0.5) == (y == 1))[dis], hour[dis])
            model["fit"][(m, h)] = res
            log(f"{MARKET_RU[m]} {h} мин: сейф {_pc(res['new']['all'][0])} (как сейчас {_pc(res['old']['all'][0])}), "
                f"безубыток {_pc(res['new']['be'])} ({time.time() - t0:.0f} с)")
    for m in sorted(bounds):                                  # поправка на число проверок: все методы × экспирации рынка
        hs = [h for h in HORIZONS if (m, h) in model["fit"]]
        if hs:
            F = [model["fit"][(m, h)] for h in hs]
            ok = bh(np.concatenate([f["p_method"] for f in F]))
            good = bh(np.where(ok, np.concatenate([f["p_valid"] for f in F]), np.nan))     # на ПРОВЕРКЕ — среди доказанных
            for f, o, g in zip(F, ok.reshape(len(hs), -1), good.reshape(len(hs), -1)):
                f["proven"], f["confirmed"], f["stable"] = o, g, f["time"]["stable"]
    return model


def errors(V, y, hour, fit):
    """Сверка погрешности на настоящих голосах: отношение к bootstrap у частых, редких и скученных методов."""
    rows = []
    for i in np.nonzero(np.isfinite(fit["acc"]))[0]:
        k = np.nonzero(V[:, i])[0]
        hit = (V[k, i] > 0) == (y[k] == 1)
        top = np.sort(np.bincount(_hours_compact(hour[k])))[::-1]
        rows.append((int(i), len(k), float(top[: max(len(top) // 10, 1)].sum() / len(k)), float(fit["se"][i]),
                     boot_se(hit, hour[k]), boot_se(hit, hour[k] // 24)))
    return pd.DataFrame(rows, columns=["i", "n", "top10", "se", "boot_hour", "boot_day"])


# ----------------------------- ОТЧЁТ ---------------------------------------------------------------
def _pc(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.1f}%"


def _nm(i):
    return f"{_c.MODULES[METHODS[i][0]][0]}: {METHODS[i][1]}"


def calib_line(c, name):
    if not c["table"]:
        return f"- {name}: мнения нет (вероятность 50% почти везде)"
    if c["table"][-1][0] < 0.505:                                   # обещает меньше 50,5% — проверять нечего
        return f"- {name}: мнения почти нет, самая уверенная пятая часть обещает {c['table'][-1][0] * 100:.1f}%, вышло {c['table'][-1][1] * 100:.1f}%"
    honest = "честные" if abs(c["slope"] - 1) < 1.96 * c["slope_se"] and c["slope"] > 1.96 * c["slope_se"] else \
        "пустые: связи с исходом не видно" if c["slope"] < 1.96 * c["slope_se"] else "завышены" if c["slope"] < 1 else "занижены"
    return (f"- {name}: вероятности {honest} (наклон {c['slope']:.2f} ± {1.96 * c['slope_se']:.2f}, нужен 1), средняя ошибка "
            f"{c['ece'] * 100:.1f} п.; обещано → вышло: "
            + ", ".join(f"{q * 100:.1f} → {a * 100:.1f} ± {1.96 * se * 100:.1f}% (n {n})" for q, a, se, n in c["table"]))


def table(model):
    """Все точности построчно: рынок, экспирация, метод, срез (общая, режим, актив). Для CSV."""
    rows = []
    for (m, h), f in model["fit"].items():
        ft, tm = f["fit"], f["time"]
        for i in range(len(METHODS)):
            cells = [("общая", "все", ft["acc"][i], ft["se"][i], ft["n"][i], ft["g"][i])]
            for kind, names, k, w in (("режим", model["regimes"], "reg", "r"), ("актив", model["assets"][m], "ast", "a")):
                cells += [(kind, nm, ft[k + "_acc"][i][j], ft[k + "_se"][i][j], ft[k + "_n"][i][j], ft["g"][i] + ft[w][i][j])
                          for j, nm in enumerate(names)]
            for kind, nm, acc, se, n, w in cells:
                if np.isfinite(acc):
                    rows.append((MARKET_RU[m], h, *METHODS[i], kind, nm, int(n), round(acc * 100, 2), round(100 - acc * 100, 2),
                                 round(se * 100, 2), round(w, 4), bool(f["proven"][i]), bool(f["confirmed"][i]), bool(f["stable"][i]),
                                 bool(f["keep"][i]), *((round(100 * x, 2) for x in (*tm["acc"][i], tm["share"][i], tm["next"][i][0]))
                                                       if kind == "общая" else [np.nan] * (WF_BLOCKS + 2))))
    return pd.DataFrame(rows, columns=["рынок", "мин", "модуль", "метод", "срез", "значение", "голосов", "точность", "инверсия",
                                       "погрешность", "вес", "доказан", "подтверждён", "устойчив", "не дубль",
                                       *(f"период {b + 1}" for b in range(WF_BLOCKS)), "периодов на своей стороне", "на следующем периоде"])


def report(model):
    L = [f"# Оценка методов AI-центра — {model['trained_at'][:16].replace('T', ' ')} UTC", "",
         "На сигналы бота не влияет. Точность методов — по ОБУЧЕНИЮ, итог системы — по СЕЙФУ. Погрешность учитывает, что пары "
         "движутся вместе.", ""]
    for (m, h), f in model["fit"].items():
        ft, nw, od = f["fit"], f["new"], f["old"]
        L += [f"## {MARKET_RU[m]}, {h} мин",
              f"Направление без порога, сейф: новая система {_pc(nw['all'][0])} (нижн. {_pc(nw['all'][1])}), как сейчас "
              f"{_pc(od['all'][0])} (нижн. {_pc(od['all'][1])}), n {nw['all'][2]} / {od['all'][2]}; безубыток {_pc(nw['be'])}",
              f"Логлосс: новая {f['ll'][0]:.5f}, как сейчас {f['ll'][1]:.5f}, монетка {math.log(2):.5f}"
              + ("; оценки методов не помогли на ПРОВЕРКЕ, система отвечает 50%" if f["lam"] is None else ""),
              f"Где расходятся, новая права {_pc(f['dis'][0])} из {f['dis'][2]} (нижн. {_pc(f['dis'][1])})"]
        for name, e in (("Новая", nw), ("Как сейчас", od)):
            if e["vault"]:
                L.append(f"{name}, с порогом: ПРОВЕРКА {_pc(e['valid'][0])} → СЕЙФ {_pc(e['vault'][0])} (нижн. {_pc(e['vault'][1])}, "
                         f"n {e['vault'][2]}), свечей выше порога {_pc(e['keep'])} → " + ("✅ сдала" if e["approved"] else "❌ не сдала"))
            else:
                L.append(f"{name}, с порогом: на ПРОВЕРКЕ нижняя граница не выше безубытка → NO TRADE")
        ok = np.nonzero(f["proven"])[0]
        ok = ok[np.argsort(-np.abs(ft["g"][ok]))]
        L.append(f"Доказанных методов: {len(ok)} из {int(np.isfinite(ft['acc']).sum())}, на ПРОВЕРКЕ с поправкой на число проверок "
                 f"подтвердились {int(f['confirmed'].sum())}, из них устойчивы по времени {int((f['confirmed'] & f['stable']).sum())}")
        for i in ok[:15]:
            inv = ft["acc"][i] < 0.5
            a, v = (1 - ft["acc"][i], 1 - f["valid_acc"][i]) if inv else (ft["acc"][i], f["valid_acc"][i])
            L.append(f"- {_nm(i)}{' (ИНВЕРСИЯ)' if inv else ''}: {_pc(a)} из {int(ft['n'][i])}, на ПРОВЕРКЕ {_pc(v)}"
                     + (" ✅" if f["confirmed"][i] else " ❌ не подтвердился")
                     + ("; периоды " + " / ".join(f"{(1 - x if inv else x) * 100:.0f}" for x in f["time"]["acc"][i] if np.isfinite(x))
                        + f"%, на следующем периоде {_pc(f['time']['next'][i][0])}"))
        start = model["periods"][m]
        L.append("Walk-forward, система целиком: " + ", ".join(
            f"с {pd.Timestamp(start[b]):%d.%m %H:%M} " + (f"{_pc(a)} (n {n})" if on and n else "нет мнения") for b, on, a, _, n in f["wf"]))
        b = f["bias"]
        L.append("Доля BUY по факту (остальное SELL): " + ", ".join(f"{k} {_pc(b[k][0])} ± {1.96 * b[k][1] * 100:.1f}" for k in ("ОБУЧЕНИЕ", "ПРОВЕРКА", "СЕЙФ"))
                 + (" → ⚠️ смещение постоянно, свободный член стоит проверить" if b["steady"] else " → постоянного смещения нет")
                 + (f"; система отвечает BUY в {_pc(b['says'][0])}" if b["says"][2] else "")
                 + f"; модули молчат: {b['нет мнения, СЕЙФ'][2]} свечей СЕЙФА" + (f", рост {_pc(b['нет мнения, СЕЙФ'][0])}" if b["нет мнения, СЕЙФ"][2] >= MIN_AUDIT else ""))
        L += [calib_line(f["calib"], "вероятности новой системы, СЕЙФ"), calib_line(f["calib_old"], "вероятности «как сейчас», СЕЙФ")]
        e = f["errors"]
        if len(e):
            q = lambda x: f"{x.median():.2f} (от {x.min():.2f} до {x.max():.2f})"
            rare = e[e.n <= e.n.quantile(0.25)]
            by_day = q(e.se / e.boot_day) if f["days"] >= MIN_DAYS else f"не проверить, дней всего {f['days']}"
            L.append(f"Погрешность методов к bootstrap: по часам {q(e.se / e.boot_hour)}, по дням {by_day}, "
                     f"редкие методы по часам {q(rare.se / rare.boot_hour)}; 1 — совпадает, больше 1 — осторожнее")
        L.append("")
    seen = {}
    for f in model["fit"].values():
        for i, dup in f["groups"]:
            for j in dup:
                k = tuple(sorted((i, j)))
                seen[k] = max(seen.get(k, 0), abs(float(f["corr"][i, j])))
    L.append(f"## Дубли (корреляция голосов от {DUP_CORR:.2f})")
    L += [f"- {_nm(i)} ↔ {_nm(j)}: {r:.2f}" for (i, j), r in sorted(seen.items(), key=lambda x: -x[1])] or ["нет"]
    L += ["", f"## Постоянны ли дубли (пары, где корреляция хоть в одном срезе не ниже {DUP_CORR:.2f})"]
    for m, rows in model["dups"].items():
        L.append(f"{MARKET_RU[m]}: " + ("нет" if not rows else f"{len(rows)}"))
        L += [f"- {_nm(i)} ↔ {_nm(j)}: общая {r:.2f}, по режимам и активам |r| от {lo:.2f} до {hi:.2f}, дубль в {d} из {n} срезов, сильнее всего: {where}"
              for i, j, r, lo, hi, n, d, where in rows[:20]]
    return "\n".join(L)


def run(candles_dir, out_dir, log=print):
    """Полный расчёт. Файлы в <out_dir>/research/: method_report_*.md, method_scores.csv, method_model.pkl."""
    t0 = time.time()
    D, V = build_method_data(candles_dir, log=log)
    model = train(D, V, log=log)
    rdir = os.path.join(out_dir, "research")
    os.makedirs(rdir, exist_ok=True)
    txt = report(model)
    with open(os.path.join(rdir, f"method_report_{datetime.now(timezone.utc):%Y%m%d_%H%M}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    table(model).to_csv(os.path.join(rdir, "method_scores.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(rdir, MODEL_FILE), "wb") as fh:
        pickle.dump(model, fh)
    log(f"Оценка методов готова за {time.time() - t0:.0f} с: {rdir}")
    return model, txt
