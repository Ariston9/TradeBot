"""ПОКАЗАТЕЛИ СИГНАЛА ПО МОДЕЛЯМ (23.12): точность, уверенность и стабильность конкретной сделки для панели.
Только показ: направление, фильтры и отправка сигналов отсюда ничего не берут. Обучение — раз в сутки в фоне (c14) или
ai_signal_models_train(), отчёт — print(ai_signal_models_report()).

20 моделей, отдельно REAL и OTC и отдельно 1/2/3/5 мин: 8 логистических на признаках Fable (wog/fable_core.py), 8 логистических
на голосах методов WOG (wog/method_intel.py), 4 на деревьях решений. Каждая учится на своей случайной выборке отрезков времени,
поэтому разброс между ними показывает, насколько прогноз зависит от случайностей истории. Все модели зеркальны: перекоса
в BUY или SELL нет.

  Точность     — вероятность выигрыша в сторону сигнала, сверенная с исходами на отрезке, которого модели не видели (калибровка).
  Уверенность  — вероятность, что направление верное (настоящий шанс выше 50%): прогноз против разброса моделей и погрешности калибровки.
  Стабильность — доля моделей, которые за направление сигнала.
Оба числа с безубытком не связаны (26.12): 50% — монетка. С безубытком сравнивается только точность.

Экзамен: история делится на 8 периодов, модели каждый раз учатся на прошлом, калибруются на следующем периоде и проверяются
на ещё более позднем. Сдан, если сделки с прогнозом выше безубытка и на деле выигрывали чаще безубытка (нижняя граница 95% с поправкой
на 8 экзаменов). На сами числа экзамен не влияет (24.12): панель показывает настоящий прогноз, а пока экзамен не сдан —
с пометкой «не подтверждено».
"""
import math
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    from wog import ai_center as _c, fable_core as _f, market as _mk, method_intel as _m
except ImportError:
    import ai_center as _c
    import fable_core as _f
    import market as _mk
    import method_intel as _m

HORIZONS = _f.HORIZONS
N_FABLE, N_VOTES, N_TREES = 8, 8, 4
TREE_WEIGHT = 2                        # деревьев вдвое меньше — вес в общем прогнозе вдвое больше (семейства равны)
LAMBDA = 1e3                           # сжатие весов: задано заранее, по данным не подбирается
BLOCKS, FIRST = 8, 4                   # периоды истории; экзамен — на периодах FIRST … BLOCKS−1
SLOPES = np.linspace(0, 3, 61)         # калибровка: во сколько раз усилить или ослабить прогноз; 0 — прогноз не лучше монетки
MIN_ROWS, MIN_EXAM = 20000, 300
EXAM_Z = 2.73                          # граница 95% с поправкой на 8 экзаменов (2 рынка × 4 срока), чтобы один не сдался случайно
MODEL_FILE = "signal_models.pkl"
SIGN = np.array([-1 if c.startswith("o_") else 1 for c in _f.DIRS + _f.CONDS], "float32")     # признаки в зеркале цены
WEIGHT = np.r_[np.ones(N_FABLE + N_VOTES), np.full(N_TREES, TREE_WEIGHT)] / (N_FABLE + N_VOTES + N_TREES * TREE_WEIGHT)


# ----------------------------- ДАННЫЕ И МОДЕЛИ -----------------------------------------------------
def build_data(candles_dir, log=print):
    """→ (D: t, asset, otc, y1/y2/y3/y5; X: признаки Fable; V: голоса методов) на общих свечах обоих источников."""
    D, X = _f.build_data(candles_dir, log=log)
    d2, V = _m.build_method_data(candles_dir, log=log)
    return join(D, X, d2, V)


def join(D, X, d2, V):
    J = D.assign(_i=np.arange(len(D))).merge(d2[["t", "asset"]].assign(_j=np.arange(len(d2))), on=["t", "asset"])
    J = J.sort_values(["t", "asset"]).reset_index(drop=True)
    return (J.drop(columns=["_i", "_j"]), X.iloc[J["_i"].to_numpy()].reset_index(drop=True),
            np.nan_to_num(np.asarray(V)[J["_j"].to_numpy()].astype("float32")))


def _scale(X):
    """Единицы измерения признаков Fable по обучению: условия — в отклонениях от среднего, всё вместе — в разбросе."""
    E = X[list(_f.COND)].to_numpy("float32")
    s = {"mean": E.mean(0), "std": np.maximum(E.std(0), 1e-9), "rms": 1.0}
    s["rms"] = np.maximum(np.sqrt((_design(X, s) ** 2).mean(0)), 1e-9)
    return s


def _design(X, s):
    """Направления и их произведения с условиями рынка (как fable_core.design, но с сохранёнными единицами — для живого сигнала)."""
    O = X[list(_f.DIRS)].to_numpy("float32")
    E = np.clip((X[list(_f.COND)].to_numpy("float32") - s["mean"]) / s["std"], -3, 3)
    return np.hstack([O] + [O * E[:, [j]] for j in range(E.shape[1])]).astype("float32") / np.asarray(s["rms"], "float32")


def _logit(A, y, w):
    """Логистическая модель без свободного члена, w — вес строки. Верхняя граница вторых производных, как в fable_core.fit_logit."""
    I = np.linalg.inv(((A * w[:, None]).T @ A).astype(float) / 4 + LAMBDA * np.eye(A.shape[1]))
    b = np.zeros(A.shape[1])
    for _ in range(20):
        step = I @ (A.T @ (w * (y - _c._sig(A @ b))) - LAMBDA * b)
        b += step
        if np.abs(step).max() < 1e-5:
            break
    return b


def _bag(tr, part, rng):
    """Случайная выборка отрезков времени с возвращением → (строки, сколько раз взята каждая)."""
    u = np.unique(part[tr])
    n = np.bincount(rng.choice(u, len(u)), minlength=part.max() + 1)[part[tr]]
    return tr[n > 0], n[n > 0].astype("float32")


def fit_models(X, V, y, part, tr, seed=0):
    """Все 20 моделей по строкам tr. Соседние минуты почти одинаковы: логистическим — каждая 2-я строка, деревьям — каждая 5-я."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed)
    s = _scale(X.iloc[tr])
    M, T = _design(X, s), X.to_numpy("float32")
    out = {"scale": s, "fable": [], "votes": [], "trees": []}
    for key, A, n in (("fable", M, N_FABLE), ("votes", V, N_VOTES)):
        for _ in range(n):
            i, w = _bag(tr[rng.integers(2)::2], part, rng)
            out[key].append(_logit(A[i], y[i], w))
    for _ in range(N_TREES):
        i, w = _bag(tr[rng.integers(5)::5], part, rng)
        g = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=500,
                                           l2_regularization=50, early_stopping=False, random_state=0)
        out["trees"].append(g.fit(np.vstack([T[i], T[i] * SIGN]), np.r_[y[i], 1 - y[i]], np.r_[w, w]))      # свечи и их зеркало
    return out


def raw(models, X, V):
    """Прогнозы 20 моделей до калибровки (логит, + за BUY): строки — модели, столбцы — свечи."""
    M, T = _design(X, models["scale"]), X.to_numpy("float32")
    return np.array([M @ b for b in models["fable"]] + [V @ b for b in models["votes"]]
                    + [(g.decision_function(T) - g.decision_function(T * SIGN)) / 2 for g in models["trees"]])


def calibrate(z, y, hour):
    """Во сколько раз усилить общий прогноз z, чтобы он совпал с исходами → (наклон, его погрешность с группировкой по часам)."""
    a = float(SLOPES[np.argmin([_c._logloss(_c._sig(k * z), y) for k in SLOPES])])
    p = _c._sig(a * z)
    g = np.bincount(hour, weights=z * (y - p))
    return a, float(math.sqrt((g ** 2).sum()) / max((z ** 2 * p * (1 - p)).sum(), 1e-9))


def measure(Z, a, se):
    """Показатели сделок (доли): Z — прогнозы моделей в сторону сделки. → точность, уверенность, стабильность."""
    P = _c._sig(a * Z)
    z = WEIGHT @ Z
    p = _c._sig(a * z)
    sd = np.sqrt(P.var(0) + (se * z / 4) ** 2)
    conf = _norm_cdf((p - 0.5) / np.maximum(sd, 1e-6))
    return p, conf, (Z > 0).mean(0)


def _norm_cdf(x):
    return 0.5 * np.array([math.erfc(-v / math.sqrt(2)) for v in np.atleast_1d(x)])


# ----------------------------- ЭКЗАМЕН И ОБУЧЕНИЕ --------------------------------------------------
def _share(win, hour, k, z=1.96):
    """Победы на отобранных строках: (доля, нижняя граница, n)."""
    return _m.acc_lo(win[k].astype(float), hour[k], z) if k.any() else (float("nan"), float("nan"), 0)


def fit_market(D, X, V, otc, h, log=print):
    """Рынок × срок: экзамен по периодам, затем рабочие модели (обучение — все периоды, кроме последнего, калибровка — последний)."""
    k = np.nonzero((D.otc.to_numpy() == otc) & np.isfinite(D[f"y{h}"].to_numpy(float)))[0]
    if len(k) < MIN_ROWS:
        return None
    t0, be = time.time(), _mk.breakeven(otc)
    X, V, y, t = X.iloc[k].reset_index(drop=True), V[k], D[f"y{h}"].to_numpy(float)[k], D.t.iloc[k].reset_index(drop=True)
    minute, hour = t.to_numpy("datetime64[m]").astype(np.int64), pd.factorize(t.dt.floor("h"))[0]
    part = pd.factorize(t.dt.floor("3h" if otc else "D"))[0]        # OTC — всего несколько дней истории, отрезки короче
    edge = np.quantile(minute, np.arange(1, BLOCKS) / BLOCKS)
    blk = np.searchsorted(edge, minute, side="right")
    past = lambda f: np.nonzero((blk < f) & (minute < edge[f - 1] - h - 1))[0]    # исход обучения известен до начала периода f
    ex = []
    for f in range(FIRST, BLOCKS + 1):                              # f = BLOCKS — рабочая модель, проверять её ещё не на чем
        models = fit_models(X, V, y, part, past(f - 1), seed=f)
        c = np.nonzero((blk == f - 1) & (minute < (edge[f - 1] - h - 1 if f < BLOCKS else np.inf)))[0]
        a, se = calibrate(WEIGHT @ raw(models, X.iloc[c], V[c]), y[c], hour[c])
        if f == BLOCKS:
            break
        e = np.nonzero(blk == f)[0]
        Z = raw(models, X.iloc[e], V[e])
        d = np.where(WEIGHT @ Z >= 0, 1.0, -1.0)
        p, conf, stab = measure(Z * d, a, se)
        ex.append(pd.DataFrame({"f": f, "a": a, "p": p, "raw": np.abs(WEIGHT @ Z), "conf": conf, "stab": stab,
                                "win": (d > 0) == (y[e] == 1), "hour": hour[e]}))
    ex = pd.concat(ex, ignore_index=True)
    win, hr = ex.win.to_numpy(), ex.hour.to_numpy()
    acc, lo, n = _share(win, hr, (ex.p > be).to_numpy(), EXAM_Z)
    top = ex.groupby("f")["raw"].rank(pct=True).to_numpy() > 0.95
    out = {"models": models, "a": a, "se": se, "approved": bool(n >= MIN_EXAM and lo > be), "be": be,
           "exam": {"acc": acc, "lo": lo, "n": n, "all": _share(win, hr, np.ones(len(win), bool)), "top": _share(win, hr, top),
                    "p_max": float(ex.p.max()), "slopes": ex.groupby("f")["a"].first().tolist()},
           "span": (str(t.iloc[0]), str(t.iloc[-1])), "rows": len(k), "assets": int(D.asset.iloc[k].nunique())}
    log(f"Модели сигнала — {_m.MARKET_RU[otc]} {h} мин: экзамен {'СДАН' if out['approved'] else 'не сдан'}, {time.time() - t0:.0f} с")
    return out


def train(D, X, V, log=print):
    fit = {(m, h): fit_market(D, X, V, m, h, log) for m in (0, 1) for h in HORIZONS}
    return {"version": 1, "trained_at": datetime.now(timezone.utc).isoformat(), "fit": {k: v for k, v in fit.items() if v}}


# ----------------------------- ЖИВОЙ СИГНАЛ --------------------------------------------------------
def score(model, x, votes, otc, expiry, direction, payout_pct=None):
    """Показатели сигнала. x — строка признаков Fable (Series), votes — исходные голоса методов (ai_center.module_votes, invert=set())."""
    f = ((model or {}).get("fit") or {}).get((int(otc), int(expiry or 0)))
    if f is None or direction not in ("BUY", "SELL"):
        return None
    X = x[list(_f.DIRS + _f.CONDS)].astype(float).to_frame().T.reset_index(drop=True)
    if not np.isfinite(X.to_numpy()).all():                        # разрыв котировок: после него час на разгон
        return None
    V = np.array([[float(np.ravel(votes[mk][n])[0]) for mk, n in _m.METHODS]], "float32")
    be = _mk.breakeven(otc, payout_pct if (payout_pct or 0) > 0 else None)
    Z = raw(f["models"], X, np.nan_to_num(V)) * (1 if direction == "BUY" else -1)
    ok = f["approved"] and be >= f["be"] - 0.02                     # экзамен сдан при обычной выплате
    p, conf, stab = measure(Z, f["a"], f["se"])
    return {"kind": "models", "accuracy": round(float(p[0]) * 100, 1), "confidence": round(float(conf[0]) * 100),
            "stability": round(float(stab[0]) * 100), "breakeven": round(be * 100, 1), "approved": bool(ok),
            "flat": f["a"] == 0,                                    # калибровка 0: прогноз не лучше монетки, точность и уверенность всегда 50%
            "models": len(Z), "agree": int((Z[:, 0] > 0).sum()), "trained_at": model["trained_at"]}


# ----------------------------- ОТЧЁТ ---------------------------------------------------------------
def report(model):
    pc = lambda r: "нет случаев" if not r[2] else f"{r[0] * 100:.1f}% (нижняя граница {r[1] * 100:.1f}%, {r[2]} случаев)"
    L = [f"# Показатели сигнала по моделям — {model['trained_at'][:16].replace('T', ' ')} UTC", "",
         "Экзамен: модели учатся на прошлом, калибруются на следующем периоде и проверяются на ещё более позднем. Сдан, если сделки",
         "с прогнозом выше безубытка и на деле выигрывали чаще безубытка (нижняя граница 95% с поправкой на 8 экзаменов). Не сдан — панель покажет прогноз с пометкой «не подтверждено».", ""]
    for (m, h), f in model["fit"].items():
        e = f["exam"]
        L += [f"## {_m.MARKET_RU[m]}, {h} мин: {'СДАН' if f['approved'] else 'не сдан'}",
              f"История {f['span'][0][:16]} — {f['span'][1][:16]}, пар {f['assets']}, свечей {f['rows']}, безубыток {f['be'] * 100:.1f}%",
              f"- прогноз выше безубытка: {pc((e['acc'], e['lo'], e['n']))}",
              f"- 5% самых сильных прогнозов: {pc(e['top'])}",
              f"- все прогнозы: {pc(e['all'])}",
              f"- самый высокий прогноз {e['p_max'] * 100:.1f}%; калибровка по периодам {', '.join(f'{a:.2f}' for a in e['slopes'])}, "
              f"рабочая {f['a']:.2f} ± {1.96 * f['se']:.2f} (1 — прогноз верен, 0 — не лучше монетки)", ""]
    return "\n".join(L)


def load_model(out_dir):
    try:
        with open(os.path.join(out_dir, "research", MODEL_FILE), "rb") as fh:
            return pickle.load(fh)
    except FileNotFoundError:
        return None


def run(candles_dir, out_dir, log=print):
    """Обучение и экзамен. Файлы: <out_dir>/research/signal_models.pkl и signal_models_report_*.md."""
    t0 = time.time()
    D, X, V = build_data(candles_dir, log=log)
    model = train(D, X, V, log=log)
    txt, rdir = report(model), os.path.join(out_dir, "research")
    os.makedirs(rdir, exist_ok=True)
    tmp = os.path.join(rdir, MODEL_FILE + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(model, fh)
    os.replace(tmp, os.path.join(rdir, MODEL_FILE))                 # бот не прочитает недописанный файл
    with open(os.path.join(rdir, f"signal_models_report_{datetime.now(timezone.utc):%Y%m%d_%H%M}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    log(f"Модели сигнала готовы за {time.time() - t0:.0f} с")
    return model, txt
