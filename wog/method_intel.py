"""ОЦЕНКА МЕТОДОВ AI-центра (22.12): каждый метод оценивается отдельно, центр складывает проверенные оценки, а не голоса.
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
  • проверок сотни, поэтому «доказан» — только после поправки Бенджамини — Хохберга.
"""
import glob
import math
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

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
    nh = int(hour.max()) + 1 if len(hour) else 1
    r = np.bincount(cell.astype(np.int64) * nh + hour, hit - p[cell], n_cell * nh).reshape(n_cell, nh)
    se = np.sqrt((r ** 2).sum(1)) / np.maximum(n, 1)
    se = np.maximum(se, 0.5 / np.sqrt(np.maximum(n, 1)))        # не меньше, чем у независимых случаев
    return p, se, n


def acc_lo(hit, hour):
    """Точность, нижняя граница 95% (Уилсон по эффективному числу случаев) и n."""
    n = len(hit)
    if not n:
        return float("nan"), float("nan"), 0
    p, se, _ = cell_stats(hit, _hours_compact(hour), np.zeros(n, np.int64), 1)
    n_eff = 0.25 / se[0] ** 2
    return float(p[0]), float(_ind.wilson_lo(p[0] * n_eff, n_eff)), n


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
    acc, se, n = np.full(M, np.nan), np.full(M, np.nan), np.zeros(M)
    ra, rs_, rn = (np.full((M, n_reg), np.nan) for _ in range(3))
    aa, as_, an = (np.full((M, n_ast), np.nan) for _ in range(3))
    for i in range(M):
        k = np.nonzero(V[:, i])[0]
        n[i] = len(k)
        if len(k) < MIN_VOTES:
            continue
        hit = (V[k, i] > 0) == (y[k] == 1)
        p_, s_, _ = cell_stats(hit, hour[k], np.zeros(len(k), np.int64), 1)
        acc[i], se[i] = p_[0], s_[0]
        for cell, nc, A, S, N in ((reg, n_reg, ra, rs_, rn), (ast, n_ast, aa, as_, an)):
            p_, s_, n_ = cell_stats(hit, hour[k], cell[k], nc)
            few = n_ < MIN_CELL
            A[i], S[i], N[i] = np.where(few, np.nan, p_), np.where(few, np.nan, s_), n_
    g = shrink(acc - 0.5, se)
    r = shrink((ra - acc[:, None]).ravel(), rs_.ravel()).reshape(M, n_reg)
    a = shrink((aa - acc[:, None]).ravel(), as_.ravel()).reshape(M, n_ast)
    return {"g": 4 * g, "r": 4 * r, "a": 4 * a, "acc": acc, "se": se, "n": n,      # 4 — доля → логарифм шансов у 50%
            "reg_acc": ra, "reg_se": rs_, "reg_n": rn, "ast_acc": aa, "ast_se": as_, "ast_n": an}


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
    """Порог уверенности — по ПРОВЕРКЕ, точность — по СЕЙФУ. Подряд идущие решения одной пары — одна сделка."""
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
    for q in (0.0,) + tuple(_c.CONF_Q):
        thr = float(np.quantile(conf[va], q))
        sel = _c.thin(A, T, d, va & (conf >= thr) & (conf > 0))
        a_, l_, n_ = acc_lo(hit[sel], hour[sel])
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


def train(D, V, log=print):
    """→ модель: по каждому рынку и экспирации — оценки методов, дубли, веса модулей, экзамен и сравнение с нынешним способом."""
    seg, bounds = _c.split_parts(D)
    regimes = sorted({str(x) for x in D.mregime})
    reg_all = pd.Categorical(D.mregime.astype(str), categories=regimes).codes.astype(np.int64)
    minute = D.t.to_numpy("datetime64[m]").astype(np.int64)
    model = {"version": 1, "trained_at": datetime.now(timezone.utc).isoformat(), "methods": METHODS, "regimes": regimes,
             "bounds": {m: [str(x) for x in b] for m, b in bounds.items()}, "assets": {}, "fit": {}}
    for m in sorted(bounds):
        assets = sorted(D.asset[D.otc == m].unique())
        model["assets"][m] = assets
        ast_all = pd.Categorical(D.asset, categories=assets).codes.astype(np.int64)
        for h in HORIZONS:
            y_all = D[f"y{h}"].to_numpy(float)
            idx = np.nonzero((D.otc.to_numpy() == m) & (seg >= 0) & ~np.isnan(y_all) & (minute % h == 0))[0]
            sg, y, reg, ast, Vh = seg[idx], y_all[idx], reg_all[idx], ast_all[idx], V[idx]
            hour = _hours(D.t.to_numpy()[idx])
            tr, va, vt = sg == 0, sg == 1, sg == 2
            if tr.sum() < 1000 or va.sum() < 500 or vt.sum() < 300:
                log(f"{MARKET_RU[m]} {h} мин: мало данных")
                continue
            mid = np.median(minute[idx][tr])
            first = tr & (minute[idx] < mid - _c.PURGE_MIN)
            second = tr & (minute[idx] >= mid)
            size = (len(regimes), len(assets))
            fit_on = lambda k: fit_methods(Vh[k], y[k], hour[k], reg[k], ast[k], *size)
            half = fit_on(first)
            keep1, _ = duplicates(vote_corr(Vh[first]), half)
            S2 = module_evidence(Vh[second], half, keep1, reg[second], ast[second])
            fit = fit_on(tr)
            R = vote_corr(Vh[tr])
            keep, groups = duplicates(R, fit)
            S = module_evidence(Vh, fit, keep, reg, ast)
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
            p0 = _baseline(Vh, y, reg, regimes, tr, va)
            z = (fit["acc"] - 0.5) / fit["se"]
            chk = fit_on(va)                                  # подтверждается ли метод на ПРОВЕРКЕ (СЕЙФ методам не показываем)
            res = {"fit": fit, "keep": keep, "groups": groups, "corr": R, "lam": best[1], "w": (best[2] * used / sd).tolist(),
                   "p_method": np.array([_p2(x) if np.isfinite(x) else np.nan for x in z]),
                   "valid_acc": chk["acc"], "valid_se": chk["se"],
                   "ll": (_c._logloss(p[vt], y[vt]), _c._logloss(p0[vt], y[vt])),
                   "new": _exam(D, idx, p, y, hour, m, va, vt), "old": _exam(D, idx, p0, y, hour, m, va, vt)}
            dis = vt & (p != 0.5) & ((p >= 0.5) != (p0 >= 0.5))
            res["dis"] = acc_lo(((p >= 0.5) == (y == 1))[dis], hour[dis])
            model["fit"][(m, h)] = res
            log(f"{MARKET_RU[m]} {h} мин: сейф {_pc(res['new']['all'][0])} (как сейчас {_pc(res['old']['all'][0])}), "
                f"безубыток {_pc(res['new']['be'])}")
    for m in sorted(bounds):                                  # поправка на число проверок: все методы × экспирации рынка
        hs = [h for h in HORIZONS if (m, h) in model["fit"]]
        if hs:
            ok = bh(np.concatenate([model["fit"][(m, h)]["p_method"] for h in hs])).reshape(len(hs), -1)
            for h, o in zip(hs, ok):
                f = model["fit"][(m, h)]
                f["proven"] = o
                side = np.sign(f["fit"]["acc"] - 0.5)
                f["confirmed"] = o & (side * (f["valid_acc"] - 0.5) > 1.645 * f["valid_se"])
    return model


# ----------------------------- ОТЧЁТ ---------------------------------------------------------------
def _pc(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.1f}%"


def _nm(i):
    return f"{_c.MODULES[METHODS[i][0]][0]}: {METHODS[i][1]}"


def table(model):
    """Все точности построчно: рынок, экспирация, метод, срез (общая, режим, актив). Для CSV."""
    rows = []
    for (m, h), f in model["fit"].items():
        ft = f["fit"]
        for i in range(len(METHODS)):
            cells = [("общая", "все", ft["acc"][i], ft["se"][i], ft["n"][i], ft["g"][i])]
            for kind, names, k, w in (("режим", model["regimes"], "reg", "r"), ("актив", model["assets"][m], "ast", "a")):
                cells += [(kind, nm, ft[k + "_acc"][i][j], ft[k + "_se"][i][j], ft[k + "_n"][i][j], ft["g"][i] + ft[w][i][j])
                          for j, nm in enumerate(names)]
            for kind, nm, acc, se, n, w in cells:
                if np.isfinite(acc):
                    rows.append((MARKET_RU[m], h, *METHODS[i], kind, nm, int(n), round(acc * 100, 2), round(100 - acc * 100, 2),
                                 round(se * 100, 2), round(w, 4), bool(f["proven"][i]), bool(f["confirmed"][i]), bool(f["keep"][i])))
    return pd.DataFrame(rows, columns=["рынок", "мин", "модуль", "метод", "срез", "значение", "голосов", "точность", "инверсия",
                                       "погрешность", "вес", "доказан", "подтверждён", "не дубль"])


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
        L.append(f"Доказанных методов: {len(ok)} из {int(np.isfinite(ft['acc']).sum())}, на ПРОВЕРКЕ подтвердились {int(f['confirmed'].sum())}")
        for i in ok[:15]:
            inv = ft["acc"][i] < 0.5
            a, v = (1 - ft["acc"][i], 1 - f["valid_acc"][i]) if inv else (ft["acc"][i], f["valid_acc"][i])
            L.append(f"- {_nm(i)}{' (ИНВЕРСИЯ)' if inv else ''}: {_pc(a)} из {int(ft['n'][i])}, на ПРОВЕРКЕ {_pc(v)}"
                     + (" ✅" if f["confirmed"][i] else " ❌ не подтвердился"))
        L.append("")
    seen = {}
    for f in model["fit"].values():
        for i, dup in f["groups"]:
            for j in dup:
                k = tuple(sorted((i, j)))
                seen[k] = max(seen.get(k, 0), abs(float(f["corr"][i, j])))
    L.append(f"## Дубли (корреляция голосов от {DUP_CORR:.2f})")
    L += [f"- {_nm(i)} ↔ {_nm(j)}: {r:.2f}" for (i, j), r in sorted(seen.items(), key=lambda x: -x[1])] or ["нет"]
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
