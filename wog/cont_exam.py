"""ЭКЗАМЕН ЧИСЛОВЫХ ПРИЗНАКОВ (22.12): становится ли прогноз лучше, если к голосам методов добавить силу, давность, расстояние до
уровня и статистику (wog/cont_features.py). Только отчёт, сигналы и модель центра не меняются. Запуск в Colab: ai_features_exam().

Две одинаковые модели (градиентный бустинг) на одних и тех же свечах: А — только голоса, Б — голоса + числовые признаки.
REAL и OTC — отдельно. Время делится на ОБУЧЕНИЕ 50% → ПРОВЕРКА 25% (сколько деревьев, порог) → СЕЙФ 25% (итог).
Берётся каждая 5-я минута: исходы на 1–5 мин не перекрываются. Погрешность — по часам. Перекоса BUY/SELL нет: модель учится
на свечах и их зеркале. Модель хуже монетки на ПРОВЕРКЕ отвечает 50% — это честное «не знаю».
СЕЙФ частично совпадает с сейфом прежних отчётов, поэтому успех здесь — повод для теневой проверки, а не для торговли.
"""
import glob
import math
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    from wog import ai_center as _c, cont_features as _f, method_intel as _m
except ImportError:
    import ai_center as _c
    import cont_features as _f
    import method_intel as _m

HORIZONS = (1, 2, 3, 5)
STRIDE = 5
TREES = dict(learning_rate=0.03, max_iter=150, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=10.0,
             max_bins=63, early_stopping=False, random_state=0)
VOTES = [f"v{i}" for i in range(len(_m.METHODS))]


def build_data(candles_dir, log=print, min_rows=None):
    """→ (D: t, asset, otc, y1/y2/y3/y5; X: голоса и числовые признаки) по всему архиву, каждая STRIDE-я минута."""
    from wog_ai import research as rs
    from wog_ai.ai_engine import stitch
    from wog_ai.feature_engineering import make_labels
    min_rows = _c.CENTER_MIN_ROWS if min_rows is None else min_rows
    Ds, Xs = [], []
    for f in sorted(glob.glob(os.path.join(candles_dir, "*_60.csv"))):
        c = pd.read_csv(f, parse_dates=["datetime"], date_format="ISO8601").drop_duplicates("datetime", keep="last")
        c = c.set_index("datetime").sort_index()[["open", "high", "low", "close"]].astype(float)
        if len(c) < min_rows:
            continue
        c, _ = stitch(c)
        F = rs.build_features(c, levels=False).iloc[300:]
        F = F[F.index.minute % STRIDE == 0]
        if F.empty:
            continue
        mv = _c.module_votes(F, invert=set())
        V = np.column_stack([mv[mk][n] for mk, n in _m.METHODS]).astype("float32")
        Xs.append(pd.concat([pd.DataFrame(V, index=F.index, columns=VOTES), _f.build(c).reindex(F.index)], axis=1)
                  .reset_index(drop=True))
        Y = make_labels(c, horizons=list(HORIZONS), entry="next_open").reindex(F.index)
        d = pd.DataFrame({"t": F.index, "asset": os.path.basename(f)[:-7], "otc": int(f.endswith("_otc_60.csv"))})
        for h in HORIZONS:
            d[f"y{h}"] = Y[f"y{h}"].to_numpy("float32")
        Ds.append(d)
    if not Ds:
        raise RuntimeError("В архиве нет пар с достаточной историей")
    D = pd.concat(Ds, ignore_index=True)
    log(f"Экзамен признаков — данные: {D.asset.nunique()} инструментов, {len(D)} свечей (каждая {STRIDE}-я минута), "
        f"голосов {len(VOTES)}, числовых признаков {Xs[0].shape[1] - len(VOTES)}")
    return D, pd.concat(Xs, ignore_index=True)


def mirror(X):
    M = _f.mirror(X)
    v = [c for c in VOTES if c in X]
    M[v] = -X[v]
    return M


def fit_predict(X, Xm, y, tr, va):
    """Модель на свечах и зеркале; число деревьев — по ПРОВЕРКЕ. → (вероятности роста, логлосс проверки, деревьев)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    g = HistGradientBoostingClassifier(**TREES)
    g.fit(np.vstack([X[tr], Xm[tr]]), np.r_[y[tr], 1 - y[tr]])
    best = (math.log(2), 0)                                       # 0 деревьев — монетка
    for i, (a, b) in enumerate(zip(g.staged_predict_proba(X[va]), g.staged_predict_proba(Xm[va])), 1):
        ll = _c._logloss((a[:, 1] + 1 - b[:, 1]) / 2, y[va])
        if ll < best[0]:
            best = (ll, i)
    if not best[1]:
        return np.full(len(X), 0.5), best[0], 0
    for i, (a, b) in enumerate(zip(g.staged_predict_proba(X), g.staged_predict_proba(Xm)), 1):
        if i == best[1]:
            return (a[:, 1] + 1 - b[:, 1]) / 2, best[0], i


def single_tests(X, y, hour, tr, va):
    """Каждый числовой признак отдельно: связь с направлением на ОБУЧЕНИИ (с поправкой на число проверок) и на ПРОВЕРКЕ.
    Пары _up/_dn — разность сторон; e_* сами направления не дают, поэтому проверяются вместе со знаком последней минуты."""
    rows = []
    last = np.sign(np.nan_to_num(X["o_r1"].to_numpy(float)))
    for col in X.columns:
        if col in VOTES or col.endswith("_dn"):
            continue
        x = X[col].to_numpy(float)
        if col.endswith("_up"):
            x, name = x - X[col[:-3] + "_dn"].to_numpy(float), col[:-3]
        elif col.startswith("e_"):
            x, name = (x - np.nanmedian(x[tr])) * last, col + " × последняя минута"
        else:
            name = col
        x = np.nan_to_num(x)
        lim = np.quantile(np.abs(x[tr]), 0.99)
        x = np.clip(x, -lim, lim) if lim > 0 else x
        z = []
        for part in (tr, va):
            u = x[part] * (2 * y[part] - 1)
            s = np.bincount(np.unique(hour[part], return_inverse=True)[1], u)
            z.append(u.sum() / math.sqrt(max((s ** 2).sum(), 1e-12)))
        rows.append((name, z[0], z[1]))
    R = pd.DataFrame(rows, columns=["feature", "z_train", "z_valid"])
    R["proven"] = _m.bh([_m._p2(z) for z in R.z_train])
    R["confirmed"] = R.proven & (np.sign(R.z_train) * R.z_valid > 1.645)
    return R


def examine(D, X, log=print):
    seg, bounds = _c.split_parts(D)
    Xm = mirror(X)
    out = {"bounds": bounds, "fit": {}, "single": {}}
    for m in sorted(bounds):
        for h in HORIZONS:
            y_all = D[f"y{h}"].to_numpy(float)
            idx = np.nonzero((D.otc.to_numpy() == m) & (seg >= 0) & ~np.isnan(y_all))[0]
            sg, y, hour = seg[idx], y_all[idx], _m._hours(D.t.to_numpy()[idx])
            tr, va, vt = sg == 0, sg == 1, sg == 2
            if tr.sum() < 5000 or va.sum() < 2000 or vt.sum() < 2000:
                log(f"{_m.MARKET_RU[m]} {h} мин: мало данных")
                continue
            res = {}
            for key, cols in (("A", VOTES), ("B", list(X.columns))):
                p, _, n = fit_predict(X[cols].to_numpy("float32")[idx], Xm[cols].to_numpy("float32")[idx], y, tr, va)
                res[key] = {"trees": n, "ll": _c._logloss(p[vt], y[vt]), "exam": _m._exam(D, idx, p, y, hour, m, va, vt),
                            "loss": -(y * np.log(p) + (1 - y) * np.log(1 - p))[vt]}
            g = res["A"].pop("loss") - res["B"].pop("loss")          # выигрыш Б на каждой свече сейфа
            s = np.bincount(np.unique(hour[vt], return_inverse=True)[1], g - g.mean())
            res["gain"] = (float(g.mean()), float(np.sqrt((s ** 2).sum()) / len(g)))
            out["fit"][(m, h)] = res
            out["single"][(m, h)] = single_tests(X.iloc[idx].reset_index(drop=True), y, hour, tr, va)
            log(f"{_m.MARKET_RU[m]} {h} мин: голоса {_m._pc(res['A']['exam']['all'][0])}, с признаками {_m._pc(res['B']['exam']['all'][0])}")
    return out


def report(out):
    pc = _m._pc
    L = [f"# Экзамен числовых признаков — {datetime.now(timezone.utc):%d.%m.%Y %H:%M} UTC", "",
         "А — только голоса методов, Б — голоса + сила, давность, расстояние, статистика. Точность — по СЕЙФУ. На сигналы не влияет.",
         "Части (обучение | проверка | сейф): " + "; ".join(
             f"{_m.MARKET_RU[m]} {b[0]:%d.%m} | {b[1]:%d.%m} | {b[2]:%d.%m} — {b[3]:%d.%m}" for m, b in out["bounds"].items()), ""]
    for (m, h), r in out["fit"].items():
        be, (g, se) = r["A"]["exam"]["be"], r["gain"]
        verdict = ("✅ признаки помогают" if g > 1.96 * se else "❌ признаки мешают" if g < -1.96 * se else "разницы не видно")
        L.append(f"## {_m.MARKET_RU[m]}, {h} мин — {verdict}")
        for key, name in (("A", "А, голоса"), ("B", "Б, с признаками")):
            x = r[key]
            e = x["exam"]
            line = (f"- {name}: " + (f"{pc(e['all'][0])} (нижн. {pc(e['all'][1])}, n {e['all'][2]})" if x["trees"] else "не лучше монетки, ответ 50%")
                    + f", логлосс {x['ll']:.5f} (монетка {math.log(2):.5f})")
            if e["vault"]:
                line += (f"; с порогом {pc(e['vault'][0])} (нижн. {pc(e['vault'][1])}, n {e['vault'][2]}), безубыток {pc(be)} "
                         + ("✅" if e["approved"] else "❌"))
            L.append(line)
        s = out["single"][(m, h)]
        ok = s[s.proven].sort_values("z_train", key=abs, ascending=False)
        L.append(f"- признаки по отдельности: доказано {len(ok)} из {len(s)}, на ПРОВЕРКЕ подтвердились {int(ok.confirmed.sum())}"
                 + (": " + ", ".join(f"{x.feature} ({'по ходу' if x.z_train > 0 else 'против'})" for x in ok[ok.confirmed].head(10).itertuples())
                    if ok.confirmed.any() else ""))
        L.append("")
    return "\n".join(L)


def run(candles_dir, out_dir, log=print):
    """Полный расчёт. Отчёт — <out_dir>/research/features_report_*.md."""
    t0 = time.time()
    D, X = build_data(candles_dir, log=log)
    out = examine(D, X, log=log)
    txt = report(out)
    rdir = os.path.join(out_dir, "research")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, f"features_report_{datetime.now(timezone.utc):%Y%m%d_%H%M}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    log(f"Экзамен признаков готов за {time.time() - t0:.0f} с")
    return out, txt
