"""ЯДРО FABLE-ONLY (23.12): собственные признаки из котировок и собственная статистическая модель. Голоса WOG не используются.
Только расчёт и отчёт: на сигналы бота не влияет. Запуск в Colab: ai_fable_exam(), потом print(ai_fable_report()).

Источник один — закрытые свечи M1. Всё меряется в единицах текущей волатильности (σ минутного приращения), старших таймфреймов нет:
вместо них окна 5, 15, 60 и 240 минут, поэтому незакрытая свеча старшего ТФ попасть в расчёт не может. Разрывы архива вырезаны.
Имя признака задаёт поведение в зеркале цены: o_* — направление (меняет знак), e_* — условие рынка (не меняется).
Условие само по себе не говорит BUY или SELL: оно только усиливает или ослабляет направления (произведения o × e).

Модель: логистическая, без свободного члена, REAL и OTC отдельно, 1/2/3/5 мин отдельно. Веса — по ОБУЧЕНИЮ, сила сжатия и порог —
по ПРОВЕРКЕ, точность — по СЕЙФУ. Контроль — градиентный бустинг на тех же признаках: не пропускает ли прямая линия что-то сложное.
Статистика (погрешность по часам, поправка на число проверок, пороги, калибровка, периоды) общая с wog/method_intel.py.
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
    from wog import ai_center as _c, cont_exam as _x, method_intel as _m
except ImportError:
    import ai_center as _c
    import cont_exam as _x
    import method_intel as _m

HORIZONS = (1, 2, 3, 5)
LAMBDA = (1e2, 1e3, 1e4, 1e5)         # сила сжатия весов: сетка задана заранее
CAP = 5.0
STRONG = 0.80                         # «сильное» значение признака — верхние 20% по модулю на ОБУЧЕНИИ
MODEL_FILE = "fable_core.pkl"
COND = ("e_vol", "e_er", "e_vr")      # условия, с которыми перемножаются направления
GROUPS = {"тренд": ("o_trend15", "o_trend60", "o_trend240"), "структура": ("o_swing", "o_swing_pos"),
          "импульс": ("o_imp1", "o_imp5", "o_imp15"), "ускорение": ("o_acc5", "o_acc15"),
          "уровни": ("o_pos60", "o_pos240", "o_touch"), "истощение": ("o_fade", "o_wick", "o_run", "o_stretch"),
          "аномалии": ("o_shock", "o_shock_echo"), "автокорреляция": ("o_ac1", "o_ac5"), "возврат": ("o_return",),
          "волатильность": ("e_vol",), "режим": ("e_er", "e_vr")}
RU = {"o_trend15": "тренд 15 мин", "o_trend60": "тренд 60 мин", "o_trend240": "тренд 240 мин", "o_swing": "свинги выше или ниже прежних",
      "o_swing_pos": "место между свингами", "o_imp1": "последняя минута", "o_imp5": "импульс 5 мин", "o_imp15": "импульс 15 мин",
      "o_acc5": "ускорение 5 мин", "o_acc15": "ускорение 15 мин", "o_pos60": "место в диапазоне часа",
      "o_pos240": "место в диапазоне 4 часов", "o_touch": "касания края диапазона", "o_fade": "затухание движения",
      "o_wick": "тени свечей", "o_run": "серия свечей", "o_stretch": "растяжение от среднего", "o_shock": "выброс",
      "o_shock_echo": "недавние выбросы", "o_ac1": "автокорреляция 1 мин", "o_ac5": "автокорреляция 5 мин",
      "o_return": "вероятность возврата", "e_vol": "волатильность выше обычной", "e_er": "прямое движение", "e_vr": "трендовый рынок"}
DIRS = tuple(c for g in GROUPS.values() for c in g if c.startswith("o_"))
CONDS = tuple(c for g in GROUPS.values() for c in g if c.startswith("e_"))


# ----------------------------- ПРИЗНАКИ ------------------------------------------------------------
def _cap(x, cap=CAP):
    return x.clip(-cap, cap)


def _slope_corr(p, w):
    """Корреляция цены со временем за w минут: знак — направление, модуль — насколько ход ровный."""
    return p.rolling(w).corr(pd.Series(np.arange(len(p), dtype=float), p.index))


def _swings(x, k=3):
    """Два последних подтверждённых максимума ряда. Свинг известен только через k свечей после вершины."""
    top = x.shift(k)
    new = top.where((top == x.rolling(2 * k + 1).max()) & (top != top.shift(1)))
    last = new.ffill()
    return last, new.dropna().shift(1).reindex(x.index).ffill()


def features(m1):
    """Признаки по закрытым свечам M1 (индекс — время). Строка t использует только свечи до t включительно."""
    m1 = m1[["open", "high", "low", "close"]].astype(float)
    step = m1.index.to_series().diff() == pd.Timedelta(minutes=1)
    r = m1["close"].diff().where(step, 0.0)
    p = r.cumsum()                                                # цена без разрывов архива
    hi, lo = p + (m1["high"] - m1["close"]), p - (m1["close"] - m1["low"])
    var = (r ** 2).ewm(halflife=30, min_periods=60).mean()
    s = np.sqrt(var).replace(0, np.nan)
    s0 = s.shift(1)                                               # σ до текущей свечи: выброс не прячет сам себя
    move = lambda w: (p - p.shift(w)) / (s * math.sqrt(w))
    z1, m5, m15 = _cap(r / s0), move(5), move(15)
    F = {f"o_trend{w}": _slope_corr(p, w) for w in (15, 60, 240)}

    h1, h2 = _swings(hi)
    n1, n2 = _swings(-lo)
    l1, l2 = -n1, -n2
    F["o_swing"] = _cap(((h1 - h2) + (l1 - l2)) / (2 * s * math.sqrt(15)))
    F["o_swing_pos"] = _cap((p - (h1 + l1) / 2) / (s * math.sqrt(15)))

    F["o_imp1"], F["o_imp5"], F["o_imp15"] = z1, _cap(m5), _cap(m15)
    F["o_acc5"] = _cap((m5 - m5.shift(5)) / math.sqrt(2))
    F["o_acc15"] = _cap((m15 - m15.shift(15)) / math.sqrt(2))

    for w in (60, 240):
        top, bot = hi.rolling(w).max(), lo.rolling(w).min()
        F[f"o_pos{w}"] = 2 * (p - bot) / (top - bot).replace(0, np.nan) - 1
    near = 0.5 * s
    up, dn = (hi >= top.shift(1) - near).astype(float), (lo <= bot.shift(1) + near).astype(float)
    F["o_touch"] = _cap((up.rolling(60).sum() - dn.rolling(60).sum()) / 5)

    first = (p.shift(5) - p.shift(15)) / (s * math.sqrt(10))      # сначала сильный ход, потом слабее
    F["o_fade"] = _cap(-np.sign(first) * (first.abs() - (np.sign(first) * m5).clip(lower=0)).clip(lower=0))
    body_hi, body_lo = m1[["open", "close"]].max(axis=1), m1[["open", "close"]].min(axis=1)
    F["o_wick"] = _cap((((body_lo - m1["low"]) - (m1["high"] - body_hi)) / s0).rolling(3).mean())
    sg = np.sign(r)
    F["o_run"] = _cap(sg * (sg.groupby((sg != sg.shift(1)).cumsum()).cumcount() + 1), 8)
    F["o_stretch"] = _cap((p - p.rolling(60).mean()) / p.rolling(60).std().replace(0, np.nan))

    shock = np.sign(z1) * (z1.abs() - 2.5).clip(lower=0)
    F["o_shock"], F["o_shock_echo"] = shock, shock.shift(1).ewm(halflife=5, min_periods=1).mean() * 5

    r1, r5 = _cap(r / s0), _cap(m5)
    F["o_ac1"] = r1.rolling(240).corr(r1.shift(1)) * r1
    F["o_ac5"] = r5.rolling(720, min_periods=240).corr(r5.shift(5)) * r5
    big = m5.shift(5).abs() >= 1                                  # ход 5 мин назад, исход которого уже известен
    back = (np.sign(p - p.shift(5)) == -np.sign(m5.shift(5))).astype(float).where(big)
    n = big.astype(float).rolling(1440, min_periods=240).sum()
    F["o_return"] = (1 - 2 * (back.fillna(0).rolling(1440, min_periods=240).sum() + 25) / (n + 50)) * _cap(m5) * 5

    slow = np.sqrt((r ** 2).rolling(1440, min_periods=240).mean()).replace(0, np.nan)
    F["e_vol"] = _cap(np.log(s / slow), 2)
    F["e_er"] = (p - p.shift(60)).abs() / r.abs().rolling(60).sum().replace(0, np.nan)
    v5 = (p - p.shift(5)).rolling(240).var()
    F["e_vr"] = _cap(np.log(v5 / (5 * r.rolling(240).var()).replace(0, np.nan)), 2)
    X = pd.DataFrame(F, index=m1.index)[list(DIRS + CONDS)].replace([np.inf, -np.inf], np.nan)
    return X.where(step.rolling(60).sum() >= 50).astype("float32")    # после разрыва — час на разгон


def build_data(candles_dir, log=print, min_rows=None):
    """→ (D: t, asset, otc, y1/y2/y3/y5; X: признаки) по всем парам архива. Вход — по открытию следующей свечи."""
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
        X = features(c).iloc[300:].dropna()
        if X.empty:
            continue
        Y = make_labels(c, horizons=list(HORIZONS), entry="next_open").reindex(X.index)
        d = pd.DataFrame({"t": X.index, "asset": os.path.basename(f)[:-7], "otc": int(f.endswith("_otc_60.csv"))})
        for h in HORIZONS:
            d[f"y{h}"] = Y[f"y{h}"].to_numpy("float32")
        Ds.append(d)
        Xs.append(X.reset_index(drop=True))
    if not Ds:
        raise RuntimeError("В архиве нет пар с достаточной историей")
    D = pd.concat(Ds, ignore_index=True)
    log(f"Fable-only — данные: {D.asset.nunique()} инструментов, {len(D)} свечей, направлений {len(DIRS)}, условий {len(CONDS)}")
    return D, pd.concat(Xs, ignore_index=True)


# ----------------------------- ФАКТОРЫ -------------------------------------------------------------
def design(X, tr):
    """Направления и их произведения с условиями, в единицах разброса на ОБУЧЕНИИ. → (матрица, имена (направление, условие))."""
    O, E = X[list(DIRS)].to_numpy(float), X[list(COND)].to_numpy(float)
    E = np.clip((E - E[tr].mean(0)) / np.maximum(E[tr].std(0), 1e-9), -3, 3)
    M = np.hstack([O] + [O * E[:, [j]] for j in range(E.shape[1])])
    M /= np.maximum(np.sqrt((M[tr] ** 2).mean(0)), 1e-9)          # без вычитания среднего: ноль остаётся «нет мнения»
    return M, [(d, None) for d in DIRS] + [(d, c) for c in COND for d in DIRS]


def name(f):
    return RU[f[0]] + (f" × {RU[f[1]]}" if f[1] else "")


def _score(x, s, hour):
    """Связь фактора с исходом: среднее x·(±1), погрешность по часам, число часов."""
    u = x * s
    b = np.bincount(hour, u - u.mean())
    g = len(b)
    return u.mean(), max(math.sqrt((b ** 2).sum() * _m._few(g)) / len(u), math.sqrt((u ** 2).mean() / len(u))), g


def factor_quality(M, y, hour, blk, ast, tr, va):
    """Качество каждого фактора отдельно: связь с исходом на ОБУЧЕНИИ и ПРОВЕРКЕ, точность сильных значений, устойчивость."""
    s, rows = 2 * y - 1, []
    ht, hv = _m._hours_compact(hour[tr]), _m._hours_compact(hour[va])
    for j in range(M.shape[1]):
        x = M[:, j]
        a, se, g = _score(x[tr], s[tr], ht)
        b, sb, gb = _score(x[va], s[va], hv)
        side, cut = (1 if a >= 0 else -1), np.quantile(np.abs(x[tr]), STRONG)
        u = side * x * s
        big = (np.abs(x) >= cut) & (x != 0)
        acc = [float((u[k & big] > 0).mean()) if (k & big).any() else float("nan") for k in (tr, va)]
        keep = lambda code, on: (np.bincount(code[on], u[on])[np.unique(code[on])] > 0).mean()
        rows.append((side, a / se, 2 * _m.p_one(abs(a), se, g), side * b / sb, _m.p_one(side * b, sb, gb), *acc,
                     float(keep(blk, blk >= 0)), float(keep(ast, tr | va))))
    return pd.DataFrame(rows, columns=["side", "z", "p_train", "z_valid", "p_valid", "acc_train", "acc_valid", "periods", "assets"])


# ----------------------------- МОДЕЛЬ --------------------------------------------------------------
def fit_logit(X, y, lams, iters=100):
    """Логистическая модель без свободного члена для каждой силы сжатия. Вместо точной матрицы вторых производных берётся её
    верхняя граница XᵀX/4: она одна на все шаги и силы, спуск монотонный, а у вероятностей около 50% граница почти точна."""
    G, B, b = X.T @ X / 4, [], np.zeros(X.shape[1])
    for lam in sorted(lams, reverse=True):                        # от сильного сжатия к слабому, с готовой точки
        A = np.linalg.inv(G + lam * np.eye(len(b)))
        for _ in range(iters):
            step = A @ (X.T @ (y - _c._sig(X @ b)) - lam * b)
            b = b + step
            if np.abs(step).max() < 1e-6:
                break
        B.append((lam, b))
    return B


def fit_model(X, y, tr, va):
    """Логистическая модель: веса — по tr, сила сжатия — по va. Не лучше монетки на va → ответ 50%."""
    M, names = design(X, tr)
    best = (math.log(2), None, np.zeros(M.shape[1]))
    for lam, b in fit_logit(M[tr], y[tr], LAMBDA):
        ll = _c._logloss(_c._sig(M[va] @ b), y[va])
        if ll < best[0]:
            best = (ll, lam, b)
    return _c._sig(M @ best[2]), {"lam": best[1], "w": best[2].tolist(), "names": names}, M


def fit_trees(X, y, tr, va):
    """Контроль: градиентный бустинг на свечах и их зеркале, число деревьев — по va. Каждая 5-я минута, как в экзамене признаков."""
    A = X.to_numpy("float32")
    B = A * np.array([-1 if c.startswith("o_") else 1 for c in X.columns], "float32")
    p, _, n = _x.fit_predict(A, B, y, tr, va)
    return p, n


def walk_forward(X, y, hour, blk):
    """Каждый шаг: веса — по прошлому, сжатие — по последнему прошлому периоду, прогноз — на следующий."""
    p, rows = np.full(len(y), np.nan), []
    for f in range(_m.WF_FROM, _m.WF_BLOCKS):
        q = np.nonzero((blk >= 0) & (blk <= f))[0]
        b = blk[q]
        pf, info, _ = fit_model(X.iloc[q], y[q], b < f - 1, b == f - 1)
        te = b == f
        p[q[te]] = pf[te]
        k = q[te][np.abs(pf[te] - 0.5) > 1e-9]
        rows.append((f, info["lam"] is not None, *_m.acc_lo((p[k] > 0.5) == (y[k] == 1), hour[k])))
    return p, rows


def train(D, X, log=print):
    seg, bounds = _c.split_parts(D)
    minute = D.t.to_numpy("datetime64[m]").astype(np.int64)
    ast_all, otc = pd.factorize(D.asset)[0], D.otc.to_numpy()
    out = {"version": 1, "trained_at": datetime.now(timezone.utc).isoformat(), "bounds": {m: [str(x) for x in b] for m, b in bounds.items()},
           "fit": {}, "periods": {}, "dups": {}}
    for m in sorted(bounds):
        early = np.nonzero((otc == m) & ((seg == 0) | (seg == 1)))[0]
        blk_all = np.full(len(D), -1)
        blk_all[early], out["periods"][m] = _m.periods(D.t.to_numpy()[early])
        R = np.corrcoef(X[list(DIRS)].to_numpy(float)[(otc == m) & (seg == 0)].T)
        out["dups"][m] = [(DIRS[i], DIRS[j], float(R[i, j])) for i, j in zip(*np.triu_indices(len(DIRS), 1)) if abs(R[i, j]) >= _m.DUP_CORR]
        for h in HORIZONS:
            t0 = time.time()
            y_all = D[f"y{h}"].to_numpy(float)
            idx = np.nonzero((otc == m) & (seg >= 0) & ~np.isnan(y_all) & (minute % h == 0))[0]
            sg, y, Xh, hour = seg[idx], y_all[idx], X.iloc[idx], _m._hours(D.t.to_numpy()[idx])
            tr, va, vt = sg == 0, sg == 1, sg == 2
            if tr.sum() < 1000 or va.sum() < 500 or vt.sum() < 300:
                log(f"{_m.MARKET_RU[m]} {h} мин: мало данных")
                continue
            p, info, M = fit_model(Xh, y, tr, va)
            five = minute[idx] % _x.STRIDE == 0
            pt = np.full(len(y), 0.5)
            pt[five], trees = fit_trees(Xh[five], y[five], tr[five], va[five])
            wp, wf = walk_forward(Xh, y, hour, blk_all[idx])
            cal = lambda q: _m.calibration_audit(q, y, hour)
            out["fit"][(m, h)] = {**info, "trees": trees, "factors": factor_quality(M, y, hour, blk_all[idx], ast_all[idx], tr, va),
                                  "exam": _m._exam(D, idx, p, y, hour, m, va, vt), "exam_trees": _m._exam(D, idx[five], pt[five], y[five], hour[five], m, va[five], vt[five]),
                                  "ll": (_c._logloss(p[vt], y[vt]), _c._logloss(pt[vt & five], y[vt & five])),
                                  "calib": cal(np.where(vt, p, np.nan)), "calib_wf": cal(wp), "wf": wf}
            log(f"{_m.MARKET_RU[m]} {h} мин: сейф {_m._pc(out['fit'][(m, h)]['exam']['all'][0])}, "
                f"безубыток {_m._pc(_c.BREAKEVEN[m])} ({time.time() - t0:.0f} с)")
    for m in sorted(bounds):                                  # поправка на число проверок: все факторы × экспирации рынка
        F = [f["factors"] for (o, _), f in out["fit"].items() if o == m]
        if F:
            ok = _m.bh(np.concatenate([f.p_train for f in F]))
            good = _m.bh(np.where(ok, np.concatenate([f.p_valid for f in F]), np.nan))
            for f, o, g in zip(F, ok.reshape(len(F), -1), good.reshape(len(F), -1)):
                f["proven"], f["confirmed"] = o, g
                f["stable"] = f.periods >= _m.STABLE_SHARE
    return out


# ----------------------------- ОТЧЁТ ---------------------------------------------------------------
def report(out):
    pc = _m._pc
    L = [f"# Fable-only: собственные признаки и модель — {out['trained_at'][:16].replace('T', ' ')} UTC", "",
         "Голоса WOG не используются. На сигналы не влияет. Веса — по ОБУЧЕНИЮ, сжатие и порог — по ПРОВЕРКЕ, точность — по СЕЙФУ.",
         "Части (обучение | проверка | сейф): " + "; ".join(
             f"{_m.MARKET_RU[m]} " + " | ".join(f"{pd.Timestamp(x):%d.%m}" for x in b[:3]) + f" — {pd.Timestamp(b[3]):%d.%m}"
             for m, b in out["bounds"].items())]
    for (m, h), f in out["fit"].items():
        e = f["exam"]
        L += ["", f"## {_m.MARKET_RU[m]}, {h} мин — " + ("✅ экзамен сдан" if e["approved"] else "❌ экзамен не сдан")]
        for ex, on, ll, nm in ((e, f["lam"] is not None, f["ll"][0], "модель"), (f["exam_trees"], f["trees"] > 0, f["ll"][1], "контроль, деревья")):
            line = f"- {nm}: " + (f"СЕЙФ {pc(ex['all'][0])} (нижн. {pc(ex['all'][1])}, n {ex['all'][2]})" if on else "не лучше монетки на ПРОВЕРКЕ, ответ 50%")
            line += f", логлосс {ll:.5f} (монетка {math.log(2):.5f}), безубыток {pc(ex['be'])}"
            if on:
                line += (f"; с порогом ПРОВЕРКА {pc(ex['valid'][0])} → СЕЙФ {pc(ex['vault'][0])} (нижн. {pc(ex['vault'][1])}, n {ex['vault'][2]})"
                         if ex["vault"] else "; ни один порог не выше безубытка → NO TRADE")
            L.append(line)
        start = out["periods"][m]
        L.append("- walk-forward: " + ", ".join(f"с {pd.Timestamp(start[b]):%d.%m %H:%M} " + (f"{pc(a)} (n {n})" if on and n else "нет мнения")
                                                for b, on, a, _, n in f["wf"]))
        L += [_m.calib_line(f["calib"], "вероятности, СЕЙФ"), _m.calib_line(f["calib_wf"], "вероятности, walk-forward")]
        q = f["factors"].assign(name=[name(x) for x in f["names"]])
        ok = q[q.proven].sort_values("p_train")
        L.append(f"- факторов {len(q)}: доказано на ОБУЧЕНИИ {len(ok)}, подтверждено на ПРОВЕРКЕ {int(ok.confirmed.sum())}, "
                 f"из них устойчивы по времени {int((ok.confirmed & ok.stable).sum())}")
        L += [f"  - {x.name} ({'по ходу' if x.side > 0 else 'против'}): сильные значения {pc(x.acc_train)} → {pc(x.acc_valid)}, "
              f"держит сторону в {x.periods * 100:.0f}% периодов и у {x.assets * 100:.0f}% пар " + ("✅" if x.confirmed else "❌")
              for x in ok.head(8).itertuples(index=False)]
    L += ["", f"## Повторы (корреляция направлений от {_m.DUP_CORR:.2f})"]
    for m, r in out["dups"].items():
        L.append(f"{_m.MARKET_RU[m]}: " + ("нет" if not r else "; ".join(f"{RU[a]} ↔ {RU[b]} {c:.2f}" for a, b, c in r)))
    return "\n".join(L)


def run(candles_dir, out_dir, log=print):
    """Полный расчёт. Отчёт — <out_dir>/research/fable_core_report_*.md, факторы — fable_core_factors.csv."""
    t0 = time.time()
    D, X = build_data(candles_dir, log=log)
    out = train(D, X, log=log)
    txt, rdir = report(out), os.path.join(out_dir, "research")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, MODEL_FILE), "wb") as fh:
        pickle.dump(out, fh)
    pd.concat([f["factors"].assign(рынок=_m.MARKET_RU[m], мин=h, фактор=[name(x) for x in f["names"]]) for (m, h), f in out["fit"].items()]
              ).to_csv(os.path.join(rdir, "fable_core_factors.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(rdir, f"fable_core_report_{datetime.now(timezone.utc):%Y%m%d_%H%M}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    log(f"Fable-only готов за {time.time() - t0:.0f} с")
    return out, txt
