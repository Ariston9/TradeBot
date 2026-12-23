"""Безопасное обновление центра решений и строгий допуск (23.12). На сигналы влияет через допуск и выбор модели.

1. ЗАМЕНА МОДЕЛИ. Раньше обучение раз в сутки всегда заменяло модель. Теперь новая модель заменяет прежнюю, только если
   точнее предсказывает на свечах, которые не участвовали в обучении ни одной из них (СЕЙФ новой модели, начиная с конца
   ПРОВЕРКИ прежней). Мера — логлосс по 1, 2 и 3 минутам, рынки REAL и OTC — с равным весом; погрешность — по часам,
   потому что соседние свечи и пары в один час зависимы. Нет доказанного выигрыша — остаётся прежняя модель.
   Без сравнения модель ставится, только если прежней нет или она несовместима с кодом (другие методы, экспирация FORCED).

2. ДОПУСК. Экзамен, который повторяют каждый день на почти тех же свечах, рано или поздно сдаётся случайно. Теперь допуск —
   две сдачи ПОДРЯД на периодах без общих свечей: первый — СЕЙФ при обучении, следующие — только свечи после обучения,
   модель и порог при этом заморожены. Период оценивается один раз, когда набралось нужное число сделок. Несданный
   период снимает допуск. Направление («центр против FORCED») дополнительно должно быть выше безубытка.

Журнал периодов хранится в самой модели: model["periods"][(вид, рынок, экспирация)] = [{"from", "to", "n", "acc", "lo", "ok"}].
"""
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

EXAM_VERSION = 1
REPLACE_Z = 1.64          # насколько уверенно новая модель должна быть лучше (погрешностей): ошибочная замена ≤ 5%
WORSE_Z = -1.64           # и ни на одном рынке не хуже прежней с той же уверенностью
MIN_HOURS = 24            # часов общих новых свечей на рынке, чтобы его сравнивать
BLOCK_N = (200, 1000)     # сделок в следующем периоде: как в сейфе, но в этих пределах
BLOCK_ALWAYS = 3000       # свечей в следующем периоде экзамена направления
KIND_RU = {"signal": "сигналы центра", "forced": "фильтр FORCED", "always": "направление"}


def _c():
    try:
        from wog import ai_center as c
    except ImportError:
        import ai_center as c
    return c


def twice(periods):
    """Допуск: два последних периода сданы подряд."""
    return len(periods) >= 2 and bool(periods[-1]["ok"] and periods[-2]["ok"])


def methods_signature():
    c = _c()
    return sorted(f"{k}: {n}" for k, (_, methods) in c.MODULES.items() for n in methods)


# ----------------------------- прогнозы готовой модели на таблице обучения -----------------------------
def table_for(model, D):
    """Таблица с оценками модулей в том виде, в каком модель обучена (исходные голоса или с переворотом методов)."""
    inv = [x for x in D.columns if x.startswith("inv_mod_")]
    if not inv:
        return D
    if not model.get("invert"):
        return D.drop(columns=inv)
    return D.drop(columns=[x[4:] for x in inv]).rename(columns={x: x[4:] for x in inv})


def predict(model, T):
    """{экспирация: P(BUY)} для строк таблицы T (см. table_for)."""
    c = _c()
    X = c.design(T[[f"mod_{k}" for k in c.MOD_KEYS]].to_numpy(float), T.mregime.values, T.otc.values, model["regimes"])
    return {h: c._pair_apply(X @ np.asarray(w) + b0, T.asset.values, model["pair"][h]["cal"])
            for h, (w, b0, _) in model["w"].items()}


def _predict_forced(fm, T, d):
    c = _c()
    X = c.forced_design(T[[f"mod_{k}" for k in c.MOD_KEYS]].to_numpy(float), T[c.FORCED_RAW].to_numpy(float), d,
                        T.mregime.values, fm["regimes"])
    return c._sig(((X - np.asarray(fm["mu"])) / np.asarray(fm["sd"])) @ np.asarray(fm["w"]) + fm["b"])


# ----------------------------- 1. новая модель против прежней -----------------------------
def incompatible(old):
    """Почему прежнюю модель нельзя оставить без сравнения (None — можно сравнивать)."""
    c = _c()
    if not old:
        return "прежней модели нет"
    if old.get("modules") != c.MOD_KEYS or old.get("methods", methods_signature()) != methods_signature():
        return "в коде изменился список методов"
    if old.get("invert_candidate") != c.candidate_signature():
        return "сменился список кандидатов на переворот методов"
    if old.get("sym") != c.SYMMETRIC or "always" not in old or not old.get("w"):
        return "прежняя модель старого формата"
    if old.get("forced_h", c.FORCED_H) != c.FORCED_H:
        return f"сменилась экспирация FORCED ({old['forced_h']} → {c.FORCED_H} мин)"
    return None


def compare(old, new, D):
    """Новая против прежней на свечах, которых не было в обучении обеих. → {"better", "z", "markets", "text"}."""
    markets, lines = {}, []
    for m in (0, 1):
        if m not in new["bounds"] or m not in old["bounds"]:
            continue
        start = max(pd.Timestamp(old["bounds"][m][2]), pd.Timestamp(new["bounds"][m][2]))
        T = D[(D.otc.values == m) & (D.t.values >= np.datetime64(start))]
        if T.empty:
            continue
        po, pn = predict(old, table_for(old, T)), predict(new, table_for(new, T))
        diffs, acc = [], []
        for h in sorted(set(po) & set(pn)):
            y = T[f"y{h}"].to_numpy(float)
            ll = [-(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1))) for p in (po[h], pn[h])]
            diffs.append(ll[0] - ll[1])                                 # > 0 — новая точнее
            ok = ~np.isnan(y)
            acc.append([float(((p[ok] >= 0.5) == (y[ok] == 1)).mean()) for p in (po[h], pn[h])])
        if not diffs:
            continue
        d = np.nanmean(np.vstack(diffs), axis=0) if len(diffs) > 1 else diffs[0]
        ok = ~np.isnan(d)
        g = pd.DataFrame({"h": T.t.values[ok].astype("datetime64[h]"), "d": d[ok]}).groupby("h").d.agg(["sum", "size"])
        if len(g) < MIN_HOURS:
            lines.append(f"  {'OTC' if m else 'реальные'}: общих новых часов {len(g)}, нужно {MIN_HOURS} — не сравниваем")
            continue
        n, mean = g["size"].sum(), g["sum"].sum() / g["size"].sum()
        se = float(np.sqrt(((g["sum"] - mean * g["size"]) ** 2).sum()) / n)
        markets[m] = (float(mean), se)
        a = np.mean(acc, axis=0)
        lines.append(f"  {'OTC' if m else 'реальные'}: свечей {n} за {len(g)} ч с {start:%d.%m %H:%M}; точность прежней {a[0] * 100:.1f}%, "
                     f"новой {a[1] * 100:.1f}%; выигрыш новой {mean * 1e5:+.1f}e-5 ± {se * 1e5:.1f}e-5")
    if not markets:
        return {"better": False, "z": float("nan"), "markets": {}, "text": lines + ["  сравнить не на чем — остаётся прежняя модель"]}
    mean = np.mean([v[0] for v in markets.values()])
    se = np.sqrt(sum(v[1] ** 2 for v in markets.values())) / len(markets)
    z = float(mean / se) if se > 0 else 0.0
    worse = [m for m, (a, s) in markets.items() if s > 0 and a / s < WORSE_Z]
    better = z >= REPLACE_Z and not worse
    lines.append(f"  итог: {z:+.1f} погрешности (для замены нужно ≥ {REPLACE_Z})"
                 + (f"; хуже на рынке {', '.join('OTC' if m else 'реальные' for m in worse)}" if worse else "")
                 + (" → ✅ новая модель точнее" if better else " → остаётся прежняя модель"))
    return {"better": bool(better), "z": z, "markets": markets, "text": lines}


# ----------------------------- 2. допуск: две сдачи подряд -----------------------------
def start_periods(model):
    """Первый период — СЕЙФ при обучении. Вызывается один раз для модели; дальше периоды только добавляются."""
    c = _c()
    P, B = {}, model["bounds"]
    span = lambda m: {"from": str(B[m][2]), "to": str(B[m][3])}
    for (m, h), e in (model.get("exam") or {}).items():
        a, n, lo = e["vault"]
        P[("signal", m, h)] = [dict(span(m), n=int(n), acc=float(a), lo=float(lo), ok=bool(model["approved"].get((m, h))))]
    for m, fm in (model.get("forced") or {}).items():
        if fm.get("exam"):
            a, n, lo = fm["exam"]["vault"]
            P[("forced", m, 0)] = [dict(span(m), n=int(n), acc=float(a), lo=float(lo), ok=bool(fm["approved"]))]
    for (m, h), a in (model.get("always") or {}).items():
        acc, n = float(a["acc_vault"][0]), int(a["n_vault"])
        lo = c._wilson_lo(int(round(acc * n)), n)
        P[("always", m, h)] = [dict(span(m), n=n, acc=acc, lo=float(lo), ok=bool(a["approved"] and lo > c.BREAKEVEN[m]))]
    model["periods"], model["exam_v"], model["forced_h"], model["methods"] = P, EXAM_VERSION, c.FORCED_H, methods_signature()


def _blocks(t, rows, size, start):
    """Строки rows после start по времени, по size штук; одна минута в два периода не попадает. Неполный хвост ждёт."""
    rows = rows[t[rows] > start]
    rows = rows[np.argsort(t[rows], kind="stable")]
    while len(rows) >= size:
        end = t[rows[size - 1]]
        cut = int(np.searchsorted(t[rows], end, side="right"))
        yield rows[:cut]
        rows = rows[cut:]


def forward(model, D):
    """Экзамен замороженной модели на свечах после её обучения: добавляет завершённые периоды. → сколько добавлено."""
    c = _c()
    added = 0
    purge = np.timedelta64(c.PURGE_MIN, "m")
    for m in (0, 1):
        keys = [k for k in model["periods"] if k[1] == m]
        if not keys:
            continue
        since = min(np.datetime64(pd.Timestamp(model["periods"][k][-1]["to"])) for k in keys)
        T = table_for(model, D[(D.otc.values == m) & (D.t.values > since)])
        if T.empty:
            continue
        t, assets, be = T.t.values.astype("datetime64[ns]"), T.asset.values, c.BREAKEVEN[m]
        P = predict(model, T)
        lean = np.sign(np.nan_to_num(T.forced_lean.to_numpy(float)))
        for key in keys:
            kind, _, h = key
            hist = model["periods"][key]
            start = np.datetime64(pd.Timestamp(hist[-1]["to"])) + purge
            size = int(np.clip(hist[0]["n"], *BLOCK_N))
            if kind == "always":
                y = T[f"y{h}"].to_numpy(float)
                d = np.where(P[h] >= 0.5, 1, -1)
                sel = ~np.isnan(y) & (lean != 0) & (pd.to_datetime(T.t).dt.minute.to_numpy() % c.ALWAYS_STRIDE == 0)
                size = BLOCK_ALWAYS
            elif kind == "signal":
                y = T[f"y{h}"].to_numpy(float)
                d = np.where(P[h] >= 0.5, 1, -1)
                sel = c.thin(assets, t, d, ~np.isnan(y) & (t > start) & (np.abs(P[h] - 0.5) >= model["thr"][(m, h)]))
            else:
                fm = model["forced"][m]
                y, d = T[f"y{model['forced_h']}"].to_numpy(float), lean
                base = ~np.isnan(y) & (t > start) & (lean != 0) & (T.forced_ok.to_numpy(float) == 1)
                sel = c.thin(assets, t, d, base & (_predict_forced(fm, T, np.where(d == 0, 1, d)) >= fm["thr"]))
                rest = c.thin(assets, t, d, base) & (T.mregime.astype(object).to_numpy() != "SIDEWAYS")
            hit = (y == 1) == (d > 0)
            for b in _blocks(t, np.nonzero(sel)[0], size, start):
                k, n = int(hit[b].sum()), len(b)
                lo = float(c._wilson_lo(k, n))
                ok = lo > be
                if kind == "always":                                    # и прав чаще FORCED там, где они расходятся
                    dis = b[d[b] != lean[b]]
                    ok = ok and len(dis) >= c.ALWAYS_MIN_DIS and c._wilson_lo(int(hit[dis].sum()), len(dis)) > 0.5
                if kind == "forced":                                    # и лучше FORCED без фильтра на тех же свечах
                    r = rest & (t >= t[b[0]]) & (t <= t[b[-1]])
                    ok = ok and k / n > float(hit[r].mean() if r.any() else 0.0)
                hist.append({"from": str(pd.Timestamp(t[b[0]])), "to": str(pd.Timestamp(t[b[-1]])), "n": n, "acc": k / n,
                             "lo": lo, "ok": bool(ok)})
                added += 1
    return added


def apply_approvals(model):
    """Допуск в полях, которые читает бот: только две сдачи подряд."""
    for (kind, m, h), hist in model["periods"].items():
        ok = twice(hist)
        if kind == "signal":
            model["approved"][(m, h)] = ok
        elif kind == "forced":
            model["forced"][m]["approved"] = ok
        else:
            model["always"][(m, h)]["approved"] = ok


def periods_text(model):
    c = _c()
    out = []
    for (kind, m, h), hist in sorted(model["periods"].items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        name = f"{KIND_RU[kind]}, {'OTC' if m else 'реальные'}, {h or model['forced_h']} мин"
        out.append(f"- {name}: " + " → ".join(f"{p['acc'] * 100:.1f}% (n {p['n']}, нижн. {p['lo'] * 100:.1f}%, по {pd.Timestamp(p['to']):%d.%m %H:%M}) "
                                              + ("✅" if p["ok"] else "❌") for p in hist[-4:])
                   + f"; безубыток {c.BREAKEVEN[m] * 100:.1f}% → " + ("ДОПУЩЕНО" if twice(hist) else "не допущено"))
    return out or ["- экзаменовать нечего: на ПРОВЕРКЕ ни один порог не прошёл"]


# ----------------------------- итог обучения: какую модель оставить -----------------------------
def finish(new, rep, D, out_dir, log=print, extra_head=(), t_start=None):
    """Сравнить новую модель с прежней, провести экзамен на новых свечах, записать модель и отчёт. → (модель в работе, отчёт)."""
    c = _c()
    t_start = time.time() if t_start is None else t_start
    rdir = os.path.join(out_dir, "research")
    path = os.path.join(rdir, c.MODEL_FILE)
    try:
        with open(path, "rb") as fh:
            old = pickle.load(fh)
    except FileNotFoundError:
        old = None
    except Exception as e:                                              # файл повреждён — работать на нём всё равно нельзя
        log(f"⚠️ Прежняя модель центра не читается: {type(e).__name__}: {e}")
        old = None
    start_periods(new)
    why = incompatible(old)
    if why:
        replace, cmp_ = True, [f"  без сравнения: {why}"]
    else:
        r = compare(old, new, D)
        replace, cmp_ = r["better"], r["text"]
    if replace:
        model = new
    else:
        model = old
        if model.get("exam_v") != EXAM_VERSION:                         # модель до 23.12: её прежний экзамен — первый период
            start_periods(model)
        forward(model, D)
    apply_approvals(model)
    model["checked_at"] = datetime.now(timezone.utc).isoformat()
    yes = lambda items: ", ".join(items) or "ничего"
    mk = lambda m: "OTC" if m else "реальные"
    span = "; ".join(f"{mk(m)} {pd.Timestamp(b[0]):%d.%m} | {pd.Timestamp(b[1]):%d.%m %H:%M} | {pd.Timestamp(b[2]):%d.%m %H:%M} — "
                     f"{pd.Timestamp(b[3]):%d.%m %H:%M}" for m, b in model["bounds"].items())
    head = [f"# Центр решений AI Engine — обучение и проверка {datetime.now(timezone.utc):%d.%m.%Y %H:%M} UTC", "",
            f"В работе: {'НОВАЯ модель' if replace else 'ПРЕЖНЯЯ модель от ' + model['trained_at'][:16].replace('T', ' ') + ' UTC'}",
            "Новая модель против прежней (свечи, которых не было в обучении обеих):", *cmp_, "",
            f"Данные: {D.asset.nunique()} инструментов, {len(D)} свечей. Части модели в работе (обучение | проверка | сейф): {span}",
            "Допуск — две сдачи подряд на разных периодах, выше безубытка:", *periods_text(model),
            "Допущено к торговле (рынок × экспирация): "
            + yes([f"{mk(m)} {h} мин" for (m, h), v in sorted(model["approved"].items()) if v]),
            "Фильтр FORCED допущен: " + yes([mk(m) for m, v in model["forced"].items() if v.get("approved")]),
            "Экзамен направления сдан: " + yes([f"{mk(m)} {h} мин" for (m, h), v in sorted(model["always"].items()) if v.get("approved")]),
            *extra_head, f"Время: {time.time() - t_start:.0f} с", "",
            "## Обучение новой модели (✅ ниже — только первая сдача)" + ("" if replace else " — в работу не поставлена"), ""]
    txt = "\n".join(head + rep)
    os.makedirs(rdir, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(model, fh)
    if replace and os.path.exists(path):
        os.replace(path, path + ".prev")
    os.replace(tmp, path)                                               # бот не прочитает недописанный файл
    with open(os.path.join(rdir, f"center_report_{datetime.now(timezone.utc):%Y%m%d_%H%M}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    log(f"Центр решений: {'поставлена новая модель' if replace else 'оставлена прежняя модель'} → {path}")
    for x in cmp_:
        log(x)
    return model, txt
