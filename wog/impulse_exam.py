"""ЭКЗАМЕН ОДНОГО ПРАВИЛА (22.12): против импульсной свечи ≥ 2 ATR, реальные пары, 2 и 3 мин. Только отчёт, сигналы не меняются.
Запуск в Colab: ai_impulse_exam().

Правило взято из оценки методов (method_intel) без подбора: порог 2 ATR и экспирации здесь не меняются.
Экзамен — на свечах, по которым метод не выбирали: всё до начала данных центра, СЕЙФ оценки методов и всё после неё.
Границы один раз берутся из method_model.pkl и сохраняются в impulse_exam_bounds.json: новая оценка методов их не сдвинет.
Сдано, если на этих свечах вместе нижняя граница точности выше безубытка и каждая большая часть тоже выше безубытка.
Погрешность — по часам (пары движутся вместе) и с поправкой на две экспирации.
«Вход на минуту позже» показывает, сколько перевеса остаётся при опоздании: перевес, живущий одно мгновение, не поймать.
"""
import glob
import json
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    from wog import ai_center as _c, indicators as _ind, method_intel as _m
except ImportError:
    import ai_center as _c
    import indicators as _ind
    import method_intel as _m

RULE = ("candles", "против импульсной свечи ≥ 2 ATR")
HORIZONS = (2, 3)
Z = 2.24                    # 95% с поправкой на две проверки (2 и 3 мин)
MIN_N = 300                 # сделок на экзамене — меньше не решаем
MIN_PART = 100              # часть экзамена от стольких сделок должна сама быть выше безубытка
BOUNDS_FILE = "impulse_exam_bounds.json"
PARTS = ("до данных центра", "сейф", "после оценки методов")
SEEN = "по этим свечам метод выбран"


def load_bounds(rdir):
    """Начало данных центра, начало сейфа и конец данных оценки методов (реальные пары)."""
    path = os.path.join(rdir, BOUNDS_FILE)
    if not os.path.exists(path):
        src = os.path.join(rdir, _m.MODEL_FILE)
        if not os.path.exists(src):
            raise RuntimeError("Нет оценки методов: сначала ai_methods_train()")
        with open(src, "rb") as fh:
            b = pickle.load(fh)["bounds"][0]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"start": b[0], "vault": b[2], "end": b[3]}, fh)
    with open(path, encoding="utf-8") as fh:
        return {k: pd.Timestamp(v) for k, v in json.load(fh).items()}


def build(candles_dir, log=print):
    """Сделки правила по всему архиву реальных пар: время, пара, направление, исход при входе сразу и на минуту позже."""
    from wog_ai import research as rs
    from wog_ai.ai_engine import stitch
    from wog_ai.feature_engineering import make_labels
    fn, frames, total = _c.MODULES[RULE[0]][1][RULE[1]], [], 0
    first = last = None
    for f in sorted(glob.glob(os.path.join(candles_dir, "*_60.csv"))):
        if f.endswith("_otc_60.csv"):
            continue
        c = pd.read_csv(f, parse_dates=["datetime"], date_format="ISO8601").drop_duplicates("datetime", keep="last")
        c = c.set_index("datetime").sort_index()[["open", "high", "low", "close"]].astype(float)
        if len(c) < _c.CENTER_MIN_ROWS:
            continue
        c, _ = stitch(c)
        F = rs.build_features(c, levels=False).iloc[300:]
        if F.empty:
            continue
        total += len(F)
        first = F.index[0] if first is None else min(first, F.index[0])
        last = F.index[-1] if last is None else max(last, F.index[-1])
        d = np.nan_to_num(np.asarray(fn(F), float))
        F = F[d != 0]
        Y = make_labels(c, horizons=list(HORIZONS), entry="next_open")
        out = pd.DataFrame({"t": F.index, "d": d[d != 0]})
        for h in HORIZONS:
            out[f"y{h}"] = Y[f"y{h}"].reindex(F.index).to_numpy(float)
            out[f"late{h}"] = Y[f"y{h}"].reindex(F.index + pd.Timedelta(minutes=1)).to_numpy(float)
        out["asset"] = os.path.basename(f)[:-7]
        frames.append(out)
    if not frames:
        raise RuntimeError("В архиве нет реальных пар с достаточной историей")
    D = pd.concat(frames, ignore_index=True)
    log(f"Экзамен правила: {len(frames)} реальных пар, {total} свечей {first:%d.%m.%Y} — {last:%d.%m.%Y}, свечей с импульсом {len(D)}")
    return D


def split(t, b):
    """Часть экзамена для каждой свечи; рядом с границами — пауза, чтобы исходы частей не пересекались."""
    pg = pd.Timedelta(minutes=_c.PURGE_MIN)
    t = pd.Series(pd.to_datetime(np.asarray(t)))
    return np.select([t < b["start"] - pg, (t >= b["start"]) & (t < b["vault"] - pg), (t >= b["vault"]) & (t <= b["end"]),
                      t > b["end"] + pg], [PARTS[0], SEEN, PARTS[1], PARTS[2]], default="пауза")


def score(D, sel, h, late=False):
    """Точность, нижняя граница и n. Подряд идущие сигналы пары в одну сторону — одна сделка; ничьи не считаются."""
    y = D[f"{'late' if late else 'y'}{h}"].to_numpy()
    sel = _c.thin(D.asset.to_numpy(), D.t.to_numpy("datetime64[ns]"), D.d.to_numpy(), sel) & ~np.isnan(y)
    n = int(sel.sum())
    if not n:
        return float("nan"), float("nan"), 0
    hit = (y[sel] == 1) == (D.d.to_numpy()[sel] > 0)
    hour = np.unique(D.t.to_numpy("datetime64[h]")[sel], return_inverse=True)[1]
    p, se, _ = _m.cell_stats(hit, hour, np.zeros(n, np.int64), 1)
    n_eff = 0.25 / se[0] ** 2
    return float(p[0]), float(_ind.wilson_lo(p[0] * n_eff, n_eff, Z)), n


def examine(D, b):
    """→ {экспирация: точности по частям, итог, вход позже, по месяцам, сдано ли}."""
    D = D.sort_values(["asset", "t"]).reset_index(drop=True)
    part = split(D.t, b)
    fresh = np.isin(part, PARTS)
    month = D.t.dt.strftime("%Y-%m").to_numpy()
    be, res = _c.BREAKEVEN[0], {}
    for h in HORIZONS:
        r = {"parts": {k: score(D, part == k, h) for k in PARTS + (SEEN,)}, "exam": score(D, fresh, h),
             "late": score(D, fresh, h, late=True),
             "months": {k: score(D, fresh & (month == k), h) for k in sorted(set(month[fresh]))}}
        big = [r["parts"][k][0] for k in PARTS if r["parts"][k][2] >= MIN_PART]
        r["enough"] = r["exam"][2] >= MIN_N
        r["passed"] = bool(r["enough"] and r["exam"][1] > be and all(p > be for p in big))
        res[h] = r
    return res


def report(res, b):
    pc = _m._pc
    line = lambda name, s: f"- {name}: {pc(s[0])} (нижн. {pc(s[1])}, сделок {s[2]})"
    be = _c.BREAKEVEN[0]
    L = [f"# Экзамен правила «{RULE[1]}» — реальные пары, {datetime.now(timezone.utc):%d.%m.%Y %H:%M} UTC", "",
         f"Безубыток {pc(be)}. Метод выбран по свечам {b['start']:%d.%m.%Y} — {b['vault']:%d.%m.%Y}, в экзамен они не входят. "
         "На сигналы бота не влияет.", ""]
    for h, r in res.items():
        verdict = "✅ СДАНО" if r["passed"] else "❌ НЕ СДАНО" if r["enough"] else f"⏳ мало сделок (нужно {MIN_N})"
        L += [f"## {h} мин — {verdict}", line("экзамен, всё вместе", r["exam"])]
        L += [line(k, r["parts"][k]) for k in PARTS]
        L += [line("вход на минуту позже", r["late"]), line(f"для сравнения, {SEEN}", r["parts"][SEEN]),
              "- по месяцам: " + ("; ".join(f"{k} {pc(s[0])} ({s[2]})" for k, s in r["months"].items()) or "—"), ""]
    return "\n".join(L)


def run(candles_dir, out_dir, log=print):
    """Полный расчёт. Отчёт — <out_dir>/research/impulse_report_*.md."""
    t0 = time.time()
    rdir = os.path.join(out_dir, "research")
    b = load_bounds(rdir)
    res = examine(build(candles_dir, log=log), b)
    txt = report(res, b)
    with open(os.path.join(rdir, f"impulse_report_{datetime.now(timezone.utc):%Y%m%d_%H%M}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    log(f"Экзамен правила готов за {time.time() - t0:.0f} с")
    return res, txt
