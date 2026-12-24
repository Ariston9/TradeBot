# ======================================================================
# «СИГНАЛЫ ГЛАЗАМИ ЦЕНТРА»: ПОВТОРЯЕТСЯ ЛИ РАЗНИЦА (24.12.2026)
#
# Отчёт ai_signal_features (c14) сравнивает выигрыш сигналов, когда метод был ЗА направление и когда ПРОТИВ. Методов около 30, сигналов
# мало, поэтому часть больших разниц появляется случайно. Здесь та же разница считается на данных, которых в отчёте нет:
#   • журнал центра — остальные свечи ai_votes с живой ценой, сделка по направлению центра;
#   • архив — свечи после обучения модели центра; считается при её обучении (раз в сутки) → research/method_check.json.
# REAL и OTC считаются отдельно, итог — с весами по доле рынков в сигналах отчёта. Только отчёт: сигналы не меняются.
# ======================================================================
import json, os

import numpy as np
import pandas as pd

FILE = "method_check.json"
MIN_GROUP = 30            # меньше сделок «за» или «против» — разницу не считаем
MIN_EFFECT = 0.03         # разница меньше 3 пунктов сигналу не поможет, даже если она настоящая
MAX_ERR = 0.08            # погрешность больше 8 пунктов — данных мало, ни «да», ни «нет»


def groups(win, side):
    """[выигрышей ЗА, всего ЗА, выигрышей ПРОТИВ, всего ПРОТИВ]; side — голос метода × направление сделки."""
    win, side = np.asarray(win), np.asarray(side)
    f, a = side > 0, side < 0
    return [int(win[f].sum()), int(f.sum()), int(win[a].sum()), int(a.sum())]


def diff(by_market, share):
    """Разница «за − против» и её погрешность (95%) по рынкам {0: groups, 1: groups} с весами share. Мало сделок — None."""
    d = var = 0.0
    for m, w in share.items():
        if not w:
            continue
        wf, nf, wa, na = (by_market or {}).get(m) or (0, 0, 0, 0)
        if min(nf, na) < MIN_GROUP:
            return None
        pf, pa = wf / nf, wa / na
        d += w * (pf - pa)
        var += w * w * (pf * (1 - pf) / nf + pa * (1 - pa) / na)
    return d, 1.96 * var ** 0.5


def repeats(base, other):
    """Повторилась ли разница base на других данных other = (разница, погрешность): "да" / "нет" / "мало"."""
    if other is None:
        return "мало"
    d, err = other
    if d * base > 0 and abs(d) >= MIN_EFFECT and abs(d) > err:
        return "да"
    return "мало" if err > MAX_ERR else "нет"


def verdict(checks):
    """Итог по проверкам на других данных: повторилась — все, где данных хватает, ответили «да»."""
    if "нет" in checks:
        return "❌ не повторилась"
    return "✅ повторилась" if "да" in checks else "❔ данных пока мало"


def by_chance(win, sides, min_n, gap=0.08, rounds=1000):
    """Сколько методов показали бы разницу ≥ gap при случайных итогах (итоги перемешиваются между сигналами)."""
    F, A = (sides > 0).astype(float), (sides < 0).astype(float)
    ok = (F.sum(0) >= min_n) & (A.sum(0) >= min_n)
    if not ok.any():
        return 0.0
    F, A = F[:, ok] / F[:, ok].sum(0), A[:, ok] / A[:, ok].sum(0)
    rng, y = np.random.default_rng(0), np.asarray(win, float)
    W = np.stack([rng.permutation(y) for _ in range(rounds)])
    return float((np.abs(W @ F - W @ A) >= gap).sum(1).mean())


def archive_check(model, T, votes, predict):
    """{экспирация: {рынок: {метод: groups}}} на свечах после обучения модели. T — таблица центра, votes — голоса методов в том же порядке."""
    start = {m: pd.Timestamp(b[1]) for m, b in model["bounds"].items()}
    new = np.zeros(len(T), bool)
    for m, t in start.items():
        new |= (T["otc"].to_numpy() == m) & (T["t"] >= t).to_numpy()
    out = {}
    for h, p in predict(model, T).items():
        y, d = T[f"y{h}"].to_numpy(float), np.where(p >= 0.5, 1, -1)
        for m in start:
            k = new & ~np.isnan(y) & (T["otc"].to_numpy() == m)
            win = (y[k] == 1) == (d[k] > 0)
            out.setdefault(str(h), {})[str(m)] = {c: groups(win, votes[c].to_numpy()[k] * d[k]) for c in votes}
    return {"model": model["trained_at"], "from": {str(m): str(t) for m, t in start.items()}, "to": str(T["t"].max()), "h": out}


def save(out_dir, res):
    path = os.path.join(out_dir, "research", FILE)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def load(out_dir):
    try:
        with open(os.path.join(out_dir, "research", FILE), encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, ValueError):
        return None


def journal_check(V, h, skip):
    """{рынок: {метод: groups}} по журналу центра V: сделка по направлению центра на h мин, итог — живая цена.
    skip — пары (пара, время свечи), которые уже есть в отчёте."""
    V = V[V[f"p{h}"].notna() & V[f"px{h}"].notna() & V["entry_price"].notna() & V["modes"].notna()]
    V = V[(V[f"px{h}"] != V["entry_price"]) & ~pd.MultiIndex.from_frame(V[["pair", "t"]]).isin(skip)]
    d = np.where(V[f"p{h}"] >= 0.5, 1, -1)
    win = (V[f"px{h}"] > V["entry_price"]).to_numpy() == (d > 0)
    votes = pd.DataFrame([json.loads(x) for x in V["modes"]], dtype=float).fillna(0.0)
    otc = V["otc"].to_numpy()
    return len(V), {m: {c: groups(win[otc == m], (votes[c].to_numpy() * d)[otc == m]) for c in votes} for m in (0, 1)}
