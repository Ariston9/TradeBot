"""«Направление всегда» для AI-центра (19.12): экзамен центр против FORCED и уровни сигнала.
Вынесено из ai_center.py (тот близок к пределу размера одной заливки); ai_center импортирует отсюда."""
import numpy as np
import pandas as pd

try:
    from wog import indicators as _ind, market as _mk
except ImportError:
    import indicators as _ind
    import market as _mk

BREAKEVEN = {0: _mk.BREAKEVEN["REAL"], 1: _mk.BREAKEVEN["OTC"]}
_wilson_lo = _ind.wilson_lo

# ----------------------------- «НАПРАВЛЕНИЕ ВСЕГДА» ------------------------------------------------
# По запросу пользователя бот всегда даёт направление. Кто его даёт — центр или FORCED — решает экзамен:
# центр заменяет FORCED, если в СЕЙФЕ там, где они расходятся, центр прав чаще (нижняя граница Уилсона > 50%,
# расхождений ≥ ALWAYS_MIN_DIS), на ПРОВЕРКЕ его точность тоже выше, а в СЕЙФЕ нижняя граница его точности выше
# безубытка (23.12). Допуск — после второй сдачи подряд на новых свечах (wog/center_exam.py). Свечи — каждая ALWAYS_STRIDE-я минута:
# соседние почти одинаковы, иначе число независимых случаев завышено.
# Уровень уверенности — вероятность центра в сторону выданного направления; границы — по ПРОВЕРКЕ
# (верхние 15% — сильный, следующие 35% — средний, остальные — слабый), точность каждого уровня — по СЕЙФУ.
# 19.12: центр без перекоса в одну сторону. Обучение на свечах + их зеркале (оценки модулей с обратным знаком, исход
# наоборот): свободный член и флаг OTC не могут выучить, куда рынок дрейфовал в окне обучения. Без зеркала центр
# давал SELL в 80–95% свечей (архив 17–19.12: в окне обучения OTC шёл вниз) и проигрывал, когда рынок разворачивался.
SYMMETRIC = True


def mirror_xy(X, y, Xm):
    """Строки обучения + зеркальные (Xm — признаки с оценками модулей −S), исход 1 − y."""
    return (np.vstack([X, Xm]), np.r_[y, 1 - y]) if SYMMETRIC else (X, y)


def mirror_z(z, y):
    """Поправка пары без сдвига в одну сторону: оценка центра z и −z, исход y и 1 − y."""
    return (np.r_[z, -z], np.r_[y, 1 - y]) if SYMMETRIC else (z, y)


ALWAYS_STRIDE = 5
ALWAYS_MIN_DIS = 200
GRADE_Q = (("сильный", 0.85), ("средний", 0.50))
GRADES = ("сильный", "средний", "слабый")


def _grade_idx(q, thr):
    """Номер уровня (0 — сильный, 1 — средний, 2 — слабый) по вероятности q и границам thr [(имя, порог), ...]."""
    q = np.asarray(q, float)
    return np.where(q >= thr[0][1], 0, np.where(q >= thr[1][1], 1, 2))


def train_always(D, seg, h, p, y):
    """→ ({(рынок, h): экзамен и уровни}, строки отчёта)."""
    out, rep = {}, []
    if "forced_lean" not in D:
        return out, [f"Направление всегда ({h} мин): нет данных FORCED в таблице"]
    f = np.sign(np.nan_to_num(D.forced_lean.to_numpy(float)))
    stride = (pd.to_datetime(D.t).dt.minute.to_numpy() % ALWAYS_STRIDE) == 0
    ok = ~np.isnan(y) & (f != 0) & stride
    d = np.where(p >= 0.5, 1, -1)
    up = y == 1
    hits = {"CENTER": up == (d > 0), "FORCED": up == (f > 0)}
    qs = {"CENTER": np.maximum(p, 1 - p), "FORCED": np.where(f > 0, p, 1 - p)}
    otc = D.otc.values
    rep.append(f"Направление всегда ({h} мин): центр против FORCED на одних свечах (каждая {ALWAYS_STRIDE}-я минута)")
    for m in (0, 1):
        name, be = ("OTC" if m else "реальные"), BREAKEVEN[m]
        va, vt = ok & (seg == 1) & (otc == m), ok & (seg == 2) & (otc == m)
        if va.sum() < 500 or vt.sum() < 300:
            rep.append(f"  {name}: мало данных (проверка {int(va.sum())}, сейф {int(vt.sum())})")
            continue
        hc, hf = hits["CENTER"], hits["FORCED"]
        dis = vt & (d != f)
        k, nd = int((hc & dis).sum()), int(dis.sum())
        lo = _wilson_lo(k, nd)
        acc_va = (float(hc[va].mean()), float(hf[va].mean()))
        acc_vt = (float(hc[vt].mean()), float(hf[vt].mean()))
        nv = int(vt.sum())
        lo_c = _wilson_lo(int(hc[vt].sum()), nv)                     # 23.12: мало быть лучше FORCED — нужно быть выше безубытка
        appr = bool(nd >= ALWAYS_MIN_DIS and lo > 0.5 and acc_va[0] > acc_va[1] and lo_c > be)
        grades, stats = {}, {}
        for src in ("CENTER", "FORCED"):
            q, hit = qs[src], hits[src]
            thr = [(g, float(np.quantile(q[va], qv))) for g, qv in GRADE_Q]
            gi = _grade_idx(q, thr)
            st = {}
            for i, g in enumerate(GRADES):
                mm = vt & (gi == i)
                n, w = int(mm.sum()), int(hit[mm].sum())
                st[g] = (w / n if n else float("nan"), n, _wilson_lo(w, n))
            grades[src], stats[src] = thr, st
        out[(m, h)] = {"approved": appr, "acc_valid": acc_va, "acc_vault": acc_vt, "dis": (k, nd, lo),
                       "grades": grades, "stats": stats, "n_vault": nv}
        src = "CENTER" if appr else "FORCED"
        rep.append(f"  {name}: СЕЙФ — центр {acc_vt[0] * 100:.1f}% (нижн. {lo_c * 100:.1f}%, безубыток {be * 100:.1f}%), FORCED {acc_vt[1] * 100:.1f}% (n {int(vt.sum())}); "
                   f"где расходятся — центр прав {k / nd * 100 if nd else float('nan'):.1f}% из {nd} (нижн. {lo * 100:.1f}%); "
                   f"ПРОВЕРКА — центр {acc_va[0] * 100:.1f}%, FORCED {acc_va[1] * 100:.1f}% → "
                   + ("✅ первая сдача" if appr else "❌ экзамен не сдан"))
        rep.append(f"    уровни ({'центр' if appr else 'FORCED'}, СЕЙФ; безубыток {be * 100:.1f}%): "
                   + "; ".join(f"{g} {v[0] * 100:.1f}% (n {v[1]}, нижн. {v[2] * 100:.1f}%)" for g, v in stats[src].items()))
    return out, rep


def decide_always(model, p_by_h, pair, expiry, forced_dir, force=False):
    """Направление по запросу: {"source": CENTER/FORCED, "dir", "p_dir", "grade", "acc", "n", "lo", "be", "approved"}
    или None (центр не обучен этому режиму / нет вероятности на эту экспирацию).
    force=True (19.12): направление даёт центр и без сданного экзамена; approved показывает, сдан ли он."""
    otc = 1 if str(pair).endswith(" OTC") else 0
    try:
        h = int(expiry)
    except (TypeError, ValueError):
        return None
    a = ((model or {}).get("always") or {}).get((otc, h))
    p = (p_by_h or {}).get(h)
    if a is None or p is None:
        return None
    src = "CENTER" if force or a["approved"] or forced_dir not in ("BUY", "SELL") else "FORCED"
    dirn = ("BUY" if p >= 0.5 else "SELL") if src == "CENTER" else forced_dir
    q = float(p) if dirn == "BUY" else 1.0 - float(p)
    g = GRADES[int(_grade_idx([q], a["grades"][src])[0])]
    acc, n, lo = a["stats"][src][g]
    return {"source": src, "dir": dirn, "p_dir": round(q, 4), "grade": g, "acc": acc, "n": n, "lo": lo,
            "be": BREAKEVEN[otc], "approved": bool(a["approved"])}
