# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 8) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# PATCH QUANT GUARD — защита квант-модели: новая модель ставится, только если она честно прошла тест
#
# 15.12: задача модели — прогноз только в самых уверенных случаях (QUANT_TOP из c07).
# Данные делятся по времени: обучение 60% / проверка 20% (на ней выбирается порог уверенности) / тест 20%.
# Модель (претендент) ставится, только если:
#   1. на тесте уверенных прогнозов не меньше QUANT_MIN_N;
#   2. их нижняя граница точности (95%, Уилсон) выше безубытка рынка (QUANT_BREAKEVEN);
#   3. если прежняя модель есть: на свечах ПОСЛЕ её обучения (не меньше QG_MIN_TEST) уверенные прогнозы
#      претендента не хуже уверенных прогнозов прежней больше чем на QG_TOL. Если таких свечей мало —
#      сравнение нечестное, прежняя модель остаётся (переобучайте не чаще раза в неделю).
# Прежняя модель при замене сохраняется как …pkl.prev1, отклонённый претендент — как …pkl.candidate.
# Все решения пишутся в quant_guard_log.csv. Сводка: print(quant_guard_report()).
# Поставить модель в обход защиты: QUANT_FORCE_SAVE = True (на одно обучение).
# ======================================================================
import os, math, shutil, pickle
import numpy as np, pandas as pd
from datetime import datetime, timezone

QUANT_GUARD      = True
QUANT_FORCE_SAVE = False
QG_MIN_TEST      = 2000      # минимум свечей в честном экзамене
QG_MIN_Z         = 2.0       # (до 15.12) не используется
QG_P             = 0.10      # (до 15.12) не используется
QG_TOL           = 0.005     # претендент может быть хуже прежней не больше чем на 0,5 п.п.
_QG_LOG = os.path.join(os.path.dirname(LOG_FILE), "quant_guard_log.csv")
_QG_COLS = ["time_utc", "market", "horizon", "decision", "model", "test_acc", "n", "new_acc", "old_acc", "new_z", "b", "c", "p", "why"]


def _qg_sel(q, d):
    """Уверенные прогнозы модели q на данных d: (число, верных)."""
    p = q["model"].predict_proba(d[q["features"]])[:, 1]
    sel = np.abs(p - 0.5) >= q["thr"]
    return int(sel.sum()), int(((p[sel] > 0.5).astype(int) == d["y"].values[sel]).sum())


def _qg_decide(path, cand, te, rep, market):
    """(ставить?, причина, цифры). cand — {model, features, thr}, обученный без тестового отрезка."""
    if QUANT_FORCE_SAVE or not QUANT_GUARD:
        return True, "защита выключена (QUANT_FORCE_SAVE / QUANT_GUARD)", {}
    n, lo, be = rep["n_sel"], rep["low_sel"], QUANT_BREAKEVEN.get(market, BREAKEVEN["REAL"])
    cmp_ = {"n": n, "new_acc": rep["acc_sel"]}
    if n < QUANT_MIN_N:
        return False, f"мало уверенных прогнозов на тесте: {n} (нужно {QUANT_MIN_N})", cmp_
    if lo <= be:
        return False, (f"нижняя граница уверенных прогнозов {lo * 100:.1f}% не выше безубытка {be * 100:.1f}% "
                       f"({rep['acc_sel'] * 100:.1f}% на {n})"), cmp_
    if not os.path.exists(path):
        return True, f"прежней модели нет; уверенные {rep['acc_sel'] * 100:.1f}% на {n}, нижняя граница {lo * 100:.1f}%", cmp_
    try:
        old = pickle.load(open(path, "rb"))
    except Exception as e:
        return True, f"прежнюю модель не прочитать ({type(e).__name__}) — заменена", cmp_
    if old.get("thr") is None or any(f not in te.columns for f in old.get("features", [])):
        return True, "прежняя модель старого формата (до 15.12) — заменена", cmp_
    t_old = pd.Timestamp(old["trained_at"]).tz_convert("UTC") if old.get("trained_at") else None
    ex = te if t_old is None else te[pd.to_datetime(te["dt"], utc=True) > t_old]
    if len(ex) < QG_MIN_TEST:
        return False, (f"честное сравнение с прежней моделью невозможно: {len(ex)} свечей после её обучения "
                       f"(нужно {QG_MIN_TEST}) — переобучите позже"), dict(cmp_, n_cmp=len(ex))
    nn, wn = _qg_sel(cand, ex)
    no, wo = _qg_sel(old, ex)
    an, ao = (wn / nn if nn else 0.0), (wo / no if no else 0.0)
    cmp_.update(n_cmp=len(ex), cmp_new=an, cmp_old=ao, cmp_n_new=nn, cmp_n_old=no, old_acc=ao)
    if an + QG_TOL < ao:
        return False, f"на {len(ex)} свежих свечах претендент {an:.1%} ({nn}) хуже прежней {ao:.1%} ({no})", cmp_
    return True, f"претендент {an:.1%} ({nn}) не хуже прежней {ao:.1%} ({no}) на {len(ex)} свежих свечах", cmp_


def _qg_log(market, horizon, ok, why, cmp_, rep):
    row = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "market": market, "horizon": horizon,
           "decision": "УСТАНОВЛЕНА" if ok else "ОТКЛОНЕНА", "model": rep.get("model"), "test_acc": round(rep.get("acc_sel", 0), 4)}
    for k in _QG_COLS[6:-1]:
        v = cmp_.get(k)
        row[k] = round(v, 4) if isinstance(v, float) else v
    row["why"] = why
    try:
        pd.DataFrame([row], columns=_QG_COLS).to_csv(_QG_LOG, mode="a", header=not os.path.exists(_QG_LOG), index=False)
    except Exception as e:
        print("⚠️ журнал защиты:", e)


def quant_guard_report(last=12):
    try:
        d = pd.read_csv(_QG_LOG)
    except FileNotFoundError:
        return "Решений защиты пока нет."
    return "\n".join(f"{r.time_utc[:16]} {r.market} {r.horizon} мин: {r.decision} — {r.why}" for r in d.tail(last).itertuples())


def fit_and_report(data, horizon=None, save=True, verbose=True, market="REAL"):
    """Обучение «только уверенные прогнозы» + честный отчёт + защита (см. шапку ячейки)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    horizon, F = horizon or QUANT_HORIZON, QUANT_SEL_FEATURES
    data = data.sort_values("dt").reset_index(drop=True)
    cut1, cut2 = data["dt"].quantile(0.6), data["dt"].quantile(0.8)
    tr, va, te = data[data["dt"] <= cut1], data[(data["dt"] > cut1) & (data["dt"] <= cut2)], data[data["dt"] > cut2]
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=500,
                                           l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                           random_state=0).fit(tr[F], tr["y"])            # обучение — 60%
    pv = model.predict_proba(va[F])[:, 1]
    thr = float(np.quantile(np.abs(pv - 0.5), 1 - QUANT_TOP))     # порог уверенности — по проверке (20%)
    p = model.predict_proba(te[F])[:, 1]                          # ТЕСТ модель и порог ещё не видели
    y = te["y"].values
    hit = (p > 0.5).astype(int) == y
    acc, n = float(hit.mean()), len(y)
    lo, hi = _ci(int(hit.sum()), n)
    z = (acc - 0.5) / math.sqrt(0.25 / n)
    sel = np.abs(p - 0.5) >= thr
    n_sel, w_sel = int(sel.sum()), int(hit[sel].sum())
    acc_sel = w_sel / n_sel if n_sel else 0.0
    low_sel = (_ci(w_sel, n_sel)[0] / 100) if n_sel else 0.0
    be = QUANT_BREAKEVEN.get(market, BREAKEVEN["REAL"])
    rep = {"model": f"GradBoost d3, топ {QUANT_TOP * 100:g}%", "n_train": len(tr), "n_test": n, "acc": acc,
           "ci": (lo, hi), "z": z, "thr": thr, "n_sel": n_sel, "acc_sel": acc_sel, "low_sel": low_sel,
           "test_from": str(te["dt"].min())[:16], "test_to": str(te["dt"].max())[:16],
           "by_pair": {pr: (int((sel & g).sum()), int(hit[sel & g].sum()))
                       for pr in te["pair"].unique() for g in [(te["pair"] == pr).values]}}
    if verbose:
        print(f"=== ОТЧЁТ (обучение {len(tr)} | проверка {len(va)} | тест {n}: {rep['test_from']} — {rep['test_to']}) ===")
        print(f"Все минуты теста: {acc * 100:.2f}% (ДИ {lo:.1f}–{hi:.1f}%, z={z:.1f})")
        print(f"Самые уверенные {QUANT_TOP * 100:g}% (порог выбран на проверке): {acc_sel * 100:.1f}% на {n_sel}, "
              f"нижняя граница {low_sel * 100:.1f}% | безубыток {be * 100:.1f}%")
        top_pairs = sorted(rep["by_pair"].items(), key=lambda kv: -kv[1][0])[:6]
        print("   по парам: " + ", ".join(f"{k} {v[1]}/{v[0]}" for k, v in top_pairs if v[0]))
    rep["saved"] = False
    if save:
        path = _model_path(market, horizon)                              # свой файл на рынок и горизонт
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {"model": model, "features": F, "thr": thr, "horizon": horizon,
                   "trained_at": datetime.now(timezone.utc).isoformat(), "report": rep}
        ok, why, cmp_ = _qg_decide(path, payload, te, rep, market)
        rep["guard"] = {"promoted": ok, "why": why, **cmp_}
        _qg_log(market, horizon, ok, why, cmp_, rep)
        if not ok:
            with open(path + ".candidate", "wb") as fh:                   # отклонённый претендент — для истории
                pickle.dump(payload, fh)
            if verbose:
                print(f"🛡 ЗАЩИТА: модель {market} {horizon} мин НЕ установлена — {why}. Работает прежняя (если есть).")
            return rep
        if os.path.exists(path):
            shutil.copy(path, path + ".prev1")                            # прежняя модель — в резерв
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(payload, fh)
        os.replace(tmp, path)
        rep["saved"] = True
        if horizon == QUANT_HORIZON:
            _QUANT[_qkey(market)] = payload
        _QUANT_H[(_qkey(market), horizon)] = payload
        if verbose:
            print(f"🛡 ЗАЩИТА: модель {market} {horizon} мин установлена — {why}.")
            print(f"Сохранена: {path}" + (f" и подключена к боту (режим {QUANT_MODE})." if horizon == QUANT_HORIZON
                  else f" (сигналы QUANT — только для QUANT_HORIZON={QUANT_HORIZON}; эта пишется в CSV как qp_{horizon}m)."))
    return rep


print(f"✅ Защита квант-модели {'включена' if QUANT_GUARD else 'ВЫКЛЮЧЕНА'}: модель ставится, только если её уверенные "
      f"прогнозы на тесте выше безубытка и не хуже прежней. Журнал: print(quant_guard_report())")
