# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 8) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# PATCH QUANT GUARD — защита квант-модели: новая модель заменяет старую, только если она лучше
# Вставить ОТДЕЛЬНОЙ ЯЧЕЙКОЙ сразу после PATCH v8 (до ячеек train_quant_models_all).
# Заменяет fit_and_report: обучение и отчёт прежние, меняется только сохранение.
#
# Как решается, ставить ли новую модель (претендента):
#   1. Обе модели сдают один экзамен — последние 20% времени, которые претендент не видел.
#      Если прежняя модель обучалась позже начала этого отрезка (то есть часть его уже видела),
#      экзамен — только свечи после её обучения; если их меньше QG_MIN_TEST — сравнение нечестное,
#      и прежняя модель остаётся (переобучайте не чаще раза в неделю).
#   2. Претендент должен быть лучше монетки: z > QG_MIN_Z на экзамене.
#   3. И значимо лучше прежней модели на тех же свечах (тест Макнемара, p < QG_P).
#   Если прежней модели нет — достаточно пункта 2.
#   4. (13.12) И нижняя граница точности на тесте выше безубыточности 54,1% (QUANT_SAVE_ONLY_IF_PASS из c07).
# Прежняя модель при замене сохраняется как …pkl.prev1, отклонённый претендент — как …pkl.candidate.
# Все решения пишутся в PO/quant_guard_log.csv. Сводка: print(quant_guard_report()).
# Поставить новую модель в обход защиты: QUANT_FORCE_SAVE = True (на одно обучение).
# ======================================================================
import os, math, shutil, pickle
import numpy as np, pandas as pd
from datetime import datetime, timezone

QUANT_GUARD      = True
QUANT_FORCE_SAVE = False
QG_MIN_TEST      = 2000      # минимум свечей в честном экзамене
QG_MIN_Z         = 2.0       # претендент лучше монетки (z > 2 ≈ 95%)
QG_P             = 0.10      # значимость превосходства над прежней моделью
_QG_LOG = os.path.join(os.path.dirname(LOG_FILE), "quant_guard_log.csv")
_QG_COLS = ["time_utc", "market", "horizon", "decision", "model", "test_acc", "n", "new_acc", "old_acc", "new_z", "b", "c", "p", "why"]


def _qg_acc(m, feats, d):
    p = m.predict_proba(d[feats].values)[:, 1]
    return ((p >= 0.5).astype(int) == d["y"].values)


def _qg_decide(path, challenger, te, rep):
    """(ставить?, причина, цифры). challenger — модель, обученная без экзаменационного отрезка."""
    if QUANT_FORCE_SAVE or not QUANT_GUARD:
        return True, "защита выключена (QUANT_FORCE_SAVE / QUANT_GUARD)", {}
    if not os.path.exists(path):
        hit = _qg_acc(challenger, QUANT_FEATURES, te); n = len(hit); acc = float(hit.mean()) if n else 0.0
        z = (acc - 0.5) / math.sqrt(0.25 / max(n, 1))
        cmp_ = {"n": n, "new_acc": acc, "new_z": z}
        if z > QG_MIN_Z:
            return True, f"прежней модели нет; претендент {acc:.1%} на {n} (z={z:.1f})", cmp_
        return False, f"прежней модели нет, но претендент не лучше монетки: {acc:.1%} на {n} (z={z:.1f})", cmp_
    try:
        old = pickle.load(open(path, "rb"))
    except Exception as e:
        return True, f"прежнюю модель не прочитать ({type(e).__name__}) — заменена", {}
    feats_old = old.get("features") or QUANT_FEATURES
    if any(f not in te.columns for f in feats_old):
        return False, "у прежней модели другие признаки — сравнить нельзя (поставить: QUANT_FORCE_SAVE = True)", {}
    ex = te
    t_old = pd.Timestamp(old.get("trained_at")).tz_convert(None) if old.get("trained_at") else None
    if t_old is not None and pd.Timestamp(te["dt"].min()) <= t_old:
        ex = te[pd.to_datetime(te["dt"]) > t_old]                    # прежняя модель видела всё до своего обучения
    n = len(ex)
    if n < QG_MIN_TEST:
        return False, (f"честный экзамен слишком мал: {n} свечей после обучения прежней модели "
                       f"(нужно {QG_MIN_TEST}) — переобучите позже"), {"n": n}
    hn = _qg_acc(challenger, QUANT_FEATURES, ex); ho = _qg_acc(old["model"], feats_old, ex)
    an, ao = float(hn.mean()), float(ho.mean())
    z = (an - 0.5) / math.sqrt(0.25 / n)
    b, c = int((hn & ~ho).sum()), int((~hn & ho).sum())               # Макнемар: где модели расходятся
    p = 0.5 * math.erfc(((b - c) / math.sqrt(b + c)) / math.sqrt(2)) if b + c else 1.0
    cmp_ = {"n": n, "new_acc": an, "old_acc": ao, "new_z": z, "b": b, "c": c, "p": p}
    if z <= QG_MIN_Z:
        return False, f"претендент не лучше монетки: {an:.1%} на {n} (z={z:.1f}); прежняя {ao:.1%}", cmp_
    if not (b > c and p < QG_P):
        return False, f"претендент {an:.1%} не лучше прежней {ao:.1%} значимо (p={p:.2f}) на {n} свечах", cmp_
    return True, f"претендент {an:.1%} лучше прежней {ao:.1%} на {n} свечах (p={p:.3f})", cmp_


def _qg_log(market, horizon, ok, why, cmp_, rep):
    row = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "market": market, "horizon": horizon,
           "decision": "УСТАНОВЛЕНА" if ok else "ОТКЛОНЕНА", "model": rep.get("model"), "test_acc": round(rep.get("acc", 0), 4)}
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
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import log_loss
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.base import clone
    horizon = horizon or QUANT_HORIZON
    data = data.sort_values("dt").reset_index(drop=True)
    cut1, cut2 = data["dt"].quantile(0.6), data["dt"].quantile(0.8)
    tr, va, te = data[data["dt"] <= cut1], data[(data["dt"] > cut1) & (data["dt"] <= cut2)], data[data["dt"] > cut2]
    X = lambda d: d[QUANT_FEATURES].values
    cands = {f"LogReg C={c}": make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
             for c in (0.003, 0.03, 0.3)}
    cands["GradBoost d3"] = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                           l2_regularization=1.0, random_state=0)
    best_name, best_ll = None, 9.9
    for name, m in cands.items():
        m.fit(X(tr), tr["y"])
        ll = log_loss(va["y"], m.predict_proba(X(va))[:, 1])
        if verbose:
            print(f"  валидация {name:<14} logloss={ll:.4f}")
        if ll < best_ll:
            best_name, best_ll = name, ll
    base = clone(cands[best_name]).fit(X(tr), tr["y"])                    # обучение — 60%
    model = _calibrate(base, X(va), va["y"].values)                       # калибровка — отдельные 20%
    p_raw = base.predict_proba(X(te))[:, 1]
    p = model.predict_proba(X(te))[:, 1]                                  # ТЕСТ модель ещё не видела
    y = te["y"].values
    pred, conf = (p >= 0.5).astype(int), np.maximum(p, 1 - p)
    acc, n = float((pred == y).mean()), len(y)
    lo, hi = _ci(int((pred == y).sum()), n)
    z = (acc - 0.5) / math.sqrt(0.25 / n)
    rep = {"model": best_name, "n_train": len(tr) + len(va), "n_test": n, "acc": acc, "ci": (lo, hi), "z": z, "buckets": [],
           "brier_raw": float(np.mean((p_raw - y) ** 2)), "brier_cal": float(np.mean((p - y) ** 2))}
    if verbose:
        print(f"\n=== ОТЧЁТ (тест = последние 20% времени, модель их не видела) ===")
        print(f"Модель: {best_name} | обучение: {len(tr) + len(va)} | тест: {n}")
        print(f"Точность на тесте: {acc * 100:.2f}%   95% ДИ: {lo:.1f}–{hi:.1f}%   (z={z:.1f}; |z|<2 = неотличимо от монетки)")
        print(f"Калибровка (isotonic на отдельных 20%): Brier {rep['brier_raw']:.4f} → {rep['brier_cal']:.4f}  (монетка 0.2500)")
        print("По откалиброванной уверенности (на тесте):")
    for a, b in ((0.50, 0.52), (0.52, 0.54), (0.54, 0.56), (0.56, 1.01)):
        m = (conf >= a) & (conf < b)
        if m.sum():
            w = int((pred[m] == y[m]).sum()); l2, h2 = _ci(w, int(m.sum()))
            rep["buckets"].append((a, b, int(m.sum()), w / m.sum() * 100))
            if verbose:
                print(f"   уверенность {a:.2f}–{min(b, 1):.2f}: n={int(m.sum()):>5}  точность {w / m.sum() * 100:5.1f}%  (ДИ {l2:.0f}–{h2:.0f}%)")
    if verbose:
        if lo > 54.1:
            print("ВЕРДИКТ: ✅ нижняя граница выше 54% (безубыточность при выплате 85%). Нужна проверка на новых данных.")
        elif z > 2:
            print("ВЕРДИКТ: 🟡 преимущество над монеткой есть, но безубыточность (≈54%) не доказана.")
        else:
            print("ВЕРДИКТ: ❌ преимущество не доказано. Сигналы C торговать нельзя — только информация.")
    # 13.12: сохраняется ровно та модель, которая сдавала тест и экзамен защиты (обучение 60%, калибровка 20%).
    # Раньше ставилась другая — переобученная на 80% и откалиброванная на тестовых 20%, на чистых данных не проверенная.
    final = model
    if save:
        path = _model_path(market, horizon)                              # свой файл на рынок и горизонт
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ok, why, cmp_ = _qg_decide(path, model, te, rep)
        if ok and globals().get("QUANT_SAVE_ONLY_IF_PASS", True) and not (QUANT_FORCE_SAVE or not QUANT_GUARD) and lo <= 54.1:
            ok, why = False, (f"нижняя граница точности на тесте {lo:.1f}% не выше безубыточности 54,1% "
                              f"(QUANT_SAVE_ONLY_IF_PASS)")
        rep["guard"] = {"promoted": ok, "why": why, **cmp_}
        _qg_log(market, horizon, ok, why, cmp_, rep)
        payload = {"model": final, "features": QUANT_FEATURES, "horizon": horizon,
                   "trained_at": datetime.now(timezone.utc).isoformat(), "report": rep}
        if not ok:
            with open(path + ".candidate", "wb") as fh:                   # отклонённый претендент — для истории
                pickle.dump(payload, fh)
            if verbose:
                print(f"🛡 ЗАЩИТА: новая модель {market} {horizon} мин НЕ установлена — {why}. Работает прежняя.")
            return rep
        if os.path.exists(path):
            shutil.copy(path, path + ".prev1")                            # прежняя модель — в резерв
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(payload, fh)
        os.replace(tmp, path)
        if horizon == QUANT_HORIZON:
            _QUANT[_qkey(market)] = {"model": final, "features": QUANT_FEATURES, "report": rep}
        _QUANT_H[(_qkey(market), horizon)] = {"model": final, "features": QUANT_FEATURES, "report": rep}
        if verbose:
            print(f"🛡 ЗАЩИТА: новая модель {market} {horizon} мин установлена — {why}.")
            print(f"Модель {market} сохранена: {path}" + (" и загружена в бота." if horizon == QUANT_HORIZON
                  else f" (в бота НЕ загружена: QUANT_HORIZON={QUANT_HORIZON})."))
    return rep


print(f"✅ Защита квант-модели {'включена' if QUANT_GUARD else 'ВЫКЛЮЧЕНА'}: новая модель ставится, только если "
      f"она лучше прежней на честном экзамене. Журнал: print(quant_guard_report())")
