# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 11). 13.12.2026: мета-модель v2.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# =====================================================================
# META MODEL v2 — теневая модель «выиграет ли этот сигнал»
# Вставить ОТДЕЛЬНОЙ ЯЧЕЙКОЙ после PATCH v10 (c10) и до запуска бота.
#
# Учится на ваших сигналах из Market Memory (signals_v7_market_memory.sqlite3), у которых сохранены
# признаки рынка. Итог: цена из Telegram (s5) → живая цена → по свечам.
# Признаки (v2): тип сигнала, экспирация, OTC, отсеян или нет, уверенность квант-модели и ~40 признаков рынка
# (импульс, EMA, RSI, форма свечи, тренды M5/M15, очки сетапов, запас хода), развёрнутые «по ходу сделки».
# Модель — логистическая регрессия с сильной регуляризацией (v1 был бустинг по паре и часу: на проверке
# по дням вперёд AUC около 0,48, т.е. хуже монетки — подгонялся под случайности конкретных дней).
#
# ТЕНЕВОЙ РЕЖИМ: пишет оценку meta_p (вероятность WIN) в signals_v7.csv и НИЧЕГО не блокирует.
# Честная проверка — «по дням вперёд»: модель учится на днях до D и оценивается на дне D.
# В отчёте есть ВЕРДИКТ: ориентироваться на meta_p можно только при «✅ различает».
# Команды: print(meta_train()) — переобучить и показать проверку;
#          print(meta_report()) — как meta_p сработала на живых сигналах.
# =====================================================================

import glob
import json
import math
import os
import pickle
import threading
import time
import warnings

import numpy as np
import pandas as pd
from datetime import datetime, timezone

META_ENABLED = True           # 18.12: выключена — по живой цене meta_p не отличает выигрыши от проигрышей
META_VERSION = 2               # v2: рыночные признаки по ходу сделки + логистическая регрессия
META_MODEL_PATH = os.path.join(os.path.dirname(LOG_FILE), "meta_model.pkl")
META_MIN_SAMPLES = 1500        # меньше — не обучаемся
META_RETRAIN_HOURS = 24        # автоматическое переобучение раз в сутки (в фоне)
META_EVAL_DAYS = 7             # сколько последних дней показывать в проверке «по дням вперёд»
META_C = 0.02                  # сила регуляризации: меньше = осторожнее модель (меньше подгонки под шум)
META_AUC_OK = 0.53             # «различает сигналы»: AUC по дням вперёд не ниже этого и выше 0,5 в 2/3 дней

# Признаки рынка из Market Memory, развёрнутые «по ходу сделки»: + = движение в сторону сигнала.
_META_DIR = ["r1", "r2", "r3", "r5", "r10", "z1", "run", "d_ema9", "d_ema21", "d_ema50", "ema_gap",
             "rsi", "rsi_chg", "body", "cpos", "t5", "s5", "rsi5", "d5_ema21", "pos5",
             "t15", "s15", "rsi15", "d15_ema21", "pos15", "sp_PULLBACK", "sp_REJECTION", "sp_RANGE",
             "sp_BREAKOUT", "sp_BREAKOUT_RETEST", "sp_REVERSAL", "sp_LIQUIDITY_SWEEP"]
META_FEATURES = (["g_forced", "g_quant", "g_round", "expiry", "otc", "off", "conf"]
                 + [n + "_a" for n in _META_DIR]
                 + ["wick_with", "wick_against", "room", "back", "rng", "vol_ratio", "atr_pct", "hsin", "hcos"])

_META = {"model": None, "pairs": {}, "groups": {}, "report": None, "trained_at": 0.0, "training": False,
         "version": META_VERSION, "ok": False}
_META_LOCK = threading.Lock()


def _meta_group(setup):
    s = str(setup or "")
    for suf in ("_2M", "_3M", "_OFF", "_RND"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s if s in ("QUANT", "FORCED", "ROUND") else ("AB" if s and s != "nan" else "NONE")


def _meta_frame(df):
    """Признаки мета-модели из столбцов ts, pair, direction, expiry, setup, model_p и признаков рынка (FEATURE_NAMES)."""
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    sg = np.where(df["direction"].astype(str).str.upper() == "BUY", 1.0, -1.0)
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)
    mp = num("model_p")
    df["conf"] = np.where(sg > 0, mp, 1.0 - mp)
    df["expiry"] = num("expiry")
    df["otc"] = df["pair"].astype(str).str.endswith(" OTC").astype(float)
    setup = df["setup"].astype(str)
    df["off"] = setup.str.endswith("_OFF").astype(float)
    df["group"] = df["setup"].map(_meta_group)
    for g in ("forced", "quant", "round"):
        df["g_" + g] = (df["group"] == g.upper()).astype(float)
    for n in _META_DIR:
        df[n + "_a"] = num(n) * sg
    uw, lw, hi, lo = num("uw"), num("lw"), num("to_hi30"), num("to_lo30")
    df["wick_with"] = np.where(sg > 0, uw, lw)          # тень в сторону сделки (сопротивление движению)
    df["wick_against"] = np.where(sg > 0, lw, uw)
    df["room"] = np.where(sg > 0, hi, lo)               # запас хода до экстремума 30 свечей по ходу сделки
    df["back"] = np.where(sg > 0, lo, hi)
    for n in ("rng", "vol_ratio", "atr_pct", "hsin", "hcos"):
        df[n] = num(n)
    return df


def _meta_dataset():
    """Только сигналы с полными признаками рынка (Market Memory). Итог там уже берётся
    в порядке: цена из Telegram (s5) → живая цена; итог по свечам не используется."""
    try:
        with _memory_connect() as con:
            m = pd.read_sql("""SELECT timestamp_utc, pair, direction, expiry_min, setup, model_p, features_json, outcome
                               FROM market_memory WHERE outcome IN ('WIN','LOSE')""", con)
    except Exception as e:
        print("⚠️ meta: Market Memory не прочитана:", e)
        return pd.DataFrame()
    if m.empty:
        return pd.DataFrame()
    f = pd.DataFrame([json.loads(x) for x in m["features_json"]])
    d = pd.concat([pd.DataFrame({"ts": m["timestamp_utc"], "pair": m["pair"], "direction": m["direction"],
                                 "expiry": m["expiry_min"], "setup": m["setup"], "model_p": m["model_p"],
                                 "y": m["outcome"]}), f], axis=1)
    d = d.drop_duplicates(["ts", "pair", "direction", "expiry", "setup"], keep="last")
    d = _meta_frame(d).dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    d["win"] = (d["y"] == "WIN").astype(int)
    d["day"] = d["ts"].dt.strftime("%Y-%m-%d")
    return d


def _meta_fit(tr):
    """Логистическая регрессия с сильной регуляризацией: на шумных данных она подгоняется меньше,
    чем бустинг по паре и часу (тот на проверке по дням давал AUC ниже 0,5)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mdl = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                        LogisticRegression(C=META_C, max_iter=3000))
    mdl.fit(tr[META_FEATURES], tr["win"])
    return mdl, {}, {}


def _wilson(w, n, z=1.96):
    """Нижняя граница Уилсона в процентах; n = 0 → NaN (общая формула wog/indicators.py)."""
    return _ind.wilson_lo(w, n, z) * 100 if n else float("nan")


def meta_train(verbose=True):
    """Проверка «по дням вперёд» + обучение на всех данных. Возвращает текстовый отчёт."""
    d = _meta_dataset()
    if len(d) < META_MIN_SAMPLES:
        return f"Мета-модель: {len(d)} сигналов с признаками и результатом, нужно хотя бы {META_MIN_SAMPLES}."
    from sklearn.metrics import roc_auc_score
    days = sorted(d["day"].unique())
    rows, lines, aucs = [], [], []
    for day in days[-META_EVAL_DAYS:]:
        tr, te = d[d["day"] < day], d[d["day"] == day]
        if len(tr) < 800 or len(te) < 30:
            continue
        mdl, _, _ = _meta_fit(tr)
        p = mdl.predict_proba(te[META_FEATURES])[:, 1]
        te = te.assign(p=p, top=p >= np.quantile(p, 0.8))
        rows.append(te)
        a = roc_auc_score(te["win"], p) if te["win"].nunique() > 1 else float("nan")
        aucs.append(a)
        lines.append(f"  {day}: сигналов {len(te):>5}, все {te['win'].mean() * 100:5.1f}%, "
                     f"верхние 20% {te[te['top']]['win'].mean() * 100:5.1f}%, AUC {a:.3f}")
    out = [f"Мета-модель v{META_VERSION}: {len(d)} сигналов с признаками и результатом, {len(days)} дней ({days[0]} … {days[-1]})."]
    ok = False
    if rows:
        R = pd.concat(rows)
        tw, tn = int(R[R["top"]]["win"].sum()), int(R["top"].sum())
        auc = roc_auc_score(R["win"], R["p"]) if R["win"].nunique() > 1 else float("nan")
        good_days = sum(1 for a in aucs if a > 0.5)
        ok = bool(auc >= META_AUC_OK and good_days * 3 >= len(aucs) * 2)
        out += ["Проверка по дням вперёд (модель не видела проверяемый день):"] + lines
        out.append(f"  ИТОГО: все {R['win'].mean() * 100:.1f}% (n={len(R)}), верхние 20% {tw / tn * 100:.1f}% "
                   f"(n={tn}, нижняя граница {_wilson(tw, tn):.1f}%), AUC {auc:.3f}, AUC > 0,5 в {good_days} из {len(aucs)} дней")
        out.append("  ВЕРДИКТ: " + ("✅ meta_p различает сигналы (AUC ≥ %.2f и выше 0,5 в 2/3 дней)." % META_AUC_OK if ok else
                                 "❌ meta_p пока НЕ различает сигналы надёжно — ориентироваться на неё нельзя, "
                                 "она пишется в CSV только для наблюдения."))
    mdl, _, _ = _meta_fit(d)
    with _META_LOCK:
        _META.update(model=mdl, pairs={}, groups={}, report="\n".join(out), trained_at=time.time(),
                     version=META_VERSION, ok=ok)
    try:
        tmp = META_MODEL_PATH + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump({k: _META[k] for k in ("model", "pairs", "groups", "report", "trained_at", "version", "ok")}, fh)
        os.replace(tmp, META_MODEL_PATH)
    except Exception as e:
        out.append(f"⚠️ не сохранена: {e}")
    return "\n".join(out)


def _meta_load():
    try:
        with open(META_MODEL_PATH, "rb") as fh:
            obj = pickle.load(fh)
        if obj.get("version") != META_VERSION:          # старая модель v1 — переобучить на новых признаках
            return False
        _META.update(obj)
        return True
    except Exception:
        return False


def _meta_maybe_retrain():
    if _META["training"] or time.time() - _META["trained_at"] < META_RETRAIN_HOURS * 3600:
        return
    _META["training"] = True

    def job():
        try:
            meta_train(verbose=False)
            print("🧠 Мета-модель переобучена (тень). Отчёт: print(meta_train()) или print(_META['report'])")
        except Exception as e:
            print("⚠️ meta retrain:", e)
            _META["trained_at"] = time.time()        # не пытаться каждую минуту
        finally:
            _META["training"] = False
    threading.Thread(target=job, daemon=True).start()


def meta_predict(pair, direction, expiry_min, indicators, ts=None):
    """Вероятность WIN по мета-модели (0..1) или None (нет модели или нет признаков рынка)."""
    with _META_LOCK:
        mdl = _META["model"]
    if mdl is None:
        return None
    ind = indicators or {}
    feats = ind.get("memory_features")
    if not isinstance(feats, dict) or not feats:
        return None
    row = dict(feats)
    row.update(ts=ts or datetime.now(timezone.utc), pair=pair, direction=direction, expiry=expiry_min,
               setup=ind.get("setup"), model_p=ind.get("model_p"))
    X = _meta_frame(pd.DataFrame([row]))[META_FEATURES]
    return round(float(mdl.predict_proba(X)[:, 1][0]), 4)


_META_BASE_LOG = getattr(log_signal, "_meta_base", log_signal)


def _meta_log_signal(pair, direction, probability, expiry_min, entry_price, indicators=None, ts=None):
    ind = dict(indicators or {})
    if META_ENABLED:
        try:
            ind["meta_p"] = meta_predict(pair, direction, expiry_min, ind, ts)
            _meta_maybe_retrain()
        except Exception as e:
            print("⚠️ meta_p:", e)
    return _META_BASE_LOG(pair, direction, probability, expiry_min, entry_price, ind, ts=ts)


_meta_log_signal._meta_base = _META_BASE_LOG
log_signal = _meta_log_signal


def meta_report(min_n=100):
    """Живая проверка: результат сигналов по уровням meta_p (итог — как в «Статистике», _outcome)."""
    d = _with_outcome(_stats_log())
    if "meta_p" not in d.columns:
        return "meta_p ещё не записывалась."
    col = "result"
    d = d[pd.to_numeric(d["meta_p"], errors="coerce").notna() & d[col].isin(["WIN", "LOSE"])].copy()
    if len(d) < min_n:
        return f"Мало сигналов с meta_p и результатом: {len(d)} (нужно хотя бы {min_n}, лучше 500+)."
    d["meta_p"] = d["meta_p"].astype(float)
    d["win"] = d[col] == "WIN"
    d["q"] = pd.qcut(d["meta_p"].rank(method="first"), 5, labels=["нижние 20%", "20–40%", "40–60%", "60–80%", "верхние 20%"])
    g = d.groupby("q", observed=True).agg(n=("win", "size"), w=("win", "sum"), lo=("meta_p", "min"), hi=("meta_p", "max"))
    out = [f"meta_p на живых записях (сигналы и shadow): {len(d)}, всего {d['win'].mean() * 100:.1f}%"]
    for q, r in g.iterrows():
        out.append(f"  {q:<12} meta_p {r['lo']:.3f}–{r['hi']:.3f}: {int(r['n']):>5} сигналов, "
                   f"{r['w'] / r['n'] * 100:5.1f}% (нижняя граница {_wilson(int(r['w']), int(r['n'])):.1f}%)")
    return "\n".join(out)


if not _meta_load():
    try:
        print(meta_train())
    except Exception as e:
        print("⚠️ Мета-модель не обучена:", e)
else:
    print(_META.get("report") or "")
print(f"✅ META MODEL v{META_VERSION} (тень): meta_p пишется в CSV, сигналы не блокируются. "
      "Команды: print(meta_train()), print(meta_report())")
