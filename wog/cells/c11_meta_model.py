# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 11) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# =====================================================================
# META MODEL v1 — теневая модель «выиграет ли этот сигнал»
# Вставить ОТДЕЛЬНОЙ ЯЧЕЙКОЙ после PATCH v10 (c10) и до запуска бота.
#
# Учится на ваших же сигналах с известным результатом:
#   • Market Memory (signals_v7_market_memory.sqlite3) — переживает очистку CSV;
#   • все файлы signals_v7*.csv в папке TradeBot_logs (включая архивы).
# Признаки: пара, OTC/реальная, тип сигнала (A/B, QUANT, FORCED), направление, экспирация,
# час UTC, уверенность квант-модели в направлении сигнала, ATR, тренды M5/M15 по ходу сделки.
#
# ТЕНЕВОЙ РЕЖИМ: пишет оценку meta_p (вероятность WIN) в signals_v7.csv и НИЧЕГО не блокирует.
# Честная проверка — «по дням вперёд»: модель учится на днях до D и оценивается на дне D.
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

META_ENABLED = True
META_MODEL_PATH = os.path.join(os.path.dirname(LOG_FILE), "meta_model.pkl")
META_CSV_GLOB = os.path.join(os.path.dirname(os.path.dirname(LOG_FILE)), "**", "signals_v7*.csv")
META_MIN_SAMPLES = 1500        # меньше — не обучаемся
META_RETRAIN_HOURS = 24        # автоматическое переобучение раз в сутки (в фоне)
META_EVAL_DAYS = 7             # сколько последних дней показывать в проверке «по дням вперёд»
META_FEATURES = ["pair_c", "group_c", "sg", "expiry", "hour", "otc", "conf", "atr_pct", "t5a", "t15a"]

_META = {"model": None, "pairs": {}, "groups": {}, "report": None, "trained_at": 0.0, "training": False}
_META_LOCK = threading.Lock()


def _meta_group(setup):
    s = str(setup or "")
    for suf in ("_2M", "_3M", "_OFF", "_RND"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s if s in ("QUANT", "FORCED") else ("AB" if s and s != "nan" else "NONE")


def _meta_frame(df):
    """Общие признаки из столбцов ts, pair, direction, expiry, setup, model_p, atr_pct, t5, t15."""
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    sg = np.where(df["direction"].astype(str).str.upper() == "BUY", 1.0, -1.0)
    mp = pd.to_numeric(df["model_p"], errors="coerce")
    df["sg"] = sg
    df["conf"] = np.where(sg > 0, mp, 1.0 - mp)
    df["t5a"] = pd.to_numeric(df["t5"], errors="coerce") * sg
    df["t15a"] = pd.to_numeric(df["t15"], errors="coerce") * sg
    df["atr_pct"] = pd.to_numeric(df["atr_pct"], errors="coerce")
    df["expiry"] = pd.to_numeric(df["expiry"], errors="coerce")
    df["hour"] = df["ts"].dt.hour
    df["otc"] = df["pair"].astype(str).str.endswith(" OTC").astype(float)
    df["group"] = df["setup"].map(_meta_group)
    return df


def _meta_dataset():
    parts = []
    # 1) Market Memory
    try:
        with _memory_connect() as con:
            m = pd.read_sql("""SELECT timestamp_utc, pair, direction, expiry_min, setup, model_p, features_json, outcome
                               FROM market_memory WHERE outcome IN ('WIN','LOSE')""", con)
        if len(m):
            f = pd.DataFrame([json.loads(x) for x in m["features_json"]])
            parts.append(pd.DataFrame({"ts": m["timestamp_utc"], "pair": m["pair"], "direction": m["direction"],
                                       "expiry": m["expiry_min"], "setup": m["setup"], "model_p": m["model_p"],
                                       "atr_pct": f.get("atr_pct"), "t5": f.get("t5"), "t15": f.get("t15"),
                                       "y": m["outcome"]}))
    except Exception as e:
        print("⚠️ meta: Market Memory не прочитана:", e)
    # 2) CSV (текущий и архивы): результат по живой цене, если есть
    for path in sorted(set(glob.glob(META_CSV_GLOB, recursive=True))):
        try:
            c = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        if not {"timestamp_utc", "pair", "direction", "expiry_min"}.issubset(c.columns):
            continue
        res = c["result"] if "result" in c.columns else pd.Series(np.nan, index=c.index)
        if "result_live" in c.columns:
            res = c["result_live"].where(c["result_live"].isin(["WIN", "LOSE", "DRAW"]), res)
        parts.append(pd.DataFrame({"ts": c["timestamp_utc"], "pair": c["pair"], "direction": c["direction"],
                                   "expiry": c["expiry_min"], "setup": c.get("setup"), "model_p": c.get("model_p"),
                                   "atr_pct": c.get("atr_pct"), "t5": c.get("trend_m5"), "t15": c.get("trend_m15"),
                                   "y": res}))
    if not parts:
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        d = pd.concat(parts, ignore_index=True)
    d = d[d["y"].isin(["WIN", "LOSE"])]
    d = d.drop_duplicates(["ts", "pair", "direction", "expiry", "setup"], keep="last")
    d = _meta_frame(d).dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    d["win"] = (d["y"] == "WIN").astype(int)
    d["day"] = d["ts"].dt.strftime("%Y-%m-%d")
    return d


def _meta_codes(d, pairs, groups):
    d = d.copy()
    d["pair_c"] = d["pair"].map(pairs).astype(float)      # новая пара → NaN (модель это понимает)
    d["group_c"] = d["group"].map(groups).astype(float)
    return d


def _meta_fit(tr):
    from sklearn.ensemble import HistGradientBoostingClassifier
    pairs = {p: i for i, p in enumerate(sorted(tr["pair"].astype(str).unique()))}
    groups = {g: i for i, g in enumerate(sorted(tr["group"].unique()))}
    X = _meta_codes(tr, pairs, groups)[META_FEATURES]
    mdl = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=2.0,
                                         min_samples_leaf=40, categorical_features=[0, 1], random_state=0)
    mdl.fit(X, tr["win"])
    return mdl, pairs, groups


def _wilson(w, n, z=1.96):
    if n == 0:
        return float("nan")
    p = w / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n) * 100


def meta_train(verbose=True):
    """Проверка «по дням вперёд» + обучение на всех данных. Возвращает текстовый отчёт."""
    d = _meta_dataset()
    if len(d) < META_MIN_SAMPLES:
        return f"Мета-модель: {len(d)} сигналов с результатом, нужно хотя бы {META_MIN_SAMPLES}."
    from sklearn.metrics import roc_auc_score
    days = sorted(d["day"].unique())
    rows, lines = [], []
    for day in days[-META_EVAL_DAYS:]:
        tr, te = d[d["day"] < day], d[d["day"] == day]
        if len(tr) < 800 or len(te) < 30:
            continue
        mdl, pairs, groups = _meta_fit(tr)
        p = mdl.predict_proba(_meta_codes(te, pairs, groups)[META_FEATURES])[:, 1]
        te = te.assign(p=p, top=p >= np.quantile(p, 0.8))
        rows.append(te)
        lines.append(f"  {day}: сигналов {len(te):>5}, все {te['win'].mean() * 100:5.1f}%, "
                     f"верхние 20% {te[te['top']]['win'].mean() * 100:5.1f}%")
    out = [f"Мета-модель: {len(d)} сигналов с результатом, {len(days)} дней ({days[0]} … {days[-1]})."]
    if rows:
        R = pd.concat(rows)
        tw, tn = int(R[R["top"]]["win"].sum()), int(R["top"].sum())
        auc = roc_auc_score(R["win"], R["p"]) if R["win"].nunique() > 1 else float("nan")
        out += ["Проверка по дням вперёд (модель не видела проверяемый день):"] + lines
        out.append(f"  ИТОГО: все {R['win'].mean() * 100:.1f}% (n={len(R)}), верхние 20% {tw / tn * 100:.1f}% "
                   f"(n={tn}, нижняя граница {_wilson(tw, tn):.1f}%), AUC {auc:.3f}")
        out.append("  AUC 0.50 = не лучше монетки. Польза есть, только если верхние 20% стабильно выше «все» "
                   "почти каждый день и нижняя граница выше 54%.")
    mdl, pairs, groups = _meta_fit(d)
    with _META_LOCK:
        _META.update(model=mdl, pairs=pairs, groups=groups, report="\n".join(out), trained_at=time.time())
    try:
        tmp = META_MODEL_PATH + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump({k: _META[k] for k in ("model", "pairs", "groups", "report", "trained_at")}, fh)
        os.replace(tmp, META_MODEL_PATH)
    except Exception as e:
        out.append(f"⚠️ не сохранена: {e}")
    return "\n".join(out)


def _meta_load():
    try:
        with open(META_MODEL_PATH, "rb") as fh:
            _META.update(pickle.load(fh))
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
    """Вероятность WIN по мета-модели (0..1) или None."""
    with _META_LOCK:
        mdl, pairs, groups = _META["model"], _META["pairs"], _META["groups"]
    if mdl is None:
        return None
    ind = indicators or {}
    row = pd.DataFrame([{"ts": ts or datetime.now(timezone.utc), "pair": pair, "direction": direction,
                         "expiry": expiry_min, "setup": ind.get("setup"), "model_p": ind.get("model_p"),
                         "atr_pct": ind.get("atr_pct"), "t5": ind.get("trend_m5"), "t15": ind.get("trend_m15")}])
    X = _meta_codes(_meta_frame(row), pairs, groups)[META_FEATURES]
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
    """Живая проверка: результат сигналов по уровням meta_p (по result_live)."""
    d = _read_log()
    if "meta_p" not in d.columns:
        return "meta_p ещё не записывалась."
    col = "result_live" if "result_live" in d.columns else "result"
    d = d[pd.to_numeric(d["meta_p"], errors="coerce").notna() & d[col].isin(["WIN", "LOSE"])].copy()
    if len(d) < min_n:
        return f"Мало сигналов с meta_p и результатом: {len(d)} (нужно хотя бы {min_n}, лучше 500+)."
    d["meta_p"] = d["meta_p"].astype(float)
    d["win"] = d[col] == "WIN"
    d["q"] = pd.qcut(d["meta_p"].rank(method="first"), 5, labels=["нижние 20%", "20–40%", "40–60%", "60–80%", "верхние 20%"])
    g = d.groupby("q", observed=True).agg(n=("win", "size"), w=("win", "sum"), lo=("meta_p", "min"), hi=("meta_p", "max"))
    out = [f"meta_p на живых сигналах: {len(d)}, всего {d['win'].mean() * 100:.1f}% ({col})"]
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
print("✅ META MODEL v1 (тень): meta_p пишется в CSV, сигналы не блокируются. "
      "Команды: print(meta_train()), print(meta_report())")
