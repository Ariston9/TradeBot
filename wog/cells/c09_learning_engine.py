# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 9) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# =====================================================================
# PATCH v9.1 — LEARNING ENGINE + MARKET MEMORY (FIXED)
# Вставить отдельной ячейкой ПОСЛЕ PATCH v8 и ДО запуска Telegram-бота.
# Перед первым запуском после старой ошибочной версии: Runtime -> Restart session,
# затем выполнить ячейки сверху вниз. Не запускать бот до выполнения этой ячейки.
#
# Исправления:
# 1) Обёртки log_signal/evaluate_pending_signals идемпотентны: повторный запуск
#    ячейки не создаёт рекурсию и всегда вызывает исходную функцию.
# 2) SQLite-соединения корректно закрываются.
# 3) Market Memory сохраняет только реальные FEATURE_NAMES из v8.
# 4) WIN/LOSE синхронизируются с CSV — только по живой цене (s5_result / result_live); статистика CSV показывается отдельно.
# 5) Старые CSV-сигналы без memory_features НЕ превращаются в фальшивые
#    обучающие примеры. Импортируются только строки с полным снимком признаков.
# 6) VOID не считается ни WIN, ни LOSE.
# =====================================================================

import os, json, time, sqlite3, pickle, threading, ast
from contextlib import contextmanager
from datetime import datetime, timezone
import numpy as np
import pandas as pd

# ---------- Проверка зависимостей предыдущих ячеек ----------
_required = ["LOG_FILE", "FEATURE_NAMES", "log_signal", "evaluate_pending_signals",
             "_read_log", "CSV_LOCK"]
_missing = [x for x in _required if x not in globals()]
if _missing:
    raise RuntimeError("PATCH v9.1: сначала выполни PATCH v7/v7.2 и PATCH v8. Нет: " + ", ".join(_missing))

MEMORY_DB = os.path.splitext(LOG_FILE)[0] + "_market_memory.sqlite3"
LEARNING_MODEL_PATH = os.path.splitext(LOG_FILE)[0] + "_learning_model.pkl"
LEARNING_MIN_SAMPLES = 300
LEARNING_HOLDOUT_MIN = 100
LEARNING_RETRAIN_EVERY = 200
LEARNING_MIN_EDGE = 0.01
_MEMORY_LOCK = threading.RLock()
LEARNING_FEATURES = list(FEATURE_NAMES) + ["signal_dir", "expiry_min"]

if "_LEARNING_STATE" not in globals():
    _LEARNING_STATE = {"model": None, "features": list(LEARNING_FEATURES),
                       "report": None, "last_train_count": 0}
else:
    _LEARNING_STATE.setdefault("model", None)
    _LEARNING_STATE.setdefault("features", list(LEARNING_FEATURES))
    _LEARNING_STATE.setdefault("report", None)
    _LEARNING_STATE.setdefault("last_train_count", 0)


@contextmanager
def _memory_connect():
    """Открывает SQLite и гарантированно закрывает соединение после операции."""
    folder = os.path.dirname(MEMORY_DB)
    if folder:
        os.makedirs(folder, exist_ok=True)
    con = sqlite3.connect(MEMORY_DB, timeout=30)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""CREATE TABLE IF NOT EXISTS market_memory (
            signal_key TEXT PRIMARY KEY,
            timestamp_utc TEXT NOT NULL,
            pair TEXT NOT NULL,
            direction TEXT NOT NULL,
            expiry_min INTEGER NOT NULL,
            setup TEXT,
            features_json TEXT NOT NULL,
            model_p REAL,
            learning_p REAL,
            outcome TEXT,
            price_at_expiry REAL,
            created_at TEXT NOT NULL,
            evaluated_at TEXT
        )""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_memory_outcome_time ON market_memory(outcome, timestamp_utc)")
        con.execute("CREATE TABLE IF NOT EXISTS memory_meta (key TEXT PRIMARY KEY, value TEXT)")
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def _memory_normalize_ts(ts):
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def _memory_key(ts, pair, direction, expiry, setup):
    return json.dumps([_memory_normalize_ts(ts), str(pair), str(direction),
                       int(expiry), str(setup or "")], ensure_ascii=False)


def _memory_add_signal(pair, direction, expiry_min, indicators, ts):
    """Сохраняет признаки, рассчитанные PATCH v8 в момент создания сигнала."""
    if not isinstance(indicators, dict):
        return False
    feats = indicators.get("memory_features")
    if not isinstance(feats, dict) or not feats:
        return False

    clean = {}
    for name in FEATURE_NAMES:
        try:
            value = float(feats[name])
            if not np.isfinite(value):
                return False
            clean[name] = value
        except (KeyError, TypeError, ValueError):
            # Не обучаемся на неполных или искусственно дополненных нулями признаках.
            return False

    stamp = _memory_normalize_ts(ts)
    setup = indicators.get("setup", "")
    key = _memory_key(stamp, pair, direction, expiry_min, setup)
    try:
        model_p = indicators.get("model_p")
        model_p = float(model_p) if model_p is not None and np.isfinite(float(model_p)) else None
    except (TypeError, ValueError):
        model_p = None
    learning_p = learning_engine_predict(clean, direction, expiry_min)

    try:
        with _MEMORY_LOCK, _memory_connect() as con:
            cur = con.execute("""INSERT OR IGNORE INTO market_memory
                (signal_key,timestamp_utc,pair,direction,expiry_min,setup,features_json,
                 model_p,learning_p,created_at)
                 VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (key, stamp, str(pair), str(direction), int(expiry_min), str(setup),
                 json.dumps(clean, ensure_ascii=False), model_p, learning_p,
                 datetime.now(timezone.utc).isoformat()))
        return cur.rowcount > 0
    except Exception as e:
        print("⚠️ Market Memory save error:", e)
        return False


# ---------- Идемпотентная обёртка логгера ----------
# Если ячейку PATCH повторно запустили, достаём исходную функцию из атрибута
# предыдущей обёртки, а не сохраняем обёртку как её собственную базу.
_current_log = log_signal
_BASE_LOG_SIGNAL = getattr(_current_log, "_learning_engine_base", _current_log)


def _learning_engine_log_signal(pair, direction, probability, expiry_min,
                                 entry_price, indicators=None, ts=None):
    result = _BASE_LOG_SIGNAL(pair, direction, probability, expiry_min,
                              entry_price, indicators, ts=ts)
    try:
        _log_later(job=(_memory_add_signal, (pair, direction, expiry_min, dict(indicators or {}),
                                             ts or datetime.now(timezone.utc))))      # 23.12: фоном, сигнал не ждёт Диск
    except Exception as e:
        print("⚠️ Learning Engine snapshot error:", e)
    return result

_learning_engine_log_signal._learning_engine_base = _BASE_LOG_SIGNAL
_learning_engine_log_signal._learning_engine_wrapped = True
log_signal = _learning_engine_log_signal


# ---------- Синхронизация результатов CSV -> SQLite ----------
def _memory_sync_outcomes():
    try:
        with CSV_LOCK:
            df = _read_log()
        required = {"timestamp_utc", "pair", "direction", "expiry_min", "evaluated", "result"}
        if df.empty or not required.issubset(df.columns):
            return 0

        changed = 0
        with _MEMORY_LOCK, _memory_connect() as con:
            for _, row in df.iterrows():
                evaluated = row.get("evaluated", False)
                evaluated = evaluated if isinstance(evaluated, (bool, np.bool_)) else str(evaluated).strip().lower() in ("true", "1", "yes")
                s5 = str(row.get("s5_result", "")).strip().upper()
                live = str(row.get("result_live", "")).strip().upper()
                if s5 in ("WIN", "LOSE", "DRAW"):
                    outcome, price = s5, row.get("s5_price_at_expiry")
                elif live in ("WIN", "LOSE", "DRAW"):
                    outcome, price = live, row.get("price_live_at_expiry")
                else:                                            # 13.12: исход по свечам (result) не берём —
                    outcome, price = None, None                  # модели учатся только на живых результатах
                if not evaluated and outcome is None:
                    continue
                try:
                    expiry = int(row["expiry_min"])
                    ts = _memory_normalize_ts(row["timestamp_utc"])
                    setup = row.get("setup", "")
                    if pd.isna(setup): setup = ""
                    key = _memory_key(ts, row["pair"], row["direction"], expiry, setup)
                except Exception:
                    continue
                try:
                    price = float(price) if pd.notna(price) else None
                except (TypeError, ValueError):
                    price = None
                if outcome is None:                              # снять прежнюю метку «по свечам», если она была
                    con.execute("""UPDATE market_memory SET outcome=NULL, price_at_expiry=NULL
                        WHERE signal_key=? AND outcome IS NOT NULL""", (key,))
                    continue
                cur = con.execute("""UPDATE market_memory
                    SET outcome=?, price_at_expiry=?, evaluated_at=?
                    WHERE signal_key=? AND (outcome IS NULL OR outcome <> ?)""",
                    (outcome, price, datetime.now(timezone.utc).isoformat(), key, outcome))
                changed += cur.rowcount
        return changed
    except Exception as e:
        print("⚠️ Market Memory outcome sync error:", e)
        return 0


# ---------- Идемпотентная обёртка оценщика ----------
_current_evaluator = evaluate_pending_signals
_BASE_EVALUATE_PENDING_SIGNALS = getattr(
    _current_evaluator, "_learning_engine_base", _current_evaluator)


def _learning_engine_evaluate_pending_signals(*args, **kwargs):
    result = _BASE_EVALUATE_PENDING_SIGNALS(*args, **kwargs)
    added = _memory_sync_outcomes()
    if added:
        print(f"🧠 Market Memory: размечено новых результатов WIN/LOSE: {added}")
        learning_engine_maybe_train()
    return result

_learning_engine_evaluate_pending_signals._learning_engine_base = _BASE_EVALUATE_PENDING_SIGNALS
_learning_engine_evaluate_pending_signals._learning_engine_wrapped = True
evaluate_pending_signals = _learning_engine_evaluate_pending_signals


def _memory_dataset():
    with _MEMORY_LOCK, _memory_connect() as con:
        rows = con.execute("""SELECT timestamp_utc, features_json, direction, outcome, expiry_min, setup
            FROM market_memory WHERE outcome IN ('WIN','LOSE')
            ORDER BY timestamp_utc ASC""").fetchall()
    if not rows:
        return pd.DataFrame()
    out = []
    shadow = _shadow_setup(pd.Series([r[5] for r in rows], dtype=object))   # 22.12: на shadow (не сделки) не учимся
    for (ts, raw, direction, outcome, expiry, _), sh in zip(rows, shadow):
        if sh:
            continue
        try:
            features = json.loads(raw)
            if not all(name in features for name in FEATURE_NAMES):
                continue
            item = {name: float(features[name]) for name in FEATURE_NAMES}
            if not all(np.isfinite(v) for v in item.values()):
                continue
            item["signal_dir"] = 1.0 if str(direction).upper() == "BUY" else -1.0
            item["expiry_min"] = float(expiry)
            item["y"] = int(outcome == "WIN")
            item["dt"] = pd.to_datetime(ts, utc=True)
            out.append(item)
        except Exception:
            continue
    return pd.DataFrame(out).sort_values("dt").reset_index(drop=True) if out else pd.DataFrame()


def learning_engine_train(force=False, verbose=True):
    """Обучает отдельную модель на live-ситуациях; Quant-модель не перезаписывает."""
    data = _memory_dataset()
    n = len(data)
    if n < LEARNING_MIN_SAMPLES:
        if verbose:
            print(f"🧠 Learning Engine: {n}/{LEARNING_MIN_SAMPLES} размеченных ситуаций. Пока накапливаем опыт.")
        return {"status": "insufficient_data", "samples": n}
    last = int(_LEARNING_STATE.get("last_train_count", 0))
    # 22.12: last > n — счётчик прежней модели, обученной вместе с shadow: иначе переобучения не было бы, пока n его не догонит
    if not force and last <= n and n - last < LEARNING_RETRAIN_EVERY:
        return {"status": "not_due", "samples": n}

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, log_loss
    cut = max(1, min(n - LEARNING_HOLDOUT_MIN, int(n * 0.8)))
    train, test = data.iloc[:cut], data.iloc[cut:]
    if len(test) < LEARNING_HOLDOUT_MIN or train["y"].nunique() < 2 or test["y"].nunique() < 2:
        if verbose:
            print("🟡 Learning Engine: пока недостаточно обоих классов в train/holdout.")
        return {"status": "insufficient_classes_or_holdout", "samples": n}

    Xtr, Xte = train[LEARNING_FEATURES].to_numpy(), test[LEARNING_FEATURES].to_numpy()
    ytr, yte = train["y"].to_numpy(), test["y"].to_numpy()
    candidate = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.04,
        max_leaf_nodes=15, l2_regularization=2.0, random_state=42)
    candidate.fit(Xtr, ytr)
    p = candidate.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    acc = float(accuracy_score(yte, pred))
    baseline = float(max(np.mean(yte), 1 - np.mean(yte)))
    try:
        ll = float(log_loss(yte, p, labels=[0, 1]))
    except Exception:
        ll = None
    report = {"samples": n, "train": len(train), "holdout": len(test),
              "accuracy": acc, "baseline": baseline, "logloss": ll,
              "trained_at": datetime.now(timezone.utc).isoformat()}

    if acc < baseline + LEARNING_MIN_EDGE:
        _LEARNING_STATE["last_train_count"] = n
        if verbose:
            print(f"🟡 Кандидат отклонён: accuracy={acc:.3f}, baseline={baseline:.3f}. Активная модель не изменена.")
        return {"status": "rejected", **report}
    old_model = _LEARNING_STATE.get("model")
    if old_model is not None:
        # Сравнение на ОДНИХ И ТЕХ ЖЕ сделках: только контрольные сделки после обучения прежней модели
        # (она обучалась на всех данных до своего trained_at и эти сделки уже видела).
        old_feats = _LEARNING_STATE.get("features") or list(LEARNING_FEATURES)
        t_old = (_LEARNING_STATE.get("report") or {}).get("trained_at")
        ex = test[test["dt"] > pd.to_datetime(t_old, utc=True)] if t_old else test.iloc[0:0]
        if len(ex) < LEARNING_HOLDOUT_MIN or any(f not in ex.columns for f in old_feats):
            _LEARNING_STATE["last_train_count"] = n
            if verbose:
                print(f"🟡 Кандидат прошёл порог ({acc:.3f} > {baseline:.3f}), но честно сравнить с текущей моделью нельзя: "
                      f"новых контрольных сделок после её обучения {len(ex)} (нужно {LEARNING_HOLDOUT_MIN}). Не активирован.")
            return {"status": "not_comparable", "fresh_holdout": len(ex), **report}
        yex = ex["y"].to_numpy()
        acc_new = float(((candidate.predict_proba(ex[LEARNING_FEATURES].to_numpy())[:, 1] >= 0.5).astype(int) == yex).mean())
        acc_old = float(((old_model.predict_proba(ex[old_feats].to_numpy())[:, 1] >= 0.5).astype(int) == yex).mean())
        report.update(cmp_n=len(ex), cmp_new=acc_new, cmp_old=acc_old)
        if acc_new + 0.005 < acc_old:
            _LEARNING_STATE["last_train_count"] = n
            if verbose:
                print(f"🟡 Кандидат хуже текущей модели на тех же {len(ex)} сделках: {acc_new:.3f} против {acc_old:.3f}. Не активирован.")
            return {"status": "not_promoted", **report}

    candidate.fit(data[LEARNING_FEATURES].to_numpy(), data["y"].to_numpy())
    payload = {"model": candidate, "features": list(LEARNING_FEATURES), "report": report}
    tmp = LEARNING_MODEL_PATH + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, LEARNING_MODEL_PATH)
    _LEARNING_STATE.update(model=candidate, features=list(LEARNING_FEATURES),
                           report=report, last_train_count=n)
    if verbose:
        print(f"✅ Learning Engine активирован. Holdout accuracy={acc:.2%}, baseline={baseline:.2%}, n={len(test)}")
    return {"status": "promoted", **report}


def learning_engine_maybe_train():
    if not globals().get("AI_BRAIN_ENABLED", True):      # 23.12: ответ модели читает только AI Brain (c10); он выключен — не обучаем
        return None                                      # вручную: learning_engine_train(force=True)
    try:
        return learning_engine_train(force=False, verbose=True)
    except Exception as e:
        print("⚠️ Learning Engine training error:", e)
        return {"status": "error", "error": str(e)}


def load_learning_model():
    try:
        with open(LEARNING_MODEL_PATH, "rb") as fh:
            payload = pickle.load(fh)
        if payload.get("features") != list(LEARNING_FEATURES):
            print("⚠️ Learning model feature schema changed; model not loaded.")
            return False
        report = payload.get("report") or {}
        _LEARNING_STATE.update(model=payload["model"], features=payload["features"],
                               report=report, last_train_count=int(report.get("samples", 0)))
        print("🧠 Learning Engine model loaded:", report)
        return True
    except FileNotFoundError:
        return False
    except Exception as e:
        print("⚠️ Learning model load error:", e)
        return False


def learning_engine_predict(features, direction, expiry=1):
    model = _LEARNING_STATE.get("model")
    if model is None or not isinstance(features, dict):
        return None
    try:
        xrow = [float(features[n]) for n in FEATURE_NAMES]
        xrow.append(1.0 if str(direction).upper() == "BUY" else -1.0)
        xrow.append(float(expiry or 1))
        return float(model.predict_proba(np.asarray([xrow], dtype=float))[0, 1])
    except Exception as e:
        print("⚠️ Learning model prediction error:", e)
        return None


def _memory_csv_stats():
    """Статистика сигналов всей истории CSV, в том числе старых записей без признаков. Shadow — только счётчиком."""
    try:
        with CSV_LOCK:
            df = _with_outcome(_stats_log())
        if df.empty or "result" not in df.columns:
            return {"total": len(df), "shadow": 0, "evaluated": 0, "wins": 0, "losses": 0, "winrate": None}
        sh = _shadow_setup(df["setup"]) if "setup" in df.columns else pd.Series(False, index=df.index)
        df = df[~sh]                                                      # 22.12: shadow — не сделки
        result = df["result"].astype(str).str.upper().str.strip()
        wins, losses = int((result == "WIN").sum()), int((result == "LOSE").sum())
        done = wins + losses
        return {"total": len(df), "shadow": int(sh.sum()), "evaluated": done, "wins": wins, "losses": losses,
                "winrate": wins / done if done else None}
    except Exception as e:
        print("⚠️ CSV stats error:", e)
        return {"total": 0, "shadow": 0, "evaluated": 0, "wins": 0, "losses": 0, "winrate": None}


def market_memory_import_csv(verbose=True):
    """Импортирует из CSV только сигналы, где реально сохранён полный memory_features.
    Старые строки без признаков остаются в CSV-статистике, но не попадают в ML.
    """
    try:
        with CSV_LOCK:
            df = _read_log()
        if df.empty or "memory_features" not in df.columns:
            if verbose:
                print("ℹ️ В CSV нет колонки memory_features. Старые сигналы доступны в CSV-статистике, но не для обучения.")
            return {"imported": 0, "skipped_no_features": len(df)}

        imported = skipped = 0
        for _, row in df.iterrows():
            raw = row.get("memory_features")
            if not isinstance(raw, str) or not raw.strip() or raw.strip().lower() in ("nan", "none", ""):
                skipped += 1
                continue
            try:
                try:
                    feats = json.loads(raw)
                except Exception:
                    feats = ast.literal_eval(raw)
                if not isinstance(feats, dict) or not all(k in feats for k in FEATURE_NAMES):
                    skipped += 1
                    continue
                indicators = {"memory_features": feats, "setup": row.get("setup", ""),
                              "model_p": row.get("model_p")}
                ts = row.get("timestamp_utc")
                ok = _memory_add_signal(row["pair"], row["direction"], int(row["expiry_min"]), indicators, ts)
                imported += int(ok)
            except Exception:
                skipped += 1
        synced = _memory_sync_outcomes()
        result = {"imported": imported, "skipped_no_features": skipped, "outcomes_synced": synced}
        if verbose:
            print("📥 CSV → Market Memory:", result)
        return result
    except Exception as e:
        print("⚠️ CSV import error:", e)
        return {"imported": 0, "error": str(e)}


def market_memory_stats():
    """Показывает отдельно общую историю CSV и пригодную для ML Market Memory."""
    csv_stats = _memory_csv_stats()
    try:
        with _MEMORY_LOCK, _memory_connect() as con:
            total = con.execute("SELECT COUNT(*) FROM market_memory").fetchone()[0]
            marks = pd.DataFrame(con.execute("SELECT setup, outcome FROM market_memory WHERE outcome IN ('WIN','LOSE')").fetchall(),
                                 columns=["setup", "outcome"])
            by_setup = con.execute("""SELECT COALESCE(setup,'(без сетапа)'), COUNT(*),
                ROUND(100.0*SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END)/COUNT(*),1)
                FROM market_memory WHERE outcome IN ('WIN','LOSE')
                GROUP BY setup ORDER BY COUNT(*) DESC""").fetchall()
        sh = _shadow_setup(marks["setup"])                                # 22.12: общий винрейт — без shadow
        done, wins, sh_done = int((~sh).sum()), int((marks["outcome"][~sh] == "WIN").sum()), int(sh.sum())
    except Exception as e:
        print("⚠️ Market Memory stats error:", e)
        return {"csv": csv_stats, "error": str(e)}

    print("\n===== SIGNAL CSV (вся история) =====")
    print(f"Сигналов: {csv_stats['total']} (shadow отдельно: {csv_stats['shadow']}) | WIN: {csv_stats['wins']} | LOSE: {csv_stats['losses']}")
    if csv_stats["winrate"] is not None:
        print(f"CSV win rate: {csv_stats['winrate']:.2%}")
    print("\n===== MARKET MEMORY (полные признаки) =====")
    print(f"Сохранено ситуаций: {total} | размечено WIN/LOSE: сигналов {done}, shadow {sh_done}")
    if done:
        print(f"Win rate памяти (без shadow): {wins / done:.2%}")
    print("По сетапам (setup, count, winrate %; *_OFF — shadow):")
    for row in by_setup:
        print(" ", row)
    print("Learning model:", (_LEARNING_STATE.get("report") or "ещё не обучена"))
    return {"csv": csv_stats, "total": total, "evaluated": done, "wins": wins,
            "winrate": wins / done if done else None, "by_setup": by_setup,
            "model_report": _LEARNING_STATE.get("report")}


# Подхватываем ранее сохранённую модель, если она совместима с текущими признаками.
load_learning_model()
print("✅ PATCH v9.1 загружен: Learning Engine + Market Memory (fixed)")
print("   SQLite:", MEMORY_DB)
print("   Команды: market_memory_stats(), market_memory_import_csv(), learning_engine_train(force=True)")
