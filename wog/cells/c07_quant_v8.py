# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 7) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# PATCH v8 — квант-модель для сигналов класса C (направление на 1 минуту)
# Работает поверх patch_v7 + patch_v7.1 (проверено именно на этой связке);
# совместим и с patch_v7.2. Вставить ОТДЕЛЬНОЙ ЯЧЕЙКОЙ после v7.1 и до
# ячейки «СТАБИЛЬНЫЙ ЗАПУСК ДЛЯ COLAB».
#
# Идея: вместо ручной формулы «перевеса индикаторов» модель САМА взвешивает ~42 признака:
#   M1 (импульс, z-score, EMA-расстояния, RSI, форма свечи, серии, расстояние до экстремумов,
#   режим волатильности) + M5 + M15 (тренд, наклон, RSI, позиция в диапазоне) + время суток +
#   очки ВСЕХ 7 ваших сетапов (со знаком). Обучается на истории свечей Pocket Option и проверяется
#   на ОТЛОЖЕННОМ периоде, которого не видела (walk-forward). Бот показывает направление
#   всегда, а честную точность вы видите в отчёте обучения и в stats_quant_by_confidence().
#
# Запуск обучения (отдельной ячейкой, ~5–10 минут):   train_quant_model()
# После обучения модель подхватывается автоматически, перезапуск бота не нужен.
# ======================================================================
import os, pickle, time, contextvars
import numpy as np
import pandas as pd

# ---------------------- СОВМЕСТИМОСТЬ С v7.1 --------------------------
for _n, _v in (("FORCED_MIN_LEAN", 0), ("FORCED_REQUIRE_SESSION", False),
               ("FORCED_REQUIRE_TREND_ALIGN", False), ("FORCED_SHADOW_EXPIRIES", [])):
    globals().setdefault(_n, _v)          # в v7.1 этих настроек нет — берём безопасные значения


def _ci(w, n, z=1.96):
    """95% доверительный интервал Уилсона для доли побед, в процентах (общая формула wog/indicators.py)."""
    lo, hi = _ind.wilson(w, n, z)
    return max(0.0, lo) * 100, min(1.0, hi) * 100


def _fetch_hist(pair, interval, n):
    """Как get_series, но БЕЗ проверки «последняя свеча не старше часа» — чтобы обучать и в выходные."""
    if pair not in PAIR_MAP:
        return None, {"error": f"Пара {pair} не найдена в PAIR_MAP"}
    sym, ex = PAIR_MAP[pair]
    t0 = time.monotonic()
    with _data_lock(pair):                       # 13.12: очередь своей пары, а не общая на все
        t1 = time.monotonic()
        try:
            df = PO.get_hist(symbol=sym, exchange=ex, interval=INTERVAL_MAP[interval], n_bars=n)
        except Exception as e:
            return None, {"error": str(e)}
        finally:
            _fetch_note(pair, interval, n, t1 - t0, time.monotonic() - t1)
    if df is None or df.empty:
        return None, {"error": "Пустой ответ от Pocket Option"}
    df = df.reset_index()
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df["dt_utc"] = pd.to_datetime(df["datetime"], utc=True)
    return df, None


# ---------------------------- НАСТРОЙКИ -------------------------------
QUANT_HORIZON  = 1          # экспирация QUANT-сигналов, мин (15.12: на 1 мин модель прошла тест, на 2 мин — нет)
# 15.12: новая задача модели — прогноз только в самых уверенных случаях (см. «УВЕРЕННЫЕ ПРОГНОЗЫ» ниже)
QUANT_MODE     = "off"      # 18.12: выключена (в тени 36% на живой цене). "shadow" — прогнозы в CSV как QUANT_OFF; "live" — сигналы QUANT
QUANT_TOP      = 0.1       # доля самых уверенных прогнозов (10% минут); порог выбирается на проверочных данных
QUANT_MIN_N    = 300        # минимум уверенных прогнозов на тесте, чтобы модель могла быть принята
QUANT_BREAKEVEN = BREAKEVEN                         # 18.12: общий словарь (c04 / wog/market.py): 85% → 54,1%, 92% → 52,1%
QUANT_WARMUP   = 400        # свечей M1, нужных для признаков модели вживую
TRAIN_PAIRS    = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD",
              "AUD/USD", "AUD/CAD", "AUD/CHF", "EUR/JPY", "GBP/JPY", "GBP/CHF", "GBP/AUD", "EUR/GBP", "AUD/JPY", "CAD/JPY", "CAD/CHF", "CHF/JPY"] # "EUR/GBP", "AUD/JPY", "CAD/JPY", "CAD/CHF", "CHF/JPY"
TRAIN_BARS     = 100000       # свечей M1 на пару из архива Pocket Option (~10 торговых дней)

_QUANT = {"obj": None, "otc": None}          # obj — модель реального рынка, otc — модель OTC
_QUANT_MARKET = contextvars.ContextVar("quant_market", default="REAL")   # рынок пары, которую сейчас анализирует бот


def _qkey(market):
    return "otc" if str(market).upper() == "OTC" else "obj"


def _model_path(market="REAL", horizon=None):
    """quant_model_h1.pkl — реальный рынок, quant_model_h1_otc.pkl — OTC."""
    suffix = "_otc" if _qkey(market) == "otc" else ""
    return os.path.join(os.path.dirname(LOG_FILE), f"quant_model_h{horizon or QUANT_HORIZON}{suffix}.pkl")


# ------------------------- УВЕРЕННЫЕ ПРОГНОЗЫ: ПРИЗНАКИ КВАНТ-МОДЕЛИ (15.12) -------------------------
# Квант-модель учится на 20 признаках M1, которые считаются сразу для всей истории одной функцией —
# и при обучении, и вживую (обучение — минуты вместо часов). Проверка 15.12 на 8 реальных парах
# (тест 20.11–11.12): все минуты 51,0%, самые уверенные 2% — 56,7–57,6%, нижняя граница 54,6–55,5%.
# Перевес — в основном откат после сильной минутной свечи с длинной тенью. На тиках AUD/USD слабее (53–54%),
# поэтому модель сначала работает в теневом режиме (QUANT_MODE = "shadow").
QUANT_SEL_FEATURES = ["r1", "r2", "r3", "r5", "r10", "d_ema9", "d_ema21", "d_ema50", "rsi", "rsi_chg",
                      "body", "uw", "lw", "pos30", "pos60", "vol_ratio", "d_sma105", "d_sma315", "hsin", "hcos"]


def _sel_frame(raw1):
    """Признаки для КАЖДОЙ закрытой свечи M1 (только прошлое и сама свеча) + флаг ok (прогрев, нет пропусков)."""
    d = raw1[["dt_utc", "open", "high", "low", "close"]].copy()
    d["dt_utc"] = pd.to_datetime(d["dt_utc"], utc=True)
    d = d.drop_duplicates("dt_utc", keep="last").sort_values("dt_utc").reset_index(drop=True)
    o, h, l, c = (d[k].astype(float) for k in ("open", "high", "low", "close"))
    atr = _ind.atr(d, 14)
    f = pd.DataFrame({"dt": d["dt_utc"]})
    for n in (1, 2, 3, 5, 10):
        f[f"r{n}"] = (c - c.shift(n)) / atr
    for sp in (9, 21, 50):
        f[f"d_ema{sp}"] = (c - _ind.ema(c, sp)) / atr
    rsi = _ind.rsi(c, 14)
    f["rsi"], f["rsi_chg"] = rsi - 50, rsi.diff()
    rg = (h - l).replace(0, np.nan)
    f["body"], f["uw"], f["lw"] = (c - o) / rg, (h - np.maximum(o, c)) / rg, (np.minimum(o, c) - l) / rg
    for w in (30, 60):
        hi, lo = h.rolling(w).max(), l.rolling(w).min()
        f[f"pos{w}"] = (c - lo) / (hi - lo) - 0.5
    f["vol_ratio"] = atr / atr.rolling(60).mean()
    f["d_sma105"] = (c - c.rolling(105).mean()) / atr          # ≈ средняя M5×21 (SMA точна и на коротком окне)
    f["d_sma315"] = (c - c.rolling(315).mean()) / atr          # ≈ средняя M15×21
    hh = f["dt"].dt.hour + f["dt"].dt.minute / 60
    f["hsin"], f["hcos"] = np.sin(2 * np.pi * hh / 24), np.cos(2 * np.pi * hh / 24)
    gap = f["dt"].diff().dt.total_seconds().ne(60).astype(int)
    f["ok"] = (gap.rolling(240).sum() == 0) & (np.arange(len(f)) >= 330)   # прогрев SMA315, 4 ч без пропусков
    f["close"] = c
    f[QUANT_SEL_FEATURES] = f[QUANT_SEL_FEATURES].replace([np.inf, -np.inf], np.nan)
    return f


def _sel_labels(f, horizon):
    """y = 1, если close[t+h] > close[t]; ничьи, пропуски и непрогретые свечи — NaN."""
    fut = f["close"].shift(-horizon)
    cont = (f["dt"].shift(-horizon) - f["dt"]).dt.total_seconds().eq(60 * horizon)
    y = np.where(fut > f["close"], 1.0, np.where(fut < f["close"], 0.0, np.nan))
    return pd.Series(np.where(f["ok"] & cont, y, np.nan), index=f.index)


def _sel_p(q, raw1, f=None):
    """Вероятность роста по последней закрытой свече — только если модель уверена (иначе None)."""
    if q is None or raw1 is None or len(raw1) < QUANT_WARMUP or "thr" not in q:
        return None
    f = _sel_frame(raw1.tail(QUANT_WARMUP + 50)) if f is None else f
    if not bool(f["ok"].iloc[-1]):
        return None
    p = float(q["model"].predict_proba(f[q["features"]].iloc[[-1]])[:, 1][0])
    return p if abs(p - 0.5) >= q["thr"] else None


def train_quant_model(pairs=None, n_bars=None, step=None, horizon=None, save=True, market=None):
    """train_quant_model(market="REAL") — модель на одну экспирацию (QUANT_HORIZON)."""
    if market is None:
        market = "OTC" if pairs and all(str(p).endswith(" OTC") for p in pairs) else "REAL"
    return train_quant_models_all(market, [horizon or QUANT_HORIZON], pairs, n_bars)


# ------------------------- LIVE-ПРОГНОЗ -------------------------------
def _sel_ok(obj, name):
    if obj.get("thr") is None or obj.get("features") != QUANT_SEL_FEATURES:
        print(f"⚠️ {name}: модель старого формата (до 15.12) — не загружена. Переобучите: train_quant_models_all(...)")
        return False
    return True


def load_quant_model(market="REAL"):
    key = _qkey(market)
    try:
        with open(_model_path(market), "rb") as fh:
            obj = pickle.load(fh)
    except Exception:
        _QUANT[key] = None
        return False
    if obj.get("horizon") not in (None, QUANT_HORIZON) or not _sel_ok(obj, f"Квант-модель {market}"):
        _QUANT[key] = None
        return False
    _QUANT[key] = obj
    r = obj.get("report", {})
    print(f"🧠 Квант-модель {market} {QUANT_HORIZON} мин загружена: уверенные прогнозы на тесте "
          f"{r.get('acc_sel', 0) * 100:.1f}% (n={r.get('n_sel')}) | режим {QUANT_MODE}")
    return True


def _quant_p_up(raw1, raw5=None, raw15=None, market=None, any_mode=False):
    """Вероятность роста, только когда модель уверена. В теневом режиме — None (кроме any_mode=True)."""
    if QUANT_MODE != "live" and not any_mode:
        return None
    q = _QUANT[_qkey(market or _QUANT_MARKET.get())]             # модель рынка анализируемой пары
    try:
        return _sel_p(q, raw1)
    except Exception as e:
        print("⚠️ quant error:", e)
        return None


load_quant_model("REAL")
load_quant_model("OTC")


# ------------------------- ПРОГНОЗ НА НЕСКОЛЬКО ЭКСПИРАЦИЙ -------------
QUANT_HORIZONS = [1, 2, 3, 5, 7]      # экспирации, на которые обучаются модели; прогнозы пишутся в CSV (qp_1m, qp_2m, ...)
_QUANT_H = {}                      # {("otc"/"obj", экспирация): модель}


def train_quant_models_all(market="OTC", horizons=None, pairs=None, n_bars=None, step=None):
    """Одна выгрузка истории M1 — модели на все экспирации QUANT_HORIZONS (каждая со своим отчётом и защитой).
    Пока идёт обучение в ячейке, бот замирает; в фоне: train_quant_models_bg("REAL")."""
    horizons = sorted(horizons or QUANT_HORIZONS)
    market = str(market).upper()
    if pairs is None:
        if market == "OTC":
            base = globals().get("_PO_REAL_PAIRS") or TRAIN_PAIRS
            pairs = [p + " OTC" for p in base if (p + " OTC") in PAIR_MAP]
        else:
            pairs = TRAIN_PAIRS
    pairs = [p for p in pairs if str(p).endswith(" OTC") == (market == "OTC")]
    n_bars = n_bars or TRAIN_BARS
    frames, t0 = [], time.time()
    for pair in pairs:
        r1, e1 = _fetch_hist(pair, "1min", n_bars)
        if r1 is None:
            print(f"❌ {pair}: нет данных ({e1})")
            continue
        f = _sel_frame(_closed_only(r1, 1))
        for h in horizons:
            f[f"y{h}"] = _sel_labels(f, h)
        f["pair"] = pair
        frames.append(f.drop(columns=["close"]))
        print(f"{pair}: свечей {len(f)}, годных {int(f['ok'].sum())}  ({time.time() - t0:.0f} c)")
    if not frames:
        return "Нет данных для обучения."
    data = pd.concat(frames, ignore_index=True)
    reps = {}
    for h in horizons:
        print(f"\n########## ЭКСПИРАЦИЯ {h} МИН ##########")
        d = data.dropna(subset=[f"y{h}"]).copy()
        d["y"] = d[f"y{h}"].astype(int)
        reps[h] = fit_and_report(d, h, True, market=market)
    print("\nИТОГ по экспирациям (тест, модель его не видела):")
    for h, r in reps.items():
        g = r.get("guard", {})
        print(f"  {h} мин: все минуты {r['acc'] * 100:.1f}% | уверенные {r['n_sel']}: {r['acc_sel'] * 100:.1f}%, "
              f"нижняя граница {r['low_sel'] * 100:.1f}% | {'✅ установлена' if g.get('promoted') else '❌ не установлена'}")
    return reps


def train_quant_models_bg(market="REAL", **kw):
    """Обучение в фоновом потоке: ячейка сразу завершается, бот и панель продолжают работать (чуть медленнее)."""
    import threading
    t = threading.Thread(target=train_quant_models_all, args=(market,), kwargs=kw, daemon=True)
    t.start()
    print(f"⏳ Квант-модель {market}: обучение запущено в фоне, отчёт появится в выводе этой ячейки.")
    return t


def load_quant_models_all():
    for mk in ("REAL", "OTC"):
        for h in QUANT_HORIZONS:
            try:
                with open(_model_path(mk, h), "rb") as fh:
                    obj = pickle.load(fh)
            except Exception:
                continue
            if _sel_ok(obj, f"Модель {mk} {h} мин"):
                _QUANT_H[(_qkey(mk), h)] = obj
    if _QUANT_H:
        print("🧠 Модели по экспирациям:", ", ".join(f"{'OTC' if k == 'otc' else 'REAL'} {h}м" for k, h in sorted(_QUANT_H)))


_QP_CACHE = {}                     # {пара: {экспирация: вероятность}} — по последнему анализу пары


def quant_p_all(raw1, pair):
    """Уверенные прогнозы на каждую экспирацию по свечам M1: {1: 0.57, 3: 0.44}; неуверенные не попадают."""
    key = _qkey("OTC" if str(pair).endswith(" OTC") else "REAL")
    out, f = {}, None
    for (k, h), q in _QUANT_H.items():
        if k == key:
            try:
                if f is None:
                    f = _sel_frame(raw1.tail(QUANT_WARMUP + 50))      # признаки один раз на все экспирации
                p = _sel_p(q, raw1, f)
                if p is not None:
                    out[h] = p
            except Exception:
                pass
    _QP_CACHE[pair] = out
    return out


# Запись прогнозов на все экспирации в CSV (колонки qp_1m, qp_2m, ...): оборачиваем log_signal.
_qm_base = getattr(log_signal, "_qmulti_base", log_signal)


def _log_signal_qmulti(pair, direction, probability, expiry_min, entry_price, indicators=None, ts=None):
    try:
        if isinstance(indicators, dict) and _QUANT_H:
            ps = _QP_CACHE.get(pair)                               # 15.12: считаются при анализе пары (quant_p_all)
            if ps:
                indicators = dict(indicators, **{f"qp_{h}m": round(p, 4) for h, p in sorted(ps.items())})
    except Exception as e:
        print("⚠️ qp:", e)
    return _qm_base(pair, direction, probability, expiry_min, entry_price, indicators, ts=ts)


_log_signal_qmulti._qmulti_base = _qm_base
log_signal = _log_signal_qmulti
load_quant_models_all()


# ------------------------- СТАТИСТИКА МОДЕЛИ ПО ЖИВЫМ СДЕЛКАМ ---------
def stats_quant_by_confidence(market=None):
    """print(stats_quant_by_confidence("REAL")) / ("OTC") — точность QUANT-сигналов по уверенности модели."""
    df = _with_outcome(_stats_log())
    if df.empty or "model_p" not in df.columns:
        return "Нет данных модели в логе."
    if market:
        otc = df["pair"].astype(str).str.endswith(" OTC")
        df = df[otc] if str(market).upper() == "OTC" else df[~otc]
    d = df[df["result"].isin(["WIN", "LOSE"]) & df["setup"].isin(["QUANT", "QUANT_OFF"]) & df["model_p"].notna()].copy()
    if len(d) < 30:
        return f"Мало данных: оценено {len(d)} QUANT-сигналов."
    d["win"] = d["result"] == "WIN"
    d["conf"] = np.maximum(d["model_p"], 1 - d["model_p"])
    w, n = int(d["win"].sum()), len(d)
    lo, hi = _ci(w, n)
    lines = [f"QUANT-сигналов: {n}, точность {w / n * 100:.1f}%  (95% ДИ {lo:.1f}–{hi:.1f}%)  | безубыточность ≈54%"]
    for a, b in ((0.50, 0.52), (0.52, 0.54), (0.54, 0.56), (0.56, 1.01)):
        g = d[(d["conf"] >= a) & (d["conf"] < b)]
        if len(g):
            gw = int(g["win"].sum()); l2, h2 = _ci(gw, len(g))
            lines.append(f"   уверенность {a:.2f}–{min(b, 1):.2f}: n={len(g):>4}  {gw / len(g) * 100:5.1f}%  (ДИ {l2:.0f}–{h2:.0f}%)"
                         + ("  (мало данных)" if len(g) < 50 else ""))
    ab = df[df["result"].isin(["WIN", "LOSE"]) & ~df["setup"].astype(str).str.startswith(("FORCED", "QUANT")) & df["model_p"].notna()].copy()
    if len(ab) >= 20:
        agree = ((ab["model_p"] >= 0.5) == (ab["direction"] == "BUY"))
        for name, g in (("A/B, модель СОГЛАСНА", ab[agree]), ("A/B, модель против", ab[~agree])):
            if len(g):
                lines.append(f"   {name}: n={len(g)}  {((g['result'] == 'WIN').mean() * 100):.1f}%")
    return "\n".join(lines)


# ------------------------- ТЕКСТЫ -------------------------------------
REASON_TRANSLATE_RU.update({
    "QUANT_MODEL": "Квант-модель: уверенный прогноз (только самые уверенные случаи)",
    "QUANT_SHADOW": "Квант-модель: уверенный прогноз (теневой режим, в чат не идёт)",
    "QUANT_FILTERED": "Слабый сигнал отсеян порогом уверенности модели",
})


def _digest_line(res):
    arrow = "🟢 BUY" if res["dir"] == "BUY" else "🔴 SELL"
    g = res.get("grade") or _grade(res["prob"])
    mark = "⭐" if g in ("A", "B") else "▫️"
    px = res.get("entry_live") if res.get("entry_live") is not None else res["entry_price"]
    line = f"{mark} {res['pair']}: {arrow} {g} • {res['expiry']} мин • вход {_fmt_px(px)}"
    if res.get("model_conf"):
        md = res.get("model_dir")
        if g in ("A", "B") and md:                      # у A/B показываем, согласна ли модель с направлением
            line += " • модель " + ("✅ согласна" if md == res["dir"] else "⚠️ против")
        else:
            line += f" • модель {res['model_conf'] * 100:.0f}%"
    warns = [REASON_TRANSLATE_RU.get(r, "") for r in res["reasons"] if r in ("OUT_OF_SESSION", "LOW_VOLATILITY", "SPIKE")]
    if warns:
        line += "\n   ⚠️ " + ", ".join(w for w in warns if w)
    line += "".join("\n   " + REASON_TRANSLATE_RU.get(r, r) for r in res["reasons"] if r in RUN_MARKS or r.startswith(("MS_", "SETUP_", "📏", "🧩 Связки")))   # 29.12
    return line


def _format_digest(rows):
    bc = rows[0]["bar_close"].strftime("%H:%M")
    n_strong = sum(1 for r in rows if (r.get("grade") or _grade(r["prob"])) in ("A", "B"))
    head = f"{'🔔' if n_strong else '🕐'} *Свеча {bc} UTC*"
    body = "\n".join(_digest_line(r) for r in rows)
    foot = ("⚡ Входить сразу (сигнал живёт ≈45 сек).\n"
            "A/B — подтверждённый сетап. C — слабый: прогноз модели, % = её уверенность (не вероятность выигрыша).")
    return f"{head}\n{body}\n\n{foot}"


print("✅ PATCH v8 загружен (15.12: модель «только уверенные прогнозы»). Модели: реальный рынок —",
      "есть" if _QUANT["obj"] else "нет", "| OTC —", "есть" if _QUANT["otc"] else "нет", f"| режим {QUANT_MODE}.",
      'Обучить: train_quant_models_bg("REAL") — в фоне, или train_quant_models_all("REAL")')
