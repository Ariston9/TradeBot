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
#   очки ВСЕХ 7 ваших сетапов (со знаком). Обучается на истории TradingView и проверяется
#   на ОТЛОЖЕННОМ периоде, которого не видела (walk-forward). Бот показывает направление
#   всегда, а честную точность вы видите в отчёте обучения и в stats_quant_by_confidence().
#
# Запуск обучения (отдельной ячейкой, ~5–10 минут):   train_quant_model()
# После обучения модель подхватывается автоматически, перезапуск бота не нужен.
# ======================================================================
import os, json, math, pickle, time, asyncio, contextvars
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# ---------------------- СОВМЕСТИМОСТЬ С v7.1 --------------------------
for _n, _v in (("FORCED_MIN_LEAN", 0), ("FORCED_REQUIRE_SESSION", False),
               ("FORCED_REQUIRE_TREND_ALIGN", False), ("FORCED_SHADOW_EXPIRIES", [])):
    globals().setdefault(_n, _v)          # в v7.1 этих настроек нет — берём безопасные значения


def _ci(w, n, z=1.96):
    """95% доверительный интервал Уилсона для доли побед, в процентах."""
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h) * 100, (c + h) * 100


def _fetch_hist(pair, interval, n):
    """Как get_tv_series, но БЕЗ проверки «последняя свеча не старше часа» — чтобы обучать и в выходные."""
    if pair not in TV_MAP:
        return None, {"error": f"Пара {pair} не найдена в TV_MAP"}
    sym, ex = TV_MAP[pair]
    t0 = time.monotonic()
    with _data_lock(pair):                       # 13.12: очередь своей пары, а не общая на все
        t1 = time.monotonic()
        try:
            df = tv.get_hist(symbol=sym, exchange=ex, interval=INTERVAL_MAP[interval], n_bars=n)
            time.sleep(TV_DELAY)
        except Exception as e:
            return None, {"error": str(e)}
        finally:
            _fetch_note(pair, interval, n, t1 - t0, time.monotonic() - t1)
    if df is None or df.empty:
        return None, {"error": "Пустой ответ от TradingView"}
    df = df.reset_index()
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df["dt_utc"] = pd.to_datetime(df["datetime"], utc=True)
    return df, None


# ---------------------------- НАСТРОЙКИ -------------------------------
QUANT_HORIZON  = 2          # на сколько минут вперёд предсказываем (1 = следующая свеча)
QUANT_MIN_CONF = 0.50       # 0.50 = показывать всегда. Выше (напр. 0.53) = слабые прогнозы скрываются (QUANT_OFF)
TRAIN_PAIRS    = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD",
              "AUD/USD", "AUD/CAD", "AUD/CHF", "EUR/JPY", "GBP/JPY", "GBP/CHF", "GBP/AUD",
              "EUR/GBP", "AUD/JPY", "CAD/JPY", "CAD/CHF", "CHF/JPY"]
TRAIN_BARS     = 200000       # свечей M1 на пару из архива Pocket Option (~10 торговых дней)
TRAIN_STEP     = 4          # брать каждую 4-ю свечу (быстрее; точность не страдает)
QUANT_SAVE_ONLY_IF_PASS = True   # сохранять и включать модель, только если нижняя граница точности на тесте > 54,1%
MODEL_PATH     = os.path.join(os.path.dirname(LOG_FILE), f"quant_model_h{QUANT_HORIZON}.pkl")

_QUANT = {"obj": None, "otc": None}          # obj — модель реального рынка, otc — модель OTC
_QUANT_MARKET = contextvars.ContextVar("quant_market", default="REAL")   # рынок пары, которую сейчас анализирует бот


def _qkey(market):
    return "otc" if str(market).upper() == "OTC" else "obj"


def _model_path(market="REAL", horizon=None):
    """quant_model_h1.pkl — реальный рынок, quant_model_h1_otc.pkl — OTC."""
    suffix = "_otc" if _qkey(market) == "otc" else ""
    return os.path.join(os.path.dirname(LOG_FILE), f"quant_model_h{horizon or QUANT_HORIZON}{suffix}.pkl")
_SETUP_ORDER = ["PULLBACK", "REJECTION", "RANGE", "BREAKOUT", "BREAKOUT_RETEST", "REVERSAL", "LIQUIDITY_SWEEP"]
_BASE_FEATURES = [
    "r1", "r2", "r3", "r5", "r10", "z1", "run",
    "d_ema9", "d_ema21", "d_ema50", "ema_gap", "rsi", "rsi_chg",
    "body", "uw", "lw", "cpos", "rng", "to_hi30", "to_lo30", "vol_ratio", "atr_pct",
    "t5", "s5", "rsi5", "d5_ema21", "pos5",
    "t15", "s15", "rsi15", "d15_ema21", "pos15",
    "hsin", "hcos",
]
FEATURE_NAMES = _BASE_FEATURES + ["sp_" + n for n in _SETUP_ORDER]
_LEVEL_FEATURES = ["rnd_up", "rnd_dn", "rnd10_up", "rnd10_dn", "lv_up", "lv_up_n", "lv_dn", "lv_dn_n",
                   "lv_cnt", "lv_bal", "lv_bounce"]
_STAT_FEATURES = ["ac1_30", "ac1_60", "ac2_60", "vr5_60", "rz1", "z5", "rng_z", "anom10",
                  "skew60", "kurt60", "tail60", "up60"]
_M30_FEATURES = ["t30", "s30", "rsi30", "d30_ema21", "pos30"]       # M30 (из M15): тренд, наклон, RSI, отрыв от EMA21, позиция
_SETUP_EXTRA = ["BREAKOUT_FADE", "IMPULSE_FADE"]   # 13.12: сетапы, которых не было в признаках (только в квант-модели)
QUANT_FEATURES = (FEATURE_NAMES + _LEVEL_FEATURES + _STAT_FEATURES + _M30_FEATURES
                  + ["sp_" + n for n in _SETUP_EXTRA])   # квант-модель; Learning Engine и память — FEATURE_NAMES


# ------------------------- УРОВНИ: КРУГЛЫЕ И НЕСКОЛЬКО S/R ------------
LEVEL_TOUCH_ATR   = 0.3    # точки разворота ближе 0,3 ATR склеиваются в один уровень
LEVEL_MIN_TOUCHES = 2      # уровень = минимум 2 касания
LEVEL_NEAR_ATR    = 2.0    # «рядом с ценой» = в пределах 2 ATR


def _price_digits(cl):
    """Знаков после запятой у котировки: 3 для JPY/NOK, 5 для EUR/USD."""
    x = np.asarray(cl[-30:], dtype=float)
    for d in range(7):
        if np.all(np.abs(x * 10 ** d - np.round(x * 10 ** d)) < 1e-3):
            return d
    return 5


def _round_dist(price, step, atr, cap):
    """Расстояние (в ATR) до ближайшего круглого уровня выше и ниже цены."""
    k = math.floor(price / step + 1e-9)
    return min(((k + 1) * step - price) / atr, cap), min((price - k * step) / atr, cap)


def _pivots(h, l, k):
    """Точки разворота: экстремум среди k свечей слева и справа (подтверждён закрытыми свечами)."""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    if len(h) < 2 * k + 1:
        return np.array([])
    wh, wl = sw(h, 2 * k + 1).max(axis=1), sw(l, 2 * k + 1).min(axis=1)
    ch, cl_ = h[k:len(h) - k], l[k:len(l) - k]
    return np.concatenate([ch[ch == wh], cl_[cl_ == wl]])


def _levels(points, tol):
    """Склеивает близкие точки разворота в уровни: [(цена, касаний), ...]."""
    out = []
    for p in np.sort(points):
        if out and p - out[-1][-1] <= tol:
            out[-1].append(p)
        else:
            out.append([p])
    return [(float(np.mean(g)), len(g)) for g in out]


def _level_features(d1, d5, d15, atr):
    c = d1.iloc[-1]
    price, hi, lo, op = float(c["close"]), float(c["high"]), float(c["low"]), float(c["open"])
    pt = 10.0 ** -_price_digits(d1["close"].values)
    f = {}
    f["rnd_up"], f["rnd_dn"] = _round_dist(price, 100 * pt, atr, 10.0)        # «нулевые»: 116.200, 1.08500
    f["rnd10_up"], f["rnd10_dn"] = _round_dist(price, 1000 * pt, atr, 30.0)   # сильные: 116.000, 1.08000
    pts = np.concatenate([_pivots(d1["high"].values[-150:], d1["low"].values[-150:], 3),
                          _pivots(d5["high"].values[-60:], d5["low"].values[-60:], 2),
                          _pivots(d15["high"].values[-40:], d15["low"].values[-40:], 2)])
    lv = [(p, n) for p, n in _levels(pts, LEVEL_TOUCH_ATR * atr) if n >= LEVEL_MIN_TOUCHES]
    up = min([(p - price, n) for p, n in lv if p > price], default=(10 * atr, 0))
    dn = min([(price - p, n) for p, n in lv if p <= price], default=(10 * atr, 0))
    f["lv_up"], f["lv_up_n"] = min(up[0] / atr, 10.0), float(up[1])           # ближайшее сопротивление
    f["lv_dn"], f["lv_dn_n"] = min(dn[0] / atr, 10.0), float(dn[1])           # ближайшая поддержка
    near = [(p, n) for p, n in lv if abs(p - price) <= LEVEL_NEAR_ATR * atr]
    f["lv_cnt"] = float(len(near))                                            # сколько уровней рядом
    s_up = sum(n for p, n in near if p > price)
    s_dn = sum(n for p, n in near if p <= price)
    f["lv_bal"] = (s_dn - s_up) / (s_dn + s_up + 1.0)                         # перевес поддержки (+) или сопротивления (−)
    tol, b = 0.25 * atr, 0.0                                                  # отскок последней свечи от уровня
    for p, n in near + [(price - f["rnd_dn"] * atr, 1), (price + f["rnd_up"] * atr, 1)]:
        if lo <= p + tol and price > p and price > op:
            b += n                                                            # от поддержки вверх
        elif hi >= p - tol and price < p and price < op:
            b -= n                                                            # от сопротивления вниз
    f["lv_bounce"] = b
    return f


# ------------------------- СТАТИСТИКА ДОХОДНОСТЕЙ ---------------------
def _stat_features(d1, atr):
    """Автокорреляция, аномалии и распределение доходностей M1 (по закрытым свечам)."""
    cl = d1["close"].values.astype(float)
    r = np.diff(cl) / atr                                   # доходности в ATR (не зависят от цены пары)
    rng = (d1["high"].values - d1["low"].values).astype(float) / atr
    f = {}

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0

    r30, r60 = r[-30:], r[-60:]
    f["ac1_30"] = corr(r30[1:], r30[:-1])                   # автокорреляция с лагом 1 за 30 свечей
    f["ac1_60"] = corr(r60[1:], r60[:-1])                   # за 60 свечей
    f["ac2_60"] = corr(r60[2:], r60[:-2])                   # лаг 2
    v1 = np.var(r60)
    s5 = np.convolve(r60, np.ones(5), "valid")
    f["vr5_60"] = float(np.var(s5) / (5 * v1)) if v1 > 0 else 1.0   # variance ratio: >1 тренд, <1 возврат к среднему

    med = np.median(r60)
    mad = 1.4826 * np.median(np.abs(r60 - med))
    rz = (r - med) / mad if mad > 0 else np.zeros_like(r)
    sd = np.std(r60)
    f["rz1"] = float(rz[-1])                                # робастный z-score последней свечи
    f["z5"] = float(r[-5:].sum() / (sd * math.sqrt(5))) if sd > 0 else 0.0   # z-score движения за 5 свечей
    rs = np.std(rng[-60:])
    f["rng_z"] = float((rng[-1] - rng[-60:].mean()) / rs) if rs > 0 else 0.0  # аномальный размер свечи
    f["anom10"] = float((np.abs(rz[-10:]) > 3).sum())       # аномальных свечей за последние 10

    c = r60 - r60.mean()
    m2 = np.mean(c ** 2)
    f["skew60"] = float(np.mean(c ** 3) / m2 ** 1.5) if m2 > 0 else 0.0      # асимметрия
    f["kurt60"] = float(np.mean(c ** 4) / m2 ** 2 - 3) if m2 > 0 else 0.0    # толщина хвостов (эксцесс)
    up, dn = r60[r60 > 0], -r60[r60 < 0]
    f["tail60"] = (float(np.log(np.quantile(up, 0.9) / np.quantile(dn, 0.9)))
                   if len(up) >= 5 and len(dn) >= 5 and np.quantile(dn, 0.9) > 0 and np.quantile(up, 0.9) > 0 else 0.0)
    f["up60"] = float((r60 > 0).mean() - 0.5)               # перевес растущих свечей
    return f


# ------------------------- КАЛИБРОВКА ВЕРОЯТНОСТЕЙ --------------------
class _CalibratedQuant:
    """Модель + калибровка уверенности на отдельных данных (isotonic).
    Направление прогноза — как у модели; уверенность = фактическая доля верных прогнозов на калибровочных данных."""
    def __init__(self, base, iso):
        self.base, self.iso = base, iso

    def predict_proba(self, X):
        p = self.base.predict_proba(X)[:, 1]
        conf = np.clip(self.iso.predict(np.maximum(p, 1 - p)), 0.5 + 1e-6, 0.99)
        pc = np.where(p >= 0.5, conf, 1 - conf)
        return np.c_[1 - pc, pc]


def _calibrate(base, Xc, yc):
    from sklearn.isotonic import IsotonicRegression
    p = base.predict_proba(Xc)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(np.maximum(p, 1 - p), ((p >= 0.5) == yc).astype(float))
    return _CalibratedQuant(base, iso)


if "_to_m30" not in globals():                    # определена в PATCH v7; запасной вариант
    def _to_m30(raw15):
        d = raw15.set_index(pd.to_datetime(raw15["dt_utc"], utc=True))
        agg = d.resample("30min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "dt_utc": "count"})
        agg = agg[agg["dt_utc"] == 2].drop(columns="dt_utc")
        return agg.reset_index()


# ------------------------- ПРИЗНАКИ (одинаковые для обучения и live) --
def _features(raw1, raw5, raw15):
    """Вектор признаков по ЗАКРЫТЫМ свечам (без заглядывания в будущее). None, если данных мало."""
    if len(raw1) < 60 or len(raw5) < 60 or len(raw15) < 60:
        return None
    d1, d5, d15 = _prep(raw1), _prep(raw5), _prep(raw15)
    c, p = d1.iloc[-1], d1.iloc[-2]
    atr = float(c["atr"])
    if not atr > 0:
        return None
    cl = d1["close"].values
    rng = max(float(c["high"] - c["low"]), 1e-12)
    k = _candle(c)
    std20 = float(np.std(np.diff(cl[-21:]))) + 1e-12
    col = np.sign(d1["close"].values[-8:] - d1["open"].values[-8:])
    run = 0
    for v in col[::-1]:
        if v == col[-1] and v != 0:
            run += 1
        else:
            break
    run = float(run * col[-1])
    hi30, lo30 = float(d1["high"].values[-30:].max()), float(d1["low"].values[-30:].min())
    atr_avg = max(float(d1["atr"].iloc[-60:].mean()), 1e-12)
    t5, s5 = _htf_trend(d5)
    t15, s15 = _htf_trend(d15)
    c5, c15 = d5.iloc[-1], d15.iloc[-1]
    a5, a15 = max(float(c5["atr"]), 1e-12), max(float(c15["atr"]), 1e-12)

    def pos(d):
        seg = d.iloc[-60:]
        h, l = float(seg["high"].max()), float(seg["low"].min())
        return (float(d["close"].iloc[-1]) - l) / max(h - l, 1e-12) - 0.5

    ts = pd.Timestamp(d1["dt_utc"].iloc[-1])
    hh = ts.hour + ts.minute / 60
    f = {
        "r1": (cl[-1] - cl[-2]) / atr, "r2": (cl[-1] - cl[-3]) / atr, "r3": (cl[-1] - cl[-4]) / atr,
        "r5": (cl[-1] - cl[-6]) / atr, "r10": (cl[-1] - cl[-11]) / atr,
        "z1": (cl[-1] - cl[-2]) / std20, "run": run,
        "d_ema9": (c["close"] - c["ema9"]) / atr, "d_ema21": (c["close"] - c["ema21"]) / atr,
        "d_ema50": (c["close"] - c["ema50"]) / atr, "ema_gap": (c["ema9"] - c["ema21"]) / atr,
        "rsi": c["rsi"] - 50, "rsi_chg": c["rsi"] - p["rsi"],
        "body": (c["close"] - c["open"]) / rng, "uw": k["uw"], "lw": k["lw"], "cpos": k["pos"] - 0.5,
        "rng": rng / atr, "to_hi30": (hi30 - c["close"]) / atr, "to_lo30": (c["close"] - lo30) / atr,
        "vol_ratio": atr / atr_avg, "atr_pct": atr / float(c["close"]) * 100,
        "t5": t5, "s5": s5, "rsi5": c5["rsi"] - 50, "d5_ema21": (c5["close"] - c5["ema21"]) / a5, "pos5": pos(d5),
        "t15": t15, "s15": s15, "rsi15": c15["rsi"] - 50, "d15_ema21": (c15["close"] - c15["ema21"]) / a15,
        "pos15": pos(d15),
        "hsin": math.sin(2 * math.pi * hh / 24), "hcos": math.cos(2 * math.pi * hh / 24),
    }
    d30 = _prep(_to_m30(raw15))                    # M30 из M15: нужно ≥ 120 свечей M15 (лучше 240)
    if len(d30) >= 30:
        t30, s30 = _htf_trend(d30)
        c30 = d30.iloc[-1]
        a30 = max(float(c30["atr"]), 1e-12)
        f.update(t30=t30, s30=s30, rsi30=c30["rsi"] - 50, d30_ema21=(c30["close"] - c30["ema21"]) / a30, pos30=pos(d30))
    else:
        f.update(t30=0.0, s30=0.0, rsi30=0.0, d30_ema21=0.0, pos30=0.0)
    f.update(_level_features(d1, d5, d15, atr))
    f.update(_stat_features(d1, atr))
    t1, s1 = _htf_trend(d1)                        # 13.12: без t1 сетап RANGE падал с ошибкой и признак всегда был 0
    ctx = {"d1": d1, "d5": d5, "d15": d15, "t1": t1, "s1": s1, "t5": t5, "t15": t15, "s15": s15}
    for name in _SETUP_ORDER + _SETUP_EXTRA:       # очки сетапов, со знаком (BUY +, SELL −)
        try:
            r = _SETUP_FUNCS[name](ctx)
        except Exception:
            r = None
        f["sp_" + name] = 0.0 if not r else float(r["points"] if r["dir"] == "BUY" else -r["points"])
    return {n: (float(f[n]) if np.isfinite(f[n]) else 0.0) for n in QUANT_FEATURES}


# ------------------------- ДАТАСЕТ ИЗ ИСТОРИИ -------------------------
def build_dataset(pair, r1, r5, r15, step=2, horizon=1):
    """Для каждой закрытой M1-свечи t: признаки по данным ДО её закрытия, метка = close[t+horizon] > close[t]."""
    r1, r5, r15 = r1.reset_index(drop=True), r5.reset_index(drop=True), r15.reset_index(drop=True)
    naive = lambda s: s.dt.tz_convert("UTC").dt.tz_localize(None)
    dt1 = naive(r1["dt_utc"]).values
    ct5 = (naive(r5["dt_utc"]) + pd.Timedelta(minutes=5)).values       # момент закрытия M5-свечей
    ct15 = (naive(r15["dt_utc"]) + pd.Timedelta(minutes=15)).values
    close = r1["close"].values
    one, m59 = np.timedelta64(horizon, "m"), np.timedelta64(59, "m")
    rows = []
    for t in range(150, len(r1) - horizon, max(1, step)):
        if dt1[t] - dt1[t - 59] != m59 or dt1[t + horizon] - dt1[t] != one:   # пропуски данных/выходные
            continue
        if close[t + horizon] == close[t]:
            continue
        T = dt1[t] + np.timedelta64(1, "m")                                   # закрытие сигнальной свечи
        i5, i15 = int(np.searchsorted(ct5, T, side="right")), int(np.searchsorted(ct15, T, side="right"))
        f = _features(r1.iloc[t - 149:t + 1], r5.iloc[max(0, i5 - 120):i5], r15.iloc[max(0, i15 - 240):i15])
        if f is None:
            continue
        f.update(dt=dt1[t], pair=pair, y=int(close[t + horizon] > close[t]))
        rows.append(f)
    return pd.DataFrame(rows)


# ------------------------- ОБУЧЕНИЕ И ЧЕСТНЫЙ ОТЧЁТ -------------------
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
    passed = lo > 54.1
    if save and not passed and QUANT_SAVE_ONLY_IF_PASS:
        save = False
        if verbose:
            print("Модель НЕ сохранена и НЕ включена: проверку не прошла (QUANT_SAVE_ONLY_IF_PASS = True). "
                  "Прежняя модель, если была, осталась без изменений.")
    rep["saved"] = bool(save)
    # 13.12: сохраняется ровно та модель, чья точность в отчёте (обучение 60%, калибровка 20%, тест 20%).
    # Раньше она переобучалась на 80% и калибровалась на тестовых 20% — сохранённая модель на чистых данных не проверялась.
    final = model
    if save:
        path = _model_path(market, horizon)                              # свой файл на рынок и горизонт
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"model": final, "features": QUANT_FEATURES, "horizon": horizon,
                         "trained_at": datetime.now(timezone.utc).isoformat(), "report": rep}, fh)
        if horizon == QUANT_HORIZON:
            _QUANT[_qkey(market)] = {"model": final, "features": QUANT_FEATURES, "report": rep}
        _QUANT_H[(_qkey(market), horizon)] = {"model": final, "features": QUANT_FEATURES, "report": rep}
        if verbose:
            print(f"Модель {market} сохранена: {path}" + (" и загружена в бота." if horizon == QUANT_HORIZON
                  else f" (в бота НЕ загружена: QUANT_HORIZON={QUANT_HORIZON})."))
    return rep


def train_quant_model(pairs=None, n_bars=None, step=None, horizon=None, save=True, market=None):
    """train_quant_model(market="REAL") — модель реальных пар, train_quant_model(market="OTC") — модель OTC."""
    if market is None:
        market = "OTC" if pairs and all(str(p).endswith(" OTC") for p in pairs) else "REAL"
    market = str(market).upper()
    if pairs is None:
        if market == "OTC":                                      # OTC-версии ваших реальных пар, без экзотики
            base = globals().get("_PO_REAL_PAIRS") or TRAIN_PAIRS
            pairs = [p + " OTC" for p in base if (p + " OTC") in TV_MAP]
        else:
            pairs = TRAIN_PAIRS
    keep = [p for p in pairs if str(p).endswith(" OTC") == (market == "OTC")]
    if len(keep) < len(pairs):
        print(f"⚠️ Пропущены пары другого рынка: {[p for p in pairs if p not in keep]}")
    if not keep:
        return f"Нет пар для рынка {market}."
    print(f"Обучение модели для рынка {market}: {len(keep)} пар")
    pairs, n_bars, step, horizon = keep, n_bars or TRAIN_BARS, step or TRAIN_STEP, horizon or QUANT_HORIZON
    frames, t0 = [], time.time()
    for pair in pairs:
        r1, e1 = _fetch_hist(pair, "1min", n_bars)
        r5, e5 = _fetch_hist(pair, "5min", n_bars)
        r15, e15 = _fetch_hist(pair, "15min", n_bars)
        if r1 is None or r5 is None or r15 is None:
            print(f"❌ {pair}: нет данных ({e1 or e5 or e15})")
            continue
        r1, r5, r15 = _closed_only(r1, 1), _closed_only(r5, 5), _closed_only(r15, 15)
        ds = build_dataset(pair, r1, r5, r15, step, horizon)
        print(f"{pair}: свечей M1={len(r1)}, M5={len(r5)}, M15={len(r15)} → примеров {len(ds)}  ({time.time() - t0:.0f} c)")
        if len(ds):
            frames.append(ds)
    if not frames:
        return "Нет данных для обучения."
    data = pd.concat(frames, ignore_index=True)
    print(f"Всего примеров: {len(data)}. Обучение и проверка...")
    return fit_and_report(data, horizon, save, market=market)


# ------------------------- LIVE-ПРОГНОЗ -------------------------------
def load_quant_model(market="REAL"):
    key = _qkey(market)
    try:
        with open(_model_path(market), "rb") as fh:
            obj = pickle.load(fh)
        if obj.get("horizon") not in (None, QUANT_HORIZON):
            print(f"⚠️ Модель {market} обучена на {obj.get('horizon')} мин, а QUANT_HORIZON={QUANT_HORIZON}: не загружена.")
            _QUANT[key] = None
            return False
        _QUANT[key] = obj
        r = obj.get("report", {})
        print(f"🧠 Квант-модель {market} загружена: {r.get('model')} | тест-точность {r.get('acc', 0) * 100:.1f}% (n={r.get('n_test')})")
        return True
    except Exception:
        _QUANT[key] = None
        return False


def _quant_p_up(raw1, raw5, raw15, market=None):
    q = _QUANT[_qkey(market or _QUANT_MARKET.get())]             # модель рынка анализируемой пары
    if q is None:
        return None
    try:
        f = _features(raw1, raw5, raw15)
        if f is None:
            return None
        return float(q["model"].predict_proba(np.array([[f[n] for n in q["features"]]]))[:, 1][0])
    except Exception as e:
        print("⚠️ quant error:", e)
        return None


load_quant_model("REAL")
load_quant_model("OTC")


# ------------------------- ПРОГНОЗ НА НЕСКОЛЬКО ЭКСПИРАЦИЙ -------------
QUANT_HORIZONS = [2, 3, 5, 7]      # экспирации, на которые обучаются модели; прогнозы пишутся в CSV (qp_1m, qp_2m, ...)
_QUANT_H = {}                      # {("otc"/"obj", экспирация): модель}


def train_quant_models_all(market="OTC", horizons=None, pairs=None, n_bars=None, step=None):
    """Одна выгрузка истории — модели сразу на все экспирации QUANT_HORIZONS (каждая со своим отчётом)."""
    horizons = sorted(horizons or QUANT_HORIZONS)
    market = str(market).upper()
    if pairs is None:
        if market == "OTC":
            base = globals().get("_PO_REAL_PAIRS") or TRAIN_PAIRS
            pairs = [p + " OTC" for p in base if (p + " OTC") in TV_MAP]
        else:
            pairs = TRAIN_PAIRS
    pairs = [p for p in pairs if str(p).endswith(" OTC") == (market == "OTC")]
    n_bars, step, H = n_bars or TRAIN_BARS, step or TRAIN_STEP, max(horizons)
    frames, t0 = [], time.time()
    for pair in pairs:
        r1, e1 = _fetch_hist(pair, "1min", n_bars)
        r5, e5 = _fetch_hist(pair, "5min", n_bars)
        r15, e15 = _fetch_hist(pair, "15min", n_bars)
        if r1 is None or r5 is None or r15 is None:
            print(f"❌ {pair}: нет данных ({e1 or e5 or e15})")
            continue
        r1, r5, r15 = _closed_only(r1, 1), _closed_only(r5, 5), _closed_only(r15, 15)
        ds = build_dataset(pair, r1, r5, r15, step, H)          # признаки один раз; непрерывность до самой длинной экспирации
        if not len(ds):
            continue
        cl = pd.Series(r1["close"].values, index=r1["dt_utc"].dt.tz_convert("UTC").dt.tz_localize(None).values)
        cl = cl[~cl.index.duplicated(keep="last")]
        c0 = cl.reindex(ds["dt"].values).values
        for h in horizons:
            ch = cl.reindex(ds["dt"].values + np.timedelta64(h, "m")).values
            ds[f"y{h}"] = np.where(ch > c0, 1.0, np.where(ch < c0, 0.0, np.nan))   # ничья — не в обучение
        frames.append(ds)
        print(f"{pair}: примеров {len(ds)}  ({time.time() - t0:.0f} c)")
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
        print(f"  {h} мин: точность {r['acc'] * 100:.1f}%  ДИ {r['ci'][0]:.1f}–{r['ci'][1]:.1f}%  "
              f"| калибровка: Brier {r.get('brier_raw', 0):.4f} → {r.get('brier_cal', 0):.4f}")
    return reps


def load_quant_models_all():
    for mk in ("REAL", "OTC"):
        for h in QUANT_HORIZONS:
            try:
                with open(_model_path(mk, h), "rb") as fh:
                    _QUANT_H[(_qkey(mk), h)] = pickle.load(fh)
            except Exception:
                pass
    if _QUANT_H:
        print("🧠 Модели по экспирациям:", ", ".join(f"{'OTC' if k == 'otc' else 'REAL'} {h}м" for k, h in sorted(_QUANT_H)))


def quant_p_all(features, pair):
    """Вероятность роста на каждую экспирацию по готовому вектору признаков: {1: 0.51, 2: 0.49, ...}."""
    key = _qkey("OTC" if str(pair).endswith(" OTC") else "REAL")
    out = {}
    for (k, h), q in _QUANT_H.items():
        if k == key and isinstance(features, dict):
            try:
                out[h] = float(q["model"].predict_proba(np.array([[features[n] for n in q["features"]]]))[:, 1][0])
            except Exception:
                pass
    return out


# Запись прогнозов на все экспирации в CSV (колонки qp_1m, qp_2m, ...): оборачиваем log_signal,
# не трогая обёртку Learning Engine (она подхватит эту функцию как свою базу при перезапуске своей ячейки).
_qm_cur = getattr(log_signal, "_learning_engine_base", log_signal)
_qm_base = getattr(_qm_cur, "_qmulti_base", _qm_cur)


def _log_signal_qmulti(pair, direction, probability, expiry_min, entry_price, indicators=None, ts=None):
    try:
        if isinstance(indicators, dict) and _QUANT_H:
            ps = quant_p_all(indicators.get("memory_features"), pair)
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
    df = _with_outcome(_read_log())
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
    "QUANT_MODEL": "Слабый сигнал: прогноз статистической модели (M1+M5+M15+сетапы)",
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
    return line


def _format_digest(rows):
    bc = rows[0]["bar_close"].strftime("%H:%M")
    n_strong = sum(1 for r in rows if (r.get("grade") or _grade(r["prob"])) in ("A", "B"))
    head = f"{'🔔' if n_strong else '🕐'} *Свеча {bc} UTC*"
    body = "\n".join(_digest_line(r) for r in rows)
    foot = ("⚡ Входить сразу (сигнал живёт ≈45 сек).\n"
            "A/B — подтверждённый сетап. C — слабый: прогноз модели, % = её уверенность (не вероятность выигрыша).")
    return f"{head}\n{body}\n\n{foot}"


print("✅ PATCH v8 загружен. Модели: реальный рынок —", "есть" if _QUANT["obj"] else "нет",
      "| OTC —", "есть" if _QUANT["otc"] else "нет",
      '(без модели C-сигналы идут по формуле). Обучить: train_quant_model(market="REAL") / ("OTC")')
