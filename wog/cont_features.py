"""ЧИСЛОВЫЕ ПРИЗНАКИ поверх голосов методов (22.12). Голоса и модель центра не меняются: признаки пока видит только экзамен
(wog/cont_exam.py). Считаются по свечам M1, старшие ТФ — только закрытые свечи.

1. Структура M1/M5/M15/M30: пробои вверх и вниз хранятся РАЗДЕЛЬНО (в center они вычитаются и могут дать ноль).
   Для каждой стороны: давность (1 — только что, 0 — давно или не было), сила (насколько закрылись за свингом, ATR),
   расстояние до пробитого уровня (ATR; плюс — цена ещё за уровнем) и «жив» — не было закрытия обратно за уровень.
   CHoCH — тот же пробой, но против прежней структуры: отдельно вверх и вниз.
2. Сила движения: наклон EMA20, ROC3, RSI, z-score, ранг за час, тело свечи — числом, а не порогом; давность импульса ≥ 2 ATR.
3. Статистика: волатильность к суточной и её кластеры, асимметрия, эксцесс, хвосты, автокорреляция (короткая, длинная,
   изменение, при высокой волатильности), сила возврата к среднему, устойчивость тренда, доля разворотов после экстремума.

Имя признака задаёт, что с ним делает зеркало цены: o_* меняет знак, *_up и *_dn меняются местами, e_* не меняется.
e_* — свойства рынка: сами по себе они не говорят BUY или SELL.
"""
import numpy as np
import pandas as pd

try:
    from wog import ai_center as _c, indicators as _ind
except ImportError:
    import ai_center as _c
    import indicators as _ind

TFS = {1: 3, 5: 2, 15: 2, 30: 2}      # таймфрейм → свеч справа для подтверждения свинга
FRESH = 10.0                          # давность: exp(−свечей ТФ / FRESH)
CAP = 10.0                            # расстояния и силы — не больше 10 ATR


def _clip(x, cap=CAP):
    return np.clip(x, -cap, cap)


def _since(ev):
    """Сколько строк прошло с последнего события (NaN — ещё не было) и номер строки события."""
    i = np.arange(len(ev))
    last = np.maximum.accumulate(np.where(ev, i, -1))
    return np.where(last >= 0, i - last, np.nan), last


def _fresh(age):
    return np.nan_to_num(np.exp(-age / FRESH))


def breaks(df, k):
    """Пробои свингов таймфрейма отдельно вверх и вниз: давность, сила, уровень, жив ли; CHoCH вверх и вниз."""
    S = _c.structure_table(df, k)
    a = _ind.atr(df).replace(0, np.nan)
    prev = S["struct"].shift(1)
    out = pd.DataFrame(index=df.index)
    for side, s, sw in (("up", 1, "sw_h"), ("dn", -1, "sw_l")):
        x, ref = s * df["close"], s * S[sw].shift(1)
        ev = ((x > ref) & ~(x.shift(1) > ref)).to_numpy()        # первое закрытие за последним свингом
        age, last = _since(ev)
        at = np.where(last >= 0, last, 0)
        lvl = np.where(last >= 0, ref.to_numpy()[at], np.nan)
        back = _since((x < lvl).to_numpy())[1]                   # последнее закрытие обратно за уровнем
        out["fresh_" + side] = _fresh(age)
        out["str_" + side] = np.where(last >= 0, _clip(((x - ref) / a).to_numpy()[at]), 0.0)
        out["lvl_" + side] = s * lvl
        out["live_" + side] = ((last >= 0) & (back < last)).astype(float)
        out["choch_" + side] = _fresh(_since(ev & (prev == -s).to_numpy())[0])
    return out


def _corr(x, y, w, need=None):
    return x.rolling(w, min_periods=need or w // 2).corr(y).replace([np.inf, -np.inf], np.nan)


def stats_features(m1, a):
    """Статистика приращений цены M1 (в ATR). Приращения через разрыв архива не считаются."""
    c = m1["close"]
    step = m1.index.to_series().diff() == pd.Timedelta(minutes=1)
    r = (c.diff() / a.shift(1)).where(step).clip(-CAP, CAP)
    r1, ab = r.shift(1), r.abs()
    sd60, sd1d = r.rolling(60, min_periods=30).std(), c.diff().where(step).rolling(1440, min_periods=240).std()
    raw60 = c.diff().where(step).rolling(60, min_periods=30).std()
    z = (c - c.rolling(20).mean()) / c.rolling(20).std().replace(0, np.nan)
    ac60, ac240 = _corr(r, r1, 60), _corr(r, r1, 240)
    hv = ab.shift(1) >= ab.shift(1).rolling(240, min_periods=60).median()   # прошлая минута была подвижной
    ext = ab.shift(1) >= 2 * sd60.shift(1)                       # прошлая минута — экстремум; развернулась ли эта
    rev = (np.sign(r) == -np.sign(r1)).astype(float).where(ext & (r != 0) & r.notna())
    v5 = (c.diff(5) / a.shift(5)).where(step).clip(-CAP, CAP)
    out = pd.DataFrame({
        "e_vol": np.log(raw60 / sd1d.replace(0, np.nan)),
        "e_vol_cluster": _corr(ab, ab.shift(1), 240),
        "e_kurt": r.rolling(240, min_periods=120).kurt(),
        "e_tail": (ab >= 3 * r.rolling(240, min_periods=120).std()).astype(float).rolling(240, min_periods=120).mean(),
        "e_ac60": ac60, "e_ac240": ac240, "e_ac_change": ac60 - ac240,
        "e_ac_stable": np.sign(ac60).rolling(240, min_periods=60).mean().abs(),
        "e_ac_highvol": _corr(r.where(hv), r1.where(hv), 240, 60),
        "e_mean_rev": -_corr(r, z.shift(1), 240),
        "e_trend_persist": v5.rolling(240, min_periods=120).var() / (5 * r.rolling(240, min_periods=120).var()),
        "e_p_reversal": (rev.fillna(0).rolling(1440, min_periods=240).sum() + 5) / (rev.notna().astype(float).rolling(1440, min_periods=240).sum() + 10),
        "o_skew": r.rolling(240, min_periods=120).skew(),
        "o_z20": z.clip(-5, 5), "o_r1": r}, index=m1.index)
    out["o_ac_next"] = out["e_ac60"] * out["o_r1"]                # что автокорреляция обещает следующей минуте
    out["o_mr_next"] = -out["e_mean_rev"] * out["o_z20"]          # что обещает возврат к среднему
    return out


def build(m1):
    """Все числовые признаки для свечей M1 (индекс — время, open/high/low/close). Только закрытые свечи."""
    m1 = m1[["open", "high", "low", "close"]].astype(float)
    a = _ind.atr(m1).replace(0, np.nan)
    A, c = a.to_numpy(), m1["close"].to_numpy()
    out = {}
    for tf, k in TFS.items():
        h = m1 if tf == 1 else _c._resample(m1, tf)
        J = np.arange(len(m1)) if tf == 1 else _c._last_closed(m1.index, h.index, tf)
        ok, Jc = J >= 0, np.where(J >= 0, J, 0)
        pick = lambda s: np.where(ok, np.asarray(s, float)[Jc], np.nan)
        B, ha = breaks(h, k), _ind.atr(h).replace(0, np.nan)
        for side, s in (("up", 1), ("dn", -1)):
            for col in ("fresh", "str", "live", "choch"):
                out[f"bos{tf}_{col}_{side}"] = pick(B[f"{col}_{side}"])
            out[f"bos{tf}_dist_{side}"] = _clip(s * (c - pick(B["lvl_" + side])) / A)
        e = _ind.ema(h["close"], 20)
        out[f"o_slope{tf}"] = pick(_clip((e - e.shift(3)) / ha))
        out[f"o_roc{tf}"] = pick(_clip((h["close"] - h["close"].shift(3)) / ha))
    body = (m1["close"] - m1["open"]).to_numpy() / a.shift(1).to_numpy()
    out["o_body"] = _clip(body)
    out["o_rsi"] = _ind.rsi(m1["close"]).to_numpy() / 50 - 1
    lo, hi = m1["low"].rolling(60).min().to_numpy(), m1["high"].rolling(60).max().to_numpy()
    out["o_rank60"] = (c - (lo + hi) / 2) / np.where(hi > lo, hi - lo, np.nan)
    for side, s in (("up", 1), ("dn", -1)):
        out[f"imp_fresh_{side}"] = _fresh(_since(np.nan_to_num(s * body) >= 2)[0])
    return pd.DataFrame(out, index=m1.index).join(stats_features(m1, a)).astype("float32")


def mirror(X):
    """Признаки зеркальной цены: рост ↔ падение."""
    M = X.copy()
    for col in X.columns:
        if col.startswith("o_"):
            M[col] = -X[col]
        elif col.endswith("_up"):
            M[col], M[col[:-3] + "_dn"] = X[col[:-3] + "_dn"], X[col]
    return M
