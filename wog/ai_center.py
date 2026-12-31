"""ЦЕНТР РЕШЕНИЙ AI Engine (16.12). Пакет wog_ai на Google Drive не меняется: признаки добавляются поверх
(wog/ai_fix.py → apply(center=True)), центр решений обучается в еженедельном исследовании и функцией ai_center_train().

1. Новые признаки (все — без заглядывания вперёд: только закрытые свечи, свинги — после подтверждения):
   • структура рынка M1/M5/M15: HH/LH, HL/LL, структура, BOS, CHoCH (M30 — уже в пакете);
   • зоны спроса и предложения (Supply & Demand) на M5 и M15: база из 1–3 узких свечей + уход импульсной свечой;
     зона живёт, пока цена не закрылась за её дальней границей и пока касаний не больше SD_MAX_TOUCH;
   • микропаттерны M1: Micro Pullback, Micro Breakout, Momentum Shift, Exhaustion (затухание).
2. Шесть аналитических модулей → оценка модуля от −1 (SELL) до +1 (BUY) = сумма голосов его методов / число методов:
   1 состояние рынка · 2 структура · 3 сила движения · 4 ликвидность, уровни, спрос/предложение · 5 свечи и микроцена ·
   6 статистика. Вероятность каждого модуля — его калиброванная оценка P(BUY) на исторических данных.
3. Центр решений (модуль 7): логистическая модель по оценкам модулей с учётом режима рынка и рынка (OTC/реальные) —
   так учитываются надёжность модуля в текущем режиме и дублирование модулей между собой; отдельно на 1/2/3 мин.
   Калибровка по парам: поправка к общей вероятности для каждой пары, сжатая к общей оценке (мало данных — мало поправки).
   Время делится на ОБУЧЕНИЕ (50%) → ПРОВЕРКА (25%: калибровка по парам, порог уверенности) → СЕЙФ (25%: экзамен).
   NO TRADE — полноценное решение: если ни на одной экспирации уверенность не дотягивает до порога, при котором
   на проверке и в сейфе выигрыш был выше безубыточности (нижняя граница 95%), центр отвечает NO TRADE.
"""
import math
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# ----------------------------- НАСТРОЙКИ ПРИЗНАКОВ --------------------------------------------------
SD_TF = (5, 15)            # таймфреймы зон спроса/предложения
SD_BASE_MAX = 3            # база — до 3 свечей
SD_BASE_BODY = 0.6         # тело свечи базы ≤ 0,6 ATR(ТФ)
SD_DEPART = 1.5            # свеча ухода из базы: тело ≥ 1,5 ATR(ТФ) и ≥ 50% диапазона
SD_MAX_TOUCH = 2           # после 2 касаний зона считается отработанной
SD_MAX_AGE = 300           # зона старше 300 свечей ТФ забывается
CAP = 20.0                 # расстояния в ATR(M1), не больше 20
MS_TF = {1: 3, 5: 2, 15: 2}   # структура: таймфрейм → свинг подтверждается k свечами справа
EXPIRIES = (1, 2, 3)
CENTER_SIGNED = ["ms1_struct", "ms5_struct", "ms15_struct", "ms15_bos", "ms15_choch", "sd5_side", "sd15_side",
                 "mc_pullback", "mc_breakout", "mc_mom_shift", "mc_exhaust"]
try:                                        # 18.12: выплаты и безубыток — один словарь на проект (wog/market.py)
    from wog import market as _mk
except ImportError:
    import market as _mk
BREAKEVEN = {0: _mk.BREAKEVEN["REAL"], 1: _mk.BREAKEVEN["OTC"]}   # реальные (выплата 85%) / OTC (92%)


try:                                        # 19.12: общие индикаторы и Уилсон (wog/indicators.py)
    from wog import indicators as _ind
except ImportError:
    import indicators as _ind
_atr = _ind.atr


def _resample(m1, tf):
    return m1.resample(f"{tf}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna(subset=["close"])


def _last_closed(m1_index, htf_index, tf):
    """Для каждой свечи M1 — номер последней свечи ТФ, закрытой к закрытию свечи M1 (−1 — ещё нет)."""
    close_htf = htf_index.values + np.timedelta64(tf, "m")
    return np.searchsorted(close_htf, m1_index.values + np.timedelta64(1, "m"), "right") - 1


# ----------------------------- СТРУКТУРА РЫНКА: HH/HL/LH/LL, BOS, CHoCH ---------------------------
def _swings(df, k):
    """Последний и предыдущий подтверждённые свинги (high/low); известны через k свечей после экстремума."""
    h, l = df["high"], df["low"]
    is_h = (h == h.rolling(2 * k + 1, center=True).max()) & (h > h.shift(1).rolling(k, min_periods=1).max())
    is_l = (l == l.rolling(2 * k + 1, center=True).min()) & (l < l.shift(1).rolling(k, min_periods=1).min())
    sh, sl = h.where(is_h).shift(k), l.where(is_l).shift(k)       # плато (равные соседние экстремумы) — один свинг
    last_h, last_l = sh.ffill(), sl.ffill()
    prev_h = sh.dropna().shift(1).reindex(df.index).ffill()
    prev_l = sl.dropna().shift(1).reindex(df.index).ffill()
    return last_h, last_l, prev_h, prev_l


def structure_table(df, k):
    """Структура на свечах таймфрейма df: hh (+1 HH, −1 LH), hl (+1 HL, −1 LL), struct (+1 HH+HL, −1 LH+LL),
    bos (+1/−1: пробой свинга закрытием за последние 3 свечи ТФ), choch (пробой против прежней структуры), свинги."""
    c = df["close"]
    lh, ll, ph, pl = _swings(df, k)
    hh, hl = np.sign(lh - ph), np.sign(ll - pl)
    struct = pd.Series(np.where((hh > 0) & (hl > 0), 1.0, np.where((hh < 0) & (hl < 0), -1.0, 0.0)), index=df.index)
    ref_h, ref_l = lh.shift(1), ll.shift(1)
    bos_up = ((c > ref_h) & ~(c.shift(1) > ref_h)).astype(float)      # событие: первое закрытие за последним свингом
    bos_dn = ((c < ref_l) & ~(c.shift(1) < ref_l)).astype(float)
    prev = struct.shift(3)
    choch = (((bos_up > 0) & (prev < 0)).astype(float) - ((bos_dn > 0) & (prev > 0)).astype(float)).rolling(3, min_periods=1).sum()
    bos = bos_up.rolling(3, min_periods=1).max() - bos_dn.rolling(3, min_periods=1).max()
    return pd.DataFrame({"hh": hh, "hl": hl, "struct": struct, "bos": bos, "choch": np.sign(choch), "sw_h": lh, "sw_l": ll},
                        index=df.index)


def structure_features(m1, htf, tf, a1, k):
    """Структура таймфрейма tf для каждой свечи M1 (только закрытые свечи ТФ); расстояния до свингов — в ATR(M1)."""
    p = f"ms{tf}_"
    cols = ["hh", "hl", "struct", "bos", "choch", "to_sw_h", "to_sw_l"]
    out = pd.DataFrame(np.nan, index=m1.index, columns=[p + c for c in cols])
    if htf is None or len(htf) < 2 * k + 3:
        return out
    S = structure_table(htf, k)
    J = np.arange(len(m1)) if tf == 1 else _last_closed(m1.index, htf.index, tf)    # M1: своя же свеча (уже закрыта)
    ok = J >= 0
    Jc = np.where(ok, J, 0)
    a = a1.values.astype(float)
    a = np.where(a > 0, a, np.nan)
    c1 = m1["close"].values.astype(float)
    for col in ("hh", "hl", "struct", "bos", "choch"):
        out[p + col] = np.where(ok, S[col].values[Jc], np.nan)
    out[p + "to_sw_h"] = np.where(ok, np.clip((S["sw_h"].values[Jc] - c1) / a, -CAP, CAP), np.nan)
    out[p + "to_sw_l"] = np.where(ok, np.clip((c1 - S["sw_l"].values[Jc]) / a, -CAP, CAP), np.nan)
    return out


# ----------------------------- ЗОНЫ СПРОСА И ПРЕДЛОЖЕНИЯ (SUPPLY & DEMAND) ------------------------
def sd_zone_table(df):
    """Для каждой свечи ТФ (после её закрытия) — ближайшая живая зона спроса ниже/внутри цены и предложения выше/внутри.
    Зона: база из 1–SD_BASE_MAX свечей с телом ≤ SD_BASE_BODY·ATR, затем уход свечой с телом ≥ SD_DEPART·ATR.
    Спрос: ближняя граница = верх тел базы, дальняя = минимум базы; предложение — зеркально.
    Зона снимается, когда цена закрылась за дальней границей, после SD_MAX_TOUCH касаний или через SD_MAX_AGE свечей."""
    o, h, l, c = (df[x].values.astype(float) for x in ("open", "high", "low", "close"))
    a = _atr(df).values
    n = len(c)
    cols = ["dem_px", "dem_far", "dem_str", "dem_touch", "sup_px", "sup_far", "sup_str", "sup_touch"]
    res = np.full((n, len(cols)), np.nan)
    zones = []                       # [вид(+1 спрос/−1 предложение), ближняя, дальняя, сила, касания, бар создания, цена вне зоны?]
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-12)
    for j in range(n):
        keep = []
        for z in zones:                                   # 1) обновить живые зоны свечой j
            kind, px, far, st, tch, born, away = z
            if kind > 0:
                if c[j] < far:
                    continue
                inside = l[j] <= px
            else:
                if c[j] > far:
                    continue
                inside = h[j] >= px
            if inside and away:
                tch += 1
            away = not inside
            if tch > SD_MAX_TOUCH or j - born > SD_MAX_AGE:
                continue
            keep.append([kind, px, far, st, tch, born, away])
        zones = keep
        aj = a[j - 1] if j > 0 else np.nan               # 2) новая зона: свеча j — уход из базы
        if j >= 2 and aj > 0 and body[j] >= SD_DEPART * aj and body[j] / rng[j] >= 0.5:
            b0 = j
            while b0 - 1 >= 0 and j - (b0 - 1) <= SD_BASE_MAX and body[b0 - 1] <= SD_BASE_BODY * aj:
                b0 -= 1
            if b0 < j:
                bo, bc, bh, bl = o[b0:j], c[b0:j], h[b0:j], l[b0:j]
                if c[j] > o[j] and c[j] > bh.max():       # уход вверх → зона спроса
                    zones.append([1, float(np.maximum(bo, bc).max()), float(bl.min()), float(body[j] / aj), 0, j, True])
                elif c[j] < o[j] and c[j] < bl.min():     # уход вниз → зона предложения
                    zones.append([-1, float(np.minimum(bo, bc).min()), float(bh.max()), float(body[j] / aj), 0, j, True])
        best_d = best_s = None                            # 3) ближайшие зоны к цене закрытия
        for z in zones:
            if z[0] > 0 and z[2] <= c[j] and (best_d is None or z[1] > best_d[1]):
                best_d = z
            if z[0] < 0 and z[2] >= c[j] and (best_s is None or z[1] < best_s[1]):
                best_s = z
        if best_d is not None:
            res[j, 0:4] = best_d[1], best_d[2], best_d[3], best_d[4]
        if best_s is not None:
            res[j, 4:8] = best_s[1], best_s[2], best_s[3], best_s[4]
    return pd.DataFrame(res, index=df.index, columns=cols)


def sd_features(m1, htf, tf, a1):
    """Зоны спроса/предложения ТФ для каждой свечи M1: расстояние до ближней границы в ATR(M1), сила, касания,
    sd{tf}_side: +1 — цена M1 в зоне спроса (минимум свечи дошёл до неё), −1 — в зоне предложения."""
    p = f"sd{tf}_"
    cols = ["dem", "sup", "dem_str", "sup_str", "dem_touch", "sup_touch", "side"]
    out = pd.DataFrame(np.nan, index=m1.index, columns=[p + x for x in cols])
    if htf is None or len(htf) < 20:
        return out
    Z = sd_zone_table(htf)
    J = _last_closed(m1.index, htf.index, tf)
    ok = J >= 0
    Jc = np.where(ok, J, 0)
    a = a1.values.astype(float)
    a = np.where(a > 0, a, np.nan)
    c1, h1, l1 = (m1[x].values.astype(float) for x in ("close", "high", "low"))
    g = lambda col: np.where(ok, Z[col].values[Jc], np.nan)
    dpx, dfar, spx, sfar = g("dem_px"), g("dem_far"), g("sup_px"), g("sup_far")
    out[p + "dem"] = np.clip(np.nan_to_num((c1 - dpx) / a, nan=CAP), -CAP, CAP)
    out[p + "sup"] = np.clip(np.nan_to_num((spx - c1) / a, nan=CAP), -CAP, CAP)
    out[p + "dem_str"], out[p + "sup_str"] = np.nan_to_num(g("dem_str")), np.nan_to_num(g("sup_str"))
    out[p + "dem_touch"], out[p + "sup_touch"] = g("dem_touch"), g("sup_touch")
    in_d = (l1 <= dpx) & (c1 >= dfar)
    in_s = (h1 >= spx) & (c1 <= sfar)
    out[p + "side"] = np.where(in_d & ~in_s, 1.0, np.where(in_s & ~in_d, -1.0, 0.0))
    out.loc[~ok, p + "side"] = np.nan
    return out


# ----------------------------- МИКРОПАТТЕРНЫ M1 ----------------------------------------------------
def micro_features(m1, a1, F):
    """Micro Pullback, Micro Breakout, Momentum Shift, Exhaustion: +1 BUY, −1 SELL, 0 — нет."""
    o, h, l, c = m1["open"], m1["high"], m1["low"], m1["close"]
    A = a1.replace(0, np.nan)
    up, dn = c > o, c < o
    t1, t5 = np.sign(F["sl_ema20"]), np.sign(F["m5_sl_ema20"]) if "m5_sl_ema20" in F else np.sign(F["sl_ema20"])
    trend = pd.Series(np.where((t1 > 0) & (t5 > 0), 1, np.where((t1 < 0) & (t5 < 0), -1, 0)), index=m1.index)
    cnt_dn = dn.shift(1).astype(float).rolling(3, min_periods=1).sum()          # откат 1–3 свечи перед текущей
    cnt_up = up.shift(1).astype(float).rolling(3, min_periods=1).sum()
    depth_up = (h.rolling(6).max().shift(1) - l.rolling(3).min()) / A          # глубина отката в ATR
    depth_dn = (h.rolling(3).max() - l.rolling(6).min().shift(1)) / A
    mpb = np.where((trend > 0) & (cnt_dn >= 1) & (depth_up <= 2.0) & up & (c > h.shift(1)), 1.0,
                   np.where((trend < 0) & (cnt_up >= 1) & (depth_dn <= 2.0) & dn & (c < l.shift(1)), -1.0, 0.0))
    hi10, lo10 = h.rolling(10).max().shift(1), l.rolling(10).min().shift(1)
    tight = (hi10 - lo10) / A <= 3.0                                             # узкий диапазон 10 свечей
    mbo = np.where(tight & up & (c > hi10), 1.0, np.where(tight & dn & (c < lo10), -1.0, 0.0))
    r3 = (c - c.shift(3)) / A
    msh = np.where((r3 >= 0.8) & (r3.shift(3) <= -0.8), 1.0, np.where((r3 <= -0.8) & (r3.shift(3) >= 0.8), -1.0, 0.0))
    fn = F["fade_n"] if "fade_n" in F else pd.Series(0.0, index=m1.index)
    exh = np.where(fn >= 2, -1.0, np.where(fn <= -2, 1.0, 0.0))                 # 3+ свечи подряд с уменьшающимся телом → против них
    return pd.DataFrame({"mc_pullback": mpb, "mc_breakout": mbo, "mc_mom_shift": msh, "mc_exhaust": exh}, index=m1.index)


# ----------------------------- FORCED: ПЕРЕВЕС ИНДИКАТОРОВ (как _lean_direction бота) -------------------------
# 17.12: тот же расчёт, что у сетапа FORCED (c06 _lean_direction + фильтр тренда c10), по закрытым свечам каждого ТФ:
# s = 2·тренд M15 + тренд M5 + тренд M1 + 2·тренд M30 ± EMA9/EMA21 ± цена/EMA21 ± цвет свечи ± RSI/50,
# RSI ≥ 75 → −3, ≤ 25 → +3; s = 0 → по цвету свечи. forced_ok — проходит фильтр тренда (M5 и M15 не против, один «за»).
_ema = _ind.ema


def _rsi14(c):
    return _ind.rsi(c, 14)


def _trend_bot(df):
    """Тренд как _htf_trend бота: +1 / −1 / 0 по EMA9/21/50, цене и наклону EMA21 за 5 свечей (в ATR); < 60 свечей — 0."""
    c = df["close"]
    e9, e21, e50 = _ema(c, 9), _ema(c, 21), _ema(c, 50)
    slope = (e21 - e21.shift(5)) / _atr(df).clip(lower=1e-12)
    up = (e9 > e21) & (e21 > e50) & (c > e21) & (slope > 0.15)
    dn = (e9 < e21) & (e21 < e50) & (c < e21) & (slope < -0.15)
    t = np.where(up, 1.0, np.where(dn, -1.0, 0.0))
    t[:59] = 0.0
    return t


def forced_features(m1, m5, m15):
    """forced_lean (знак — направление FORCED, модуль — сила перевеса) и forced_ok для каждой свечи M1."""
    out = pd.DataFrame({"forced_lean": np.nan, "forced_ok": np.nan}, index=m1.index)
    if len(m1) < 60:
        return out
    c, o = m1["close"], m1["open"]
    t1 = _trend_bot(m1)
    th = {}
    m30 = None
    if m15 is not None and len(m15) >= 2:
        g = m15.resample("30min", label="left", closed="left")
        m30 = g.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        m30 = m30[g["close"].count() == 2].dropna(subset=["close"])                # только полные получасы (две M15)
    for tf, htf in ((5, m5), (15, m15), (30, m30)):
        if htf is None or len(htf) < 60:
            th[tf] = np.zeros(len(m1))
            continue
        J = _last_closed(m1.index, htf.index, tf)
        tv = _trend_bot(htf)
        th[tf] = np.where(J >= 0, tv[np.clip(J, 0, None)], 0.0)
    e9, e21, rsi = _ema(c, 9), _ema(c, 21), _rsi14(c)
    pm = lambda cond: np.where(cond, 1.0, -1.0)
    s = 2 * th[15] + th[5] + t1 + 2 * th[30] + pm(e9 > e21) + pm(c > e21) + pm(c > o) + pm(rsi > 50)
    s = s - 3 * (rsi >= 75).to_numpy() + 3 * (rsi <= 25).to_numpy()
    s = np.where(s == 0, pm(c >= o), s)
    sg = np.sign(s)
    ok = (th[15] != -sg) & (th[5] != -sg) & ((th[15] == sg) | (th[5] == sg))
    out["forced_lean"] = s.astype(float)
    out["forced_ok"] = ok.astype(float)
    return out


def center_features(m1, m5, m15, F, a1):
    """Все новые признаки для свечей M1 (m1 — индекс по времени, колонки open/high/low/close)."""
    parts = []
    for tf, k in MS_TF.items():
        htf = m1 if tf == 1 else (m5 if tf == 5 else m15)
        parts.append(structure_features(m1, htf, tf, a1, k))
    for tf in SD_TF:
        parts.append(sd_features(m1, m5 if tf == 5 else m15, tf, a1))
    parts.append(micro_features(m1, a1, F))
    parts.append(forced_features(m1, m5, m15))                  # 17.12: перевес FORCED
    return pd.concat(parts, axis=1)


def patch_features():
    """Добавить новые признаки в build_features пакета (живой анализ и исследование). Повторный вызов безопасен.
    Вызывается из wog/ai_fix.apply(center=True) до обёртки исследования (_gapfix)."""
    from wog_ai import feature_engineering as fe, research as rs, technical as ta
    if not getattr(fe.build_features, "_center", False):
        base = fe.build_features

        def build_features(m1, m5=None, m15=None, levels=True, level_rows=None, m30=None):
            F = base(m1, m5, m15, levels=levels, level_rows=level_rows, m30=m30)
            m1o = fe._ohlc(m1)
            m5o = fe._ohlc(m5) if m5 is not None else _resample(m1o, 5)
            m15o = fe._ohlc(m15) if m15 is not None else _resample(m1o, 15)
            m1o = m1o.reindex(F.index)
            X = center_features(m1o, m5o, m15o, F, ta.atr(m1o))
            return F.join(X)

        build_features.__dict__.update(base.__dict__)          # сохранить метки других дополнений (_mtfq)
        build_features._center = True
        fe.build_features = build_features
    if not getattr(rs.build_features, "_gapfix", False):
        rs.build_features = fe.build_features
    for col in CENTER_SIGNED:                                   # новые признаки — и в гипотезы исследования
        if col not in rs.SIGNED:
            rs.SIGNED.append(col)


# ----------------------------- ШЕСТЬ АНАЛИТИЧЕСКИХ МОДУЛЕЙ ---------------------------------------
def _c(G, name):
    return G[name].to_numpy(dtype=float) if name in G else np.full(len(G), np.nan)


def _sg(x):
    return np.nan_to_num(np.sign(x))


def _thr(x, k):
    return np.where(np.abs(np.nan_to_num(x)) >= k, np.sign(np.nan_to_num(x)), 0.0)


def _flag(G, up, dn):
    return _sg(np.nan_to_num(_c(G, up)) - np.nan_to_num(_c(G, dn)))


def _reg(G, name):
    return (G["mregime"].astype(object).to_numpy() == name) if "mregime" in G else np.zeros(len(G), bool)


def _overbought(G):
    """17.12: одна «перекупленность/перепроданность» вместо трёх совпадающих методов: RSI ≥ 70 / ≤ 30, стохастик ≥ 85 / ≤ 15,
    %b Боллинджера ≥ 0,95 / ≤ 0,05 — голос против края, если согласны хотя бы 2 из 3. В пакете rsi14, stoch_k и bb_pos
    уже центрированы (RSI − 50, K − 50, %b − 0,5)."""
    s = _thr(_c(G, "rsi14"), 20) + _thr(_c(G, "stoch_k"), 35) + _thr(_c(G, "bb_pos"), 0.45)
    return np.where(s >= 2, -1.0, np.where(s <= -2, 1.0, 0.0))


def _bos_cont(G, bos, choch):
    """17.12: BOS только как продолжение — если на той же свече нет CHoCH (CHoCH — частный случай BOS, считался дважды)."""
    return np.where(np.nan_to_num(_c(G, choch)) != 0, 0.0, _sg(_c(G, bos)))


def _acorr(G):
    ac, b = _c(G, "ac1_60"), _sg(_c(G, "body"))
    return np.where(ac <= -0.2, -b, np.where(ac >= 0.2, b, 0.0))


# Модуль → методы. Метод: функция(таблица признаков) → массив голосов (+1 BUY, −1 SELL, 0 — воздерживается).
# 17.12: исправлен масштаб (rsi14, stoch_k, bb_pos, pct_rank60 центрированы) и убраны дубли методов (совпадали на 96–98%).
# Новый метод — одна строка; модуль = сумма голосов / число методов (от −1 до +1).
MODULES = {
    "state": ("Состояние рынка", {
        "направление режима": lambda G: _sg(_c(G, "mr_dir")),
        "боковик: против края": lambda G: np.where(_reg(G, "SIDEWAYS"), -_thr(_c(G, "bb_pos"), 0.45), 0.0),
    }),
    "structure": ("Структура рынка", {
        "структура M1 (HH/HL)": lambda G: _sg(_c(G, "ms1_struct")),
        "структура M5": lambda G: _sg(_c(G, "ms5_struct")),
        "структура M15": lambda G: _sg(_c(G, "ms15_struct")),
        "структура M30": lambda G: _sg(_c(G, "m30_struct")),
        "BOS M15 (продолжение)": lambda G: _bos_cont(G, "ms15_bos", "ms15_choch"),
        "BOS M30 (продолжение)": lambda G: _bos_cont(G, "m30_bos", "m30_choch"),
        "CHoCH M1": lambda G: _sg(_c(G, "ms1_choch")),
        "CHoCH M15": lambda G: _sg(_c(G, "ms15_choch")),
        "CHoCH M30": lambda G: _sg(_c(G, "m30_choch")),
    }),
    "momentum": ("Сила движения", {
        "тренд M1": lambda G: _sg(_c(G, "sl_ema20")),
        "тренд M5": lambda G: _sg(_c(G, "m5_sl_ema20")),
        "тренд M15": lambda G: _sg(_c(G, "m15_sl_ema20")),
        "тренд M30": lambda G: _sg(_c(G, "m30_sl_ema20")),
        "импульс M1 (ROC3)": lambda G: _thr(_c(G, "roc3"), 1.0),
        "импульс M5": lambda G: _thr(_c(G, "q5_roc3"), 1.0),
        "импульс M30": lambda G: _thr(_c(G, "q30_roc3"), 1.0),
        "MACD": lambda G: _sg(_c(G, "macd_hist")),
        "DI": lambda G: _sg(_c(G, "di_diff")),
        "RSI 60–70 / 30–40": lambda G: np.where(np.abs(np.nan_to_num(_c(G, "rsi14"))) < 20, _thr(_c(G, "rsi14"), 10), 0.0),
        "перевес FORCED": lambda G: _sg(_c(G, "forced_lean")),      # 17.12: сетап FORCED как метод центра
        "сильная свеча 1–2 ATR": lambda G: np.where(np.abs(np.nan_to_num(_c(G, "impulse_size"))) < 2, _thr(_c(G, "impulse_size"), 1.0), 0.0),
    }),
    "liquidity": ("Ликвидность, уровни, спрос/предложение", {
        "снятие ликвидности": lambda G: _flag(G, "sweep_l", "sweep_h"),
        "ложный пробой": lambda G: _flag(G, "false_bo_dn", "false_bo_up"),
        "FVG": lambda G: _flag(G, "fvg_up5", "fvg_dn5"),
        "уровень M30 (поддержка/сопротивление)": lambda G: _thr(_c(G, "m30_lv_side"), 0.5),
        "микроуровень M1": lambda G: _thr(_c(G, "m1_lv_side"), 0.5),
        "зона спроса/предложения M5": lambda G: _sg(_c(G, "sd5_side")),
        "зона спроса/предложения M15": lambda G: _sg(_c(G, "sd15_side")),
    }),
    "candles": ("Свечи и микроцена", {
        "цвет свечи (без поглощения)": lambda G: np.where(np.nan_to_num(_c(G, "engulf")) != 0, 0.0, _sg(_c(G, "body"))),
        "пин-бар (отвержение тенью)": lambda G: _flag(G, "pin_bull", "pin_bear"),
        "поглощение": lambda G: _sg(_c(G, "engulf")),
        "против импульсной свечи ≥ 2 ATR": lambda G: -_thr(_c(G, "impulse_size"), 2.0),
        "Micro BOS": lambda G: _flag(G, "bos_up5", "bos_dn5"),
        "Micro Pullback": lambda G: _sg(_c(G, "mc_pullback")),
        "Micro Breakout": lambda G: _sg(_c(G, "mc_breakout")),
        "Momentum Shift": lambda G: _sg(_c(G, "mc_mom_shift")),
        "Exhaustion (затухание)": lambda G: _sg(_c(G, "mc_exhaust")),
    }),
    "stats": ("Статистика", {
        "z-score откат": lambda G: -_thr(_c(G, "z_close20"), 2.0),
        "против аномальной свечи": lambda G: -_thr(_c(G, "rz1"), 4.0),
        "автокорреляция": _acorr,
        "ранг цены за час": lambda G: -_thr(_c(G, "pct_rank60"), 0.45),
        "расширение волатильности": lambda G: np.where(_c(G, "vol_exp") >= 2.0, _sg(_c(G, "roc3")), 0.0),
        "перекупленность: откат (RSI/стохастик/Боллинджер, 2 из 3)": _overbought,
    }),
}
MOD_KEYS = list(MODULES)


# 18.12: перевёрнутые методы — по журналу сигналов бота сигнал чаще выигрывал, когда метод голосовал ПРОТИВ.
# INVERT_METHODS — КАНДИДАТЫ на переворот. В бой переворот идёт только после экзамена: при обучении центр учится
# дважды — с переворотом и без — и переворот остаётся, только если с ним в сейфе допущено больше (или с тем же
# числом — нижние границы выше безубытка в сумме больше). Иначе модель учится на исходных голосах.
# ACTIVE_INVERT — с каким списком работает загруженная модель (load_model ставит его из model["invert"]):
# им считаются голоса везде в центре — оценки модулей, решения, журнал голосов.
# После изменения списка кандидатов центр переобучается сам (c14: model["invert_candidate"] не совпал).
# «BOS M15» и «ускорение» из отчёта в центре больше нет: 17.12 убраны как дубли («BOS M15 (продолжение)», «импульс M1»).
INVERT_METHODS = {("structure", "CHoCH M30"), ("momentum", "импульс M5"), ("momentum", "тренд M1"),
                  ("structure", "структура M15"), ("liquidity", "FVG"), ("momentum", "DI"), ("state", "направление режима")}


ACTIVE_INVERT = set()


def module_votes(G, invert=None):
    """Голоса всех методов: {модуль: {метод: массив голосов}} для таблицы признаков G (одна строка — живой анализ).
    Методы из invert (по умолчанию ACTIVE_INVERT — список загруженной модели) — с обратным знаком."""
    invert = ACTIVE_INVERT if invert is None else invert
    out = {}
    for mk, (_, methods) in MODULES.items():
        out[mk] = {}
        for name, fn in methods.items():
            try:
                v = np.asarray(fn(G), float)
            except Exception:
                v = np.zeros(len(G))
            v = np.nan_to_num(v)
            out[mk][name] = -v if (mk, name) in invert else v
    return out


def invert_signature(inv=None):
    """Список перевёрнутых методов строками; по умолчанию — тот, с которым работает модель (ACTIVE_INVERT)."""
    return sorted(f"{mk}: {n}" for mk, n in (ACTIVE_INVERT if inv is None else inv))


def candidate_signature():
    """Кандидаты на переворот (INVERT_METHODS) строками."""
    return invert_signature(INVERT_METHODS)


def _invert_from_signature(sig):
    out = set()
    for x in sig or []:
        mk, _, name = str(x).partition(": ")
        out.add((mk, name))
    return out


def module_scores(G, votes=None):
    """Оценки модулей: mod_<модуль> = сумма голосов / число методов (от −1 до +1)."""
    votes = votes or module_votes(G)
    return pd.DataFrame({f"mod_{mk}": np.sum(list(v.values()), axis=0) / len(v) for mk, v in votes.items()}, index=G.index)


# ----------------------------- ЦЕНТР РЕШЕНИЙ: ДАННЫЕ, ОБУЧЕНИЕ, ЭКЗАМЕН -----------------------------
SPLIT = (0.50, 0.75)           # ОБУЧЕНИЕ | ПРОВЕРКА | СЕЙФ — по времени, отдельно для OTC и реальных пар
PURGE_MIN = 10                 # пауза между частями (исходы на 1–3 мин не перекрываются)
C_GRID = (0.003, 0.03, 0.3, 3.0)
PAIR_K_GRID = (50.0, 300.0, 2000.0, 1e12)   # сила сжатия поправки пары к общей оценке (1e12 — без поправки)
CONF_Q = (0.50, 0.70, 0.80, 0.90, 0.95, 0.98)   # кандидаты порога уверенности (квантили на ПРОВЕРКЕ)
MIN_N_THR, MIN_N_VAULT = 100, 50
COOLDOWN = 3                   # подряд идущие решения по паре в одну сторону — одна сделка (как в исследовании)
MODEL_FILE = "center_model.pkl"


def asset_key(pair):
    """«AUD/CAD OTC» → «AUDCAD_otc», «EUR/USD» → «EURUSD» — как имена файлов архива свечей."""
    p = str(pair).replace("/", "").strip()
    return p[:-4].strip() + "_otc" if p.endswith(" OTC") else p


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


_wilson_lo = _ind.wilson_lo


def design(S, regime, otc, regimes):
    """Признаки центра: оценки модулей, они же × режим рынка (надёжность модуля в режиме), × OTC, флаг OTC."""
    S = np.asarray(S, float)
    otc = np.asarray(otc, float).reshape(-1, 1)
    reg = np.asarray(regime, dtype=object)
    parts = [S]
    for r in regimes:
        parts.append(S * (reg == r).reshape(-1, 1))
    parts += [S * otc, otc]
    return np.nan_to_num(np.hstack(parts))


CENTER_MIN_ROWS = 1000         # 18.12: пары с историей короче — не в обучении (было 1500: из OTC попадали 2 пары)


def build_center_data(candles_dir, log=print, min_rows=None, votes=False):
    """Таблица для обучения: по каждой паре архива — оценки модулей, режим, исходы на 1/2/3 мин (вход по открытию следующей
    свечи, ≈ вход бота через секунды). Признаки — тем же build_features, что у исследования (без разрывов, последние N дней).
    votes=True — ещё и исходные голоса методов, колонки "vote_<модуль>: <метод>" (для signal_methods)."""
    import glob
    from wog_ai import research as rs
    from wog_ai.ai_engine import stitch
    from wog_ai.feature_engineering import make_labels
    frames = []
    min_rows = CENTER_MIN_ROWS if min_rows is None else min_rows
    for f in sorted(glob.glob(os.path.join(candles_dir, "*_60.csv"))):
        c = pd.read_csv(f, parse_dates=["datetime"], date_format="ISO8601").drop_duplicates("datetime", keep="last").set_index("datetime").sort_index()
        c = c[["open", "high", "low", "close"]].astype(float)
        if len(c) < min_rows:
            continue
        c, _ = stitch(c)
        F = rs.build_features(c, levels=False).iloc[300:]
        if F.empty:
            continue
        Y = make_labels(c, horizons=list(EXPIRIES), entry="next_open").reindex(F.index)
        V = module_votes(F, invert=set())                         # 18.12: исходные голоса и голоса с переворотом —
        S = module_scores(F, V)                                    # для экзамена переворота (одно построение признаков)
        out = S.astype("float32")
        if INVERT_METHODS:
            Vi = {mk: {n: (-v if (mk, n) in INVERT_METHODS else v) for n, v in vv.items()} for mk, vv in V.items()}
            Si = module_scores(F, Vi).astype("float32")
            for c in Si.columns:
                out["inv_" + c] = Si[c].values
        if votes:
            for mk, vv in V.items():
                for n, v in vv.items():
                    out[f"vote_{mk}: {n}"] = np.asarray(v).astype("int8")
        out["mregime"] = F["mregime"].values
        for h in EXPIRIES:
            out[f"y{h}"] = Y[f"y{h}"].values.astype("float32")
        for col in FORCED_RAW:                                       # 17.12: для фильтра FORCED
            out[col] = (F[col].to_numpy(dtype="float32") if col in F else np.float32(np.nan))
        out["t"] = F.index
        out["asset"] = os.path.basename(f)[:-7]
        out["otc"] = int(f.endswith("_otc_60.csv"))
        frames.append(out.reset_index(drop=True))
        del F, Y, S, V
    if not frames:
        raise RuntimeError("В архиве нет пар с достаточной историей")
    D = pd.concat(frames, ignore_index=True).sort_values(["asset", "t"]).reset_index(drop=True)
    log(f"Центр решений — данные: {D.asset.nunique()} инструментов, {len(D)} свечей, {D.t.min():%d.%m %H:%M} — {D.t.max():%d.%m %H:%M}")
    return D


def split_parts(D):
    """0 — ОБУЧЕНИЕ, 1 — ПРОВЕРКА, 2 — СЕЙФ, −1 — пауза; отдельно для OTC и реальных пар (у них разная история)."""
    seg = np.full(len(D), -1, np.int8)
    bounds = {}
    for m in (0, 1):
        mm = D.otc.values == m
        if not mm.any():
            continue
        t = D.t.values[mm].astype("datetime64[ns]")
        t0, t1 = np.quantile(t.astype("int64"), SPLIT)
        b1, b2 = np.datetime64(int(t0), "ns"), np.datetime64(int(t1), "ns")
        pg = np.timedelta64(PURGE_MIN, "m")
        s = np.where(t < b1 - pg, 0, np.where((t >= b1) & (t < b2 - pg), 1, np.where(t >= b2, 2, -1)))
        seg[mm] = s
        bounds[m] = (pd.Timestamp(t.min()), pd.Timestamp(b1), pd.Timestamp(b2), pd.Timestamp(t.max()))
    return seg, bounds


def thin(asset, t, d, sel):
    """Оставить первое решение из серии подряд по паре в одну сторону (в пределах COOLDOWN минут)."""
    idx = np.nonzero(sel)[0]
    keep = np.zeros(len(sel), bool)
    last = {}
    for i in idx:
        k = (asset[i], d[i])
        if k in last and (t[i] - last[k]) <= np.timedelta64(COOLDOWN, "m"):
            last[k] = t[i]
            continue
        last[k] = t[i]
        keep[i] = True
    return keep


def _fit_lr(X, y, C):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=2000)
    m.fit(X, y)
    return m.coef_[0].astype(float), float(m.intercept_[0])


def _logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _fit_pair(z, y, K, iters=25):
    """Поправка пары: p = σ(b + a·z), штраф K·((a−1)² + b²)/2 тянет к общей оценке (a=1, b=0)."""
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = _sig(b + a * z)
        g_a = np.sum((p - y) * z) + K * (a - 1)
        g_b = np.sum(p - y) + K * b
        w = p * (1 - p)
        H = np.array([[np.sum(w * z * z) + K, np.sum(w * z)], [np.sum(w * z), np.sum(w) + K]])
        try:
            da, db = np.linalg.solve(H, [g_a, g_b])
        except np.linalg.LinAlgError:
            break
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-7:
            break
    return float(a), float(b)


def _pair_apply(z, assets, pc):
    a = np.array([pc.get(x, (1.0, 0.0))[0] for x in assets])
    b = np.array([pc.get(x, (1.0, 0.0))[1] for x in assets])
    return _sig(b + a * z)


def train(D, out_dir, log=print, invert=None, save=True, extra_head=()):
    """Обучение центра решений и экзамен в сейфе. Модель и отчёт — в <out_dir>/research/ (save=False — без записи).
    invert — с каким списком перевёрнутых методов посчитаны оценки модулей в D (пишется в модель)."""
    from wog_ai.market_regime import MARKET_REGIMES
    t_start = time.time()
    rdir = os.path.join(out_dir, "research")
    os.makedirs(rdir, exist_ok=True)
    seg, bounds = split_parts(D)
    S = D[[f"mod_{k}" for k in MOD_KEYS]].to_numpy(float)
    X = design(S, D.mregime.values, D.otc.values, MARKET_REGIMES)
    Xr_ = design(-S, D.mregime.values, D.otc.values, MARKET_REGIMES)   # 19.12: зеркало
    assets, tt, otc = D.asset.values, D.t.values.astype("datetime64[ns]"), D.otc.values
    model = {"version": 1, "trained_at": datetime.now(timezone.utc).isoformat(), "regimes": list(MARKET_REGIMES),
             "modules": MOD_KEYS, "bounds": {m: [str(x) for x in b] for m, b in bounds.items()},
             "w": {}, "pair": {}, "mod": {}, "thr": {}, "approved": {}, "exam": {}, "calib": {},
             "invert": invert_signature(set() if invert is None else invert),   # 18.12: с каким переворотом обучена
             "invert_candidate": candidate_signature(), "sym": SYMMETRIC}
    rep = []
    for h in EXPIRIES:
        y = D[f"y{h}"].to_numpy(float)
        ok = ~np.isnan(y)
        tr, va, vt = ok & (seg == 0), ok & (seg == 1), ok & (seg == 2)
        if tr.sum() < 1000 or va.sum() < 500:
            log(f"{h} мин: мало данных для обучения")
            continue
        best = None                                         # 1) общая модель: сила регуляризации — по ПРОВЕРКЕ
        for C in C_GRID:
            w, b0 = _fit_lr(*mirror_xy(X[tr], y[tr], Xr_[tr]), C)
            ll = _logloss(_sig(X[va] @ w + b0), y[va])
            if best is None or ll < best[0]:
                best = (ll, C, w, b0)
        _, C, w, b0 = best
        model["w"][h] = (w.tolist(), b0, C)
        mod = {}                                            # 2) вероятность каждого модуля отдельно
        for i, mk in enumerate(MOD_KEYS):
            Xm = np.column_stack([S[:, i], S[:, i] * otc])
            mw, mb = _fit_lr(np.nan_to_num(Xm[tr]), y[tr], 1.0)
            mod[mk] = (mw.tolist(), mb)
        model["mod"][h] = mod
        z = X @ w + b0                                      # 3) калибровка по парам: сила сжатия — по двум половинам ПРОВЕРКИ
        vi = np.nonzero(va)[0]
        half = vi[np.argsort(tt[vi], kind="stable")]
        h1, h2 = half[: len(half) // 2], half[len(half) // 2:]
        kll = {}
        for K in PAIR_K_GRID:
            pc = {}
            for a_ in np.unique(assets[h1]):
                m = h1[assets[h1] == a_]
                pc[a_] = _fit_pair(*mirror_z(z[m], y[m]), K)
            kll[K] = _logloss(_pair_apply(z[h2], assets[h2], pc), y[h2])
        K = min(kll, key=kll.get)
        pc = {}
        if K < 1e11:
            for a_ in np.unique(assets[vi]):
                m = vi[assets[vi] == a_]
                pc[a_] = _fit_pair(*mirror_z(z[m], y[m]), K)
        model["pair"][h] = {"K": K, "cal": pc}
        p = _pair_apply(z, assets, pc)
        d = np.where(p >= 0.5, 1, -1)
        conf = np.abs(p - 0.5)
        hit = (y == 1) == (d > 0)
        line = [f"### {h} мин — регуляризация C={C}, сжатие поправки пары K={'нет поправки' if K > 1e11 else int(K)}"]
        ll_v = _logloss(p[vt], y[vt]) if vt.any() else float("nan")
        ll_g = _logloss(_sig(z[vt]), y[vt]) if vt.any() else float("nan")
        line.append(f"СЕЙФ: логлосс центра {ll_v:.5f} (без поправки пар {ll_g:.5f}; монетка {math.log(2):.5f})")
        for m in (0, 1):                                    # 4) порог уверенности — по ПРОВЕРКЕ, экзамен — в СЕЙФЕ
            mm = otc == m
            if not (mm & va).any():
                continue
            be = BREAKEVEN[m]
            name = "OTC" if m else "реальные"
            qs = np.quantile(conf[mm & va], CONF_Q)
            cand = None
            for q, thr in zip(CONF_Q, qs):
                sel = thin(assets, tt, d, mm & va & (conf >= thr))
                n = int(sel.sum())
                if n < MIN_N_THR:
                    continue
                lo = _wilson_lo(int(hit[sel].sum()), n)
                if lo > be and (cand is None or lo > cand[2]):
                    cand = (float(thr), q, lo, hit[sel].mean(), n)
            vt_all = thin(assets, tt, d, mm & vt)
            line.append(f"{name}: все решения в сейфе {hit[vt_all].mean() * 100:.1f}% (n {int(vt_all.sum())}), безубыток {be * 100:.1f}%")
            if cand is None:
                model["thr"][(m, h)], model["approved"][(m, h)] = None, False
                line.append("  порог: на ПРОВЕРКЕ ни при одной уверенности нижняя граница не выше безубытка → NO TRADE")
                continue
            thr, q, lo_v, acc_v, n_v = cand
            sel = thin(assets, tt, d, mm & vt & (conf >= thr))
            n2 = int(sel.sum())
            acc2 = hit[sel].mean() if n2 else float("nan")
            lo2 = _wilson_lo(int(hit[sel].sum()), n2)
            ok_v = n2 >= MIN_N_VAULT and lo2 > be
            model["thr"][(m, h)], model["approved"][(m, h)] = thr, bool(ok_v)
            model["exam"][(m, h)] = {"valid": (acc_v, n_v, lo_v), "vault": (acc2, n2, lo2)}
            line.append(f"  порог уверенности {thr * 100 + 50:.1f}% (верхние {round((1 - q) * 100)}%): ПРОВЕРКА {acc_v * 100:.1f}% "
                        f"(n {n_v}, нижн. {lo_v * 100:.1f}%) → СЕЙФ {acc2 * 100:.1f}% (n {n2}, нижн. {lo2 * 100:.1f}%) → "
                        + ("✅ первая сдача" if ok_v else "❌ не подтвердилось — NO TRADE"))
        bins = np.array([0, 0.45, 0.48, 0.5, 0.52, 0.55, 1.0])   # 5) калибровка в сейфе: обещанная вероятность против факта
        cal = []
        for lo_b, hi_b in zip(bins[:-1], bins[1:]):
            m = vt & (p >= lo_b) & (p < hi_b)
            if m.sum() >= 50:
                cal.append((f"{lo_b * 100:.0f}–{hi_b * 100:.0f}%", float(p[m].mean()), float(y[m].mean()), int(m.sum())))
        model["calib"][h] = cal
        line.append("Калибровка в СЕЙФЕ (обещанная P(BUY) → фактическая доля роста): "
                    + "; ".join(f"{a} → {pm * 100:.1f}% / факт {ym * 100:.1f}% (n {n})" for a, pm, ym, n in cal))
        aw, arep = train_always(D, seg, h, p, y)  # 19.12: центр против FORCED
        model.setdefault("always", {}).update(aw)
        line += arep
        line.append("Вес модулей (без учёта режима): " + ", ".join(f"{MODULES[k][0]} {v:+.3f}" for k, v in zip(MOD_KEYS, w[:len(MOD_KEYS)])))
        rep += line + [""]
        log(" | ".join(line[:3]))
    model["forced"], frep = train_forced(D, seg, list(MARKET_REGIMES), log=log)   # 17.12: фильтр FORCED
    rep += frep + [""]
    if not save:
        return model, rep
    return _finish(model, rep, D, out_dir, log=log, extra_head=extra_head, t_start=t_start)


# 19.12: «направление всегда» (экзамен центр против FORCED, уровни сигнала) — в wog/ai_always.py
try:
    from wog.ai_always import train_always, decide_always, GRADES, ALWAYS_STRIDE, ALWAYS_MIN_DIS, GRADE_Q, mirror_xy, mirror_z, SYMMETRIC
    from wog.center_exam import finish as _finish             # 23.12: выбор модели (новая или прежняя), допуск, запись
except ImportError:
    from center_exam import finish as _finish
    from ai_always import train_always, decide_always, GRADES, ALWAYS_STRIDE, ALWAYS_MIN_DIS, GRADE_Q, mirror_xy, mirror_z, SYMMETRIC


def _exam_score(model):
    """Сколько (рынок × экспирация) и фильтров FORCED допущено и запас нижних границ над безубытком в сейфе."""
    n, margin = 0, 0.0
    for (m, h), ok in model.get("approved", {}).items():
        if ok:
            n += 1
            margin += model["exam"][(m, h)]["vault"][2] - BREAKEVEN[m]
    for m, fm in (model.get("forced") or {}).items():
        if fm.get("approved"):
            n += 1
            margin += fm["exam"]["vault"][2] - BREAKEVEN[m]
    return n, margin


def train_from_archive(candles_dir, out_dir, log=print):
    """18.12: экзамен переворота методов — центр учится без переворота и с ним; в бой идёт переворот, только если
    с ним в сейфе допущено больше (при равенстве — больше суммарный запас нижних границ над безубытком)."""
    t0 = time.time()
    D = build_center_data(candles_dir, log=log, votes=True)
    vote_cols = [c for c in D.columns if c.startswith("vote_")]
    votes = D[vote_cols].rename(columns=lambda c: c[5:])
    D = full = D.drop(columns=vote_cols)                         # full — оценки до и после переворота: для сравнения моделей
    inv_cols = [c for c in D.columns if c.startswith("inv_mod_")]
    if not INVERT_METHODS or not inv_cols:
        return _methods_check(train(D, out_dir, log=log, invert=set()), full, votes, out_dir, log)
    raw_cols = [c[4:] for c in inv_cols]
    Di = D.drop(columns=raw_cols).rename(columns={c: c[4:] for c in inv_cols})
    D = D.drop(columns=inv_cols)
    log("Экзамен переворота методов: обучение с переворотом ...")
    mi, ri = train(Di, out_dir, log=log, invert=INVERT_METHODS, save=False)
    si = _exam_score(mi)
    log("Экзамен переворота методов: обучение без переворота ...")
    mr, rr = train(D, out_dir, log=log, invert=set(), save=False)
    sr = _exam_score(mr)
    win = si[0] > sr[0] or (si[0] == sr[0] and si[0] > 0 and si[1] > sr[1])
    line = (f"Переворот методов ({len(INVERT_METHODS)}: {', '.join(n for _, n in sorted(INVERT_METHODS))}): "
            f"с переворотом допущено {si[0]} (запас {si[1] * 100:+.1f} п.), без — {sr[0]} (запас {sr[1] * 100:+.1f} п.) → "
            + ("✅ экзамен сдан, новая модель — с переворотом" if win else "❌ экзамен не сдан, новая модель — на исходных голосах"))
    log(line)
    m, r = (mi, ri) if win else (mr, rr)
    return _methods_check(_finish(m, r, full, out_dir, log=log, extra_head=(line,), t_start=t0), full, votes, out_dir, log)


def _methods_check(done, full, votes, out_dir, log=print):
    """24.12: методы «за» и «против» на свечах после обучения модели — для отчёта ai_signal_features. Сбой отчёта обучению не мешает."""
    try:
        from wog import signal_methods as sm, center_exam as ce
        sm.save(out_dir, sm.archive_check(done[0], ce.table_for(done[0], full), votes, ce.predict))
    except Exception as e:
        log(f"⚠️ Проверка методов на архиве: {type(e).__name__}: {e}")
    return done


# ----------------------------- ФИЛЬТР FORCED: БРАТЬ ЛИ СИГНАЛ (17.12) ------------------------------
# Вторая задача центра: по сигналу FORCED (направление уже выбрано) — вероятность выигрыша с учётом всех модулей,
# экстремумов (ранг цены за час, %b), расстояний до свингов M1/M5/M15 по ходу сделки и против, уровней и зон.
# Строки — свечи, где FORCED проходит фильтр тренда (forced_ok); исход — на FORCED_H мин по направлению FORCED.
# Порог — по ПРОВЕРКЕ; допуск — в СЕЙФЕ: нижняя граница > безубытка, обе половины сейфа > безубытка
# и выигрыш выше, чем у FORCED с нынешним фильтром (без боковика) на тех же свечах сейфа.
FORCED_H = 2                  # экспирация FORCED (c06: FORCED_EXPIRY_MIN)
FORCED_RAW = ["forced_lean", "forced_ok", "pct_rank60", "bb_pos", "rsi14", "sl21", "adx",
              "ms1_to_sw_h", "ms1_to_sw_l", "ms5_to_sw_h", "ms5_to_sw_l", "ms15_to_sw_h", "ms15_to_sw_l",
              "m30_lv_side", "m1_lv_side", "sd5_side", "sd15_side"]
FORCED_KEEP = (1.0, 0.7, 0.5, 0.35, 0.2, 0.1)   # доля сигналов FORCED, которую оставляет фильтр (кандидаты на ПРОВЕРКЕ)
FORCED_NAMES = (["модули по ходу сделки: " + k for k in MOD_KEYS] + ["сила перевеса", "ранг цены за час", "%b Боллинджера",
                "RSI", "наклон EMA21", "ADX/50", "до свинга M1 по ходу", "от свинга M1 сзади", "до свинга M5 по ходу",
                "от свинга M5 сзади", "до свинга M15 по ходу", "от свинга M15 сзади", "уровень M30", "микроуровень M1",
                "зона S/D M5", "зона S/D M15"])


def forced_design(S, R, d, regime, regimes):
    """Признаки фильтра, повёрнутые по направлению сделки d (+1 BUY, −1 SELL): «за сделку» всегда со знаком плюс.
    S — оценки модулей, R — FORCED_RAW (n × len(FORCED_RAW))."""
    S, R = np.asarray(S, float), np.asarray(R, float)
    d = np.asarray(d, float).reshape(-1, 1)
    c = {k: R[:, i] for i, k in enumerate(FORCED_RAW)}
    buy = d[:, 0] > 0
    up = lambda a, b: np.where(buy, c[a], c[b])                     # по ходу сделки: BUY — до максимума, SELL — до минимума
    cap = lambda x: np.clip(np.nan_to_num(x), -CAP, CAP)
    X = np.column_stack([S * d,
                         np.abs(np.nan_to_num(c["forced_lean"])) / 12.0,
                         np.nan_to_num(c["pct_rank60"]) * d[:, 0], np.nan_to_num(c["bb_pos"]) * d[:, 0],
                         np.nan_to_num(c["rsi14"]) / 50.0 * d[:, 0], np.clip(np.nan_to_num(c["sl21"]), -5, 5) * d[:, 0],
                         np.nan_to_num(c["adx"]) / 50.0,
                         cap(up("ms1_to_sw_h", "ms1_to_sw_l")), cap(up("ms1_to_sw_l", "ms1_to_sw_h")),
                         cap(up("ms5_to_sw_h", "ms5_to_sw_l")), cap(up("ms5_to_sw_l", "ms5_to_sw_h")),
                         cap(up("ms15_to_sw_h", "ms15_to_sw_l")), cap(up("ms15_to_sw_l", "ms15_to_sw_h")),
                         np.nan_to_num(c["m30_lv_side"]) * d[:, 0], np.nan_to_num(c["m1_lv_side"]) * d[:, 0],
                         np.nan_to_num(c["sd5_side"]) * d[:, 0], np.nan_to_num(c["sd15_side"]) * d[:, 0]])
    reg = np.asarray(regime, dtype=object)
    oh = np.column_stack([(reg == r).astype(float) for r in regimes]) if len(regimes) else np.zeros((len(X), 0))
    return np.hstack([X, oh])


def train_forced(D, seg, regimes, log=print):
    """Фильтр FORCED для OTC и реальных пар. → ({рынок: модель}, строки отчёта)."""
    out, rep = {}, [f"### Фильтр FORCED ({FORCED_H} мин): брать ли сигнал FORCED"]
    if "forced_lean" not in D or f"y{FORCED_H}" not in D:
        return out, rep + ["нет данных FORCED в таблице — обновите архив/обучение"]
    lean = D.forced_lean.to_numpy(float)
    okf = (D.forced_ok.to_numpy(float) == 1) & np.isfinite(lean) & (lean != 0)
    d = np.sign(np.nan_to_num(lean))
    y = D[f"y{FORCED_H}"].to_numpy(float)
    win = np.where(np.isnan(y), np.nan, ((y == 1) == (d > 0)).astype(float))
    base = okf & ~np.isnan(win)
    assets, tt, otc = D.asset.values, D.t.values.astype("datetime64[ns]"), D.otc.values
    side = D.mregime.astype(object).to_numpy() == "SIDEWAYS"
    for m in (0, 1):
        name, be = ("OTC" if m else "реальные"), BREAKEVEN[m]
        idx = np.nonzero(base & (otc == m))[0]                       # дальше — только строки этого рынка (память)
        sg_, A_, T_, d_, hit = seg[idx], assets[idx], tt[idx], d[idx], win[idx] == 1
        tr, va, vt = sg_ == 0, sg_ == 1, sg_ == 2
        if tr.sum() < 2000 or va.sum() < 1000 or vt.sum() < 500:
            rep.append(f"{name}: мало сигналов FORCED (обучение {int(tr.sum())}, проверка {int(va.sum())}, сейф {int(vt.sum())})")
            continue
        Xi = forced_design(D[[f"mod_{k}" for k in MOD_KEYS]].iloc[idx].to_numpy(float), D[FORCED_RAW].iloc[idx].to_numpy(float),
                           d_, D.mregime.values[idx], regimes)
        mu, sd = Xi[tr].mean(0), Xi[tr].std(0) + 1e-9
        Z = (Xi - mu) / sd
        yw = win[idx]
        best = None
        for C in C_GRID:
            w, b0 = _fit_lr(Z[tr], yw[tr], C)
            ll = _logloss(_sig(Z[va] @ w + b0), yw[va])
            if best is None or ll < best[0]:
                best = (ll, C, w, b0)
        ll_v, C, w, b0 = best
        p = _sig(Z @ w + b0)
        side_ = side[idx]
        cand = None
        pv = p[va]
        for keep in FORCED_KEEP:
            thr = float(np.quantile(pv, 1 - keep)) if keep < 1 else 0.0
            sel = thin(A_, T_, d_, va & (p >= thr))
            n = int(sel.sum())
            if n < MIN_N_THR:
                continue
            lo = _wilson_lo(int(hit[sel].sum()), n)
            if cand is None or lo > cand[2]:
                cand = (thr, keep, lo, float(hit[sel].mean()), n)
        all_v = thin(A_, T_, d_, vt)
        flt_v = all_v & ~side_                                       # те же свечи, без боковика (фильтр AI Engine)
        acc_all = float(hit[all_v].mean()) if all_v.any() else float("nan")
        acc_flt = float(hit[flt_v].mean()) if flt_v.any() else float("nan")
        rep.append(f"{name}: FORCED в сейфе — все {acc_all * 100:.1f}% (n {int(all_v.sum())}), без боковика (как сейчас) "
                   f"{acc_flt * 100:.1f}% (n {int(flt_v.sum())}); безубыток {be * 100:.1f}%; C={C}, логлосс проверки {ll_v:.5f}")
        res = {"w": w.tolist(), "b": b0, "mu": mu.tolist(), "sd": sd.tolist(), "C": C, "thr": None, "approved": False,
               "regimes": list(regimes), "exam": None, "base_vault": (acc_all, acc_flt)}
        if cand is None or cand[2] <= be:
            rep.append("  на ПРОВЕРКЕ ни одна доля не дала нижнюю границу выше безубытка → фильтр не допущен"
                       + (f" (лучшее: оставить {cand[1] * 100:.0f}% — {cand[3] * 100:.1f}%, нижн. {cand[2] * 100:.1f}%)" if cand else ""))
            out[m] = res
            continue
        thr, keep, lo_v, acc_v, n_v = cand
        sel = thin(A_, T_, d_, vt & (p >= thr))
        n2 = int(sel.sum())
        acc2 = float(hit[sel].mean()) if n2 else float("nan")
        lo2 = _wilson_lo(int(hit[sel].sum()), n2)
        ii = np.nonzero(sel)[0]
        ii = ii[np.argsort(T_[ii], kind="stable")]
        halves = [float(hit[h].mean()) if len(h) else float("nan") for h in (ii[: len(ii) // 2], ii[len(ii) // 2:])]
        ok = n2 >= MIN_N_VAULT and lo2 > be and all(h > be for h in halves) and acc2 > acc_flt
        res.update(thr=thr, approved=bool(ok), exam={"valid": (acc_v, n_v, lo_v), "vault": (acc2, n2, lo2), "halves": halves,
                                                     "keep": keep})
        out[m] = res
        rep.append(f"  оставить {keep * 100:.0f}% сигналов (P(выигрыш) ≥ {thr * 100:.1f}%): ПРОВЕРКА {acc_v * 100:.1f}% (n {n_v}, "
                   f"нижн. {lo_v * 100:.1f}%) → СЕЙФ {acc2 * 100:.1f}% (n {n2}, нижн. {lo2 * 100:.1f}%; половины "
                   f"{halves[0] * 100:.1f} / {halves[1] * 100:.1f}%) → " + ("✅ первая сдача" if ok else "❌ не подтвердился"))
        top = np.argsort(-np.abs(w[:len(FORCED_NAMES)]))[:6]
        rep.append("  главные признаки (+ = за выигрыш): " + ", ".join(f"{FORCED_NAMES[i]} {w[i]:+.3f}" for i in top))
    log(" | ".join(rep[:3]))
    return out, rep


def decide_forced(model, x, pair, direction, lean=None):
    """Вердикт по сигналу FORCED: TAKE / SKIP (фильтр допущен), SHADOW_TAKE / SHADOW_SKIP (не допущен — только журнал),
    SHADOW (порог не найден), NO_MODEL. x — признаки последней закрытой свечи (Series)."""
    otc = 1 if str(pair).endswith(" OTC") else 0
    fm = (model or {}).get("forced", {}).get(otc)
    out = {"verdict": "NO_MODEL", "p_win": None, "approved": False, "thr": None}
    if not fm or direction not in ("BUY", "SELL"):
        return out
    G = x.to_frame().T if isinstance(x, pd.Series) else x
    S = module_scores(G).to_numpy(float)
    R = np.array([[float(G[k].iloc[0]) if k in G and G[k].iloc[0] is not None else np.nan for k in FORCED_RAW]], float)
    if lean is not None:
        R[0, 0] = float(lean) * (1 if direction == "BUY" else -1)
    d = np.array([1.0 if direction == "BUY" else -1.0])
    X = forced_design(S, R, d, [G["mregime"].iloc[0] if "mregime" in G else None], fm["regimes"])
    p = float(_sig(((X[0] - np.asarray(fm["mu"])) / np.asarray(fm["sd"])) @ np.asarray(fm["w"]) + fm["b"]))
    thr = fm["thr"]
    take = thr is not None and p >= thr
    out.update(p_win=round(p, 4), approved=bool(fm["approved"]), thr=thr,
               verdict=("TAKE" if take else "SKIP") if fm["approved"] else
               ("SHADOW" if thr is None else "SHADOW_TAKE" if take else "SHADOW_SKIP"))   # SHADOW — порога нет (не обучен)
    return out


# ----------------------------- ЦЕНТР РЕШЕНИЙ: ЖИВОЕ РЕШЕНИЕ ----------------------------------------
def load_model(out_dir):
    """Модель центра; заодно ставит ACTIVE_INVERT — список перевёрнутых методов, с которым она обучена (18.12)."""
    global ACTIVE_INVERT
    path = os.path.join(out_dir, "research", MODEL_FILE)
    try:
        m = pickle.load(open(path, "rb"))
    except (FileNotFoundError, EOFError, pickle.UnpicklingError):
        return None
    ACTIVE_INVERT = _invert_from_signature((m or {}).get("invert"))
    return m


def pulls(model, scores, regime, pair, h=1):
    """31.12: куда и насколько каждый модуль тянет P(BUY) центра на h мин, в логитах: «+» — к BUY, «−» — к SELL.
    Вес модуля зависит от режима и рынка и бывает отрицательным: тогда центр читает голос модуля наоборот.
    "base" — постоянная часть (рынок, поправка пары). Сумма всех = логит P(BUY). → dict или None."""
    if not model or h not in model.get("w", {}):
        return None
    otc, k = 1 if str(pair).endswith(" OTC") else 0, len(MOD_KEYS)
    w, b0, _ = model["w"][h]
    a, b = model["pair"][h]["cal"].get(asset_key(pair), (1.0, 0.0))
    S = np.array([[float(scores.get(m, 0) or 0) for m in MOD_KEYS]])
    part = (design(S, [regime], [otc], model["regimes"])[0] * np.asarray(w, float))
    each = part[:-1].reshape(-1, k).sum(0) * a                    # модуль + модуль × режим + модуль × OTC; последний признак — флаг OTC
    return {**{m: round(float(v), 4) for m, v in zip(MOD_KEYS, each)}, "base": round(float(b + a * (b0 + part[-1])), 4)}


def decide(model, x, pair, payout_pct=None, votes=None):
    """Живое решение по признакам последней закрытой свечи x (Series). → оценки и вероятности модулей,
    P(BUY) на 1/2/3 мин, решение BUY / SELL / NO_TRADE, экспирация и причина."""
    G = x.to_frame().T if isinstance(x, pd.Series) else x
    votes = votes or module_votes(G)
    S = module_scores(G, votes).to_numpy(float)[0]
    otc = 1 if str(pair).endswith(" OTC") else 0
    out = {"scores": {k: round(float(v), 3) for k, v in zip(MOD_KEYS, S)}, "p": {}, "mod_p": {}, "decision": "NO_TRADE",
           "expiry": None, "reason": "NO_MODEL", "mregime": x.get("mregime") if isinstance(x, pd.Series) else None}
    if not model:
        return out
    reg = out["mregime"]
    Xr = design(S.reshape(1, -1), [reg], [otc], model["regimes"])
    out["pull"] = pulls(model, out["scores"], reg, pair)              # 31.12: только для журнала и отчёта, на решение не влияет
    pay = _mk.payout(otc, payout_pct)
    key = asset_key(pair)
    best, reasons = None, []
    for h in EXPIRIES:
        if h not in model["w"]:
            continue
        w, b0, _ = model["w"][h]
        z = float(Xr[0] @ np.asarray(w) + b0)
        a, b = model["pair"][h]["cal"].get(key, (1.0, 0.0))
        p = float(_sig(b + a * z))
        out["p"][h] = round(p, 4)
        thr, ok = model["thr"].get((otc, h)), model["approved"].get((otc, h), False)
        pd_ = max(p, 1 - p)
        if thr is None or not ok:
            reasons.append("NOT_APPROVED")
            continue
        if abs(p - 0.5) < thr:
            reasons.append("LOW_CONFIDENCE")
            continue
        if pd_ * (1 + pay) - 1 <= 0:
            reasons.append("BELOW_BREAKEVEN")
            continue
        ev = pd_ * pay - (1 - pd_)
        if best is None or ev > best[0]:
            best = (ev, h, "BUY" if p >= 0.5 else "SELL")
    hm = best[1] if best else 1
    for i, mk in enumerate(MOD_KEYS):
        mw, mb = model["mod"].get(hm, {}).get(mk, ([0.0, 0.0], 0.0))
        out["mod_p"][mk] = round(float(_sig(mw[0] * S[i] + mw[1] * S[i] * otc + mb)), 4)
    if best:
        out.update(decision=best[2], expiry=best[1], reason="EDGE")
    else:
        out["reason"] = ("LOW_CONFIDENCE" if "LOW_CONFIDENCE" in reasons else
                         "BELOW_BREAKEVEN" if "BELOW_BREAKEVEN" in reasons else "NOT_APPROVED")
    return out


REASON_RU = {"NO_MODEL": "центр ещё не обучен (ai_center_train())", "NOT_APPROVED": "преимущество не подтвердилось в сейфе",
             "LOW_CONFIDENCE": "уверенность ниже порога", "BELOW_BREAKEVEN": "вероятность ниже безубытка при текущей выплате",
             "EDGE": "есть статистическое преимущество"}
