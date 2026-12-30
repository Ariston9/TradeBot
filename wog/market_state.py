"""Состояние рынка по M1, M5 и M15 вместе (30.12). Дополняет режимы wog_ai.market_regime: вместо одного ярлыка — отдельные признаки.

Только закрытые свечи M1; ход M5 и M15 считается скользящим окном по тем же свечам, без ожидания закрытия старшей свечи.
Ход таймфрейма z = сдвиг цены за окно / (средний ход одного шага × √числа шагов): у случайного блуждания |z| обычно до 1,25.

Признаки: d1, d5, d15 — сторона M1 (15 мин), M5 (1 ч), M15 (4 ч): +1 / −1 / 0; vol — волатильность к обычной для пары;
  agree — ALIGNED (M5 и M15 в одну сторону, M1 не против), PULLBACK (M1 против общего хода M5 и M15), CONFLICT (M5 против M15),
          PARTIAL (ход виден только на одном из M5 и M15), NONE (на M5 и M15 хода нет);
  phase — START / RUN / FADE: ход последних 30 минут начался, продолжается или затухает; NONE — хода нет;
  flat  — CORRIDOR (узкий ровный диапазон за час) / SAW (рваная пила); None — не боковик;
  brk   — BREAK (вышла за границы прошлых 30 минут и держится) / FALSE_BREAK (вышла и вернулась); None — пробоя нет;
  dead  — волатильность ниже 0,65 обычной для пары, цена почти стоит.
state — главное из них для подписи, side — его сторона (+1 вверх, −1 вниз, 0 — нет). Сторону сделки модуль не выбирает.
"""
import numpy as np
import pandas as pd

# Проверка 30.12 (15 пар OTC с 17.12, 10 REAL с 11.09; пороги выбраны на первых 60% времени, цифры — на последних 40%): состояние объясняет
# 33,8% разброса волатильности следующих 15 минут на REAL (7 режимов — 5,6%, они же с подобранными порогами — 10,0%), на OTC — 0,3%.
# Сторону цены на 1 минуту ни одно состояние не подсказывает — поэтому только пометка и журнал, сигнал не меняется.
PARAMS = {"z1": 0.8, "z5": 0.9, "z15": 0.9,      # порог хода M1 / M5 / M15
          "dead": 0.65,                           # волатильность ниже этой доли обычной — мёртвый рынок
          "corr": 1.6,                            # ширина часа (в обычных ходах × √60): уже — коридор, шире — пила
          "brk": 1.5,                             # на сколько средних ходов цена должна выйти за границу
          "fade": 0.35, "start": 0.35}            # доля хода: последние 10 мин против первых 20
MIN_ROWS = 300                                    # свечей M1 до первого ответа (окно M15 — 240)
STATES = ["DEAD", "FALSE_BREAK", "BREAK", "CONFLICT", "PULLBACK", "TREND_START", "TREND_FADE", "TREND", "PARTIAL",
          "CORRIDOR", "SAW"]
STATES_RU = {"DEAD": "тихий рынок, цена почти стоит", "FALSE_BREAK": "ложный пробой", "BREAK": "пробой", "CONFLICT": "спор M5 и M15",
             "PULLBACK": "откат внутри тренда", "TREND_START": "начало тренда", "TREND_FADE": "тренд затухает",
             "TREND": "общий тренд M1, M5, M15", "PARTIAL": "тренд не на всех таймфреймах", "CORRIDOR": "ровный коридор",
             "SAW": "рваная пила"}


def parts(m1):
    """Числовые признаки по каждой свече (порогов здесь нет). m1 — open/high/low/close, индекс — время открытия."""
    c, h, l = (m1[k].astype(float) for k in ("close", "high", "low"))
    u = c.diff().abs()                                            # ход одной минуты
    base = u.rolling(240, min_periods=120).mean().replace(0, np.nan)
    out = {}
    for name, step, n in (("z1", 1, 15), ("z5", 5, 12), ("z15", 15, 16)):
        size = (c - c.shift(step)).abs().rolling(240, min_periods=120).mean().replace(0, np.nan)
        out[name] = (c - c.shift(step * n)) / (size * n ** 0.5)
    k20, k10 = base * 20 ** 0.5, base * 10 ** 0.5
    out["old"], out["new"] = (c.shift(10) - c.shift(30)) / k20, (c - c.shift(10)) / k10
    usual = u.rolling(1000, min_periods=240).mean().replace(0, np.nan)
    out["vol"] = u.rolling(15).mean() / usual
    out["width"] = (h.rolling(60).max() - l.rolling(60).min()) / (base * 60 ** 0.5)
    top, bot = h.rolling(30).max().shift(3), l.rolling(30).min().shift(3)       # границы без последних трёх свечей
    out["up"], out["dn"] = (h.rolling(3).max() - top) / base, (bot - l.rolling(3).min()) / base
    out["c_up"], out["c_dn"] = (c - top) / base, (bot - c) / base
    return pd.DataFrame(out, index=m1.index)


def classify(P, params=None):
    """parts → признаки и главное состояние."""
    p = {**PARAMS, **(params or {})}
    d1, d5, d15 = (np.sign(P[z]).where(P[z].abs() >= p[z], 0.0).to_numpy() for z in ("z1", "z5", "z15"))
    big = np.where(d5 == d15, d5, 0.0)
    agree = np.select([d5 * d15 < 0, (big != 0) & (d1 == -big), big != 0, (d5 != 0) | (d15 != 0)],
                      ["CONFLICT", "PULLBACK", "ALIGNED", "PARTIAL"], default="NONE")
    old, new = P["old"].to_numpy(), P["new"].to_numpy()
    s = np.where(np.abs(new) >= np.abs(old), np.sign(new), np.sign(old))
    a, b = s * old, s * new
    strong = np.maximum(a, b) >= p["z1"]
    phase = np.select([strong & (a < p["start"] * b), strong & (b < p["fade"] * a), strong], ["START", "FADE", "RUN"], default="NONE")
    up, dn, cu, cd = (P[k].to_numpy() for k in ("up", "dn", "c_up", "c_dn"))
    out_up, out_dn = up >= p["brk"], dn >= p["brk"]
    held = np.select([cu >= p["brk"], cd >= p["brk"]], [1.0, -1.0], default=0.0)
    false = np.where((held == 0) & (out_up != out_dn), np.where(out_up & (cu < 0), -1.0, np.where(out_dn & (cd < 0), 1.0, 0.0)), 0.0)
    brk = np.where(held != 0, "BREAK", np.where(false != 0, "FALSE_BREAK", ""))
    dead = P["vol"].to_numpy() < p["dead"]
    flat = np.where(agree == "NONE", np.where(P["width"].to_numpy() <= p["corr"], "CORRIDOR", "SAW"), "")
    fs = phase == "START"
    ff = phase == "FADE"
    al = agree == "ALIGNED"
    state = np.select([dead, brk == "FALSE_BREAK", brk == "BREAK", agree == "CONFLICT", agree == "PULLBACK", al & fs & (s == big),
                       al & ff & (s == big), al, agree == "PARTIAL", flat == "CORRIDOR"], STATES[:-1], default="SAW")
    side = np.select([dead, brk == "FALSE_BREAK", brk == "BREAK", agree == "CONFLICT", big != 0, agree == "PARTIAL"],
                     [0.0, false, held, d15, big, np.where(d5 != 0, d5, d15)], default=0.0)
    ok = P[["z1", "z5", "z15", "vol", "width", "c_up"]].notna().all(axis=1).to_numpy()
    D = pd.DataFrame({"state": state, "side": side, "agree": agree, "phase": phase, "run": s, "flat": flat, "brk": brk,
                      "dead": dead, "d1": d1, "d5": d5, "d15": d15, "vol": P["vol"].to_numpy()}, index=P.index)
    D.loc[~ok, "state"] = None
    return D


def last(m1):
    """Состояние на последней закрытой свече: словарь для сигнала и журнала или None (мало истории, разрыв в свечах)."""
    m1 = m1.tail(1100)
    t = m1.index
    if len(m1) < MIN_ROWS or (t[-1] - t[-MIN_ROWS]).total_seconds() > 60 * (MIN_ROWS + 15):
        return None
    r = classify(parts(m1).tail(1)).iloc[-1]
    if not isinstance(r["state"], str):
        return None
    return {"state": r["state"], "side": int(r["side"]), "agree": r["agree"], "phase": r["phase"], "flat": r["flat"], "brk": r["brk"],
            "d1": int(r["d1"]), "d5": int(r["d5"]), "d15": int(r["d15"]), "vol": round(float(r["vol"]), 2)}


def code(ms):
    """Код пометки для сигнала: MS_PULLBACK_UP, MS_SAW…"""
    return "MS_" + ms["state"] + {1: "_UP", -1: "_DOWN"}.get(ms["side"], "")


def translations():
    """Тексты всех кодов для REASON_TRANSLATE_RU."""
    out = {}
    for k, ru in STATES_RU.items():
        out["MS_" + k] = "🧭 Рынок: " + ru
        hint = {"CONFLICT": "старший тренд M15 ", "PULLBACK": "сам тренд ", "FALSE_BREAK": "цена вернулась "}.get(k, "")
        for sfx, w in (("_UP", "вверх"), ("_DOWN", "вниз")):
            out["MS_" + k + sfx] = f"🧭 Рынок: {ru}, {hint}{w}"
    return out
