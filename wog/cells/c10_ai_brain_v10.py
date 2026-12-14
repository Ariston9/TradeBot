# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 10) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# =====================================================================
# PATCH v10 — AI DECISION BRAIN for основного потока A/B
# Совместим с NEW_WOG_TradeBot_LearningEngine.ipynb: PATCH v7.2 + v8 + v9.1.
# Вставить ОТДЕЛЬНОЙ ЯЧЕЙКОЙ ПОСЛЕ PATCH v9.1 и ДО запуска Telegram-бота.
#
# ВАЖНО: PATCH НЕ меняет expiry/экспирацию. Она остаётся такой, какую
# задаёт существующий _decide() через EXPIRY_MIN[setup]. Пользователь
# продолжает менять её в своих существующих настройках.
#
# Режим по умолчанию — консервативный:
# - Quant AI согласен с A/B: сигнал проходит, рейтинг слегка усиливается;
# - Quant AI сильно против A/B: сигнал блокируется (не превращается в C);
# - уверенность Quant AI недостаточна: исходный A/B проходит без вмешательства;
# - если Quant-модель не загружена: исходный алгоритм работает как раньше.
# Learning Engine используется как дополнительный veto только если обученная
# модель загружена и её отчёт содержит достаточно данных.
# =====================================================================

import json
import math
import os
import threading
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# ---------------------- НАСТРОЙКИ AI DECISION BRAIN -------------------
AI_BRAIN_ENABLED = True
AI_BRAIN_MIN_QUANT_CONF = 0.56       # ниже — Quant считается нейтральным
AI_BRAIN_VETO_CONF = 0.60            # сильное несогласие выше этого порога блокирует A/B
AI_BRAIN_AGREE_BONUS = 3.0           # прибавка к рейтингу A/B при согласии, п.п.
AI_BRAIN_LEARNING_VETO = False       # включать только после накопления/проверки live-статистики
AI_BRAIN_LEARNING_MIN_SAMPLES = 300
AI_BRAIN_LEARNING_VETO_BELOW = 0.40  # прогноз WIN ниже порога может блокировать A/B


def ai_decision_brain(raw1, raw5, raw15, technical_result):
    """Оценивает уже найденный A/B-сетап; не рассчитывает и не меняет экспирацию."""
    result = {
        "enabled": bool(AI_BRAIN_ENABLED),
        "action": "PASS",
        "quant_p_up": None,
        "quant_direction": None,
        "quant_confidence": None,
        "learning_win_probability": None,
        "reason": "AI_DISABLED",
        "score": float(technical_result.get("prob", 50.0)),
    }
    if not AI_BRAIN_ENABLED:
        return result

    direction = str(technical_result.get("dir", "NONE")).upper()
    if direction not in ("BUY", "SELL"):
        result.update(action="NO_AB_SIGNAL", reason="NO_AB_SETUP")
        return result

    # Quant AI: вероятность роста цены; преобразуем её в уверенность по направлению A/B.
    p_up = None
    try:
        p_up = _quant_p_up(raw1, raw5, raw15)
        if p_up is not None and np.isfinite(float(p_up)):
            p_up = float(np.clip(p_up, 0.0, 1.0))
        else:
            p_up = None
    except Exception as exc:
        print("⚠️ AI Brain / Quant prediction:", exc)
        p_up = None

    if p_up is None:
        result.update(reason="QUANT_MODEL_UNAVAILABLE")
        return result

    q_dir = "BUY" if p_up >= 0.5 else "SELL"
    q_conf = max(p_up, 1.0 - p_up)
    directional_p = p_up if direction == "BUY" else (1.0 - p_up)
    result.update(quant_p_up=p_up, quant_direction=q_dir,
                  quant_confidence=q_conf,
                  reason="QUANT_NEUTRAL")

    # Learning Engine: вероятность WIN для конкретного направления (если модель активна).
    learning_p = None
    try:
        if "learning_engine_predict" in globals() and "_features" in globals():
            feats = _features(raw1, raw5, raw15)
            if feats is not None:
                learning_p = learning_engine_predict(feats, direction, technical_result.get("expiry") or 1)
                if learning_p is not None and np.isfinite(float(learning_p)):
                    learning_p = float(np.clip(learning_p, 0.0, 1.0))
                else:
                    learning_p = None
    except Exception as exc:
        print("⚠️ AI Brain / Learning prediction:", exc)
        learning_p = None
    result["learning_win_probability"] = learning_p

    # Сильное подтверждение Quant усиливает рейтинг, но не выше 90.
    if q_dir == direction and directional_p >= AI_BRAIN_MIN_QUANT_CONF:
        result.update(action="PASS", reason="QUANT_CONFIRMS_AB",
                      score=min(90.0, float(technical_result.get("prob", 50.0)) + AI_BRAIN_AGREE_BONUS))
    # Сильное противоречие Quant блокирует основной A/B-сигнал.
    elif q_dir != direction and q_conf >= AI_BRAIN_VETO_CONF:
        result.update(action="BLOCK", reason="QUANT_STRONGLY_OPPOSES_AB",
                      score=float(technical_result.get("prob", 50.0)))
    else:
        result.update(action="PASS", reason="QUANT_NOT_CONCLUSIVE",
                      score=float(technical_result.get("prob", 50.0)))

    # Learning veto выключен по умолчанию: включать только после проверки модели
    # на независимой выборке, чтобы не доверять маленькой/нестабильной истории.
    if AI_BRAIN_LEARNING_VETO and learning_p is not None:
        report = (_LEARNING_STATE.get("report") or {}) if "_LEARNING_STATE" in globals() else {}
        samples = int(report.get("samples", 0) or 0)
        if samples >= AI_BRAIN_LEARNING_MIN_SAMPLES and learning_p < AI_BRAIN_LEARNING_VETO_BELOW:
            result.update(action="BLOCK", reason="LEARNING_MODEL_LOW_WIN_PROBABILITY")

    return result


# -------------------- ЗАМЕНА АНАЛИЗАТОРА A/B + QUANT-C ----------------
# Берём базовую функцию только для защиты от случайного повторного патча.
# Сам анализатор ниже повторяет текущий PATCH v8, добавляя Brain до логирования.

# ====================== ПОЗДНИЙ ВХОД (C-сигналы: QUANT и FORCED) ======================
# Если к моменту анализа живая цена уже ушла В СТОРОНУ СДЕЛКИ дальше LATE_ENTRY_MAX_ATR от закрытия
# сигнальной свечи, сигнал не даётся. Проверено: 30.11–08.12 (6163 сигнала) ~47% против ~50%;
# 10–11.12 (126 сигналов, новые данные) 38,5% против 49,4%. Отклонение пишется в CSV: entry_drift_atr.
LATE_ENTRY_MAX_ATR = None      # 0.2 None = выключить фильтр (отклонение всё равно пишется в CSV)
REASON_TRANSLATE_RU["LATE_ENTRY"] = "Цена уже ушла в сторону сделки — поздний вход, сигнал пропущен"
REASON_TRANSLATE_RU["FORCED_FILTERED"] = "Сигнал против тренда M5/M15 — отсеян фильтром тренда"
REASON_TRANSLATE_RU["ROUND_BLOCKED"] = "Сигнал против нулевого уровня — отсеян блоком уровня"
REASON_TRANSLATE_RU["ROUND_FLIPPED"] = "🔄 Направление развёрнуто по нулевому уровню (индикаторы показывали в другую сторону)"
REASON_TRANSLATE_RU["NO_ROUND_LEVEL"] = "Режим «только уровни»: у цены нет нулевого уровня с ясным сценарием"

# ====================== РЕЖИМ «ТОЛЬКО НУЛЕВЫЕ УРОВНИ» ======================
# True: сигналы даёт ТОЛЬКО разбор нулевых уровней (ложный пробой, отбой, затухание, пробой, давление).
# Сетапы A/B, квант-модель и перевес индикаторов сигналов не дают. Сетап в CSV и статистике: ROUND.
ROUND_ONLY        = True
ROUND_ONLY_EXPIRY = None      # экспирация сигналов по уровню; None = как FORCED_EXPIRY_MIN


def _c_expiry(tag):
    if tag == "QUANT":
        return QUANT_HORIZON
    if tag == "ROUND":
        return ROUND_ONLY_EXPIRY or FORCED_EXPIRY_MIN
    return FORCED_EXPIRY_MIN


def _entry_drift_atr(res, direction, live_px):
    """Сдвиг живой цены от закрытия сигнальной свечи в ATR; плюс = в сторону сделки."""
    try:
        close, atr_pct = float(res["entry_price"]), float(res["atr_pct"])
        atr_abs = close * atr_pct / 100.0
        if live_px is None or not atr_abs > 0 or direction not in ("BUY", "SELL"):
            return None
        return round((float(live_px) - close) * (1 if direction == "BUY" else -1) / atr_abs, 3)
    except Exception:
        return None


# ====================== НУЛЕВЫЕ УРОВНИ — ДОПОЛНЕНИЕ к анализу ======================
# Решение принимает прежний анализ (сетапы A/B, квант-модель, перевес индикаторов). Нулевой уровень рядом с ценой
# разбирается по свечам M1 (ОТСКОК или ПРОБОЙ) и:
#   • C-сигнал по перевесу индикаторов: очки уровня добавляются к перевесу (ROUND_WEIGHT) и могут изменить направление;
#   • сетапы A/B и квант-модель: направление не меняется, в причинах отмечается «уровень за» или «уровень против».
# 13.12.2026: _price_digits из c07 ошибалась на котировках меньше 0.001 (LBP/USD 0.000013, IRR/USD 0.000024):
# уже при 0 знаках «все цены целые» (разница < 0.001), и уровень выходил 100.0. Исправленная версия заменяет
# прежнюю для всех ячеек (нулевые уровни и признаки квант-модели): перебор знаков начинается с первой значащей цифры.
def _price_digits(cl):
    """Знаков после запятой у котировки: 3 для JPY/NOK, 5 для EUR/USD, 9 для LBP/USD 0.000013053."""
    x = np.asarray(cl[-30:], dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if not len(x):
        return 5
    d0 = max(0, -int(math.floor(math.log10(float(x.min())))))       # 0.000013 → начинаем с 5 знаков
    for d in range(d0, 12):
        if np.all(np.abs(x * 10 ** d - np.round(x * 10 ** d)) < 1e-3):
            return d
    return max(5, d0)


ROUND_MIN_PRICE  = 0.01    # котировки дешевле (KES/USD, YER/USD, IRR/USD, LBP/USD) уровнями «00» не разбираются:
                           # при пределе ROUND_MAX_DIGITS = 5 шаг «00» = 0.001 больше самой цены
ROUND_ENABLED    = True    # учитывать нулевые уровни
ROUND_WEIGHT     = 1      # вес очков уровня в перевесе индикаторов (перевес обычно 1–13, очки уровня 3–7)
ROUND_BLOCK_AGAINST = False  # True = не давать C-сигнал (квант / перевес) против уровня; сейчас только отметка
ROUND_FLIP_AGAINST  = False  # True = если C-сигнал против уровня — выдать направление уровня (важнее блока)
ROUND_ZONE_ATR   = 1.0     # уровень в работе, если до него ближе 1 ATR или сигнальная свеча его коснулась
ROUND_TOL_ATR    = 0.15    # «касание» = подход к уровню ближе 0.15 ATR
ROUND_LOOK       = 15      # сколько прошлых свечей M1 разбирать у уровня
ROUND_MIN_SCORE  = 3       # минимум очков за сценарий и перевес над противоположным не меньше 2
# Сила уровня = сколько нолей в конце цены. EUR/USD: «00» 1.08500, «000» 1.08000, «0000» 1.10000;
# USD/JPY: «00» 157.200, «000» 157.000, «0000» 150.000.
ROUND_MAX_DIGITS   = 5       # котировки с 6 знаками (SAR/CNY 1.845557) считаются как 5-значные: «00» = 1.84500, 1.84600
ROUND_ZONE_MULT    = {2: 1.0, 3: 1.5, 4: 2.0}   # сильный уровень «притягивает» издалека: зона 1 / 1.5 / 2 ATR
ROUND_STRONG_BONUS = {2: 0, 3: 1, 4: 2}         # очки к отскоку; пробою нужно закрытие дальше за уровнем: 0.1 / 0.2 / 0.3 ATR
# Сила подхода к уровню (по свечам M1 до сигнальной):
ROUND_IMPULSE_ATR  = 2.0     # «сильный подход»: цена прошла к уровню ≥ 2 ATR за 5 свечей
ROUND_STREAK_MIN   = 4       # ...или 4+ свечи подряд в сторону уровня
ROUND_BIG_CANDLE   = 1.5     # ...или сигнальная свеча пробоя ≥ 1.5 ATR
ROUND_SMALL_CANDLE = 0.3     # сигнальная свеча < 0.3 ATR — слабый сигнал: −1 очко отбою/пробою по этой свече
ROUND_FADE_RATIO   = 0.6     # «затухание»: тела 3 свечей у уровня < 60% тел 3 свечей перед ними → +1 к отскоку
ROUND_IMPULSE_MODE = "off"   # сильный подход: "break" = +1 к пробою, "fade" = +1 к отскоку, "off" = только отметка и запись
                             # (на архиве 4 реальных пар, 100 тыс. минут каждая, ни "break", ни "fade" не дали устойчивого плюса)


def _round_signal(d1):
    """d1 — закрытые свечи M1 после _prep (последняя = сигнальная).
    Возвращает {"dir","why","score","level","kind","tests","zeros"} или None, если ситуация у уровня не читается."""
    if len(d1) < ROUND_LOOK + 25:
        return None
    atr = float(d1["atr"].iloc[-2])
    if not atr > 0 or float(d1["close"].iloc[-1]) < ROUND_MIN_PRICE:
        return None
    n = ROUND_LOOK + 1
    o, h, l, cl = (d1[k].values[-n:].astype(float) for k in ("open", "high", "low", "close"))
    rsi = float(d1["rsi"].iloc[-1])
    e21 = d1["ema21"].values
    slope = float((e21[-1] - e21[-6]) / atr)                      # наклон EMA21 за 5 свечей, в ATR
    unit = 10.0 ** -min(_price_digits(d1["close"].values), ROUND_MAX_DIGITS)   # пункт; 6-значные котировки как 5-значные
    best = None                                                   # (удалённость в долях зоны, уровень, нолей)
    for z in (4, 3, 2):                                           # сначала сильные: совпавшая цена получит больше нолей
        step = unit * 10 ** z
        zone = ROUND_ZONE_ATR * ROUND_ZONE_MULT.get(z, 1.0) * atr
        k = round(cl[-1] / step)
        for j in (k - 1, k, k + 1):
            lv = j * step
            dist = abs(cl[-1] - lv)
            if dist <= zone or l[-1] <= lv <= h[-1]:
                key = dist / zone
                if best is None or key < best[0] - 1e-9:
                    best = (key, lv, z)
    if best is None:
        return None
    _, L, zeros = best
    bonus = ROUND_STRONG_BONUS.get(zeros, 0)
    ref = cl[-2] if cl[-2] != L else cl[-3]
    support = ref > L                                             # подошли сверху → поддержка, снизу → сопротивление
    if support:                                                   # зеркалим: поддержка разбирается как сопротивление
        o, h, l, cl, L = -o, -l, -h, -cl, -L
        rsi, slope = 100 - rsi, -slope
    tol = ROUND_TOL_ATR * atr
    rng = max(h[-1] - l[-1], 1e-12)
    body = abs(cl[-1] - o[-1]) / rng
    uw = (h[-1] - max(o[-1], cl[-1])) / rng
    ph, pc = h[:-1], cl[:-1]
    touched = ph >= L - tol
    tests = int(touched.sum())                                    # сколько прошлых свечей доставали до уровня
    rejects = int((touched & (pc < L)).sum())                     # ...и закрылись, не пробив его
    rising = l[-5:].min() > l[-10:-5].min()                       # минимумы повышаются (поджимают к уровню)

    # --- сила подхода (в зеркале движение к уровню — всегда «вверх») ---
    bodies = np.abs(cl - o) / atr
    sig_atr = float((h[-1] - l[-1]) / atr)                        # размер сигнальной свечи в ATR
    imp = float((cl[-2] - cl[-7]) / atr)                          # путь к уровню за 5 свечей до сигнальной, в ATR
    streak = 0                                                    # свечей подряд к уровню перед сигнальной
    for i in range(len(cl) - 2, -1, -1):
        if cl[i] > o[i]:
            streak += 1
        else:
            break
    b_new, b_old = float(bodies[-4:-1].mean()), float(bodies[-7:-4].mean())
    fading = bool(imp > 0.5 and b_old > 0 and b_new < ROUND_FADE_RATIO * b_old)   # тела у уровня заметно меньше
    strong = bool(imp >= ROUND_IMPULSE_ATR or streak >= ROUND_STREAK_MIN)

    # --- сценарий ОТСКОК (против подхода) ---
    s_rev, why_rev = 0, None
    if h[-1] > L + 0.05 * atr and cl[-1] < L:
        s_rev, why_rev = 3, "ROUND_FAKEOUT"                       # проколол уровень и закрылся обратно
    elif h[-1] >= L - tol and cl[-1] < L and uw >= 0.4 and cl[-1] < o[-1]:
        s_rev, why_rev = 2, "ROUND_REJECT"                        # тень в уровень, свеча от уровня
    s_rev += (rejects >= 1) + (rejects >= 3)                      # уровень уже держал
    if tests and h[-1] < L and h[-1] < ph[touched].max():
        s_rev += 1                                                # максимумы ниже прошлого касания — сила уходит
    s_rev += rsi >= 65
    s_rev -= slope > 0.3                                          # сильный тренд в уровень — отскок слабее
    s_rev += bonus                                                # сильный уровень держит чаще
    s_rev += fading                                               # подход затухает — уровень скорее удержит
    if why_rev in ("ROUND_FAKEOUT", "ROUND_REJECT") and sig_atr < ROUND_SMALL_CANDLE:
        s_rev -= 1                                                # крошечная свеча — отбой неубедителен
    if why_rev is None and s_rev >= ROUND_MIN_SCORE:
        why_rev = "ROUND_FADE"

    # --- сценарий ПРОБОЙ (по ходу подхода) ---
    s_brk, why_brk = 0, None
    brk_dist = 0.1 * (1 + bonus) * atr                            # сильный уровень: пробой подтверждается дальше
    if cl[-1] > L + brk_dist and o[-1] < L + brk_dist and body >= 0.5 and cl[-1] > o[-1]:
        s_brk, why_brk = 2, "ROUND_BREAK"                         # закрылись за уровнем сильной свечой
    s_brk += (tests >= 2) + rising + (slope > 0.1)
    if why_brk is None and rising and tests >= 2 and L - tol <= cl[-1] <= L and cl[-1] > o[-1]:
        why_brk = "ROUND_PRESS"                                   # давят в уровень повышающимися минимумами
    s_brk -= 2 * (rsi >= 75)                                      # перекуплено — пробой ненадёжен
    if why_brk == "ROUND_BREAK":
        if sig_atr < ROUND_SMALL_CANDLE:
            s_brk -= 1                                            # крошечная свеча за уровнем — пробой неубедителен
        strong = strong or sig_atr >= ROUND_BIG_CANDLE
    if strong and ROUND_IMPULSE_MODE == "break":
        s_brk += 1                                                # сильный подход — уровень скорее пробьют
    elif strong and ROUND_IMPULSE_MODE == "fade":
        s_rev += 1                                                # сильный подход — скорее откат

    if why_rev and s_rev >= ROUND_MIN_SCORE and s_rev - s_brk >= 2:
        d, why, sc = "SELL", why_rev, s_rev
    elif why_brk and s_brk >= ROUND_MIN_SCORE and s_brk - s_rev >= 2:
        d, why, sc = "BUY", why_brk, s_brk
    else:
        return None
    if support:
        d, L = ("BUY" if d == "SELL" else "SELL"), -L
    return {"dir": d, "why": why, "score": int(sc), "level": float(L),
            "kind": "support" if support else "resistance", "tests": tests, "zeros": int(zeros),
            "imp": round(imp, 2), "sig_atr": round(sig_atr, 2), "streak": int(streak), "fading": fading, "strong": strong}


REASON_TRANSLATE_RU.update({
    "ROUND_FAKEOUT": "Нулевой уровень: ложный пробой — цена вернулась за уровень",
    "ROUND_REJECT": "Нулевой уровень: отбой — тень в уровень, свеча от уровня",
    "ROUND_FADE": "Нулевой уровень: уровень держит, импульс к нему слабеет",
    "ROUND_BREAK": "Нулевой уровень: пробой — закрытие за уровнем сильной свечой",
    "ROUND_PRESS": "Нулевой уровень: давление — минимумы растут, цену поджимают к уровню",
    "ROUND_Z3": "Сильный уровень «000»",
    "ROUND_Z4": "Очень сильный уровень «0000»",
    "ROUND_AGAINST": "⚠️ Против нулевого уровня: у уровня ожидается движение в другую сторону",
    "ROUND_IMPULSE": "Сильный импульс к уровню",
    "ROUND_FADING": "Импульс к уровню затухает",
    "ROUND_FAKEOUT_MB": "Нулевой уровень: ложный пробой за несколько свечей — цена проколола уровень и вернулась",
})


# ====================== ЛОЖНЫЙ ПРОБОЙ ЗА НЕСКОЛЬКО СВЕЧЕЙ (14.12.2026) ======================
# Обычный ROUND_FAKEOUT видит только прокол и возврат на одной (сигнальной) свече. Этот вариант ловит случаи,
# когда цена 1..ROUND_FAKEOUT_BARS−1 свечей закрывалась за уровнем, а сигнальная свеча закрылась обратно —
# туда, где цена была до пробоя. Сигнал один раз, на свече возврата; этот разбор идёт раньше обычного.
# Проверка на архиве 14.12 (OTC 23 пары, 05–14.12; реальные 8 пар, 31.08–11.12; уровни «00» и «000»;
# возврат за 2/3/5 свечей; экспирации 1–5 мин): везде 49–50%, как и у ложного пробоя на одной свече.
# Включено по решению владельца для живой проверки: в CSV у таких сигналов round_why = ROUND_FAKEOUT_MB.
ROUND_FAKEOUT_BARS = 3          # 1 = выключено (только ложный пробой на сигнальной свече); 2–5 — окно поиска прокола


def _round_fakeout_mb(d1):
    """Ложный пробой нулевого уровня с возвратом за несколько свечей: цена была по одну сторону уровня,
    1..ROUND_FAKEOUT_BARS−1 свечей закрывалась за ним, и сигнальная свеча закрылась обратно.
    Срабатывает один раз — на свече возврата. Формат ответа — как у _round_signal."""
    K = int(ROUND_FAKEOUT_BARS)
    if K < 2 or len(d1) < max(ROUND_LOOK + 25, K + 30):
        return None
    atr = float(d1["atr"].iloc[-2])
    cl = d1["close"].values.astype(float)
    if not atr > 0 or cl[-1] < ROUND_MIN_PRICE:
        return None
    unit = 10.0 ** -min(_price_digits(cl), ROUND_MAX_DIGITS)
    for z in (4, 3, 2):                                           # сначала сильные уровни
        step = unit * 10 ** z
        for side in (1, -1):                                      # 1: пробой вверх и возврат вниз → SELL
            L = (math.floor(cl[-2] / step + 1e-9) if side == 1 else math.ceil(cl[-2] / step - 1e-9)) * step
            beyond = (cl[-2] - L) * side > 0                      # предыдущая свеча закрылась за уровнем
            back = (cl[-1] - L) * side < 0                        # сигнальная закрылась обратно
            before = [(cl[-1 - j] - L) * side < 0 for j in range(2, K + 1)]   # где была цена до пробоя
            if beyond and back and any(before):
                k0 = before.index(True)                           # сколько свечей цена держалась за уровнем
                if all((cl[-2 - j] - L) * side > 0 for j in range(k0)):
                    return {"dir": "SELL" if side == 1 else "BUY", "why": "ROUND_FAKEOUT_MB",
                            "score": 3 + ROUND_STRONG_BONUS.get(z, 0), "level": round(L, 10),
                            "kind": "resistance" if side == 1 else "support", "tests": 0, "zeros": z, "imp": 0.0,
                            "sig_atr": round(float((d1["high"].iloc[-1] - d1["low"].iloc[-1]) / atr), 2),
                            "streak": int(k0 + 1), "fading": False, "strong": False}
    return None


_round_signal_1bar = _round_signal


def _round_signal(d1):
    """Сначала ложный пробой за несколько свечей (иначе возврат за уровень читается как «пробой поддержки»),
    потом обычный разбор уровня."""
    r = _round_fakeout_mb(d1) if ROUND_FAKEOUT_BARS > 1 else None
    return r if r is not None else _round_signal_1bar(d1)


# ====================== НУЛЕВЫЕ УРОВНИ НА СТАРШИХ ТАЙМФРЕЙМАХ (13.12.2026) ======================
# К разбору уровня по M1 добавляется:
#   • история уровня: сколько раз цена касалась его на M5 за день и на M15 за неделю, сколько раз уровень
#     удержал цену (отбой: бар коснулся и закрылся на прежней стороне) и сколько раз его пробили;
#   • тренд M15 и H1: идёт ли сигнал против сильного тренда (например, отбой вниз при сильном росте M15).
# Проверка на архиве 13.12 (77 тыс. сигналов уровней на реальных парах, 41 тыс. на OTC, подбор/проверка/тест):
# ни один из этих признаков не изменил результат (везде 47–51%). Поэтому по умолчанию — только отметка в Telegram
# и запись в CSV (round_htf_*), сигналы не меняются. "filter" включает отсев — сначала проверить по result_live.
ROUND_HTF_ENABLED   = False     # считать историю уровня и тренд старших ТФ
ROUND_HTF_MODE      = "note"   # "note" = только отметка и запись; "filter" = не давать ROUND-сигнал при block=True
ROUND_HTF_M5_BARS   = 288      # M5 за сутки
ROUND_HTF_M15_BARS  = 480      # M15 за неделю (5 торговых дней)
ROUND_HTF_TOL_ATR   = 0.1      # касание = бар подошёл к уровню ближе 0.1 ATR своего ТФ
ROUND_HTF_MIN_HELD  = 2        # «уровень работал» = удержал цену не меньше 2 раз и чаще, чем его пробивали
ROUND_HTF_STRONG_SLOPE = 0.3   # «сильный тренд» = тренд есть и наклон EMA21 за 5 баров ≥ 0.3 ATR
# Что отсеивается в режиме "filter" (каждое условие отдельно):
ROUND_HTF_BLOCK_AGAINST = False  # сигнал против сильного тренда M15/H1
ROUND_HTF_BLOCK_BROKEN  = False   # отбой от уровня, который на M15 за неделю чаще пробивали, чем он держал
ROUND_HTF_REQUIRE_HELD  = True  # отбой — только от уровня, который чаще удерживал цену (M5 за день или M15 за неделю);
                                 # на пробой и поджим не действует: там «держал» — довод против пробоя
_ROUND_HTF_COLS = ("round_htf_m5_touch", "round_htf_m5_held", "round_htf_m5_broken",
                   "round_htf_m15_touch", "round_htf_m15_held", "round_htf_m15_broken",
                   "round_htf_t15", "round_htf_s15", "round_htf_t60", "round_htf_s60",
                   "round_htf_against", "round_htf_held", "round_htf_block")
_ROUND_HTF_CACHE = {}

REASON_TRANSLATE_RU.update({
    "ROUND_HTF_HELD": "Уровень раньше чаще удерживал цену, чем его пробивали (M5 за день / M15 за неделю)",
    "ROUND_HTF_BROKEN": "На M15 за неделю уровень чаще пробивали, чем он держал",
    "ROUND_HTF_AGAINST": "⚠️ Сигнал против сильного тренда M15/H1",
    "ROUND_HTF_BLOCKED": "Сигнал уровня отсеян: старшие ТФ против",
})


def _round_htf_bars(pair, interval, n, ttl):
    """Свечи старшего ТФ для истории уровня. Свой кэш: общий кэш _get_closed хранит другое число свечей."""
    key, now_m = (pair, interval, n), time.monotonic()
    hit = _ROUND_HTF_CACHE.get(key)
    if hit and now_m - hit[0] < ttl:
        return hit[1]
    df, err = _fetch(pair, interval, n)
    if df is None or df.empty:
        return None
    df = _closed_only(df, _TF_MIN[interval])
    _ROUND_HTF_CACHE[key] = (now_m, df)
    return df


def _level_history(df, L, kind):
    """(касаний, удержаний, пробоев) уровня L по закрытым барам df. kind: resistance — цена под уровнем, support — над."""
    if df is None or len(df) < 20:
        return None, None, None
    d = _prep(df)
    tol = ROUND_HTF_TOL_ATR * float(d["atr"].iloc[-1])
    hi, lo, cl = d["high"].values, d["low"].values, d["close"].values
    touch = (hi >= L - tol) & (lo <= L + tol)
    held = touch & ((cl < L) if kind == "resistance" else (cl > L))
    return int(touch.sum()), int(held.sum()), int((touch & ~held).sum())


def _trend_slope(d):
    t, s = _htf_trend(d)
    return int(t), round(float(s), 2)


def _round_htf(pair, rnd, raw15):
    L, kind = rnd["level"], rnd["kind"]
    sgn = 1 if rnd["dir"] == "BUY" else -1
    m5 = _round_htf_bars(pair, "5min", ROUND_HTF_M5_BARS, ttl=300)
    m15w = _round_htf_bars(pair, "15min", ROUND_HTF_M15_BARS, ttl=900)
    out = {}
    out["htf_m5_touch"], out["htf_m5_held"], out["htf_m5_broken"] = _level_history(m5, L, kind)
    out["htf_m15_touch"], out["htf_m15_held"], out["htf_m15_broken"] = _level_history(m15w, L, kind)
    out["htf_t15"], out["htf_s15"] = _trend_slope(_prep(raw15))
    h1 = None
    if m15w is not None and len(m15w) >= 240:
        h1 = m15w.set_index(pd.to_datetime(m15w["dt_utc"], utc=True)).resample("60min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "dt_utc": "count"})
        h1 = h1[h1["dt_utc"] == 4].drop(columns="dt_utc").reset_index().rename(columns={"index": "dt_utc"})
    out["htf_t60"], out["htf_s60"] = _trend_slope(_prep(h1)) if h1 is not None and len(h1) >= 60 else (0, 0.0)
    strong = lambda t, s: t == -sgn and abs(s) >= ROUND_HTF_STRONG_SLOPE
    against = strong(out["htf_t15"], out["htf_s15"]) or strong(out["htf_t60"], out["htf_s60"])
    held_ok = any((h or 0) >= ROUND_HTF_MIN_HELD and (h or 0) > (b or 0)        # держал чаще, чем пробивали
                  for h, b in ((out["htf_m5_held"], out["htf_m5_broken"]), (out["htf_m15_held"], out["htf_m15_broken"])))
    broken_more = (out["htf_m15_broken"] or 0) > (out["htf_m15_held"] or 0)
    rebound = rnd["why"] in ("ROUND_FAKEOUT", "ROUND_REJECT", "ROUND_FADE")
    out["htf_against"] = bool(against)
    out["htf_held"] = bool(held_ok)
    out["htf_block"] = bool((ROUND_HTF_BLOCK_AGAINST and against)
                            or (ROUND_HTF_BLOCK_BROKEN and rebound and broken_more)
                            or (ROUND_HTF_REQUIRE_HELD and rebound and not held_ok))
    rs = []
    if against:
        rs.append("ROUND_HTF_AGAINST")
    if held_ok:
        rs.append("ROUND_HTF_HELD")
    elif rebound and broken_more:
        rs.append("ROUND_HTF_BROKEN")
    out["reasons"] = rs
    return out


# ====================== НОВЫЕ СЦЕНАРИИ НУЛЕВЫХ УРОВНЕЙ (13.12.2026) ======================
# МАГНИТ — цена в 0,5–2 ATR от уровня и за 3 свечи прошла к нему ≥ 0,5 ATR → ставка, что дойдёт (к уровню).
# РЕТЕСТ — за последние 10 минут закрытие перешло уровень, цена вернулась к нему (≤ 0,15 ATR) и свеча
#          оттолкнулась → по направлению пробоя.
# СЖАТИЕ — 5 свечей в диапазоне ≤ 1,5 ATR вплотную к уровню (≤ 0,3 ATR), закрытий за уровнем нет → в сторону пробоя.
# КОРИДОР — цена в нижних 20% промежутка между двумя «00» → вверх к верхнему, в верхних 20% → вниз к нижнему.
# Проверка на архиве 13.12 (OTC 16 пар и 8 реальных, подбор/проверка/тест, вход на 1 мин позже): все четыре ≈50%
# (лучшие на тесте OTC: сжатие 52,1%, коридор 50,8%, ретест 49,4%, магнит 47,9%), безубыточность 54,1% не достигнута.
# Поэтому по умолчанию — только журнал round_extra.csv (в Telegram не идёт). Итог вживую: print(round_extra_report()).
ROUND_EXTRA_MODE = "journal"    # "off" — не считать; "journal" — только журнал; "signal" — в режиме ROUND_ONLY,
                                # если классического сценария у уровня нет, сигнал даёт первый из новых
ROUND_EXTRA_SCENARIOS = ["ROUND_RETEST", "ROUND_SQUEEZE", "ROUND_MAGNET", "ROUND_CORRIDOR"]   # порядок = приоритет
ROUND_EXTRA_PRIORITY = "classic"   # "classic" — сначала классический сценарий уровня (ложный пробой, отбой, затухание,
                                   # пробой, поджим), новый — только если классического нет; "extra" — сначала новый
ROUND_MAGNET_MIN_ATR, ROUND_MAGNET_MAX_ATR, ROUND_MAGNET_APPROACH_ATR = 0.5, 2.0, 0.5
ROUND_RETEST_MAX_MIN, ROUND_RETEST_TOL_ATR = 10, 0.15
ROUND_SQUEEZE_BARS, ROUND_SQUEEZE_RANGE_ATR, ROUND_SQUEEZE_GAP_ATR = 5, 1.5, 0.3
ROUND_CORRIDOR_EDGE = 0.2
# Коридор как добавка к FORCED (режим перевеса индикаторов, ROUND_ONLY = False). Нужен ROUND_EXTRA_MODE ≠ "off"
# и "ROUND_CORRIDOR" в ROUND_EXTRA_SCENARIOS. На архиве коридор ≈50,8% (не подтверждён) — включено для живой проверки.
ROUND_CORRIDOR_FORCED = True    # True — коридор добавляет очки к перевесу FORCED; False — только запись в журнал
ROUND_CORRIDOR_WEIGHT = 2       # сколько очков перевеса даёт коридор в свою сторону (перевес обычно 1–13)
ROUND_EXTRA_LOG = os.path.join(os.path.dirname(LOG_FILE), "round_extra.csv")
_ROUND_EXTRA_LAST = {}
_ROUND_EXTRA_LOCK = threading.Lock()

REASON_TRANSLATE_RU.update({
    "ROUND_MAGNET": "Нулевой уровень: магнит — цена идёт к уровню",
    "ROUND_RETEST": "Нулевой уровень: ретест — уровень пробит, цена вернулась к нему и оттолкнулась",
    "ROUND_SQUEEZE": "Нулевой уровень: сжатие — узкий диапазон вплотную к уровню, ждём пробой",
    "ROUND_CORRIDOR": "Нулевой уровень: коридор — цена у границы между двумя уровнями, ход к другой",
    "ROUND_CORRIDOR_AGAINST": "⚠️ Против коридора: цена у границы коридора, ожидается ход в другую сторону",
})


def _round_extra(d1):
    """Новые сценарии по закрытым свечам M1 (после _prep). Список [{"dir","why","level"}] в порядке приоритета."""
    n = max(ROUND_RETEST_MAX_MIN + 2, ROUND_SQUEEZE_BARS + 1, 5)
    if len(d1) < n + 20:
        return []
    atr = float(d1["atr"].iloc[-2])
    if not atr > 0 or float(d1["close"].iloc[-1]) < ROUND_MIN_PRICE:
        return []
    o, h, l, cl = (d1[k].values.astype(float) for k in ("open", "high", "low", "close"))
    c = cl[-1]
    step = 10.0 ** -min(_price_digits(cl), ROUND_MAX_DIGITS) * 100            # уровни «00»
    up, dn = math.ceil(c / step - 1e-9) * step, math.floor(c / step + 1e-9) * step
    found = {}
    # магнит
    d_up, d_dn = (up - c) / atr, (c - dn) / atr
    toward, dist, lv = (1, d_up, up) if d_up <= d_dn else (-1, d_dn, dn)
    if ROUND_MAGNET_MIN_ATR <= dist <= ROUND_MAGNET_MAX_ATR and (c - cl[-4]) / atr * toward >= ROUND_MAGNET_APPROACH_ATR:
        found["ROUND_MAGNET"] = (toward, lv)
    # ретест
    for side in (1, -1):
        L = dn if side == 1 else up
        was_other = any((cl[-1 - k] - L) * side < 0 for k in range(2, ROUND_RETEST_MAX_MIN + 1))
        touch = (l[-1] - L) <= ROUND_RETEST_TOL_ATR * atr if side == 1 else (L - h[-1]) <= ROUND_RETEST_TOL_ATR * atr
        if was_other and touch and (c - L) * side > 0 and (c - o[-1]) * side > 0:
            found.setdefault("ROUND_RETEST", (side, L))
    # сжатие
    k = ROUND_SQUEEZE_BARS
    hh, ll, cmax, cmin = h[-k:].max(), l[-k:].min(), cl[-k:].max(), cl[-k:].min()
    if hh - ll <= ROUND_SQUEEZE_RANGE_ATR * atr:
        if cmax < up and up - hh <= ROUND_SQUEEZE_GAP_ATR * atr:
            found["ROUND_SQUEEZE"] = (1, up)
        elif cmin > dn and ll - dn <= ROUND_SQUEEZE_GAP_ATR * atr:
            found["ROUND_SQUEEZE"] = (-1, dn)
    # коридор
    pos = (c - dn) / step
    if pos <= ROUND_CORRIDOR_EDGE:
        found["ROUND_CORRIDOR"] = (1, up)
    elif pos >= 1 - ROUND_CORRIDOR_EDGE:
        found["ROUND_CORRIDOR"] = (-1, dn)
    return [{"dir": "BUY" if found[w][0] > 0 else "SELL", "why": w, "level": float(found[w][1])}
            for w in ROUND_EXTRA_SCENARIOS if w in found]


def _round_extra_journal(pair, bar_close, rx, price):
    """Пишет в round_extra.csv только первую свечу каждой серии (как проверялось на архиве)."""
    rows = []
    for x in rx:
        key = (pair, x["why"])
        last = _ROUND_EXTRA_LAST.get(key)
        _ROUND_EXTRA_LAST[key] = (bar_close, x["dir"])
        if last and last[1] == x["dir"] and bar_close - last[0] <= pd.Timedelta(minutes=1):
            continue
        rows.append({"timestamp_utc": bar_close.isoformat(), "pair": pair, "scenario": x["why"],
                     "direction": x["dir"], "level": x["level"], "price": price})
    if not rows:
        return
    with _ROUND_EXTRA_LOCK:
        head = not os.path.exists(ROUND_EXTRA_LOG)
        pd.DataFrame(rows).to_csv(ROUND_EXTRA_LOG, mode="a", header=head, index=False)


def round_extra_report(expiries=(1, 2, 3, 5), days=None):
    """print(round_extra_report()) — новые сценарии уровней по журналу и архиву свечей PO.
    «вход позже» = цена через минуту после закрытия сигнальной свечи (как реальный вход с задержкой)."""
    try:
        j = pd.read_csv(ROUND_EXTRA_LOG)
    except Exception:
        return "Журнал новых сценариев пока пуст."
    j["ts"] = pd.to_datetime(j["timestamp_utc"], utc=True).dt.tz_localize(None)
    if days:
        j = j[j["ts"] >= j["ts"].max() - pd.Timedelta(days=days)]
    res = []
    for pair, g in j.groupby("pair"):
        arch = PO._arch_get(TV_MAP[pair][0]) if pair in TV_MAP else None
        if arch is None or arch.empty:
            continue
        close = arch["close"]
        close = close[~close.index.duplicated(keep="last")]
        sg = np.where(g["direction"] == "BUY", 1, -1)
        for e in expiries:
            for late in (0, 1):                      # метка свечи = её начало: закрытие сигнальной = ts − 1 мин
                p0 = close.reindex(g["ts"] - pd.Timedelta(minutes=1 - late)).values
                p1 = close.reindex(g["ts"] - pd.Timedelta(minutes=1 - late - e)).values
                mv = np.sign(p1 - p0) * sg
                ok = np.isfinite(mv) & (mv != 0)
                for sc, mk, m in zip(g["scenario"].values[ok], ["OTC" if pair.endswith(" OTC") else "REAL"] * ok.sum(), mv[ok]):
                    res.append((sc, mk, e, late, m > 0))
    if not res:
        return f"В журнале {len(j)} записей, но исходов ещё нет (нужен архив свечей после сигнала)."
    r = pd.DataFrame(res, columns=["scenario", "market", "exp", "late", "win"])
    out = [f"Новые сценарии уровней: {len(j)} записей в журнале. Безубыточность: 54,1% при 85%, 52,1% при 92%."]
    for (sc, mk), g in r.groupby(["scenario", "market"]):
        parts = []
        for e in expiries:
            x = g[(g["exp"] == e) & (g["late"] == 1)]
            if len(x):
                w = int(x["win"].sum()); lo, hi = _ci(w, len(x))
                parts.append(f"{e}м {w / len(x) * 100:.1f}% (n={len(x)}, ДИ {lo:.0f}–{hi:.0f})")
        out.append(f"{REASON_TRANSLATE_RU.get(sc, sc).split(':')[-1].split('—')[0].strip()} [{mk}], вход позже: " + "; ".join(parts))
    return "\n".join(out)


def _round_note(rnd, direction):
    """Причины для Telegram и колонки CSV: что говорит нулевой уровень про сигнал direction."""
    cols = dict.fromkeys(("round_dir", "round_why", "round_agree", "round_score", "round_level",
                          "round_kind", "round_tests", "round_zeros", "round_imp", "round_sig_atr",
                          "round_streak", "round_fading", "round_strong") + _ROUND_HTF_COLS)
    if not rnd or direction not in ("BUY", "SELL"):
        return [], cols
    agree = rnd["dir"] == direction
    cols.update(round_dir=rnd["dir"], round_why=rnd["why"], round_agree=agree, round_score=rnd["score"],
                round_level=rnd["level"], round_kind=rnd["kind"], round_tests=rnd["tests"], round_zeros=rnd["zeros"],
                round_imp=rnd["imp"], round_sig_atr=rnd["sig_atr"], round_streak=rnd["streak"],
                round_fading=rnd["fading"], round_strong=rnd["strong"])
    rs = [rnd["why"] if agree else "ROUND_AGAINST"]
    htf = rnd.get("htf") or {}
    cols.update({k: htf.get(k[6:]) for k in _ROUND_HTF_COLS})          # round_htf_* → ключи без «round_»
    rs += htf.get("reasons", [])
    if rnd["strong"]:
        rs.append("ROUND_IMPULSE")
    elif rnd["fading"]:
        rs.append("ROUND_FADING")
    if rnd["zeros"] >= 3:
        rs.append(f"ROUND_Z{rnd['zeros']}")
    return rs, cols


def _wilson_low(w, n, z=1.96):
    if n == 0:
        return float("nan")
    p = w / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n) * 100


def backtest_round(market="OTC", pairs=None, n_bars=20000, expiries=(1, 2, 3, 5), cooldown=2):
    """Проверка сигналов нулевых уровней на архиве M1. Первые 60% истории и последние 40% — отдельно:
    верить можно только тому, что держится в ОБЕИХ частях. Окна со «ступеньками» цены пропускаются."""
    market = market.upper()
    if pairs is None:
        allp = list(EVERY_CANDLE_PAIRS)
        pairs = {"REAL": [p for p in allp if not p.endswith(" OTC")],
                 "OTC": [p for p in allp if p.endswith(" OTC")]}.get(market, allp)
    rows = []
    for pair in pairs:
        r1, e1 = _fetch_hist(pair, "1min", n_bars)
        if r1 is None:
            print(f"❌ {pair}: {e1}")
            continue
        d1 = _prep(_closed_only(r1, 1))
        if len(d1) < 500:
            continue
        o, cl, dt = d1["open"].values, d1["close"].values, d1["dt_utc"].values
        med = (d1["high"] - d1["low"]).rolling(30, min_periods=5).median().values
        jump = np.r_[False, np.abs(o[1:] - cl[:-1]) > 4 * np.maximum(med[1:], 1e-12)]
        cut, last = int(len(d1) * 0.6), -10**9
        for t in range(60, len(d1) - max(expiries)):
            if t - last <= cooldown or jump[t - 20:t + max(expiries) + 1].any():
                continue
            if dt[t] - dt[t - 40] != np.timedelta64(40, "m"):       # дыра в данных
                continue
            r = _round_signal(d1.iloc[t - 59:t + 1])
            if not r:
                continue
            last = t
            sg = 1 if r["dir"] == "BUY" else -1
            for e in expiries:
                if dt[t + e] - dt[t] != np.timedelta64(e, "m"):
                    continue
                mv = (cl[t + e] - cl[t]) * sg
                if mv != 0:
                    rows.append((pair, r["why"], r["kind"], e, "подбор" if t < cut else "проверка", mv > 0, r["zeros"],
                                 "сильный" if r["strong"] else ("затухает" if r["fading"] else "обычный")))
        print(f"✓ {pair}: {len(d1)} минут, сигналов {sum(1 for x in rows if x[0] == pair) // max(1, len(expiries))}")
    if not rows:
        print("Сигналов нет.")
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["pair", "why", "kind", "expiry", "part", "win", "zeros", "approach"])
    out = []
    for keys, g in df.groupby(["why", "expiry", "part"]):
        out.append((*keys, len(g), g["win"].mean() * 100, _wilson_low(int(g["win"].sum()), len(g))))
    for (w, a), ga in df.groupby(["why", "approach"]):
        for keys, g in ga.groupby(["expiry", "part"]):
            out.append((f"{w} | подход {a}", *keys, len(g), g["win"].mean() * 100, _wilson_low(int(g["win"].sum()), len(g))))
    for z, gz in df.groupby("zeros"):
        for keys, g in gz.groupby(["expiry", "part"]):
            out.append((f"уровень {'0' * int(z)}", *keys, len(g), g["win"].mean() * 100, _wilson_low(int(g["win"].sum()), len(g))))
    for keys, g in df.groupby(["expiry", "part"]):
        out.append(("ВСЕ", *keys, len(g), g["win"].mean() * 100, _wilson_low(int(g["win"].sum()), len(g))))
    res = pd.DataFrame(out, columns=["сценарий", "эксп", "часть", "n", "win%", "нижняя граница%"]).round(1)
    print("Безубыточность при выплате 85% — 54,1%. Смотрите нижнюю границу и обе части.")
    return res.pivot_table(index=["сценарий", "эксп"], columns="часть", values=["n", "win%", "нижняя граница%"])


def analyze_pair_every_candle(pair):
    raw1, err = _get_closed(pair, "1min", 150, ttl=0)
    if raw1 is None:
        return None, f"Нет данных для {pair}: {err}"
    raw5, err = _get_closed(pair, "5min", 120, ttl=120)
    if raw5 is None:
        return None, f"Нет данных M5 для {pair}: {err}"
    raw15, err = _get_closed(pair, "15min", 240, ttl=240)
    if raw15 is None:
        return None, f"Нет данных M15 для {pair}: {err}"
    if raw1.empty:
        return None, f"Нет данных для {pair}."

    now = datetime.now(timezone.utc)
    if (now - (raw1["dt_utc"].iloc[-1] + pd.Timedelta(minutes=1))).total_seconds() > 180:
        return None, "⚠️ Нет свежих котировок (рынок закрыт или задержка данных)."

    res = _decide(pair, raw1, raw5, raw15, now=now, enforce_fresh=True)
    rnd = (_round_signal(_prep(raw1)) if (ROUND_ENABLED or ROUND_ONLY) and res.get("bar_close") is not None
           else None)
    if rnd and ROUND_HTF_ENABLED:                                   # история уровня и тренд старших ТФ
        try:
            rnd["htf"] = _round_htf(pair, rnd, raw15)
        except Exception as e:
            print(f"⚠️ уровни на старших ТФ ({pair}):", e)
    rx = []
    if ROUND_EXTRA_MODE != "off" and res.get("bar_close") is not None:      # новые сценарии уровней
        try:
            d1x = _prep(raw1)
            rx = _round_extra(d1x)
            if rx:
                _round_extra_journal(pair, res["bar_close"], rx, float(d1x["close"].iloc[-1]))
        except Exception as e:
            print(f"⚠️ новые сценарии уровней ({pair}):", e)
    res["round"] = rnd
    res["round_extra"] = rx
    live_px, live_ts = globals().get("_po_live_price", lambda p: (None, None))(pair)   # текущая цена из потока
    res["entry_live"] = live_px
    _track = globals().get("_po_track_live", lambda *a: None)
    p_up = _quant_p_up(raw1, raw5, raw15) if res.get("bar_close") is not None else None

    if ROUND_ONLY and res.get("dir") in ("BUY", "SELL"):          # режим «только уровни»: A/B не дают сигналов
        res.update(dir="NONE", prob=50.0, expiry=None, setup=None)

    # 1) Основные A/B-сигналы: AI Decision Brain принимает решение ДО записи в CSV.
    if res.get("dir") in ("BUY", "SELL"):
        brain = ai_decision_brain(raw1, raw5, raw15, res)
        res["ai_brain"] = brain
        res["model_p"] = p_up
        if brain["action"] == "BLOCK":
            res.update(dir="NONE", expiry=None, is_new=False,
                       reasons=list(res.get("reasons", [])) + ["AI_BRAIN_BLOCK", brain["reason"]])
            res["grade"] = "BLOCKED"
            res["model_conf"] = brain.get("quant_confidence")
            res["model_dir"] = brain.get("quant_direction")
            return res, None  # Не пропускаем заблокированный A/B в ветку C/QUANT.

        # Рейтинг меняется только для отображения качества; expiry не трогаем.
        res["prob"] = float(np.clip(brain.get("score", res["prob"]), 50.0, 90.0))
        rn, rcols = _round_note(rnd, res["dir"])                 # нулевой уровень: только отметка, решение за сетапом
        rs0 = list(res.get("reasons", []))
        res["reasons"] = rs0[:1] + rn + rs0[1:]
        with _DECISION_LOCK:
            bc, last = res["bar_close"], _LAST_LOGGED.get(pair)
            if last is not None and bc == last:
                pass
            elif last is not None and (bc - last) < pd.Timedelta(minutes=COOLDOWN_MIN):
                res.update(dir="NONE", prob=50.0, expiry=None, reasons=["COOLDOWN"])
            else:
                indicators = {
                    "setup": res["setup"], "points": res["points"],
                    "atr_pct": res["atr_pct"], "trend_m1": res.get("trend_m1"), "trend_m5": res["trend_m5"],
                    "trend_m15": res["trend_m15"], "trend_m30": res.get("trend_m30"), "agree": res["agree"],
                    "model_p": p_up,
                    "memory_features": _features(raw1, raw5, raw15),
                    "ai_brain_action": brain["action"],
                    "ai_brain_reason": brain["reason"],
                    "ai_brain_score": brain["score"],
                    "ai_learning_p": brain.get("learning_win_probability"),
                    "reasons": json.dumps(res["reasons"], ensure_ascii=False),
                    "entry_live": live_px, "entry_live_utc": live_ts.isoformat() if live_ts else None,
                    **rcols,
                }
                log_signal(pair, res["dir"], res["prob"], res["expiry"],
                           res["entry_price"], indicators, ts=bc.to_pydatetime())
                _track(pair, res["dir"], res["expiry"], res["setup"], bc.to_pydatetime(), live_px, live_ts)
                _LAST_LOGGED[pair] = bc
                res["is_new"] = True

        if res["dir"] in ("BUY", "SELL"):
            res["grade"] = _grade(res["prob"])
            if p_up is not None:
                res["model_conf"] = max(p_up, 1.0 - p_up)
                res["model_dir"] = "BUY" if p_up >= 0.5 else "SELL"
            return res, None

    # 2) C/QUANT-сигналы: оставляем исходную логику PATCH v8 без изменений.
    if ("STALE_SIGNAL" in res["reasons"] or "NO_DATA" in res["reasons"] or "PRICE_STEP" in res["reasons"]
            or res["bar_close"] is None):
        return res, None

    warns = [r for r in res["reasons"]
             if r in ("OUT_OF_SESSION", "LOW_VOLATILITY", "SPIKE", "COOLDOWN")]
    if ROUND_ONLY:                                                 # сигнал только от нулевого уровня
        use_extra = ROUND_EXTRA_MODE == "signal" and rx and (not rnd or ROUND_EXTRA_PRIORITY == "extra")
        if use_extra:                                              # новый сценарий (см. ROUND_EXTRA_PRIORITY)
            direction, lean, passes, tag, why = rx[0]["dir"], None, True, "ROUND", rx[0]["why"]
        elif rnd:
            direction, lean, passes, tag, why = rnd["dir"], rnd["score"], True, "ROUND", rnd["why"]
        else:
            direction, lean, passes, tag, why = None, None, False, "ROUND", "NO_ROUND_LEVEL"
    elif p_up is not None:
        direction, conf = ("BUY" if p_up >= 0.5 else "SELL"), max(p_up, 1.0 - p_up)
        passes, tag, why = conf >= QUANT_MIN_CONF, "QUANT", "QUANT_MODEL"
        res["model_conf"] = conf
        lean = None
    else:
        direction, lean = _lean_direction(raw1, raw5, raw15)
        if rnd:                                                  # нулевой уровень — добавка к перевесу индикаторов
            s = (lean if direction == "BUY" else -lean) + ROUND_WEIGHT * rnd["score"] * (1 if rnd["dir"] == "BUY" else -1)
            if s != 0:
                direction = "BUY" if s > 0 else "SELL"
            lean = int(round(abs(s)))
        cor = next((x for x in rx if x["why"] == "ROUND_CORRIDOR"), None) if ROUND_CORRIDOR_FORCED else None
        if cor:                                                  # коридор между «00» — ещё одна добавка к перевесу
            s = (lean if direction == "BUY" else -lean) + ROUND_CORRIDOR_WEIGHT * (1 if cor["dir"] == "BUY" else -1)
            if s != 0:
                direction = "BUY" if s > 0 else "SELL"
            lean = int(round(abs(s)))
        sgn, t5, t15 = (1 if direction == "BUY" else -1), res["trend_m5"], res["trend_m15"]
        t30 = res.get("trend_m30", 0)
        passes = (lean >= FORCED_MIN_LEAN
                  and (not FORCED_REQUIRE_SESSION or "OUT_OF_SESSION" not in warns)
                  and (not FORCED_REQUIRE_TREND_ALIGN
                       or (t15 != -sgn and t5 != -sgn and (t15 == sgn or t5 == sgn)))
                  and (not globals().get("FORCED_ALIGN_M30", False) or t30 != -sgn))
        tag, why = "FORCED", "FORCED_LEAN"
    flipped = bool(ROUND_FLIP_AGAINST and tag in ("FORCED", "QUANT") and rnd and direction
                   and rnd["dir"] != direction)
    if flipped:                                                  # против уровня → берём направление уровня
        direction = rnd["dir"]
    rn, rcols = _round_note(rnd, direction)
    rcols["round_flipped"] = flipped
    if flipped:
        rn = ["ROUND_FLIPPED"] + rn
    rcols["round_extra"] = ",".join(x["why"] for x in rx) or None   # какие новые сценарии были на этой свече
    cor = next((x for x in rx if x["why"] == "ROUND_CORRIDOR"), None)
    rcols["corridor_agree"] = (cor["dir"] == direction) if (cor and direction) else None   # коридор за/против сигнала
    if cor and direction and tag == "FORCED" and ROUND_CORRIDOR_FORCED:
        rn = rn + ["ROUND_CORRIDOR" if rcols["corridor_agree"] else "ROUND_CORRIDOR_AGAINST"]
    filt_why = {"QUANT": "QUANT_FILTERED", "ROUND": "NO_ROUND_LEVEL"}.get(tag, "FORCED_FILTERED")
    if passes and ROUND_BLOCK_AGAINST and rnd and not rcols["round_agree"]:
        passes, filt_why = False, "ROUND_BLOCKED"
    if (passes and ROUND_HTF_MODE == "filter" and tag == "ROUND" and rnd and why == rnd["why"]
            and (rnd.get("htf") or {}).get("htf_block")):
        passes, filt_why = False, "ROUND_HTF_BLOCKED"
    drift = _entry_drift_atr(res, direction, live_px)            # поздний вход
    late = LATE_ENTRY_MAX_ATR is not None and drift is not None and drift > LATE_ENTRY_MAX_ATR
    if passes and late:
        passes, filt_why = False, "LATE_ENTRY"

    res.update(prob=50.0, points=0, agree=0, grade="C", lean=lean)
    if passes:
        res.update(dir=direction,
                   expiry=_c_expiry(tag),
                   setup=tag, reasons=([] if (tag == "ROUND" and rnd and why == rnd["why"]) else [why]) + rn + warns)
    else:
        res.update(dir="NONE", expiry=None, setup=None, reasons=[filt_why])

    if LOG_FORCED and direction in ("BUY", "SELL"):
        with _DECISION_LOCK:
            if _LAST_FORCED.get(pair) != res["bar_close"]:
                ts = res["bar_close"].to_pydatetime()
                extra = {
                    "points": 0, "atr_pct": res["atr_pct"], "trend_m1": res.get("trend_m1"),
                    "trend_m5": res["trend_m5"], "trend_m15": res["trend_m15"], "trend_m30": res.get("trend_m30"),
                    "agree": 0, "lean": lean, "model_p": p_up,
                    "memory_features": _features(raw1, raw5, raw15),
                    "reasons": json.dumps(res["reasons"], ensure_ascii=False),
                    "entry_live": live_px, "entry_live_utc": live_ts.isoformat() if live_ts else None,
                    **rcols, "entry_drift_atr": drift,
                }
                exp = _c_expiry(tag)
                if passes:
                    log_signal(pair, direction, 50.0, exp, res["entry_price"],
                               dict(extra, setup=tag), ts=ts)
                    _track(pair, direction, exp, tag, ts, live_px, live_ts)
                    if tag == "FORCED":
                        for e in FORCED_SHADOW_EXPIRIES:
                            log_signal(pair, direction, 50.0, e, res["entry_price"],
                                       dict(extra, setup=f"FORCED_{e}M"), ts=ts)
                            _track(pair, direction, e, f"FORCED_{e}M", ts, live_px, live_ts)
                    res["is_new"] = True
                else:
                    log_signal(pair, direction, 50.0, exp, res["entry_price"],
                               dict(extra, setup=tag + "_OFF"), ts=ts)
                    if LIVE_TRACK_OFF:                            # отсеянные — тоже по живой цене (в Telegram не идут)
                        _track(pair, direction, exp, tag + "_OFF", ts, live_px, live_ts)
                _LAST_FORCED[pair] = res["bar_close"]

    return res, None


LIVE_TRACK_OFF = True   # отслеживать живую цену и у отсеянных сигналов (FORCED_OFF / ROUND_OFF) — для честной проверки фильтров


def late_entry_report():
    """print(late_entry_report()) — поздний вход против остальных сигналов, только по живой цене (result_live)."""
    d = _read_log()
    if "result_live" not in d.columns:
        return "Живых результатов ещё нет."
    d = d[d["result_live"].isin(["WIN", "LOSE"]) & d["setup"].astype(str).str.match(r"^(FORCED|ROUND)(_OFF)?$")]
    why = d["reasons"].astype(str)
    groups = [("Поздний вход (отсеян LATE_ENTRY)", why.str.contains("LATE_ENTRY")),
              ("Отсеян другим фильтром", d["setup"].astype(str).str.endswith("_OFF") & ~why.str.contains("LATE_ENTRY")),
              ("Отправленные сигналы", ~d["setup"].astype(str).str.endswith("_OFF"))]
    lines = ["Только по живой цене. Безубыточность: 54,1% при выплате 85%, 52,1% при 92%."]
    for name, m in groups:
        g = d[m]
        n, w = len(g), int((g["result_live"] == "WIN").sum())
        if n:
            lo, hi = _ci(w, n)
            lines.append(f"{name}: {w}/{n} = {w / n * 100:.1f}% (95%: {lo:.1f}–{hi:.1f}%)")
        else:
            lines.append(f"{name}: пока нет данных")
    if "entry_drift_atr" in d.columns:
        x = d[d["entry_drift_atr"].notna()].copy()
        x["b"] = pd.cut(x["entry_drift_atr"], [-99, -0.2, 0.2, 0.5, 99],
                        labels=["цена ушла против > 0,2 ATR", "на месте (±0,2)", "ушла по сделке 0,2–0,5", "ушла по сделке > 0,5"])
        lines.append("По сдвигу цены к моменту отправки:")
        for b, g in x.groupby("b", observed=True):
            n, w = len(g), int((g["result_live"] == "WIN").sum())
            lines.append(f"  {b}: {w}/{n} = {w / n * 100:.1f}%")
    return "\n".join(lines)


print("✅ PATCH v10 AI Decision Brain загружен (+ нулевые уровни, + фильтр позднего входа "
      f"{LATE_ENTRY_MAX_ATR} ATR).")
print("   Режим «только нулевые уровни»:", "ВКЛ" if ROUND_ONLY else "ВЫКЛ")
print("   A/B управление:", "ВКЛ" if AI_BRAIN_ENABLED else "ВЫКЛ")
print("   Экспирация: НЕ ИЗМЕНЯЕТСЯ — берётся из существующих настроек _decide().")
print("   Quant-модель:", "загружена" if globals().get("_QUANT", {}).get("obj") else "не загружена — A/B остаются на старой логике")
print("   Нулевые уровни 00 / 000 / 0000:", "ВКЛ — дополнение к анализу" if ROUND_ENABLED else "ВЫКЛ",
      f"(вес в перевесе {ROUND_WEIGHT}, блок против уровня: {'ВКЛ' if ROUND_BLOCK_AGAINST else 'ВЫКЛ'})")
