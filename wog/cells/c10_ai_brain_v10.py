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
AI_BRAIN_ENABLED = False         # 18.12: выключен — без квант-модели ничего не решал (все A/B проходили с QUANT_MODEL_UNAVAILABLE)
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
        _pr = str(technical_result.get("pair") or "")              # 15.12: рынок — по паре (поток анализа не знает контекст)
        p_up = _quant_p_up(raw1, raw5, raw15, market=(("OTC" if _pr.endswith(" OTC") else "REAL") if _pr else None))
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

# 26.12: ДВИЖЕНИЕ УЖЕ ПРОШЛО. Цена закрытия дальше CHASE_MAX_ATR ATR от EMA50 в сторону сделки. Что делать — CHASE_ACTION:
#  "FLIP" — сигнал в обратную сторону, против прошедшего движения (сетап CHASE_FLIP);
#  "SKIP" — вход не даётся до отката; по запросу направление показывается с этой причиной (<сетап>_OFF, причина CHASE).
# Итоги по живой цене: print(chase_report()).
# Обратный вход: журнал 19–26.12 — OTC 53,8% из 390, реальные 52,5% из 162; архив свечей — OTC 50,0% (51 551), реальные 50,8%
# (331 367). Безубыток 52,1% / 54,1%: преимущество не доказано, включено по решению Жени (демо-счёт).
CHASE_MAX_ATR = 1.0            # None — выключить
CHASE_ACTION = "FLIP"
REASON_TRANSLATE_RU["CHASE"] = "Движение уже прошло: цена далеко от EMA50 — дождитесь отката"
REASON_TRANSLATE_RU["CHASE_FLIP"] = "Движение уже прошло: сигнал в обратную сторону от него"


def _chase(raw1, direction):
    """True — вход вслед за движением, которое уже прошло (по закрытым свечам M1)."""
    if CHASE_MAX_ATR is None or direction not in ("BUY", "SELL"):
        return False
    c = _prep(raw1).iloc[-1]
    d = (float(c["close"]) - float(c["ema50"])) / max(float(c["atr"]), 1e-12)
    return (d if direction == "BUY" else -d) >= CHASE_MAX_ATR


def chase_report():
    """print(chase_report()) — сигналы против прошедшего движения (CHASE_FLIP) и пропущенные входы (CHASE) рядом с остальными
    сигналами за то же время, только по живой цене."""
    d = _with_outcome(_stats_log())
    if d is None or d.empty or "reasons" not in d:
        return "Сделок ещё нет."
    d = d[d["result"].isin(["WIN", "LOSE"])]
    st = d["setup"].astype(str)
    flip = st == "CHASE_FLIP"
    skip = (st.str.fullmatch(r"(FORCED|AI_DIR|TREND_FORCED|SLOPE_FORCED|STRONG_FORCED|LEAN_FORCED|HOUR_EDGE)_OFF")
            & d["reasons"].astype(str).str.startswith('["CHASE"'))
    if not (flip | skip).any():
        return "Сделок с итогом по этому фильтру ещё нет."
    t = pd.to_datetime(d["timestamp_utc"], utc=True, errors="coerce")
    rest = ~_shadow_setup(d["setup"]) & ~flip & (t >= t[flip | skip].min())
    otc = d["pair"].astype(str).str.endswith(" OTC")
    lines = [f"Движение уже прошло (от {CHASE_MAX_ATR} ATR), режим {CHASE_ACTION}:"]
    for mkt, m in (("OTC", otc), ("REAL", ~otc)):
        for name, k in (("обратный сигнал", flip & m), ("пропущено", skip & m), ("остальные сигналы", rest & m)):
            w, n = int((d.loc[k, "result"] == "WIN").sum()), int(k.sum())
            if n:
                lines.append(f"  {mkt} · {name}: {w / n * 100:.1f}% побед из {n}, нижняя граница {_wilson_lo(w, n) * 100:.1f}%, "
                             f"безубыток {BREAKEVEN[mkt] * 100:.1f}%")
    return "\n".join(lines)


REASON_TRANSLATE_RU["FORCED_FILTERED"] = "Сигнал против тренда M5/M15 — отсеян фильтром тренда"

# 16.12: FORCED на реальных парах — живой журнал 11–16.12: 41,5% (183), архив 2 мес.: 49,5%. False = на реальных
# парах FORCED не выдаётся (пишется как FORCED_OFF и проверяется живой ценой, если LIVE_TRACK_OFF); на OTC без изменений.
FORCED_REAL = False
REASON_TRANSLATE_RU["FORCED_REAL_OFF"] = "FORCED на реальных парах выключен (FORCED_REAL = False)"

# 16.12: AI Engine — фильтр FORCED на OTC. Проверка на 502 FORCED OTC 11–16.12 (живой итог, признаки AI Engine по архиву):
# режим рынка SIDEWAYS — 48,3% (176; обе половины периода 49,2 / 47,7%), остальные — 58,3% (326);
# + недавний скачок цены в данных (PRICE_STEP_RECENT) — без них 59,8% (291).
# Отсеянные пишутся как FORCED_OFF и проверяются живой ценой. Режим AI Engine пишется в журнал: ai_mregime, ai_step.
FORCED_AI_FILTER = True
FORCED_AI_BLOCK = ("SIDEWAYS", "PRICE_STEP_RECENT")     # режимы (mregime) и проблемы данных AI Engine, при которых FORCED OTC не выдаётся
FORCED_AI_MIN_ER = None    # напр. 0.08: FORCED OTC только при эффективности движения за 60 мин (ER60) выше порога.
                           # Ретро: +2 пункта во 2-й половине (55,8% на 129), пока не подтверждено — выкл.; ER60 пишется в журнал (ai_er60)
REASON_TRANSLATE_RU["FORCED_AI_LOW_ER"] = "Цена топчется на месте (ER60 ниже порога) — FORCED отсеян"
REASON_TRANSLATE_RU["FORCED_AI_SIDEWAYS"] = "Боковик по AI Engine — FORCED отсеян"
REASON_TRANSLATE_RU["FORCED_AI_PRICE_STEP_RECENT"] = "Недавний скачок цены в данных (AI Engine) — FORCED отсеян"
_AI_REGIME_CACHE = {}

# 18.12: разворот FORCED у края диапазона последнего часа. FORCED идёт по тренду и в боковике после движения продаёт
# у дна и покупает у вершины. Если FORCED даёт SELL, а цена у нижнего края часа (ранг закрытия среди 60 последних
# в нижних 10%), — сигнал BUY; если BUY у верхнего края — SELL. Сетап в журнале — FORCED_FLIP (своя статистика).
FORCED_FLIP_EDGE = 0.4            # |ранг цены за час − 0,5| ≥ 0,4 — крайние 10% часа; None — выключить разворот
FORCED_FLIP_MARKETS = ("OTC",)    # где разворачивать: ("OTC",), ("OTC", "REAL") или ()
REASON_TRANSLATE_RU["FORCED_FLIP_EDGE"] = "Разворот у края диапазона часа: FORCED шёл по тренду в конец движения"

# 18.12: RANGE_EDGE — отбой от границы узкого коридора (коридор ищется динамически: длина, касания границ, ER).
RANGE_EDGE = True
RANGE_EDGE_MARKETS = ("OTC",)
RANGE_EDGE_MIN_N = 12             # самый короткий коридор, свечей M1
RANGE_EDGE_MAX_N = 90             # дальше назад не искать
RANGE_EDGE_MAX_ATR = 4.0          # ширина коридора не больше N × ATR
RANGE_EDGE_TOUCHES = 3            # касаний каждой границы (отдельных заходов)
RANGE_EDGE_MAX_ER = 0.35          # эффективность движения в коридоре (0 — пила, 1 — прямая)
RANGE_EDGE_ZONE = 0.15            # «у границы» — доля ширины коридора (не меньше 0,25 ATR)
REASON_TRANSLATE_RU["RANGE_EDGE_BUY"] = "Боковик: цена у нижней границы коридора — отбой вверх"
REASON_TRANSLATE_RU["RANGE_EDGE_SELL"] = "Боковик: цена у верхней границы коридора — отбой вниз"

# 18.12: надстройки над FORCED (FORCED_FLIP, RANGE_EDGE) идут в бой только после тени и экзамена:
#  "exam"   — пока экзамен не сдан, в бою остаётся FORCED, а надстройка пишется тенью (<сетап>_OFF, причина SHADOW_MODE)
#             и проверяется живой ценой; экзамен сдан — надстройка заменяет FORCED; провалила позже — снова тень;
#  "live"   — сразу в бой (как было до 18.12); "shadow" — только тень; "off" — выключена.
# Экзамен — по рынку (OTC / реальные): последние OVERLAY_EXAM_LAST сделок надстройки с живым итогом (тень, которая прошла
# бы фильтры, + бой), их не меньше OVERLAY_EXAM_MIN_N и нижняя граница точности (95%, Уилсон) выше безубытка рынка (BREAKEVEN).
# OVERLAY_EXAM_SINCE — с какого времени (UTC) считать сделки: у RANGE_EDGE с 18.12 вход только внутри коридора.
# 19.12: FORCED_FLIP и RANGE_EDGE выключены (тень 19.12: FLIP 23,8% на 21, RANGE_EDGE — 1 сделка).
OVERLAY_MODE = {"FORCED_FLIP": "off", "RANGE_EDGE": "off", "TREND_FORCED": "exam", "SLOPE_FORCED": "exam",
                "STRONG_FORCED": "live", "LEAN_FORCED": "exam"}   # 26.12: STRONG_FORCED в бою по решению Жени
OVERLAY_EXAM_MIN_N = 100
OVERLAY_EXAM_LAST = 300
OVERLAY_EXAM_TTL = 1800           # экзамен пересчитывается не чаще раза в N секунд
OVERLAY_EXAM_SINCE = {"RANGE_EDGE": "2026-12-18 22:00"}
# 19.12: правила «центр против FORCED → FORCED». Срабатывают, когда центр (AI_DIR) и FORCED дали разные направления:
#  TREND_FORCED  — тренд M15 за FORCED, M5 и M30 не против;
#  SLOPE_FORCED  — наклон EMA21 за FORCED больше ARB_SLOPE_MIN ATR;
#  STRONG_FORCED — режим рынка STRONG_TREND;
#  LEAN_FORCED   — сила перевеса FORCED ≥ ARB_LEAN_MIN.
# Журналы 19.12 16:13–16:45 и 17:40–18:27 (расхождений 73 и 46), FORCED прав: тренды все за FORCED 71% / 100% (17 / 3),
# наклон > 1 ATR 59% / 71% (49 / 28), STRONG_TREND 57% / 79% (30 / 19), перевес ≥ 3 56% / 65% (57 / 37).
# Утро 19.12 (240 расхождений, старый центр) — ни одно не подтвердилось (42–50%). Поэтому каждое — тень и экзамен:
# в бою FORCED вместо центра, когда в таких случаях FORCED прав чаще половины (нижняя граница > OVERLAY_EXAM_BAR —
# правило выбирает сторону, а не решает, входить ли). Совпало несколько допущенных — берётся первое по списку.
ARB_SLOPE_MIN = 1.0
ARB_LEAN_MIN = 3
ARB_RULES = ("TREND_FORCED", "SLOPE_FORCED", "STRONG_FORCED", "LEAN_FORCED")
OVERLAY_EXAM_BAR = {k: 0.5 for k in ARB_RULES}
# 26.12, решение Жени: STRONG_FORCED — сразу в бою (правило срабатывает только на OTC: режим рынка считается там),
# TREND_FORCED на OTC развёрнут. TREND_FORCED — случай «центр против FORCED», поэтому обратная сторона = направление центра:
# сигнал остаётся за центром (AI_DIR, причина TREND_REV), и другие развороты его не трогают. Сработали оба — решает STRONG_FORCED.
# Журнал 19–26.12, OTC: STRONG_FORCED 52,1% из 219 (центр на тех же свечах 47,5%); TREND_FORCED 47,3% из 461, без сильного
# тренда 43,8% из 370, вместе с ним 61,5% из 91. Сделок мало, преимущество не доказано.
ARB_REVERSE = {"TREND_FORCED": ("OTC",)}
REASON_TRANSLATE_RU["TREND_REV"] = "Против тренда M15: правило TREND_FORCED развёрнуто"
REASON_TRANSLATE_RU.update({
    "TREND_FORCED": "Центр против тренда M15 — направление FORCED (по тренду)",
    "SLOPE_FORCED": "Центр против наклона EMA21 — направление FORCED",
    "STRONG_FORCED": "Сильный тренд, центр против FORCED — направление FORCED",
    "LEAN_FORCED": "Сильный перевес FORCED, центр против — направление FORCED"})
# 24.12: HOUR_EDGE — вход по ходу движения у края часа: BUY, когда цена выше 85% закрытий последнего часа, или SELL ниже 15%.
# В журнале 19–24.12 такие сделки OTC выиграли 44,4% (248), реальные 48,6% (107); на архиве свечей обратный вход — только
# 50,3% (OTC, 47 897) и 50,8% (реальные). Поэтому сигнал получает предупреждение, а вход в обратную сторону идёт в тени и
# попадает в бой только после экзамена: не меньше 300 сделок и нижняя граница точности выше безубытка рынка.
HOUR_EDGE = 0.35                  # |ранг цены за час − 0,5|; None — выключить и предупреждение, и тень
OVERLAY_MODE["HOUR_EDGE"] = "exam"
OVERLAY_EXAM_SIZE = {"HOUR_EDGE": (300, 1000)}     # (не меньше, последних); остальные — OVERLAY_EXAM_MIN_N, OVERLAY_EXAM_LAST
REASON_TRANSLATE_RU.update({
    "HOUR_EDGE": "Вход от края часа: обратный вход сдал экзамен",
    "HOUR_EDGE_BUY": "Покупка у верха часа — такие сделки чаще проигрывали",
    "HOUR_EDGE_SELL": "Продажа у низа часа — такие сделки чаще проигрывали"})


def _hour_edge(direction, rk):
    """True — вход по ходу движения у края часа. rk — _rank60 (−0,5 — дно часа, +0,5 — вершина)."""
    if HOUR_EDGE is None or rk is None or direction not in ("BUY", "SELL"):
        return False
    return (rk if direction == "BUY" else -rk) >= HOUR_EDGE


# 26.12: переворот сигнала. Бот даёт обычный сигнал, а рядом в тени (<правило>_OFF) пишется вход в обратную сторону:
#  FLIP_FORCED — центр и FORCED смотрят в одну сторону (OTC и реальные);
#  FLIP_EMA50  — цена уже ушла от EMA50 на FLIP_EMA50_ATR ATR в сторону сделки (OTC);
#  FLIP_COIN   — центр почти 50 на 50: не дальше FLIP_COIN_MAX от половины (реальные).
# На журнале 19–26.12 ни одно из 54 правил переворота проверку не прошло, эти три — лучшие из простых. Поэтому режим "once":
# экзамен один раз, на первых FLIP_EXAM_N сделках; нижняя граница (сделки одной минуты считаются связанными, поправка на
# четыре экзамена) должна быть выше безубытка рынка. Сам в бой не включается: после сдачи — OVERLAY_MODE[правило] = "live".
FLIP_RULES = {"FLIP_FORCED": ("OTC", "REAL"), "FLIP_EMA50": ("OTC",), "FLIP_COIN": ("REAL",)}
FLIP_EMA50_ATR = 1.0
FLIP_COIN_MAX = 0.0016
FLIP_EXAM_N = 200
FLIP_EXAM_Z = 2.24                # односторонние 5% на 4 экзамена
OVERLAY_MODE.update({k: "once" for k in FLIP_RULES})     # "off" — выключить, "live" — переворачивать в бою
if CHASE_ACTION == "FLIP" and CHASE_MAX_ATR is not None:
    OVERLAY_MODE["FLIP_EMA50"] = "off"                   # те же входы уже переворачивает CHASE_FLIP в бою: print(chase_report())
REASON_TRANSLATE_RU.update({
    "FLIP_FORCED": "Переворот: центр и FORCED смотрели в одну сторону",
    "FLIP_EMA50": "Переворот: цена уже далеко ушла от EMA50 в сторону сделки",
    "FLIP_COIN": "Переворот: центр был почти 50 на 50"})


def _flip_hits(direction, mkt, forced_dir, d_ema50, p_dir):
    """Какие правила переворота сработали для сигнала direction. d_ema50 — (цена − EMA50) в ATR, p_dir — P центра за сигнал."""
    sg = 1 if direction == "BUY" else -1
    ok = {"FLIP_FORCED": forced_dir == direction,
          "FLIP_EMA50": d_ema50 is not None and d_ema50 * sg >= FLIP_EMA50_ATR,
          "FLIP_COIN": p_dir is not None and abs(p_dir - 0.5) <= FLIP_COIN_MAX}
    return [k for k, m in FLIP_RULES.items() if mkt in m and OVERLAY_MODE.get(k) != "off" and ok[k]]


def flip_exam(tag, mkt):
    """Экзамен переворота: первые FLIP_EXAM_N сделок тени → {"n", "acc", "lo", "be", "done", "passed"}. До FLIP_EXAM_N решения нет."""
    out = {"n": 0, "acc": None, "lo": None, "be": BREAKEVEN[mkt], "done": False, "passed": False}
    d = _with_outcome(_stats_log())
    if d is None or d.empty or "setup" not in d:
        return out
    rs = d["reasons"].astype(str) if "reasons" in d else pd.Series("", index=d.index)
    m = (d["setup"].astype(str) == tag + "_OFF") & rs.str.contains("SHADOW_MODE") & d["result"].isin(["WIN", "LOSE"])
    m &= d["pair"].astype(str).str.endswith(" OTC") == (mkt == "OTC")
    m &= pd.to_numeric(d["expiry_min"], errors="coerce") == int(_c_expiry("FORCED"))
    g = d[m].assign(_t=pd.to_datetime(d.loc[m, "timestamp_utc"], utc=True, errors="coerce")).sort_values("_t", kind="stable").head(FLIP_EXAM_N)
    n = len(g)
    if not n:
        return out
    y = (g["result"] == "WIN").astype(float)
    acc = float(y.mean())
    se = float(np.sqrt((((y - acc) / n).groupby(g["_t"]).sum() ** 2).sum()))   # сделки одной минуты связаны
    lo = min(acc - FLIP_EXAM_Z * se, _wilson_lo(int(y.sum()), n))
    out.update(n=n, acc=acc, lo=lo, done=n >= FLIP_EXAM_N)
    out["passed"] = bool(out["done"] and lo > out["be"])
    return out


_OVERLAY_EXAM, _OVERLAY_LOCK = {}, threading.Lock()
REASON_TRANSLATE_RU["SHADOW_MODE"] = "Надстройка в тени: экзамен ещё не сдан — в бою FORCED"

# 19.12: «направление всегда». На запрос пользователя (нажатие пары / «Получить сигнал», панель) бот всегда выдаёт
# направление: если FORCED отсеян фильтрами — направление всё равно показывается с пометкой, почему фильтры против,
# в журнал как сделка не идёт. Автосканер шлёт только сигналы, прошедшие фильтры, как раньше.
# Кто даёт направление: центр (AI_DIR) — его комбинация модулей; FORCED — только запасной, если у центра нет модели
# для этого рынка / экспирации. AI_DIR_SOURCE = "EXAM" — центр даёт направление, только сдав экзамен против FORCED
# (ai_center: где они расходятся, центр прав чаще; см. print(ai_center_report())). К сигналу — уровень (сильный /
# средний / слабый). Направление FORCED на той же свече пишется в журнал (forced_dir) — для сравнения центра с FORCED.
ALWAYS_DIRECTION = True     # False — как раньше: отсеянный FORCED показывается как «входа нет»
AI_DIR_LIVE = True          # False — центр не заменяет FORCED никогда (только уровень уверенности)
AI_DIR_SOURCE = "CENTER"     # 19.12: "CENTER" — направление всегда даёт центр; "EXAM" — только после экзамена
REASON_TRANSLATE_RU["AI_DIRECTION"] = "Направление AI-центра: на экзамене он угадывал чаще, чем FORCED"
REASON_TRANSLATE_RU["AI_DIRECTION_NOEXAM"] = "Направление AI-центра (экзамен направления ещё не сдан)"

# 18.12: блокеры свечи для C-сигналов, как у A/B: напр. ("SPIKE", "LOW_VOLATILITY") — сигнал не отправляется, пишется как
# <сетап>_OFF с этой причиной и проверяется живой ценой. () — не блокировать (по журналу 18.12: C на OTC с LOW_VOLATILITY
# 58,7% на 75 против 48,1% без флага, SPIKE — единичные случаи; блокировка не подтверждена).
C_BLOCK_WARNS = ()

# 17.12: центр решений в момент анализа (c14: ai_center_now / ai_center_forced). Один сигнал на пару за свечу, приоритет:
# 1) подтверждённые A/B; 2) сигнал центра (CENTER) — только при AI_CENTER_MODE = "LIVE" и только по рынку × экспирации,
# прошедшим экзамен в сейфе; 3) FORCED — если для рынка допущен фильтр FORCED центра, идёт только с его согласия.
# Всё, что не ушло, пишется в журнал (FORCED_OFF с причиной CENTER_SKIP / CENTER_PRIORITY) и проверяется живой ценой.
CENTER_COOLDOWN_MIN = 3          # сигналы центра по паре в ту же сторону — не чаще раза в 3 мин (как при обучении)
_LAST_CENTER = {}
REASON_TRANSLATE_RU["CENTER_EDGE"] = "AI-центр: статистическое преимущество подтверждено в сейфе"
REASON_TRANSLATE_RU.update({                                      # 26.12: панель показывала эти причины кодами
    "AI_BRAIN_BLOCK": "Сигнал A/B остановлен проверкой AI Brain",
    "NO_AB_SETUP": "Сетапа A/B нет",
    "QUANT_CONFIRMS_AB": "Квант-модель подтверждает сигнал",
    "QUANT_NEUTRAL": "Квант-модель не дала уверенного прогноза",
    "QUANT_NOT_CONCLUSIVE": "Прогноз квант-модели слишком слабый для решения",
    "QUANT_STRONGLY_OPPOSES_AB": "Квант-модель уверенно против сигнала",
    "QUANT_MODEL_UNAVAILABLE": "Квант-модель недоступна",
    "LEARNING_MODEL_LOW_WIN_PROBABILITY": "Модель обучения на прошлых сделках даёт низкий шанс"})
REASON_TRANSLATE_RU["CENTER_SKIP"] = "AI-центр против этого FORCED (фильтр центра)"
REASON_TRANSLATE_RU["CENTER_PRIORITY"] = "На этой свече сигнал AI-центра — FORCED не отправлен"
REASON_TRANSLATE_RU["SIGNAL_RULE_SKIP"] = "AI-центр: правило по журналу сигналов против этого сигнала"


_wilson_lo = _ind.wilson_lo                 # 19.12: общий Уилсон (wog/indicators.py)


def overlay_exam(tag, mkt, force=False):
    """18.12: экзамен надстройки tag на рынке mkt ("OTC" / "REAL") → {"live", "mode", "n", "acc", "lo", "be"}.
    print(overlay_report()) — состояние всех надстроек."""
    mode = OVERLAY_MODE.get(tag, "live")
    be = OVERLAY_EXAM_BAR.get(tag, BREAKEVEN[mkt])
    min_n, last_n = OVERLAY_EXAM_SIZE.get(tag, (OVERLAY_EXAM_MIN_N, OVERLAY_EXAM_LAST))
    if mode != "exam":
        return {"live": mode == "live", "mode": mode, "n": None, "acc": None, "lo": None, "be": be}
    exp = int(_c_expiry("FORCED"))                                   # 26.12: срок сделки сменили — экзамен считается по сделкам нового срока
    key, now = (tag, mkt, exp), time.time()
    with _OVERLAY_LOCK:
        hit = _OVERLAY_EXAM.get(key)
        if hit and not force and now - hit["t"] < OVERLAY_EXAM_TTL:
            return hit
        out = {"t": now, "live": False, "mode": mode, "n": 0, "acc": None, "lo": None, "be": be}
        try:
            d = _with_outcome(_stats_log())
            if d is not None and not d.empty and "setup" in d:
                st = d["setup"].astype(str)
                rs = d["reasons"].astype(str) if "reasons" in d else pd.Series("", index=d.index)
                m = ((st == tag) | ((st == tag + "_OFF") & rs.str.contains("SHADOW_MODE"))) & d["result"].isin(["WIN", "LOSE"])
                m &= d["pair"].astype(str).str.endswith(" OTC") == (mkt == "OTC")
                m &= pd.to_numeric(d["expiry_min"], errors="coerce") == exp
                g = d[m].assign(_t=pd.to_datetime(d.loc[m, "timestamp_utc"], utc=True, errors="coerce"))
                if OVERLAY_EXAM_SINCE.get(tag):
                    g = g[g["_t"] >= pd.Timestamp(OVERLAY_EXAM_SINCE[tag], tz="UTC")]
                g = g.sort_values("_t").tail(last_n)
                n, w = len(g), int((g["result"] == "WIN").sum())
                out.update(n=n, acc=w / n if n else None, lo=_wilson_lo(w, n) if n else None)
                out["live"] = bool(n >= min_n and out["lo"] > be)
        except Exception as e:
            print(f"⚠️ экзамен {tag} {mkt}:", e)
            out["t"] = now - OVERLAY_EXAM_TTL + 60                   # ошибка чтения — повторить через минуту
        if hit is not None and hit.get("live") != out["live"]:
            print(f"🎓 {tag} {mkt}: " + ("экзамен сдан — в бою" if out["live"] else "экзамен не держится — снова в тени")
                  + (f" ({out['acc'] * 100:.1f}% на {out['n']}, нижняя граница {out['lo'] * 100:.1f}%, безубыток {be * 100:.1f}%)"
                     if out["n"] else ""))
        _OVERLAY_EXAM[key] = out
        return out


def _trend_for(res, d):
    """19.12: тренды за направление d: M15 за, M5 и M30 не против (для TREND_FORCED)."""
    sg = 1 if d == "BUY" else -1
    t5, t15, t30 = res.get("trend_m5") or 0, res.get("trend_m15") or 0, res.get("trend_m30") or 0
    return t15 == sg and t5 != -sg and t30 != -sg


def _arb_hit(rule, res, d, lean, air):
    """19.12: сработало ли правило «центр против FORCED» для направления FORCED d."""
    sg = 1 if d == "BUY" else -1
    if rule == "TREND_FORCED":
        return _trend_for(res, d)
    if rule == "SLOPE_FORCED":
        return bool(air) and air.get("sl21") is not None and air["sl21"] * sg > ARB_SLOPE_MIN
    if rule == "STRONG_FORCED":
        return bool(air) and air.get("mregime") == "STRONG_TREND"
    if rule == "LEAN_FORCED":
        return lean is not None and lean >= ARB_LEAN_MIN
    return False


def _arb_live_line(tag, mkt):
    """Строка отчёта: правило в бою (сделки <tag>) или развёрнутое (сигналы центра с причиной TREND_REV), только живая цена."""
    rev = mkt in ARB_REVERSE.get(tag, ())
    name = f"  {tag} · {mkt}: " + ("развёрнуто, направление центра" if rev else "в бою (live)")
    d = _with_outcome(_stats_log())
    if d is None or d.empty or "reasons" not in d:
        return name + " — сделок пока нет"
    m = ((d["setup"].astype(str) == "AI_DIR") & d["reasons"].astype(str).str.contains('"TREND_REV"')) if rev else d["setup"].astype(str) == tag
    m &= d["result"].isin(["WIN", "LOSE"]) & (d["pair"].astype(str).str.endswith(" OTC") == (mkt == "OTC"))
    n, w = int(m.sum()), int((d.loc[m, "result"] == "WIN").sum())
    return name + (f" — {w / n * 100:.1f}% побед из {n}, нижняя граница {_wilson_lo(w, n) * 100:.1f}%, безубыток {BREAKEVEN[mkt] * 100:.1f}%"
                   if n else " — сделок пока нет")


def overlay_report():
    """print(overlay_report()) — надстройки FORCED: режим, экзамен по рынкам."""
    lines = ["Надстройки FORCED (бой — только после тени и экзамена):"]
    for tag, mode in OVERLAY_MODE.items():
        if mode == "off":                                            # 19.12: выключенные не показываем
            continue
        for mkt in FLIP_RULES.get(tag, ("OTC", "REAL")):
            if tag in FLIP_RULES:                                    # 26.12: переворот — один экзамен на первых сделках
                f = flip_exam(tag, mkt)
                verdict = ("СДАН, можно включать" if f["passed"] else "не сдан" if f["done"] else f"решение после {FLIP_EXAM_N}")
                lines.append(f"  {tag} · {mkt}: {'в бою' if mode == 'live' else 'в тени'} ({mode})" + (
                    f" — переворот {f['acc'] * 100:.1f}% на {f['n']}, нижняя граница {f['lo'] * 100:.1f}%, порог {f['be'] * 100:.1f}%, {verdict}"
                    if f["n"] else " — сделок пока нет"))
                continue
            if tag == "STRONG_FORCED" and mkt == "REAL":              # 26.12: режим рынка на реальных не считается
                continue
            if mode == "live" or mkt in ARB_REVERSE.get(tag, ()):    # 26.12: в бою — итог живых сделок, развёрнутое — обратной стороны
                lines.append(_arb_live_line(tag, mkt))
                continue
            r = overlay_exam(tag, mkt, force=True)
            st = "в бою" if r["live"] else {"exam": "в тени", "shadow": "только тень", "off": "выключена"}.get(r["mode"], r["mode"])
            ex = (f" — {r['acc'] * 100:.1f}% на {r['n']} (нужно ≥ {OVERLAY_EXAM_SIZE.get(tag, (OVERLAY_EXAM_MIN_N,))[0]}), нижняя граница {r['lo'] * 100:.1f}%, "
                  f"порог {r['be'] * 100:.1f}%" if r.get("n") else " — сделок пока нет" if r["mode"] == "exam" else "")
            lines.append(f"  {tag} · {mkt}: {st} ({mode}){ex}")
    return "\n".join(lines)


def _regime_from(x, m1s, step):
    """Режим рынка из готовых признаков x последней свечи и сшитых свечей m1s."""
    c = m1s["close"].values[-61:]
    path = float(np.abs(np.diff(c)).sum())
    return {"mregime": x.get("mregime"), "mr_dir": float(x.get("mr_dir") or 0.0), "sl21": float(x.get("sl21") or 0.0),
            "rank60": float(x.get("pct_rank60")) if x.get("pct_rank60") == x.get("pct_rank60") else None,   # 18.12
            "step": step,
            "er60": abs(c[-1] - c[0]) / path if path > 0 else 0.0}   # эффективность движения за 60 мин (0 — на месте, 1 — по прямой)


def _ai_regime(pair, bc):
    """Режим рынка AI Engine по 1100 закрытым свечам M1: {"mregime", "mr_dir", "step", "er60"} или None (нет пакета/данных).
    Нужна загруженная ячейка AI Engine (c14). ~0,1 с на расчёт; одна пара — один расчёт за свечу."""
    key = (pair, bc)
    if key in _AI_REGIME_CACHE:
        return _AI_REGIME_CACHE[key]
    ready = globals().get("ai_center_now")                       # 23.12: центр уже посчитал те же признаки на этой свече
    ready = (ready(pair, bc, wait=False) or {}).get("regime") if callable(ready) else None
    if ready:
        _AI_REGIME_CACHE[key] = ready
        return ready
    out = None
    try:
        from wog_ai.ai_engine import stitch, _to_m1
        from wog_ai.feature_engineering import latest_features
        from wog_ai.signal_filter import data_anomalies
        df, _ = _fetch_hist(pair, "1min", 1100)
        df = _upto_bar(_closed_only(df, 1), bc) if df is not None else None
        if df is not None and len(df) >= 1000:
            m1s, steps = stitch(_to_m1(df))
            with CALC_LOCK:
                x = latest_features(m1s, window=1000)
            out = _regime_from(x, m1s, "PRICE_STEP_RECENT" in data_anomalies(m1s, step_flags=steps))
    except Exception as e:
        print(f"⚠️ AI-режим [{pair}]:", e)
    if len(_AI_REGIME_CACHE) > 500:
        _AI_REGIME_CACHE.clear()
    _AI_REGIME_CACHE[key] = out
    return out

def _touch_groups(mask):
    n, prev = 0, False
    for m in mask:
        if m and not prev:
            n += 1
        prev = bool(m)
    return n


def _range_edge(raw1):
    """18.12: динамический коридор → {"dir", "lo", "hi", "pos", "w_atr", "n", "t_top", "t_bot", "er"} или None (коридора нет)."""
    try:
        d = raw1[["high", "low", "close"]].astype(float)
        if len(d) < 61 + RANGE_EDGE_MIN_N:
            return None
        h, l, c = d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy()
        pc = np.r_[np.nan, c[:-1]]
        tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
        atr = float(np.nanmean(tr[-60:]))
        if not atr > 0:
            return None
        i = len(c) - 1
        hi, lo, j = h[i - 1], l[i - 1], i - 1                      # от свечи перед текущей — назад, пока полоса узкая
        while j - 1 >= 0 and i - j < RANGE_EDGE_MAX_N:
            nh, nl = max(hi, h[j - 1]), min(lo, l[j - 1])
            if nh - nl > RANGE_EDGE_MAX_ATR * atr:
                break
            hi, lo, j = nh, nl, j - 1
        n = i - j
        if n < RANGE_EDGE_MIN_N:
            return None
        H, L, C = h[j:i], l[j:i], c[j:i + 1]
        top, bot = float(np.sort(H)[-2]), float(np.sort(L)[1])
        w = top - bot
        if w <= 0:
            return None
        tol = max(0.15 * w, 0.1 * atr)
        tt, tb = _touch_groups(H >= top - tol), _touch_groups(L <= bot + tol)
        path = float(np.abs(np.diff(C)).sum())
        er = abs(C[-1] - C[0]) / path if path > 0 else 0.0
        cur = c[i]
        out = {"lo": bot, "hi": top, "pos": round((cur - bot) / w, 3), "w_atr": round(w / atr, 2), "n": int(n),
               "t_top": int(tt), "t_bot": int(tb), "er": round(er, 3), "dir": None}
        if tt < RANGE_EDGE_TOUCHES or tb < RANGE_EDGE_TOUCHES or er > RANGE_EDGE_MAX_ER:
            return out
        if cur < bot or cur > top:                                  # 18.12: закрытие за границей коридора — не отбой
            return out
        z = max(RANGE_EDGE_ZONE * w, 0.25 * atr)
        out["dir"] = "BUY" if cur <= bot + z else "SELL" if cur >= top - z else None
        return out
    except Exception:
        return None


def _rank60(raw1, px=None):
    """18.12: ранг закрытия последней свечи среди закрытий 60 последних свечей M1, минус 0,5: −0,5 — дно часа, +0,5 — вершина
    (как pct_rank60 центра). Считается из свечей анализа — не зависит от длинной истории.
    26.12: px — живая цена входа: её место среди неё самой и 59 последних закрытий."""
    try:
        w = raw1["close"].astype(float).tail(60)
        if px is not None:
            w = pd.concat([w.iloc[-59:], pd.Series([float(px)])], ignore_index=True)
        if len(w) < 60:
            return None
        return float(w.rank(pct=True).iloc[-1]) - 0.5
    except Exception:
        return None


def _ctr_side(pair, bc):
    """18.12: направление центра на этой свече для экспирации FORCED (P(BUY) ≥ 0,5 → BUY), даже если он не допущен:
    ctr_side, ctr_p — сравнить с итогом сделки: та же сторона — тот же итог."""
    f = globals().get("ai_center_now")
    try:
        c = f(pair, bc, wait=False) if callable(f) else None
        p = ((c or {}).get("dec") or {}).get("p", {}).get(int(FORCED_EXPIRY_MIN))
    except Exception:
        p = None
    if p is None:
        return {"ctr_side": None, "ctr_p": None}
    return {"ctr_side": "BUY" if p >= 0.5 else "SELL", "ctr_p": round(float(p), 4)}


def _args_js(pair, bc):
    """24.12: взвешенные доводы за и против на этой свече (c14: ai_arguments_now) — в журнал; на сигнал не влияют."""
    f = globals().get("ai_arguments_now")
    try:
        a = f(pair, bc, int(FORCED_EXPIRY_MIN)) if callable(f) else None
    except Exception as e:
        print(f"⚠️ доводы [{pair}]:", e)
        a = None
    return json.dumps(a, ensure_ascii=False) if a else None


def _c_expiry(tag):
    if tag == "QUANT":
        return QUANT_HORIZON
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


# 13.12.2026: _price_digits из c07 ошибалась на котировках меньше 0.001 (LBP/USD 0.000013, IRR/USD 0.000024):
# уже при 0 знаках «все цены целые» (разница < 0.001), и уровень выходил 100.0. Исправленная версия заменяет
# прежнюю для признаков квант-модели: перебор знаков начинается с первой значащей цифры.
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


PO_LIVE_WAIT_SEC = 5      # 17.12: поток открыт, но живой цены ещё нет (только открылся) — ждать её до N секунд


def analyze_pair_every_candle(pair):
    # 15.12: анализ — 150 свечей M1 (до 200 Pocket Option отдаёт их из живого потока со сшивкой ступенек цены);
    # 450 свечей для квант-модели запрашиваются отдельно ниже — при запросе > 300 поток и сшивка не используются.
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
    _lp = globals().get("_po_live_price", lambda p: (None, None))
    live_px, live_ts = _lp(pair)                                     # текущая цена из потока
    _t = getattr(globals().get("PO"), "tasks", {}).get(PAIR_MAP.get(pair, (None,))[0])
    if live_px is None and _t is not None and not _t.done():          # 17.12: поток только открылся — ждём первую живую цену
        _end = time.time() + PO_LIVE_WAIT_SEC
        while live_px is None and time.time() < _end:
            time.sleep(0.25)
            live_px, live_ts = _lp(pair)
    res["entry_live"] = live_px
    _track = globals().get("_po_track_live", lambda *a: None)
    # 15.12: квант-модель даёт прогноз только в самых уверенных случаях (иначе None).
    # "shadow" — прогноз пишется в CSV как QUANT_OFF и проверяется живой ценой, на сигналы не влияет; "live" — сигнал QUANT.
    p_any = None
    q_on = (QUANT_MODE in ("shadow", "live")                         # 18.12: QUANT_MODE = "off" — модель не вызывается
            and (any(globals().get("_QUANT", {}).values()) or bool(globals().get("_QUANT_H"))))
    raw1q = _get_closed(pair, "1min", QUANT_WARMUP + 50, ttl=0)[0] if q_on and res.get("bar_close") is not None else None
    if raw1q is not None and not raw1q.empty and raw1q["dt_utc"].iloc[-1] != raw1["dt_utc"].iloc[-1]:
        raw1q = None                                                 # история для модели не дошла до той же свечи — пропуск
    if raw1q is not None:
        p_any = _quant_p_up(raw1q, raw5, raw15, market=("OTC" if pair.endswith(" OTC") else "REAL"), any_mode=True)
        try:
            quant_p_all(raw1q, pair)                                 # уверенные прогнозы на все экспирации → qp_*m в CSV
        except Exception as e:
            print("⚠️ qp:", e)
    p_up = p_any if QUANT_MODE == "live" else None
    if p_any is not None and QUANT_MODE == "shadow":
        with _DECISION_LOCK:
            if _LAST_QSHADOW.get(pair) != res["bar_close"]:
                _LAST_QSHADOW[pair] = res["bar_close"]
                qd, q = ("BUY" if p_any >= 0.5 else "SELL"), _QUANT.get(_qkey("OTC" if pair.endswith(" OTC") else "REAL")) or {}
                ts = res["bar_close"].to_pydatetime()
                log_signal(pair, qd, round((q.get("report") or {}).get("acc_sel", 0.5) * 100, 1), QUANT_HORIZON,
                           res["entry_price"], {"setup": "QUANT_OFF", "model_p": round(p_any, 4),
                                                "reasons": json.dumps(["QUANT_SHADOW"]), "entry_live": live_px,
                                                "entry_live_utc": live_ts.isoformat() if live_ts else None}, ts=ts)
                _track(pair, qd, QUANT_HORIZON, "QUANT_OFF", ts, live_px, live_ts)

    # 1) Основные A/B-сигналы: AI Decision Brain принимает решение ДО записи в CSV.
    if res.get("dir") in ("BUY", "SELL"):
        brain = ai_decision_brain(raw1q if raw1q is not None else raw1, raw5, raw15, res)   # квант-модели нужно 400 свечей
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
    if "COOLDOWN" in res["reasons"]:                                  # 18.12: по паре только что был сигнал A/B — C не выдаётся
        return res, None

    # 17.12: решение центра на эту свечу (одно на свечу, тот же расчёт идёт в журнал ai_votes)
    _cn, _need = globals().get("ai_center_now"), globals().get("ai_center_need")
    need = bool(callable(_need) and _need(pair))                    # ждать центр — только если он что-то решает для рынка
    ctr = _cn(pair, res["bar_close"], wait=need) if callable(_cn) else None
    cdec = (ctr or {}).get("dec") or {}
    ctr_live = (ctr or {}).get("mode") == "LIVE"
    ctr_sig = None
    if ctr_live and cdec.get("decision") in ("BUY", "SELL") and cdec.get("expiry"):
        lc = _LAST_CENTER.get(pair)
        cd = _entry_drift_atr(res, cdec["decision"], live_px)
        if lc and lc[1] == cdec["decision"] and res["bar_close"] - lc[0] < pd.Timedelta(minutes=CENTER_COOLDOWN_MIN):
            pass
        elif LATE_ENTRY_MAX_ATR is not None and cd is not None and cd > LATE_ENTRY_MAX_ATR:
            pass
        else:
            ctr_sig = cdec

    warns = [r for r in res["reasons"]
             if r in ("OUT_OF_SESSION", "LOW_VOLATILITY", "SPIKE", "COOLDOWN")]
    if p_up is not None:                                       # 15.12: p_up есть только при уверенном прогнозе
        q = _QUANT.get(_qkey("OTC" if pair.endswith(" OTC") else "REAL")) or {}
        direction, passes, tag, why = ("BUY" if p_up >= 0.5 else "SELL"), True, "QUANT", "QUANT_MODEL"
        res["model_conf"] = (q.get("report") or {}).get("acc_sel")   # точность уверенных прогнозов на тесте, не «сырая» вероятность
        lean = None
    else:
        direction, lean = _lean_direction(raw1, raw5, raw15)
        sgn, t5, t15 = (1 if direction == "BUY" else -1), res["trend_m5"], res["trend_m15"]
        t30 = res.get("trend_m30", 0)
        passes = (lean >= FORCED_MIN_LEAN
                  and (not FORCED_REQUIRE_SESSION or "OUT_OF_SESSION" not in warns)
                  and (not FORCED_REQUIRE_TREND_ALIGN
                       or (t15 != -sgn and t5 != -sgn and (t15 == sgn or t5 == sgn)))
                  and (not globals().get("FORCED_ALIGN_M30", False) or t30 != -sgn))
        tag, why = "FORCED", "FORCED_LEAN"
    filt_why = "QUANT_FILTERED" if tag == "QUANT" else "FORCED_FILTERED"
    if tag == "FORCED" and passes and not FORCED_REAL and not pair.endswith(" OTC"):
        passes, filt_why = False, "FORCED_REAL_OFF"
    mkt = "OTC" if pair.endswith(" OTC") else "REAL"
    air = (_ai_regime(pair, res["bar_close"]) if tag == "FORCED" and (pair.endswith(" OTC") or mkt in FORCED_FLIP_MARKETS)
           else None)
    flip_from = None
    rng = (_range_edge(raw1) if tag == "FORCED" and RANGE_EDGE and mkt in RANGE_EDGE_MARKETS
           and OVERLAY_MODE.get("RANGE_EDGE", "live") != "off" else None)
    forced_dir = direction if tag == "FORCED" else None
    rk = _rank60(raw1)                                                # 18.12: ранг закрытия за час — из тех же 150 свечей M1
    ov = None                                                         # надстройка: (сетап, направление, причина, отсев, flip_from)
    if rng and rng["dir"]:                                            # 18.12: отбой от границы узкого коридора — свой сетап
        ov = ("RANGE_EDGE", rng["dir"], "RANGE_EDGE_" + rng["dir"], "RANGE_EDGE_FILTERED", None)
    elif (passes and tag == "FORCED" and FORCED_FLIP_EDGE is not None and mkt in FORCED_FLIP_MARKETS and rk is not None
          and OVERLAY_MODE.get("FORCED_FLIP", "live") != "off"):     # 18.12: разворот у края диапазона часа
        if (direction == "SELL" and rk <= -FORCED_FLIP_EDGE) or (direction == "BUY" and rk >= FORCED_FLIP_EDGE):
            ov = ("FORCED_FLIP", "BUY" if direction == "SELL" else "SELL", "FORCED_FLIP_EDGE", "FORCED_FLIP_FILTERED", direction)
    shadow = None                                                     # 18.12: надстройка без сданного экзамена — тень
    if ov:
        ov_live = overlay_exam(ov[0], mkt)["live"]
        if ov_live:
            tag, direction, why, filt_why, flip_from = ov
            passes = True
        else:
            shadow = ov
        lbl = "" if ov_live else " (тень, в бою FORCED)"
        if ov[0] == "RANGE_EDGE":
            print(f"↔️ RANGE_EDGE{lbl} [{pair}] {ov[1]}: коридор {rng['lo']:.6g}–{rng['hi']:.6g} — {rng['n']} свечей, "
                  f"{rng['w_atr']} ATR, касаний {rng['t_bot']}/{rng['t_top']}, "
                  f"цена на {rng['pos']:.0%} коридора" + (f"; FORCED был {forced_dir}" if forced_dir != ov[1] else ""))
        else:
            print(f"🔄 FORCED_FLIP{lbl} [{pair}] {ov[4]} → {ov[1]}: цена у {'дна' if ov[1] == 'BUY' else 'вершины'} часа "
                  f"(ранг {rk + 0.5:.0%})")
    hard = [r for r in warns if r in C_BLOCK_WARNS]                  # 18.12: всплеск / низкая волатильность — как у A/B
    if passes and hard:
        passes, filt_why = False, hard[0]
    if passes and FORCED_AI_FILTER and air:
        blk = FORCED_AI_BLOCK if tag == "FORCED" else [b for b in FORCED_AI_BLOCK if b == "PRICE_STEP_RECENT"]   # FLIP / RANGE_EDGE
        hit = [b for b in blk if b == air["mregime"] or (b == "PRICE_STEP_RECENT" and air["step"])]
        if hit:
            passes, filt_why = False, "FORCED_AI_" + hit[0]
        elif FORCED_AI_MIN_ER is not None and air["er60"] < FORCED_AI_MIN_ER:
            passes, filt_why = False, "FORCED_AI_LOW_ER"
    drift = _entry_drift_atr(res, direction, live_px)            # поздний вход
    late = LATE_ENTRY_MAX_ATR is not None and drift is not None and drift > LATE_ENTRY_MAX_ATR
    if passes and late:
        passes, filt_why = False, "LATE_ENTRY"
    fv = None
    if tag == "FORCED" and direction in ("BUY", "SELL"):              # 17.12: вердикт центра по FORCED (всегда — в журнал)
        _cf = globals().get("ai_center_forced")
        try:
            fv = _cf(pair, res["bar_close"], direction, lean, wait=need) if callable(_cf) else None
        except Exception as e:
            print(f"⚠️ центр/FORCED [{pair}]:", e)
        if passes and ctr_live and fv and fv.get("verdict") == "SKIP":  # SKIP — только если фильтр допущен в сейфе
            passes, filt_why = False, "CENTER_SKIP"
    aw = None                                                         # 19.12: направление по запросу и уровень уверенности
    if tag == "FORCED" and direction in ("BUY", "SELL"):
        _caw = globals().get("ai_center_always")
        try:
            aw = (_caw(pair, res["bar_close"], _c_expiry("FORCED"), direction, wait=need,
                       force=AI_DIR_SOURCE == "CENTER") if callable(_caw) else None)
        except Exception as e:
            print(f"⚠️ центр/направление [{pair}]:", e)
        if aw and aw["source"] == "CENTER" and ctr_live and AI_DIR_LIVE:   # направление центра (сдан экзамен / AI_DIR_SOURCE)
            if aw["dir"] != direction:
                was_late, direction = late, aw["dir"]
                drift = _entry_drift_atr(res, direction, live_px)
                late = LATE_ENTRY_MAX_ATR is not None and drift is not None and drift > LATE_ENTRY_MAX_ATR
                if passes and late:
                    passes, filt_why = False, "LATE_ENTRY"
                elif not passes and was_late and filt_why == "LATE_ENTRY" and not late:   # поздним был только FORCED
                    passes = True
            tag, why = "AI_DIR", ("AI_DIRECTION" if aw.get("approved") else "AI_DIRECTION_NOEXAM")
            if passes:
                filt_why = "AI_DIR_FILTERED"
        if aw and aw["dir"] != direction:                             # уровень — только для выданного направления
            aw = None
    tshadow, c_dir = [], direction                                  # 19.12: центр против FORCED → FORCED (тень + экзамен)
    hits = ([r for r in ARB_RULES if OVERLAY_MODE.get(r, "live") != "off" and _arb_hit(r, res, forced_dir, lean, air)]
            if tag == "AI_DIR" and forced_dir in ("BUY", "SELL") and direction != forced_dir else [])
    if hits:
        t_drift = _entry_drift_atr(res, forced_dir, live_px)
        t_late = LATE_ENTRY_MAX_ATR is not None and t_drift is not None and t_drift > LATE_ENTRY_MAX_ATR
        t_ok = passes and not t_late and not ctr_sig
        t_why = "SHADOW_MODE" if t_ok else ("LATE_ENTRY" if t_late else "CENTER_PRIORITY" if ctr_sig else filt_why)
        live_r = next((r for r in hits if overlay_exam(r, mkt)["live"]), None)
        for r in hits:
            if r != live_r:
                tshadow.append((r, t_ok, t_why, forced_dir, c_dir))
        if live_r:
            if passes and t_late:
                passes, filt_why = False, "LATE_ENTRY"
            elif not passes and filt_why == "LATE_ENTRY" and not t_late:
                passes = True
            tag, direction, why, drift, aw = live_r, forced_dir, live_r, t_drift, None
            if not passes and filt_why == "AI_DIR_FILTERED":
                filt_why = "FORCED_FILTERED"
    # 26.12: выбранное Женей направление второй раз не разворачивать (ни HOUR_EDGE, ни CHASE_FLIP)
    rev = tag == "AI_DIR" and any(mkt in ARB_REVERSE.get(r, ()) for r in hits)
    fixed = rev or tag == "STRONG_FORCED"
    if rev and "TREND_REV" not in warns:
        warns = warns + ["TREND_REV"]
    edge = tag in ("FORCED", "AI_DIR") + ARB_RULES and _hour_edge(direction, rk)   # 24.12: покупка у верха / продажа у низа часа
    if edge and OVERLAY_MODE.get("HOUR_EDGE") != "off":
        e_dir = "SELL" if direction == "BUY" else "BUY"
        e_drift = _entry_drift_atr(res, e_dir, live_px)
        e_late = LATE_ENTRY_MAX_ATR is not None and e_drift is not None and e_drift > LATE_ENTRY_MAX_ATR
        e_ok = passes and not e_late and not ctr_sig
        if overlay_exam("HOUR_EDGE", mkt)["live"] and not fixed:
            if passes and e_late:
                passes, filt_why = False, "LATE_ENTRY"
            flip_from = direction
            tag, direction, why, drift, aw = "HOUR_EDGE", e_dir, "HOUR_EDGE", e_drift, None
        else:
            tshadow.append(("HOUR_EDGE", e_ok, "SHADOW_MODE" if e_ok else
                            "LATE_ENTRY" if e_late else "CENTER_PRIORITY" if ctr_sig else filt_why, e_dir, direction))
    mf = None                                                         # 26.12: переворот сигнала — тень (в бою только при "live")
    if tag in ("FORCED", "AI_DIR") and direction in ("BUY", "SELL"):
        try:
            if "OTC" == mkt and OVERLAY_MODE.get("FLIP_EMA50") != "off":
                mf = _features(raw1, raw5, raw15)
            flips = _flip_hits(direction, mkt, forced_dir if tag == "AI_DIR" else None, (mf or {}).get("d_ema50"),
                               aw["p_dir"] if aw and tag == "AI_DIR" else None)
        except Exception as e:
            print(f"⚠️ переворот [{pair}]:", e)
            flips = []
        f_dir, f_from = ("SELL" if direction == "BUY" else "BUY"), direction
        live_f = next((k for k in flips if OVERLAY_MODE.get(k) == "live"), None)
        f_ok = passes and not ctr_sig
        for k in flips:
            if k != live_f:
                tshadow.append((k, f_ok, "SHADOW_MODE" if f_ok else "CENTER_PRIORITY" if ctr_sig else filt_why, f_dir, f_from))
        if live_f:
            flip_from = direction
            tag, direction, why, drift, aw = live_f, f_dir, live_f, _entry_drift_atr(res, f_dir, live_px), None
    if tag in ("FORCED", "AI_DIR", "HOUR_EDGE") + ARB_RULES and not fixed and _chase(raw1, direction):   # 26.12: движение уже прошло
        if CHASE_ACTION == "FLIP":
            flip_from, direction = direction, "SELL" if direction == "BUY" else "BUY"
            tag, why, aw = "CHASE_FLIP", "CHASE_FLIP", None
            drift = _entry_drift_atr(res, direction, live_px)
        elif passes:
            passes, filt_why = False, "CHASE"
    # 26.12: предупреждение — по цене входа (к ней цена могла уйти от края), а тень и экзамен выше — по-прежнему по закрытию свечи
    if (OVERLAY_MODE.get("HOUR_EDGE") != "off" and tag in ("FORCED", "AI_DIR", "CHASE_FLIP") + ARB_RULES
            and _hour_edge(direction, rk if live_px is None else _rank60(raw1, live_px))):
        warns = warns + ["HOUR_EDGE_" + direction]
    srv = None
    if tag in ("FORCED", "AI_DIR") and direction in ("BUY", "SELL"):   # правило по журналу (центр); 19.12: и для AI_DIR
        _srf = globals().get("ai_signal_rule")
        if callable(_srf):
            try:
                srv = _srf(pair, res["bar_close"], tag, direction, {
                    "timestamp_utc": res["bar_close"].isoformat(),
                    "entry_live_utc": live_ts.isoformat() if live_ts else None, "lean": lean,
                    "trend_m1": res.get("trend_m1"), "trend_m5": res.get("trend_m5"), "trend_m15": res.get("trend_m15"),
                    "trend_m30": res.get("trend_m30"), "entry_drift_atr": _entry_drift_atr(res, direction, live_px),
                    "atr_pct": res.get("atr_pct"), "ai_er60": air["er60"] if air else None,
                    "ai_sl21": air["sl21"] if air else None, "ai_mregime": air["mregime"] if air else None}, wait=need)
            except Exception as e:
                print(f"⚠️ правило по журналу [{pair}]:", e)
        if passes and ctr_live and srv == "SKIP":                    # SKIP — только если правило допущено в сейфе
            passes, filt_why = False, "SIGNAL_RULE_SKIP"
    if passes and ctr_sig:
        passes, filt_why = False, "CENTER_PRIORITY"
    sh_pass, sh_why = False, None
    if shadow:                                                        # 18.12: прошла бы тень фильтры, будь она в бою
        sh_pass, sh_why = True, "SHADOW_MODE"
        s_drift = _entry_drift_atr(res, shadow[1], live_px)
        if hard:
            sh_pass, sh_why = False, hard[0]
        elif FORCED_AI_FILTER and air and "PRICE_STEP_RECENT" in FORCED_AI_BLOCK and air["step"]:
            sh_pass, sh_why = False, "FORCED_AI_PRICE_STEP_RECENT"
        elif FORCED_AI_FILTER and air and FORCED_AI_MIN_ER is not None and air["er60"] < FORCED_AI_MIN_ER:
            sh_pass, sh_why = False, "FORCED_AI_LOW_ER"
        elif LATE_ENTRY_MAX_ATR is not None and s_drift is not None and s_drift > LATE_ENTRY_MAX_ATR:
            sh_pass, sh_why = False, "LATE_ENTRY"
        elif ctr_sig:
            sh_pass, sh_why = False, "CENTER_PRIORITY"

    res.update(prob=50.0, points=0, agree=0, grade="C", lean=lean, ai_grade=aw)
    if passes:
        res.update(dir=direction,
                   expiry=_c_expiry("FORCED" if tag in ("FORCED_FLIP", "RANGE_EDGE", "AI_DIR", "HOUR_EDGE", "CHASE_FLIP") + ARB_RULES + tuple(FLIP_RULES) else tag),
                   setup=tag, reasons=[why] + warns)
    else:
        res.update(dir="NONE", expiry=None, setup=None, reasons=[filt_why])
        _ac = globals().get("_PO_AUTOSCAN")
        manual = not (_ac is not None and _ac.get())
        if (ALWAYS_DIRECTION and manual and not ctr_sig and direction in ("BUY", "SELL")
                and tag in ("FORCED", "AI_DIR", "HOUR_EDGE", "CHASE_FLIP") + ARB_RULES + tuple(FLIP_RULES)):                     # 19.12: по запросу — направление всегда
            res.update(dir=direction, expiry=_c_expiry("FORCED"), setup=tag, advisory=True,
                       reasons=[filt_why] + ([why] if tag == "CHASE_FLIP" else []) + warns)

    if LOG_FORCED and direction in ("BUY", "SELL"):
        with _DECISION_LOCK:
            if _LAST_FORCED.get(pair) != res["bar_close"]:
                ts = res["bar_close"].to_pydatetime()
                extra = {
                    "points": 0, "atr_pct": res["atr_pct"], "trend_m1": res.get("trend_m1"),
                    "trend_m5": res["trend_m5"], "trend_m15": res["trend_m15"], "trend_m30": res.get("trend_m30"),
                    "agree": 0, "lean": lean, "model_p": p_up,
                    "memory_features": mf or _features(raw1, raw5, raw15),
                    "reasons": json.dumps(res["reasons"], ensure_ascii=False),
                    "entry_live": live_px, "entry_live_utc": live_ts.isoformat() if live_ts else None,
                    "entry_drift_atr": drift,
                    "ai_mregime": air["mregime"] if air else None, "ai_step": air["step"] if air else None,
                    "ai_er60": round(air["er60"], 4) if air else None,
                    "ai_sl21": round(air["sl21"], 3) if air else None,      # 16.12: наклон EMA21 в ATR — проверка входов на откате
                    # 17.12: центр решений на этой свече: решение, P(BUY) на 2 мин, вердикт по FORCED и P(выигрыш)
                    "ctr_dec": cdec.get("decision"), "ctr_reason": cdec.get("reason"),
                    "ctr_p2": (cdec.get("p") or {}).get(2),
                    "ctr_verdict": fv.get("verdict") if fv else None, "ctr_pwin": fv.get("p_win") if fv else None,
                    "sr_verdict": srv,                                    # 18.12: правило по журналу сигналов
                    "flip_from": flip_from,                               # 18.12: каким было направление FORCED до разворота
                    "rank60": round(rk + 0.5, 3) if rk is not None else None,   # 18.12: место цены в диапазоне часа: 0 — дно, 1 — вершина
                    "forced_dir": forced_dir,                             # 18.12: направление FORCED на этой свече
                    "rng_lo": rng["lo"] if rng else None, "rng_hi": rng["hi"] if rng else None,
                    "rng_pos": rng["pos"] if rng else None, "rng_w_atr": rng["w_atr"] if rng else None,
                    "rng_er": rng["er"] if rng else None, "rng_n": rng["n"] if rng else None,
                    "rng_touch": min(rng["t_top"], rng["t_bot"]) if rng else None,
                    **_ctr_side(pair, res["bar_close"]),                  # 18.12: куда смотрит центр (тень)
                    # 19.12: направление по запросу: кто дал (CENTER / FORCED), уровень уверенности, P центра за направление
                    "aw_src": aw["source"] if aw else None, "aw_grade": aw["grade"] if aw else None,
                    "aw_p": aw["p_dir"] if aw else None,
                    "args": _args_js(pair, res["bar_close"]),             # 24.12: доводы с весами и новые сочетания (тень)
                }
                exp = _c_expiry("FORCED" if tag in ("FORCED_FLIP", "RANGE_EDGE", "AI_DIR", "HOUR_EDGE", "CHASE_FLIP") + ARB_RULES + tuple(FLIP_RULES) else tag)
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
                if shadow:                                        # 18.12: тень надстройки — всегда по живой цене (экзамен)
                    s_tag, s_dir = shadow[0], shadow[1]
                    s_exp = _c_expiry("FORCED")
                    log_signal(pair, s_dir, 50.0, s_exp, res["entry_price"], dict(
                        extra, setup=s_tag + "_OFF", flip_from=shadow[4],
                        reasons=json.dumps([sh_why] + ([shadow[2]] if sh_pass else []) + warns, ensure_ascii=False),
                        entry_drift_atr=_entry_drift_atr(res, s_dir, live_px)), ts=ts)
                    _track(pair, s_dir, s_exp, s_tag + "_OFF", ts, live_px, live_ts)
                for r, t_ok, t_why, t_dir, t_from in tshadow:     # 19.12: тени правил «центр против FORCED», 24.12: HOUR_EDGE, 26.12: FLIP_*
                    s_exp = _c_expiry("FORCED")
                    log_signal(pair, t_dir, 50.0, s_exp, res["entry_price"], dict(
                        extra, setup=r + "_OFF", flip_from=t_from, entry_drift_atr=_entry_drift_atr(res, t_dir, live_px),
                        reasons=json.dumps([t_why] + ([r] if t_ok else []) + warns, ensure_ascii=False)), ts=ts)
                    _track(pair, t_dir, s_exp, r + "_OFF", ts, live_px, live_ts)
                _LAST_FORCED[pair] = res["bar_close"]

    if ctr_sig:                                                    # 17.12: сигнал центра — вместо C/FORCED на этой свече
        d_, e_ = ctr_sig["decision"], int(ctr_sig["expiry"])
        pb = float(ctr_sig["p"].get(e_, 0.5))
        conf = pb if d_ == "BUY" else 1.0 - pb
        res.update(dir=d_, expiry=e_, setup="CENTER", grade="AI", prob=round(conf * 100, 1), points=0, agree=0,
                   model_conf=conf, model_dir=d_, reasons=["CENTER_EDGE"] + warns)
        with _DECISION_LOCK:
            if _LAST_CENTER.get(pair, (None,))[0] != res["bar_close"]:
                ts = res["bar_close"].to_pydatetime()
                log_signal(pair, d_, round(conf * 100, 1), e_, res["entry_price"], {
                    "setup": "CENTER", "points": 0, "atr_pct": res["atr_pct"], "trend_m1": res.get("trend_m1"),
                    "trend_m5": res["trend_m5"], "trend_m15": res["trend_m15"], "trend_m30": res.get("trend_m30"),
                    "agree": 0, "lean": lean, "reasons": json.dumps(["CENTER_EDGE"] + warns, ensure_ascii=False),
                    "entry_live": live_px, "entry_live_utc": live_ts.isoformat() if live_ts else None,
                    "entry_drift_atr": _entry_drift_atr(res, d_, live_px),
                    "ctr_dec": d_, "ctr_reason": ctr_sig.get("reason"), "ctr_p1": ctr_sig["p"].get(1),
                    "ctr_p2": ctr_sig["p"].get(2), "ctr_p3": ctr_sig["p"].get(3), "ai_mregime": ctr_sig.get("mregime"),
                    "ctr_mods": json.dumps(ctr_sig.get("scores") or {})}, ts=ts)
                _track(pair, d_, e_, "CENTER", ts, live_px, live_ts)
                _LAST_CENTER[pair] = (res["bar_close"], d_)
                res["is_new"] = True
    return res, None


_LAST_QSHADOW = {}      # 15.12: теневые прогнозы квант-модели — не чаще раза за свечу
LIVE_TRACK_OFF = True   # отслеживать живую цену и у отсеянных сигналов (FORCED_OFF) — для честной проверки фильтров


def late_entry_report():
    """print(late_entry_report()) — поздний вход против остальных сигналов, только по живой цене (_outcome)."""
    d = _with_outcome(_stats_log())                       # 23.12: тот же итог, что в «Статистике»; AI_DIR — направление центра
    if d.empty:
        return "Живых результатов ещё нет."
    d = d[d["result"].isin(["WIN", "LOSE"]) & d["setup"].astype(str).str.match(r"^(FORCED|AI_DIR)(_OFF)?$")]
    why = d["reasons"].astype(str)
    groups = [("Поздний вход (отсеян LATE_ENTRY)", why.str.contains("LATE_ENTRY")),
              ("Отсеян другим фильтром", d["setup"].astype(str).str.endswith("_OFF") & ~why.str.contains("LATE_ENTRY")),
              ("Отправленные сигналы", ~d["setup"].astype(str).str.endswith("_OFF"))]
    lines = ["Только по живой цене. Безубыточность: 54,1% при выплате 85%, 52,1% при 92%."]
    for name, m in groups:
        g = d[m]
        n, w = len(g), int((g["result"] == "WIN").sum())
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
            n, w = len(g), int((g["result"] == "WIN").sum())
            lines.append(f"  {b}: {w}/{n} = {w / n * 100:.1f}%")
    return "\n".join(lines)


print("✅ PATCH v10 AI Decision Brain загружен (+ фильтр позднего входа "
      f"{LATE_ENTRY_MAX_ATR} ATR).")
print("   A/B управление:", "ВКЛ" if AI_BRAIN_ENABLED else "ВЫКЛ")
print("   RANGE_EDGE (отбой от границ боковика, коридор — динамически):",
      f"{RANGE_EDGE_MIN_N}–{RANGE_EDGE_MAX_N} свечей, ≤ {RANGE_EDGE_MAX_ATR:g} ATR, касаний ≥ {RANGE_EDGE_TOUCHES}, край {RANGE_EDGE_ZONE:.0%}, "
      f"рынки {', '.join(RANGE_EDGE_MARKETS) or '—'}" if RANGE_EDGE and RANGE_EDGE_MARKETS else "ВЫКЛ")
print("   FORCED_FLIP (разворот у края часа):", f"крайние {(0.5 - FORCED_FLIP_EDGE) * 100:.0f}% диапазона часа, рынки {', '.join(FORCED_FLIP_MARKETS) or '—'}"
      if FORCED_FLIP_EDGE is not None and FORCED_FLIP_MARKETS else "ВЫКЛ")
print("   Надстройки FORCED:", ", ".join(f"{k} — {v}" for k, v in OVERLAY_MODE.items()),
      f"(exam: в бой после ≥ {OVERLAY_EXAM_MIN_N} сделок в тени, HOUR_EDGE — ≥ {OVERLAY_EXAM_SIZE['HOUR_EDGE'][0]}, с нижней границей выше безубытка; print(overlay_report()))")
print("   Блокеры C-сигналов:", ", ".join(C_BLOCK_WARNS) or "нет", "| при COOLDOWN (недавний A/B по паре) C не выдаётся")
print("   Экспирация: НЕ ИЗМЕНЯЕТСЯ — берётся из существующих настроек _decide().")
print("   Quant-модель:", "загружена" if globals().get("_QUANT", {}).get("obj") else "не загружена — A/B остаются на старой логике")


def quant_live_report():
    """print(quant_live_report()) — уверенные прогнозы квант-модели (QUANT и теневые QUANT_OFF) по живой цене."""
    d = _with_outcome(_stats_log())
    if d.empty:
        return "Живых результатов пока нет."
    d = d[d["setup"].astype(str).isin(["QUANT", "QUANT_OFF"]) & d["result"].isin(["WIN", "LOSE"])]
    if "reasons" in d.columns:
        d = d[d["reasons"].astype(str).str.contains("QUANT_SHADOW|QUANT_MODEL")]
    if d.empty:
        return "Уверенных прогнозов квант-модели с живым результатом пока нет."
    lines = [f"Квант-модель, уверенные прогнозы, только живая цена (режим {QUANT_MODE}):"]
    for mk, g in d.groupby(np.where(d["pair"].astype(str).str.endswith(" OTC"), "OTC", "REAL")):
        w, n = int((g["result"] == "WIN").sum()), len(g)
        lo = _ci(w, n)[0]
        lines.append(f"  {mk}: {w / n * 100:.1f}% на {n}, нижняя граница {lo:.1f}% (безубыток {QUANT_BREAKEVEN[mk] * 100:.1f}%)")
    return "\n".join(lines)

