# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 10) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# =====================================================================
# PATCH v10 — AI DECISION BRAIN for основного потока A/B
# 31.12: Learning Engine (c09) убран: на сигнал не влиял. Метамодель — только тень (c11).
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
# =====================================================================

import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# ---------------------- НАСТРОЙКИ AI DECISION BRAIN -------------------
AI_BRAIN_ENABLED = False         # 18.12: выключен — без квант-модели ничего не решал (все A/B проходили с QUANT_MODEL_UNAVAILABLE)
AI_BRAIN_MIN_QUANT_CONF = 0.56       # ниже — Quant считается нейтральным
AI_BRAIN_VETO_CONF = 0.60            # сильное несогласие выше этого порога блокирует A/B
AI_BRAIN_AGREE_BONUS = 3.0           # прибавка к рейтингу A/B при согласии, п.п.


def ai_decision_brain(raw1, raw5, raw15, technical_result):
    """Оценивает уже найденный A/B-сетап; не рассчитывает и не меняет экспирацию."""
    result = {
        "enabled": bool(AI_BRAIN_ENABLED),
        "action": "PASS",
        "quant_p_up": None,
        "quant_direction": None,
        "quant_confidence": None,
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

    return result


# -------------------- ЗАМЕНА АНАЛИЗАТОРА A/B + QUANT-C ----------------
# Берём базовую функцию только для защиты от случайного повторного патча.
# Сам анализатор ниже повторяет текущий PATCH v8, добавляя Brain до логирования.

# ====================== КОНТРОЛЬ ЦЕНЫ ВХОДА ======================
# 31.12: сигнал посчитан по закрытию свечи (исходная цена). Прямо перед выдачей живая цена сверяется с ней: ушла в любую сторону
# дальше ENTRY_MAX_DRIFT_ATR или закрылась уже следующая свеча (ENTRY_MAX_AGE_SEC) — сигнал отменяется до новой свечи, в журнал
# идёт как *_OFF и проверяется живой ценой: print(entry_control_report()). Журнал 19–31.12, 1 мин: такие сигналы 46,8% WIN
# (101 / 115), остальные 52,6% (1493 / 1347); с 29.12 отдельно 8 / 8, поэтому пределы широкие. None — не проверять.
ENTRY_MAX_DRIFT_ATR = 1.0
ENTRY_MAX_AGE_SEC = 60
_ENTRY_OFF = {}                # пара → (свеча, причина): отменённый сигнал не возвращается до новой свечи
REASON_TRANSLATE_RU["ENTRY_MOVED"] = "Сигнал отменён: цена слишком далеко ушла от исходной — дождитесь новой свечи"
REASON_TRANSLATE_RU["ENTRY_EXPIRED"] = "Сигнал отменён: он устарел, уже закрылась новая свеча — запросите ещё раз"
REASON_TRANSLATE_RU["LATE_ENTRY"] = "Цена уже ушла в сторону сделки — поздний вход, сигнал пропущен"   # старые записи журнала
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

# 29.12: надстройки FORCED_FLIP, RANGE_EDGE, TREND / SLOPE / STRONG / LEAN_FORCED и HOUR_EDGE удалены (в бой не вышла ни одна).
# Пустой словарь оставлен, чтобы старая ячейка 4 в Colab с OVERLAY_MODE[...] не падала.
OVERLAY_MODE = {}


# 29.12: ход длинных свечей M5. Из трёх последних закрытых M5 не меньше двух длинные (тело от 1,5 среднего за 30 свечей) и в одну
# сторону. Центр в такие минуты чаще ставит против хода (откат), в сигнале этого не было видно. Журнал голосов 19–29.12, 1 мин:
# REAL против хода 36 WIN и 59 LOSE (37,9%), но 73 из 95 — за один день 21.12; OTC против хода 52,3% из 88.
# Архив: вход по ходу 49,9% REAL (157 тыс.) и 49,6% OTC (12 тыс.) — перевеса нет ни у одной стороны.
#  "flip" — сигнал против хода разворачивается по ходу; "mark" — направление прежнее, только пометка;
#  "along" — направление прежнее, пометка только у сигналов, которые и так по ходу; "off" — выключено.
# 30.12: на REAL разворот отключён (вживую 1 WIN и 8 LOSE, без разворота было бы 8 и 1); сигналы по ходу помечаются, против хода — нет.
LONG_RUN = {"REAL": "along", "OTC": "flip"}   # OTC — тоже разворот, решение 29.12
LONG_RUN_BODY = 1.5                    # тело длинной свечи, в средних телах M5
REASON_TRANSLATE_RU["LONG_RUN_FLIP"] = "Развёрнут по ходу длинных свечей M5 (центр был против хода)"
REASON_TRANSLATE_RU["LONG_RUN_ALONG"] = "🕯 По ходу длинных свечей M5"
REASON_TRANSLATE_RU["LONG_RUN_AGAINST"] = "⚠️ Против хода длинных свечей M5"


def _long_run(raw5):
    """Ход длинных свечей по закрытым M5: "BUY" — вверх, "SELL" — вниз, None — хода нет или мало свечей."""
    try:
        b = (raw5["close"].astype(float) - raw5["open"].astype(float)).to_numpy()[-33:]
    except Exception:
        return None
    if len(b) < 33 or not np.isfinite(b).all():
        return None
    lim = LONG_RUN_BODY * float(np.abs(b[:30]).mean())
    if lim <= 0:
        return None
    up, dn = int((b[30:] >= lim).sum()), int((b[30:] <= -lim).sum())
    return "BUY" if up >= 2 else "SELL" if dn >= 2 else None


# 29.12: ход свечей M1 — четыре фазы. Ход: за 5 закрытых свечей цена прошла от 2 обычных ходов (среднее тело за час × √5).
# Ход помнится ещё 2 свечи, и последняя закрытая свеча говорит, что с ним стало:
#   RUN — свеча идёт дальше (тело от 0,5 среднего) → вход по ходу; PULLBACK — такая же свеча против хода → вход по откату;
#   FADE — после свечи от 1 среднего тело вдвое меньше прошлого или ещё короче → ход затухает, вход против хода;
#   STOP — тело меньше 0,5 среднего → ход остановился, остаётся направление центра.
# С 15-й секунды минуты «последней» считается свеча, которая идёт сейчас (по живой цене): 29.12 AUD/NZD OTC 22:21 вошёл
# на 59-й секунде по ходу закрытой свечи, а текущая уже затухала. Границы тела для неё меньше: × √(секунд / 60).
# Затухание: Exness, 6 мес., 18 пар — против хода 50,8% из 50 тыс. на 30-й секунде; OTC, свечи — 50,5% из 6 тыс.
# Журнал голосов 19–29.12, 1 мин, OTC: 56,7% → 57,6% WIN из 231 (70 LOSE стали WIN, 68 WIN стали LOSE) — в пределах случайности.
# REAL: 52,1% → 51,1% из 188, а в архиве вход по ходу на REAL 48,2–48,5% из 171 тыс.: там хуже, вернуть пометку — "mark".
# Режимы как у LONG_RUN. Если M1 развернул или подтвердил сигнал, правило M5 его уже не трогает.
M1_PHASE = {"REAL": "flip", "OTC": "flip"}   # REAL — тоже вход по ходу, решение 29.12
# 30.12: разворот именно по ходу (фаза RUN) на REAL отключён: вживую 13 WIN и 19 LOSE, без разворота было бы 19 и 13. Сигналы по ходу помечаются;
# развороты по откату и на затухании работают как раньше. Вернуть — M1_RUN["REAL"] = "flip".
M1_RUN = {"REAL": "along", "OTC": "flip"}
M1_PHASE_MOVE, M1_PHASE_BODY = 2.0, 0.5
M1_PHASE_LIVE_SEC = 15                 # с какой секунды смотреть на текущую свечу; None — только закрытые
REASON_TRANSLATE_RU["M1_RUN_FLIP"] = "Развёрнут по ходу свечей M1 (центр был против хода)"
REASON_TRANSLATE_RU["M1_RUN_ALONG"] = "🕯 По ходу свечей M1"
REASON_TRANSLATE_RU["M1_RUN_AGAINST"] = "⚠️ Против хода свечей M1"
REASON_TRANSLATE_RU["M1_PULLBACK_FLIP"] = "Развёрнут по откату на M1 (центр был за прежний ход)"
REASON_TRANSLATE_RU["M1_PULLBACK_ALONG"] = "↩️ По откату на M1"
REASON_TRANSLATE_RU["M1_PULLBACK_AGAINST"] = "⚠️ Против отката на M1"
REASON_TRANSLATE_RU["M1_FADE_FLIP"] = "Развёрнут: ход свечей M1 затухает (центр был за ход)"
REASON_TRANSLATE_RU["M1_FADE_ALONG"] = "🔻 Ход свечей M1 затухает, вход против него"
REASON_TRANSLATE_RU["M1_FADE_AGAINST"] = "⚠️ Ход свечей M1 затухает, а сигнал по ходу"
REASON_TRANSLATE_RU["M1_STOP"] = "⏸ Ход свечей M1 остановился"
REASON_TRANSLATE_RU["EDGE_FLIP"] = "Развёрнут от границы тихого рынка внутрь (центр был наружу)"
REASON_TRANSLATE_RU["EDGE_ALONG"] = "📐 От границы тихого рынка внутрь"
REASON_TRANSLATE_RU["TREND_BACK_FLIP"] = "Развёрнут против общего тренда: он слабый (центр был по тренду)"
REASON_TRANSLATE_RU["TREND_BACK_ALONG"] = "↩️ Против общего тренда: он слабый"
REASON_TRANSLATE_RU["PART_BACK_FLIP"] = "Развёрнут: тренд не на всех таймфреймах и нет нового хода"
REASON_TRANSLATE_RU["PART_TREND"] = "Сигнал пропущен: тренд не на всех таймфреймах, рынок неспокойный — дождитесь новой свечи"
# 31.12: M1 и M5 — одно решение. Смотрят в одну сторону — общая пометка; спорят — сигнал не разворачивается, остаётся сторона центра
# (раньше всегда побеждал M1). Сработал один — его правило, как прежде. Архив, спор по M1: REAL 50,0% из 17 тыс., OTC 50,2% из 2,3 тыс. False — как раньше.
M1_M5_JOINT = True
REASON_TRANSLATE_RU["RUN_BOTH"] = "🔗 M1 и M5 в одну сторону"
# 31.12: M1 и M5 в сторону сигнала — уровень силы на ступень выше: слабый → средний, средний → сильный (решение Жени). У развёрнутого сигнала
# своего уровня нет, он считается от слабого. Архив: такие входы 48,9% REAL и 49,4% OTC, итог вживую — в side_rules_report(). False — без прибавки.
JOINT_POWER = True
REASON_TRANSLATE_RU["RUN_BOTH_MID"] = "🔗 M1 и M5 в одну сторону, сила +1: средняя"
REASON_TRANSLATE_RU["RUN_BOTH_TOP"] = "🔗 M1 и M5 в одну сторону, сила +1: сильная"
REASON_TRANSLATE_RU["RUN_DISPUTE"] = "⚖️ M1 и M5 спорят, сторону выбрал центр"
RUN_MARKS = ("RUN_BOTH", "RUN_BOTH_MID", "RUN_BOTH_TOP", "RUN_DISPUTE", "EDGE_FLIP", "EDGE_ALONG", "TREND_BACK_FLIP", "TREND_BACK_ALONG", "PART_BACK_FLIP", "LONG_RUN_FLIP", "LONG_RUN_ALONG", "LONG_RUN_AGAINST", "M1_RUN_FLIP", "M1_RUN_ALONG", "M1_RUN_AGAINST",
             "M1_PULLBACK_FLIP", "M1_PULLBACK_ALONG", "M1_PULLBACK_AGAINST",
             "M1_FADE_FLIP", "M1_FADE_ALONG", "M1_FADE_AGAINST", "M1_STOP", "STRETCH_LONG")   # строки под сигналом (c07)


def _m1_phase(raw1, px=None, sec=None):
    """Фаза хода по закрытым M1 и текущей свече (px — живая цена, sec — секунд с закрытия последней):
    (фаза, сторона входа). ("STOP", None) — ход остановился, (None, None) — хода нет или мало свечей."""
    try:
        o, c = (raw1[k].astype(float).to_numpy()[-67:] for k in ("open", "close"))
    except Exception:
        return None, None
    if len(c) < 67 or not (np.isfinite(o).all() and np.isfinite(c).all()):
        return None, None
    a = np.abs(c - o)
    run = 0
    for i in (66, 65, 64):                                            # ход на последней свече или на двух предыдущих
        lim = M1_PHASE_MOVE * 5 ** 0.5 * float(a[i - 64:i - 4].mean())
        mv = float(c[i] - o[i - 4])
        if lim > 0 and abs(mv) >= lim:
            run = 1 if mv > 0 else -1
            break
    if not run:
        return None, None
    unit = float(a[6:66].mean())
    if unit <= 0:
        return None, None
    prev, k = (run * float(c[i] - o[i]) / unit for i in (65, 66))
    f = 1.0
    if px is not None and sec is not None and M1_PHASE_LIVE_SEC is not None and M1_PHASE_LIVE_SEC <= sec <= 75:
        prev, k, f = k, run * float(px - c[66]) / unit, (min(sec, 60.0) / 60) ** 0.5
    if k <= -M1_PHASE_BODY * f:
        phase, side = "PULLBACK", -run
    elif prev >= 1 and k < 0.5 * prev * f:
        phase, side = "FADE", -run
    elif k < M1_PHASE_BODY * f:
        return "STOP", None
    else:
        phase, side = "RUN", run
    return phase, "BUY" if side > 0 else "SELL"


_LOGGED_PX = {}         # 27.12: пара → (свеча, направление, цена входа, время входа), с которыми сделка записана в журнал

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
# 1) подтверждённые A/B (только при SETUPS_VIA_CENTER = False); 2) сигнал центра (CENTER) — только при AI_CENTER_MODE = "LIVE" и только по рынку × экспирации,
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
    "QUANT_MODEL_UNAVAILABLE": "Квант-модель недоступна"})
REASON_TRANSLATE_RU["CENTER_SKIP"] = "AI-центр против этого FORCED (фильтр центра)"
REASON_TRANSLATE_RU["CENTER_PRIORITY"] = "На этой свече сигнал AI-центра — FORCED не отправлен"
REASON_TRANSLATE_RU["SIGNAL_RULE_SKIP"] = "AI-центр: правило по журналу сигналов против этого сигнала"


# 31.12: сетапы из ENABLED_SETUPS больше не отправляют сигнал сами. Сетап найден → сторону всё равно выбирает AI-центр (и правила после него),
# экспирация и фильтры тоже как у обычного сигнала. Совпал с итоговой стороной — строка в сигнале; сетап и его сторона пишутся в журнал
# (su_name, su_dir), итог — в print(side_rules_report()). False — как раньше: сетап отправляет свою сторону в обход центра.
SETUPS_VIA_CENTER = True
SETUP_RU = {"PULLBACK": "Откат", "REJECTION": "Отбой", "RANGE": "Диапазон", "BREAKOUT": "Пробой", "BREAKOUT_RETEST": "Ретест пробоя",
            "REVERSAL": "Разворот", "LIQUIDITY_SWEEP": "Снятие ликвидности", "BREAKOUT_FADE": "Против пробоя", "IMPULSE_FADE": "Против импульса"}
REASON_TRANSLATE_RU.update({f"SETUP_{k}": f"✅ Сетап «{v}» подтверждает сторону" for k, v in SETUP_RU.items()})


def _text_table(head, blocks):
    """Таблица для print: заголовок и блоки строк через черту, первая колонка влево, остальные вправо. → список строк."""
    size = [max(len(r[i]) for r in [head] + [r for b in blocks for r in b]) for i in range(len(head))]
    rule = lambda l, m, r: l + m.join("─" * (k + 2) for k in size) + r
    text = lambda r: "│" + "│".join(f" {c:<{k}} " if i == 0 else f" {c:>{k}} " for i, (c, k) in enumerate(zip(r, size))) + "│"
    out = [rule("┌", "┬", "┐"), text(head)]
    for b in blocks:
        if b:
            out += [rule("├", "┼", "┤")] + [text(r) for r in b]
    return out + [rule("└", "┴", "┘")]


def market_state_report(min_n=1):
    """print(market_state_report()) — таблицы WIN / LOSE отправленных сигналов по состояниям рынка, живая цена, REAL и OTC отдельно."""
    head = "Состояния рынка по M1, M5 и M15 (отправленные сигналы)"
    d = _with_outcome(_stats_log())
    if d.empty or "ms_state" not in d.columns:
        return head + "\n  сделок пока нет"
    d = d[d["result"].isin(["WIN", "LOSE"])]
    skipped = d["result"][d["setup"].astype(str).str.endswith("_OFF") & d["ms_state"].notna() & d["reasons"].astype(str).str.contains("PART_TREND")]
    d = d[d["setup"].astype(str).isin(["AI_DIR", "FORCED"])]
    none = d[d["ms_state"].isna()]                                 # 01.01: раньше пропадали молча, и «Всего» не сходилось с другими отчётами
    d = d[d["ms_state"].notna()]
    if d.empty:
        return head + "\n  сделок пока нет"
    side = pd.to_numeric(d["ms_side"], errors="coerce").fillna(0) * np.where(d["direction"] == "BUY", 1, -1)
    otc, out = d["pair"].astype(str).str.endswith(" OTC"), [head]

    def row(name, g):
        w, n = int((g["result"] == "WIN").sum()), len(g)
        lo, hi = _ci(w, n)
        cells = [name, str(n), str(w), str(n - w), f"{w / n * 100:.1f}%", f"{lo:.0f}–{hi:.0f}%"]
        for k in (side > 0, side < 0):                             # вход по стороне рынка и против неё: WIN / LOSE
            r = g["result"][k.reindex(g.index)]
            cells.append(f"{int((r == 'WIN').sum())} / {int((r == 'LOSE').sum())}" if len(r) else "—")
        return cells

    for mkt, m in (("REAL", ~otc), ("OTC", otc)):
        if not m.any():
            continue
        groups = [({"TREND": "общий тренд"}.get(st) or _mst.STATES_RU[st].split(",")[0], d[m & (d["ms_state"] == st)]) for st in _mst.STATES]
        states = [row(nm, g) for nm, g in sorted(groups, key=lambda x: -len(x[1])) if len(g) >= max(min_n, 1)]
        vol = []
        if "ms_level" in d.columns:
            groups = [(f"волатильность {nm}", d[m & (d["ms_level"] == lv)]) for lv, nm in _mst.LEVEL_RU.items()]
            vol = [row(nm, g) for nm, g in groups if len(g) >= max(min_n, 1)]
        out += ["", mkt] + _text_table(
            ["Состояние", "Сделок", "WIN", "LOSE", "% WIN", "95%", "По рынку", "Против"], [states, vol, [row("Всего с состоянием", d[m])]])
        g = none[none["pair"].astype(str).str.endswith(" OTC") == (mkt == "OTC")]
        if len(g):
            w, n = int((g["result"] == "WIN").sum()), int(m.sum())
            w1 = w + int((d["result"][m] == "WIN").sum())
            out.append(f"Без состояния ещё {len(g)}: WIN / LOSE {w} / {len(g) - w}. Все сигналы {mkt}: {w1} / {n + len(g) - w1}.")
    if len(skipped):                                                   # 01.01: отбор PART_PICK — что дали бы пропущенные сигналы
        w = int((skipped == "WIN").sum())
        out += ["", f"Пропущены, тренд не на всех таймфреймах: были бы {w} WIN / {len(skipped) - w} LOSE ({w / len(skipped) * 100:.1f}%)."]
    out += ["", "По рынку и Против — WIN / LOSE, когда вход совпал со стороной рынка или был против неё.",
            "Вывод по состоянию — не раньше 200 сделок в нём: до этого разница в 10 п. бывает случайной.",
            "Без состояния — сигналы до появления этой отметки (30.12) и те, где у пары не хватило свечей M1 подряд."]
    return "\n".join(out)


def _run_off(code, mkt, auto=True):
    """30.12: правило сейчас отключено на этом рынке — старые сделки в таблицах остаются. auto — учитывать и автоконтроль (31.12)."""
    if auto and code.endswith("_FLIP") and (_rule_held(code, mkt) or _rule_auto_off(code, mkt)):
        return True
    if code.startswith("EDGE"):
        return EDGE_ENTRY.get(mkt) != "flip"
    if code.startswith("TREND_BACK"):
        return TREND_BACK.get(mkt) != "flip"
    if code.startswith("PART_BACK"):
        return PART_BACK.get(mkt) != "flip"
    if code.startswith(("LONG_RUN", "M1_RUN")):
        mode = LONG_RUN.get(mkt) if code.startswith("LONG_RUN") else M1_RUN.get(mkt) if M1_PHASE.get(mkt) == "flip" else M1_PHASE.get(mkt)
        return mode != "flip" if code.endswith("_FLIP") else mode not in (("flip", "mark", "along") if code.endswith("_ALONG") else ("flip", "mark"))
    return code.startswith("M1_") and code.endswith("_FLIP") and M1_PHASE.get(mkt) != "flip"


SIDE_RULES = (("M1_PULLBACK_FLIP", "Откат M1"), ("M1_FADE_FLIP", "Затухание хода M1"), ("M1_RUN_FLIP", "По ходу M1"),
              ("LONG_RUN_FLIP", "По ходу M5"), ("EDGE_FLIP", "Граница тихого рынка"),
              ("TREND_BACK_FLIP", "Против слабого общего тренда"), ("PART_BACK_FLIP", "Тренд не на всех ТФ"))   # все правила, которые меняют сторону центра


# 31.12: автоконтроль правил. Раз в 5 минут бот считает по журналу развёрнутые сделки каждого правила; правило, которое доказанно портит
# сторону центра (от RULE_AUTO_MIN сделок и весь 95% диапазон WIN ниже 50%), перестаёт разворачивать сигналы на этом рынке. REAL и OTC отдельно.
# Состояние берётся из журнала, поэтому сохраняется после перезапуска; обратно само не включается.
RULE_AUTO_OFF = True
RULE_AUTO_MIN = 20
RULE_AUTO_KEEP = set()       # не отключать, что бы ни показал журнал: {("OTC", "M1_FADE_FLIP")}
RULE_AUTO_SEC = 300
# 02.01: развороты по M1 на OTC сначала доказывают пользу. Бот записывает в журнал, куда развернул бы сигнал (M1_…_HELD, в сигнале не видно),
# но оставляет сторону центра. Правило включается само, когда прошлые развороты и записанные вместе дают от RULE_PROOF_MIN сделок и нижняя
# граница 99% диапазона WIN выше 50%. Журнал 29.12–01.01: с разворотом 43 WIN / 53 LOSE, по центру 53 / 43. Архив, 39 пар OTC: сторона
# правил 49,7% из 31 тыс. разворотов, ни одна связка условий не держится на новых свечах. () — развороты как раньше.
RULE_PROOF = {"REAL": (), "OTC": ("M1_PULLBACK_FLIP", "M1_FADE_FLIP", "M1_RUN_FLIP")}
RULE_PROOF_MIN = 100
_RULE_AUTO = {"bad": frozenset(), "good": frozenset(), "at": 0.0, "busy": False, "ready": threading.Event(), "lock": threading.Lock()}


def _rule_counts(d, held=False):
    """{(рынок, правило): (WIN, сделок)} по развёрнутым отправленным сигналам, живая цена. held — сигналы, которые правило на проверке
    только хотело развернуть: WIN — если выиграла бы сторона правила."""
    out = {(m, c): (0, 0) for m in ("REAL", "OTC") for c, _ in SIDE_RULES}
    if d is None or d.empty or "reasons" not in d.columns:
        return out
    d = d[d["setup"].astype(str).isin(["AI_DIR", "FORCED"]) & d["result"].isin(["WIN", "LOSE"])]
    why, otc, won = d["reasons"].astype(str), d["pair"].astype(str).str.endswith(" OTC"), d["result"] == "WIN"
    for m, c in out:
        k = why.str.contains(c.replace("_FLIP", "_HELD") if held else c, regex=False) & (otc == (m == "OTC"))
        out[m, c] = (int(((won != held) & k).sum()), int(k.sum()))
    return out


def _rules_proven(counts, held):
    """Правила из RULE_PROOF, которые доказали пользу: развороты и записанные на проверке вместе."""
    both = {k: (counts[k][0] + held[k][0], counts[k][1] + held[k][1]) for k in counts}
    return frozenset((m, c) for (m, c), (w, n) in both.items() if c in RULE_PROOF.get(m, ()) and n >= RULE_PROOF_MIN and _ci(w, n, 2.58)[0] > 50)


def _rules_bad(counts):
    return frozenset(k for k, (w, n) in counts.items() if n >= RULE_AUTO_MIN and _ci(w, n)[1] < 50)


def _rule_auto_refresh():
    try:
        d = _with_outcome(_stats_log())
        counts = _rule_counts(d)
        bad, good = _rules_bad(counts), _rules_proven(counts, _rule_counts(d, held=True))
        for m, c in sorted(good - _RULE_AUTO["good"]):
            print(f"✅ Автоконтроль: правило «{dict(SIDE_RULES)[c]}» на {m} доказало пользу и снова разворачивает сигналы")
        for m, c in sorted(bad - _RULE_AUTO["bad"] - RULE_AUTO_KEEP):
            print(f"🛑 Автоконтроль: правило «{dict(SIDE_RULES)[c]}» на {m} портит сторону центра и больше не разворачивает сигналы")
        _RULE_AUTO.update(bad=bad, good=good)
    except Exception as e:
        print("⚠️ автоконтроль правил:", type(e).__name__, e)      # остаётся прошлый список
    finally:
        _RULE_AUTO.update(at=time.time(), busy=False)
        _RULE_AUTO["ready"].set()


def _rule_auto_wait():
    """Журнал читает фоновый поток; ждём его (до 3 с) только в самый первый раз."""
    with _RULE_AUTO["lock"]:
        start = not _RULE_AUTO["busy"] and time.time() - _RULE_AUTO["at"] > RULE_AUTO_SEC
        if start:
            _RULE_AUTO["busy"] = True
    if start:
        threading.Thread(target=_rule_auto_refresh, daemon=True).start()
    _RULE_AUTO["ready"].wait(3)


def _rule_auto_off(code, mkt):
    """Отключил ли автоконтроль это правило."""
    if not RULE_AUTO_OFF or (mkt, code) in RULE_AUTO_KEEP:
        return False
    _rule_auto_wait()
    return (mkt, code) in _RULE_AUTO["bad"]


def _rule_held(code, mkt):
    """02.01: правило на проверке (RULE_PROOF) и ещё не доказало пользу: сторону не меняет, только пишет в журнал."""
    if code not in RULE_PROOF.get(mkt, ()):
        return False
    _rule_auto_wait()
    return (mkt, code) not in _RULE_AUTO["good"]


def _setups_table(d, mkt):
    """Сделки, где на свече был сетап: итог стороны центра (она и отправлена) и стороны сетапа."""
    if d.empty or "su_name" not in d.columns:
        return []
    d = d[d["su_name"].notna() & d["setup"].astype(str).isin(["AI_DIR", "FORCED"]) & d["result"].isin(["WIN", "LOSE"])
          & (d["pair"].astype(str).str.endswith(" OTC") == (mkt == "OTC"))]
    rows = []
    for nm, g in d.groupby("su_name"):
        won, same = g["result"] == "WIN", g["su_dir"] == g["direction"]
        w, n, su = int(won.sum()), len(g), int((won == same).sum())
        rows.append([SETUP_RU.get(nm, nm), str(n), f"{w} / {n - w}", f"{su} / {n - su}", f"{int((won & same).sum())} / {int((~won & same).sum())}"])
    return _text_table(["Сетап на свече", "Сделок", "Сигнал", "Сторона сетапа", "Когда совпали"], [rows]) if rows else []


def side_rules_report():
    """31.12: print(side_rules_report()) — все правила, которые разворачивают сторону центра: итог с правилом и без него, живая цена."""
    d = _with_outcome(_stats_log())
    counts, held = _rule_counts(d), _rule_counts(d, held=True)
    bad, good = _rules_bad(counts) - RULE_AUTO_KEEP if RULE_AUTO_OFF else (), _rules_proven(counts, held)
    out = ["Правила, которые меняют сторону центра (только развёрнутые сделки)"]
    for mkt in ("REAL", "OTC"):
        rows, tw, tn = [], 0, 0
        for code, name in SIDE_RULES:
            w, n = counts[mkt, code]
            tw, tn = tw + w, tn + n
            lo, hi = _ci(w, n) if n else (0, 100)
            say = "сделок нет" if not n else "портит" if hi < 50 else "помогает" if lo > 50 else "пока неясно"
            now = "отключено" if _run_off(code, mkt, auto=False) else "на проверке" if code in RULE_PROOF.get(mkt, ()) and (mkt, code) not in good else "отключил бот" if (mkt, code) in bad else "включено"
            rows.append([name, now, str(n), f"{w} / {n - w}", f"{n - w} / {w}", f"{2 * w - n:+d}", say, "{} / {}".format(held[mkt, code][0], held[mkt, code][1] - held[mkt, code][0]) if held[mkt, code][1] else "—"])
        out += ["", mkt] + _text_table(["Правило", "Сейчас", "Развернуло", "С правилом", "Без правила", "Разница WIN", "Вывод", "На проверке"],
                                       [rows, [["Всего", "", str(tn), f"{tw} / {tn - tw}", f"{tn - tw} / {tw}", f"{2 * tw - tn:+d}", "", ""]]])
        if len(d):
            k = d["setup"].astype(str).isin(["AI_DIR", "FORCED"]) & (d["pair"].astype(str).str.endswith(" OTC") == (mkt == "OTC"))
            why, res = d["reasons"].astype(str), d["result"]
            rows = [[nm, f"{int(((res == 'WIN') & m).sum())} / {int(((res == 'LOSE') & m).sum())}"] for nm, m in (
                ("в одну сторону", k & why.str.contains("RUN_BOTH", regex=False)), ("спорят, решил центр", k & why.str.contains("RUN_DISPUTE", regex=False)))]
            out += _text_table(["M1 и M5", "WIN / LOSE"], [rows])
        out += _setups_table(d, mkt)
    return "\n".join(out + ["", "С правилом и Без правила — WIN / LOSE. Без правила — если бы бот оставил сторону AI-центра.",
                            "Вывод «портит» или «помогает» — только когда результат не объяснить случаем (95%). Остальные сигналы идут по стороне центра.",
                            f"Автоконтроль {'включён' if RULE_AUTO_OFF else 'выключен'}: правило с выводом «портит» от {RULE_AUTO_MIN} сделок бот отключает сам.",
                            f"На проверке — правило не меняет сторону, а пишет, что дал бы его разворот (WIN / LOSE). Включится само от {RULE_PROOF_MIN} сделок, если польза доказана (99%)."])


def long_run_report():
    """print(long_run_report()) — таблицы WIN / LOSE сигналов на ходе свечей M5 и M1, живая цена, REAL и OTC отдельно."""
    st = lambda code: ", ".join(f"{k} {'отключён' if _run_off(code, k) else 'включён'}" for k in ("REAL", "OTC"))
    head = f"Ход свечей. Разворот по ходу M5: {st('LONG_RUN_FLIP')}; по ходу M1: {st('M1_RUN_FLIP')}"
    d = _with_outcome(_stats_log())
    if d.empty or "reasons" not in d.columns:
        return head + "\n  сделок пока нет"
    d = d[d["setup"].astype(str).isin(["AI_DIR", "FORCED"]) & d["result"].isin(["WIN", "LOSE"])]
    why, otc, out = d["reasons"].astype(str), d["pair"].astype(str).str.endswith(" OTC"), [head]
    names = (("EDGE_FLIP", "граница, развёрнуты внутрь"), ("EDGE_ALONG", "граница, внутрь"),
             ("TREND_BACK_FLIP", "слабый общий тренд, развёрнуты против"), ("TREND_BACK_ALONG", "слабый общий тренд, против"),
             ("PART_BACK_FLIP", "тренд не на всех ТФ, развёрнуты"),
             ("LONG_RUN_FLIP", "M5, развёрнуты по ходу"), ("LONG_RUN_ALONG", "M5, по ходу"),
             ("LONG_RUN_AGAINST", "M5, против хода"), ("M1_RUN_FLIP", "M1, развёрнуты по ходу"),
             ("M1_RUN_ALONG", "M1, по ходу"), ("M1_RUN_AGAINST", "M1, против хода"),
             ("M1_PULLBACK_FLIP", "M1, развёрнуты по откату"), ("M1_PULLBACK_ALONG", "M1, по откату"),
             ("M1_PULLBACK_AGAINST", "M1, против отката"), ("M1_FADE_FLIP", "M1, развёрнуты на затухании"),
             ("M1_FADE_ALONG", "M1, на затухании против хода"), ("M1_FADE_AGAINST", "M1, на затухании по ходу"),
             ("M1_STOP", "M1, ход остановился"))
    known = why.str.contains("|".join(c for c, _ in names))
    flip = why.str.contains("|".join(c for c, _ in names if c.endswith("_FLIP")))

    def row(name, g):
        won, f = g["result"] == "WIN", flip[g.index]
        w, n, was = int(won.sum()), len(g), int((won != f).sum())   # was — WIN, если бы развёрнутые остались на стороне центра
        lo, hi = _ci(w, n)
        return [name, str(n), str(w), str(n - w), f"{w / n * 100:.1f}%", f"{lo:.0f}–{hi:.0f}%", f"{was} / {n - was}" if f.any() else "—"]

    for mkt, m in (("REAL", ~otc), ("OTC", otc)):
        if not (m & known).any():
            continue
        rows = [(c, row(nm + (" (ОТКЛЮЧЁН)" if _run_off(c, mkt) else ""), d[m & why.str.contains(c)])) for c, nm in names if (m & why.str.contains(c)).any()]
        out += ["", mkt] + _text_table(["Ход свечей", "Сделок", "WIN", "LOSE", "% WIN", "95%", "Без разворота"],
                                       [[r for c, r in rows if c.startswith(("EDGE", "TREND_BACK", "PART_BACK"))], [r for c, r in rows if c.startswith("LONG_RUN")], [r for c, r in rows if c.startswith("M1_")],
                                        [row("Всего", d[m & known])]])
    if len(out) == 1:
        return head + "\n  сделок пока нет"
    out += ["", "Без разворота — WIN / LOSE, если бы бот оставил сторону AI-центра."]
    if any("(ОТКЛЮЧЁН)" in x for x in out):
        out.append("(ОТКЛЮЧЁН) — на этом рынке правило больше не работает, в строке только прежние сделки.")
    return "\n".join(out)


# 30.12: состояние рынка по M1, M5 и M15 вместе (wog/market_state.py): общий тренд, откат, спор таймфреймов, начало / затухание,
# ускорение и парабола, пробой, коридор или пила, тихий рынок, волатильность. Пометка в сигнале и колонки в журнале; сторону и отбор сигналов не меняет.
MARKET_STATE = True
import importlib as _il
import wog.market_state as _mst
_il.reload(_mst)
REASON_TRANSLATE_RU.update(_mst.translations())


def _market_state(m1s):
    if not MARKET_STATE:
        return None
    try:
        return _mst.last(m1s)
    except Exception as e:
        print("⚠️ состояние рынка:", type(e).__name__, e)
        return None


# 30.12: тихий рынок на REAL, цена у границы последнего часа (крайние 10% или за границей) → вход внутрь. Архив, 10 пар, 11.09–30.12,
# 1 мин: 51,6% WIN (10434 / 9788), на последних 40% времени — 52,4% (3695 / 3355); 3 мин: 52,0%. Вход на минуту позже — 50,5%, поэтому
# место цены проверяется по живой цене. На OTC и в ровном коридоре перевеса нет: там только строка с границами.
EDGE_ENTRY = {"REAL": "flip", "OTC": "off"}  # "off" — сторону не менять
EDGE_HOURS_UTC = (7, 21)                     # часы, на которых проверено


def _edge_side(mst, mkt, px, bar_close):
    """Сторона входа от границы тихого рынка внутрь: "BUY" / "SELL" или None (не тихий рынок, цена внутри, выключено)."""
    if (not mst or mst["state"] != "DEAD" or px is None or EDGE_ENTRY.get(mkt) != "flip"
            or not EDGE_HOURS_UTC[0] <= bar_close.hour < EDGE_HOURS_UTC[1]):
        return None
    return {1: "BUY", -1: "SELL"}.get(_mst.edge(mst, px))


# 01.01: общий тренд (M1, M5 и M15 в одну сторону), а режим центра — «слабый тренд» → вход только против тренда. Голоса центра OTC
# 19.12–01.01, 1 мин: против 29 / 12, по тренду 16 / 28. На свечах 39 пар OTC вход против даёт 49,5% WIN из 9440, поэтому следить за
# итогом: print(side_rules_report()); если правило доказанно портит сторону, автоконтроль отключит его сам.
TREND_BACK = {"REAL": "off", "OTC": "flip"}  # "off" — сторону не менять


def _trend_back_side(mst, mkt, air):
    """Сторона входа против слабого общего тренда: "BUY" / "SELL" или None (другое состояние или режим, выключено)."""
    if not mst or mst["state"] != "TREND" or not air or air.get("mregime") != "WEAK_TREND" or TREND_BACK.get(mkt) != "flip":
        return None
    return {1: "SELL", -1: "BUY"}.get(mst["side"])


# 01.01: тренд не на всех таймфреймах (есть только на M5 или только на M15). У рынков разные решения.
# REAL — ход за 30 минут уже идёт или его нет (RUN / NONE): сторона, обратная центру. Голоса центра 166 / 118 вместо 118 / 166, в каждом из
#   трёх отрезков 19.12–31.12 больше 50%; отправленные 82 / 51 вместо 51 / 82. На свечах 49,7% из 88322: историей не подтверждено.
# OTC — сигнал уходит только в спокойном режиме центра: сжатие или боковик (боковик — когда ход за 30 минут есть). Голоса там 117 / 68,
#   отправленные 40 / 26, остальные 118 / 123. Свечи тоже около 50%. Пропущенные идут в журнал как *_OFF с живым итогом.
# Итог: print(side_rules_report()) и print(market_state_report()). Доказанно плохой разворот автоконтроль отключит сам.
PART_BACK = {"REAL": "flip", "OTC": "off"}   # "off" — сторону не менять
PART_PICK = {"REAL": "off", "OTC": "skip"}   # "off" — ничего не пропускать


def _part_back_side(mst, mkt, direction):
    """Сторона, обратная центру, когда тренд не на всех таймфреймах и нового хода нет; None — другая обстановка или выключено."""
    if not mst or mst["state"] != "PARTIAL" or mst["phase"] not in ("RUN", "NONE") or PART_BACK.get(mkt) != "flip":
        return None
    return {"BUY": "SELL", "SELL": "BUY"}.get(direction)


def _part_skip(mst, mkt, air):
    """True — тренд не на всех таймфреймах, а режим центра неспокойный: сигнал пропускается до новой свечи."""
    reg = (air or {}).get("mregime")
    if not mst or mst["state"] != "PARTIAL" or not reg or PART_PICK.get(mkt) != "skip":
        return False
    return not (reg == "VOL_CONTRACTION" or (reg == "SIDEWAYS" and mst["phase"] != "NONE"))


def _regime_from(x, m1s, step):
    """Режим рынка из готовых признаков x последней свечи и сшитых свечей m1s."""
    c = m1s["close"].values[-61:]
    path = float(np.abs(np.diff(c)).sum())
    return {"mregime": x.get("mregime"), "mr_dir": float(x.get("mr_dir") or 0.0), "sl21": float(x.get("sl21") or 0.0),
            "rank60": float(x.get("pct_rank60")) if x.get("pct_rank60") == x.get("pct_rank60") else None,   # 18.12
            "step": step, "ms": _market_state(m1s),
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


def _rank60(raw1):
    """18.12: ранг закрытия последней свечи среди закрытий 60 последних свечей M1, минус 0,5: −0,5 — дно часа, +0,5 — вершина
    (как pct_rank60 центра). Считается из свечей анализа — не зависит от длинной истории. Только для журнала."""
    try:
        w = raw1["close"].astype(float).tail(60)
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


# 02.01: перетянутый рынок, REAL. Восемь мер хода (ROC3 M1, наклоны M5 / M15 / M30, отклонение от средней, последняя свеча, ход за 15 и 60 минут)
# смотрят в одну сторону с перевесом от STRETCH_MIN, а сигнал — против них: сделка на STRETCH_EXPIRY минут вместо обычной экспирации.
# Архив, 10 пар, 11.09–30.12, 07:00–21:00 UTC, те же сигналы центра: 5 мин 51,6% WIN из 120 тыс., 1 мин 50,9%; последняя пятая часть
# времени 52,0 и 51,0%. Новые данные (июль–август и 8 других пар), вход против перекоса: 1 мин 51,1 и 50,7%, 5 мин 51,1 и 51,3%. На OTC перевеса нет. Сторону и отбор сигналов не меняет.
# Рядом в журнал пишется та же сделка на обычной экспирации (FORCED_1M), сравнение — print(stretch_report()). "off" — как раньше.
STRETCH = {"REAL": "on", "OTC": "off"}
STRETCH_MIN, STRETCH_EXPIRY, STRETCH_HOURS_UTC = 5, 5, (7, 21)
REASON_TRANSLATE_RU["STRETCH_LONG"] = f"⏳ Рынок перетянут, вход против хода: сделка на {STRETCH_EXPIRY} мин"


def _stretch(x, raw1):
    """Перевес мер хода от -8 (перетянут вниз) до 8 (вверх); None — данных нет."""
    try:
        c, o = (raw1[k].astype(float).to_numpy() for k in ("close", "open"))
        v = [(x["roc3"], .8), (x["m5_sl_ema20"], .3), (x["m15_sl_ema20"], .3), (x["m30_sl_ema20"], .3), (x["z_close20"], 1.5),
             (c[-1] - o[-1], 0), (c[-1] - c[-16], 0), (c[-1] - c[-61], 0)]
        return int(sum((float(a) > k) - (float(a) < -k) for a, k in v))
    except Exception:
        return None


def _stretch_expiry(pair, mkt, direction, raw1, bar_close):
    """Экспирация для входа против перетянутого рынка; None — обычная."""
    if STRETCH.get(mkt) != "on" or not STRETCH_HOURS_UTC[0] <= bar_close.hour < STRETCH_HOURS_UTC[1] or not callable(globals().get("ai_center_now")):
        return None
    k = _stretch((ai_center_now(pair, bar_close, wait=False) or {}).get("x"), raw1)
    against = k is not None and abs(k) >= STRETCH_MIN and (k > 0) == (direction == "SELL")
    return STRETCH_EXPIRY if against and STRETCH_EXPIRY != FORCED_EXPIRY_MIN else None


def stretch_report():
    """print(stretch_report()) — сделки против перетянутого рынка: длинная экспирация и та же сделка на обычной, живая цена."""
    d, out = _with_outcome(_stats_log()), [f"Против перетянутого рынка: {STRETCH_EXPIRY} мин вместо {FORCED_EXPIRY_MIN}"]
    if not d.empty:
        d = d[d["reasons"].astype(str).str.contains("STRETCH_LONG") & d["result"].isin(["WIN", "LOSE"]) & ~d["setup"].astype(str).str.endswith("_OFF")]
    rows = []
    for name, m in ((f"{STRETCH_EXPIRY} мин (сигнал)", ["AI_DIR", "FORCED"]), (f"{FORCED_EXPIRY_MIN} мин (для сравнения)", [f"FORCED_{FORCED_EXPIRY_MIN}M"])):
        r = d["result"][d["setup"].isin(m)] if not d.empty else []
        if len(r):
            w, n = int((r == "WIN").sum()), len(r)
            rows.append([name, f"{w} / {n - w}", f"{w / n * 100:.1f}%", "{:.0f}–{:.0f}%".format(*_ci(w, n))])
    return "\n".join(out + (_text_table(["Сделка", "WIN / LOSE", "WIN %", "95%"], [rows]) if rows else ["Сделок с итогом ещё нет."]))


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


def _entry_cancel(pair, res, direction, px, ts):
    """Код отмены сигнала по живой цене или None. ts — время этой цены (UTC)."""
    bc = res["bar_close"]
    if _ENTRY_OFF.get(pair, (None,))[0] == bc:
        return _ENTRY_OFF[pair][1]
    drift, why = _entry_drift_atr(res, direction, px), None
    if ENTRY_MAX_AGE_SEC is not None and ts is not None and (ts - bc).total_seconds() > ENTRY_MAX_AGE_SEC:
        why = "ENTRY_EXPIRED"
    elif ENTRY_MAX_DRIFT_ATR is not None and drift is not None and abs(drift) > ENTRY_MAX_DRIFT_ATR:
        why = "ENTRY_MOVED"
    if why:
        _ENTRY_OFF[pair] = (bc, why)
    return why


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

    # 31.12: сетап только запоминается, сторону выбирает центр (ветка 2)
    su = (res["setup"], res["dir"]) if SETUPS_VIA_CENTER and res.get("dir") in ("BUY", "SELL") else None
    if su:
        res.update(dir="NONE", setup=None, expiry=None, reasons=[])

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
                    "meta_p": _meta_p(pair, res["dir"], res["expiry"], res["setup"], raw1, raw5, raw15, p_up),   # 31.12: тень, c11
                    "ai_brain_action": brain["action"],
                    "ai_brain_reason": brain["reason"],
                    "ai_brain_score": brain["score"],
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
        if lc and lc[1] == cdec["decision"] and res["bar_close"] - lc[0] < pd.Timedelta(minutes=CENTER_COOLDOWN_MIN):
            pass
        elif _entry_cancel(pair, res, cdec["decision"], live_px, live_ts):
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
    air = (_ai_regime(pair, res["bar_close"]) if tag == "FORCED" and mkt == "OTC" else None)
    flip_from = None                                                 # сторона центра, если сигнал развёрнут по ходу длинных свечей
    forced_dir = direction if tag == "FORCED" else None
    rk = _rank60(raw1)                                                # 18.12: ранг закрытия за час — из тех же 150 свечей M1
    hard = [r for r in warns if r in C_BLOCK_WARNS]                  # 18.12: всплеск / низкая волатильность — как у A/B
    if passes and hard:
        passes, filt_why = False, hard[0]
    if passes and FORCED_AI_FILTER and air:
        hit = [b for b in FORCED_AI_BLOCK if b == air["mregime"] or (b == "PRICE_STEP_RECENT" and air["step"])]
        if hit:
            passes, filt_why = False, "FORCED_AI_" + hit[0]
        elif FORCED_AI_MIN_ER is not None and air["er60"] < FORCED_AI_MIN_ER:
            passes, filt_why = False, "FORCED_AI_LOW_ER"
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
                direction = aw["dir"]
            tag, why = "AI_DIR", ("AI_DIRECTION" if aw.get("approved") else "AI_DIRECTION_NOEXAM")
            if passes:
                filt_why = "AI_DIR_FILTERED"
        if aw and aw["dir"] != direction:                             # уровень — только для выданного направления
            aw = None
    lr_ok = tag in ("FORCED", "AI_DIR") and direction in ("BUY", "SELL")
    mst = (air or {}).get("ms")                                       # 30.12: состояние рынка — из уже готового расчёта центра, без ожидания
    if mst is None and callable(globals().get("ai_center_now")):
        mst = ((ai_center_now(pair, res["bar_close"], wait=False) or {}).get("regime") or {}).get("ms")
    box = _mst.box_text(mst, live_px, _fmt_px)
    ms_mark = ([_mst.code(mst)] if mst else []) + ([box] if box else [])
    edge = _edge_side(mst, mkt, live_px, res["bar_close"]) if lr_ok else None   # 30.12: граница тихого рынка — раньше правил хода M1 и M5
    # 31.12: правило, отключённое автоконтролем, не разворачивает: уступает следующему по порядку, как режим "along"
    if edge and edge != direction and _rule_auto_off("EDGE_FLIP", mkt):
        edge = None
    edge_code = "EDGE"
    if lr_ok and not edge:                                            # 01.01: слабый общий тренд — вход против него
        edge, edge_code = _trend_back_side(mst, mkt, air), "TREND_BACK"
        if edge and edge != direction and _rule_auto_off("TREND_BACK_FLIP", mkt):
            edge = None
    if lr_ok and not edge:                                            # 01.01: тренд не на всех таймфреймах
        edge, edge_code = _part_back_side(mst, mkt, direction), "PART_BACK"
        if edge and edge != direction and _rule_auto_off("PART_BACK_FLIP", mkt):
            edge = None
    m1_mode = M1_PHASE.get(mkt, "off") if lr_ok and not edge else "off"            # 29.12: фаза хода M1 — ход, откат, остановка
    phase, run_side = (_m1_phase(raw1, live_px, (live_ts - res["bar_close"]).total_seconds() if live_ts is not None else None)
                       if m1_mode != "off" else (None, None))
    both = _long_run(raw5) if M1_M5_JOINT and run_side else None       # 31.12: сторона M5, когда M1 тоже что-то говорит
    dispute = bool(both and both != run_side)
    if dispute:
        phase, run_side = None, None
    if phase == "RUN" and m1_mode == "flip":                          # 30.12: разворот по ходу M1 включается отдельно
        m1_mode = M1_RUN.get(mkt, "off")
        if m1_mode == "off" or (m1_mode == "along" and run_side != direction):
            phase, run_side = None, None
    held_mark = []
    if run_side and m1_mode == "flip" and run_side != direction:
        if _rule_held(f"M1_{phase}_FLIP", mkt):                       # 02.01: правило на проверке — только запись в журнал
            held_mark, phase, run_side = [f"M1_{phase}_HELD"], None, None
        elif _rule_auto_off(f"M1_{phase}_FLIP", mkt):
            phase, run_side = None, None
    run_mark = ["M1_STOP"] if phase == "STOP" else []
    run_code, run_mode = f"M1_{phase}", m1_mode
    if edge:
        run_side, run_code, run_mode = edge, edge_code, "flip"
    elif not dispute and (not run_side or m1_mode != "flip"):                           # M1 направление не решает — слово за длинными свечами M5
        lr_mode = LONG_RUN.get(mkt, "off") if lr_ok else "off"
        run5 = _long_run(raw5) if lr_mode != "off" else None
        if run5 != direction and (lr_mode == "along" or (run5 and lr_mode == "flip" and _rule_auto_off("LONG_RUN_FLIP", mkt))):
            run5 = None
        if run5:
            if run_side:                                              # пометка M1 — относительно итоговой стороны
                final = run5 if lr_mode == "flip" else direction
                run_mark = [f"M1_{phase}_ALONG" if run_side == final else f"M1_{phase}_AGAINST"]
            run_side, run_code, run_mode = run5, "LONG_RUN", lr_mode
    run_flip = f"{run_code}_FLIP" if run_side and run_side != direction and run_mode == "flip" else None
    if run_flip:
        flip_from, direction, why, aw, held_mark = direction, run_side, run_flip, None, []
    elif run_side:
        run_mark = [f"{run_code}_ALONG" if run_side == direction else f"{run_code}_AGAINST"] + run_mark
    if dispute or (both and both == direction):
        joint = "RUN_DISPUTE" if dispute else "RUN_BOTH"
        if not dispute and JOINT_POWER:
            power = "средний" if not aw or aw["grade"] == "слабый" else "сильный"
            aw = dict(aw, grade=power) if aw else None
            joint = "RUN_BOTH_MID" if power == "средний" else "RUN_BOTH_TOP"
        run_mark = run_mark + [joint]
    run_mark = run_mark + held_mark
    if su and su[1] == direction:
        run_mark = run_mark + [f"SETUP_{su[0]}"]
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
    # 27.12: цена входа — на момент готового сигнала. Выше она взята до расчёта (~1,2 с), и за это время цена успевала уйти.
    # Направление уже решено и не меняется; журнал и живой итог считаются от той же цены, что показана в сигнале.
    now_px, now_ts = _lp(pair)
    if now_px is not None:
        live_px, live_ts, res["entry_live"] = now_px, now_ts, now_px
    drift = _entry_drift_atr(res, direction, live_px)
    cancel = _entry_cancel(pair, res, direction, live_px, live_ts)   # 31.12: цена ушла или сигнал устарел
    if not cancel and tag in ("FORCED", "AI_DIR") and _part_skip(mst, mkt, air):   # 01.01: тренд не на всех таймфреймах
        cancel = "PART_TREND"
        _ENTRY_OFF[pair] = (res["bar_close"], cancel)
    if cancel:
        passes, filt_why = False, cancel
    if passes and ctr_sig:
        passes, filt_why = False, "CENTER_PRIORITY"
    exp = _c_expiry("FORCED" if tag == "AI_DIR" else tag)
    long_exp = _stretch_expiry(pair, mkt, direction, raw1, res["bar_close"]) if tag in ("FORCED", "AI_DIR") else None   # 02.01
    if long_exp:
        exp, run_mark = long_exp, run_mark + ["STRETCH_LONG"]
    res.update(prob=50.0, points=0, agree=0, grade="C", lean=lean, ai_grade=aw)
    if passes:
        res.update(dir=direction,
                   expiry=exp,
                   setup=tag, reasons=[why] + run_mark + ms_mark + warns)
    else:
        res.update(dir="NONE", expiry=None, setup=None, reasons=[filt_why])
        _ac = globals().get("_PO_AUTOSCAN")
        manual = not (_ac is not None and _ac.get())
        if (ALWAYS_DIRECTION and manual and not cancel and not ctr_sig and direction in ("BUY", "SELL")
                and tag in ("FORCED", "AI_DIR")):                     # 19.12: по запросу — направление всегда
            res.update(dir=direction, expiry=exp, setup=tag, advisory=True, reasons=[filt_why] + ([run_flip] if run_flip else []) + run_mark + ms_mark + warns)

    if LOG_FORCED and direction in ("BUY", "SELL"):
        with _DECISION_LOCK:
            if _LAST_FORCED.get(pair) != res["bar_close"]:
                ts = res["bar_close"].to_pydatetime()
                extra = {
                    "points": 0, "atr_pct": res["atr_pct"], "trend_m1": res.get("trend_m1"),
                    "trend_m5": res["trend_m5"], "trend_m15": res["trend_m15"], "trend_m30": res.get("trend_m30"),
                    "agree": 0, "lean": lean, "model_p": p_up,
                    "reasons": json.dumps(res["reasons"], ensure_ascii=False),
                    "entry_live": live_px, "entry_live_utc": live_ts.isoformat() if live_ts else None,
                    "entry_drift_atr": drift,
                    "ai_mregime": air["mregime"] if air else None, "ai_step": air["step"] if air else None,
                    "ai_er60": round(air["er60"], 4) if air else None,
                    # 30.12: состояние рынка: главное, его сторона, согласие M1/M5/M15, фаза, волатильность к обычной
                    "ms_state": mst["state"] if mst else None, "ms_side": mst["side"] if mst else None,
                    "ms_agree": mst["agree"] if mst else None, "ms_phase": mst["phase"] if mst else None,
                    "ms_vol": mst["vol"] if mst else None, "ms_level": mst["level"] if mst else None,
                    "ms_change": mst["change"] if mst else None, "ms_accel": mst["accel"] if mst else None,
                    "ms_top": mst["top"] if mst else None, "ms_bot": mst["bot"] if mst else None, "ms_pos": mst["pos"] if mst else None,
                    "ai_sl21": round(air["sl21"], 3) if air else None,      # 16.12: наклон EMA21 в ATR — проверка входов на откате
                    # 17.12: центр решений на этой свече: решение, P(BUY) на 2 мин, вердикт по FORCED и P(выигрыш)
                    "ctr_dec": cdec.get("decision"), "ctr_reason": cdec.get("reason"),
                    "ctr_p2": (cdec.get("p") or {}).get(2),
                    "ctr_verdict": fv.get("verdict") if fv else None, "ctr_pwin": fv.get("p_win") if fv else None,
                    "sr_verdict": srv,                                    # 18.12: правило по журналу сигналов
                    "rank60": round(rk + 0.5, 3) if rk is not None else None,   # 18.12: место цены в диапазоне часа: 0 — дно, 1 — вершина
                    "su_name": su[0] if su else None, "su_dir": su[1] if su else None,   # 31.12: сетап на этой свече и его сторона
                    "flip_from": flip_from,                               # 29.12: сторона центра до разворота по ходу длинных свечей
                    "forced_dir": forced_dir,                             # 18.12: направление FORCED на этой свече
                    "ctr_old": (cdec.get("c2") or {}).get("old"),         # 31.12: P(BUY) прежнего центра на 1 мин
                    **_ctr_side(pair, res["bar_close"]),                  # 18.12: куда смотрит центр (тень)
                    # 19.12: направление по запросу: кто дал (CENTER / FORCED), уровень уверенности, P центра за направление
                    "aw_src": aw["source"] if aw else None, "aw_grade": aw["grade"] if aw else None,
                    "aw_p": aw["p_dir"] if aw else None,
                    "args": _args_js(pair, res["bar_close"]),             # 24.12: доводы с весами и новые сочетания (тень)
                }
                extra["meta_p"] = _meta_p(pair, direction, exp, tag if passes else tag + "_OFF", raw1, raw5, raw15, p_up)   # 31.12: тень, c11
                if passes:
                    log_signal(pair, direction, 50.0, exp, res["entry_price"],
                               dict(extra, setup=tag), ts=ts)
                    _track(pair, direction, exp, tag, ts, live_px, live_ts)
                    if tag == "FORCED":
                        for e in FORCED_SHADOW_EXPIRIES:
                            log_signal(pair, direction, 50.0, e, res["entry_price"],
                                       dict(extra, setup=f"FORCED_{e}M"), ts=ts)
                            _track(pair, direction, e, f"FORCED_{e}M", ts, live_px, live_ts)
                    if long_exp:                                      # 02.01: та же сделка на обычной экспирации — для сравнения
                        log_signal(pair, direction, 50.0, FORCED_EXPIRY_MIN, res["entry_price"],
                                   dict(extra, setup=f"FORCED_{FORCED_EXPIRY_MIN}M"), ts=ts)
                        _track(pair, direction, FORCED_EXPIRY_MIN, f"FORCED_{FORCED_EXPIRY_MIN}M", ts, live_px, live_ts)
                    res["is_new"] = True
                else:
                    log_signal(pair, direction, 50.0, exp, res["entry_price"],
                               dict(extra, setup=tag + "_OFF"), ts=ts)
                    if LIVE_TRACK_OFF:                            # отсеянные — тоже по живой цене (в Telegram не идут)
                        _track(pair, direction, exp, tag + "_OFF", ts, live_px, live_ts)
                _LAST_FORCED[pair] = res["bar_close"]
                _LOGGED_PX[pair] = (res["bar_close"], direction, live_px, live_ts)
        if _LOGGED_PX.get(pair, (None,) * 4)[:2] == (res["bar_close"], direction):
            res["entry_logged"] = _LOGGED_PX[pair][2]                 # 27.12: сделка в журнале одна на свечу — панель показывает её цену
            res["entry_logged_utc"] = _LOGGED_PX[pair][3]             # 29.12: и отсчёт до экспирации ведёт от её входа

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


def entry_control_report():
    """print(entry_control_report()) — отменённые по цене входа сигналы против отправленных и WIN по сдвигу цены. Только живая цена."""
    d = _with_outcome(_stats_log())
    if d.empty or "entry_drift_atr" not in d.columns:
        return "Контроль цены входа: живых результатов ещё нет."
    setup = d["setup"].astype(str)
    d = d[d["result"].isin(["WIN", "LOSE"]) & setup.str.match(r"^(FORCED|AI_DIR)(_OFF)?$")]
    why, off, otc = d["reasons"].astype(str), d["setup"].astype(str).str.endswith("_OFF"), d["pair"].astype(str).str.endswith(" OTC")
    drift = pd.to_numeric(d["entry_drift_atr"], errors="coerce")

    def row(name, m):
        w, n = int((d["result"][m] == "WIN").sum()), int(m.sum())
        return [name, str(w), str(n - w), f"{w / n * 100:.1f}%" if n else "—", "{:.0f}–{:.0f}%".format(*_ci(w, n)) if n else "—"]

    gone, stale = off & why.str.contains("ENTRY_MOVED"), off & why.str.contains("ENTRY_EXPIRED")
    out = [f"Контроль цены входа: отмена при сдвиге больше {ENTRY_MAX_DRIFT_ATR} ATR или через {ENTRY_MAX_AGE_SEC} с после закрытия свечи"]
    for name, mk in (("REAL", ~otc), ("OTC", otc)):
        sent = mk & ~off
        if not (sent | (mk & (gone | stale))).any():
            continue
        bands = [("ушла против сделки, от 0,5 ATR", drift <= -0.5), ("против, 0,2–0,5", (drift > -0.5) & (drift <= -0.2)),
                 ("почти на месте", drift.abs() < 0.2), ("по сделке, 0,2–0,5", (drift >= 0.2) & (drift < 0.5)),
                 ("по сделке, от 0,5 ATR", drift >= 0.5)]
        out += ["", name] + _text_table(["Сигналы", "WIN", "LOSE", "WIN %", "95%"], [
            [row("Отправлены", sent), row("Отменены: цена ушла", mk & gone), row("Отменены: устарели", mk & stale)],
            [row(n, sent & m) for n, m in bands]])
    return "\n".join(out)


print("✅ PATCH v10 AI Decision Brain загружен. Контроль цены входа: "
      f"до {ENTRY_MAX_DRIFT_ATR} ATR от исходной, до {ENTRY_MAX_AGE_SEC} с; print(entry_control_report())")
print("   A/B управление:", "ВКЛ" if AI_BRAIN_ENABLED else "ВЫКЛ")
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

