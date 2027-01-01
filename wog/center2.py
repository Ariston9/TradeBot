"""ЦЕНТР 2 (31.12): сторона сигнала на 1 минуту. Прежний центр (ai_center.py) остаётся для сравнения и на случай, когда новый молчит.

1. Методы разделены на две группы: «ход» (продолжение движения) и «разворот» (возврат, ложный пробой, край диапазона).
2. Внутри модуля у каждой группы один голос: BUY или SELL, если за сторону не меньше 2/3 голосовавших методов, иначе модуль молчит.
   Голоса больше не гасят друг друга, поэтому «Импульс» — один голос, а не сумма споров.
3. Правило одно для REAL и OTC: голос читается только прямо, вес не бывает отрицательным. Группа, которая на истории прямо не
   угадывала (или сдвигала бы вероятность меньше чем на 0,05 п.), получает вес 0: её голос виден в журнале, но сторону не решает.
4. Веса REAL и OTC обучены отдельно и отдельно для двух рынков: тренд (сильный, слабый, расширение волатильности, шок) и без тренда.
5. Уровень силы — не вероятность модели, а доля WIN новой стороны в такой же ситуации (рынок × режим): история и живые итоги.
6. Перенастроенные «Импульс» и «Ликвидность» (01.01) — дополнительные голоса tuned(): у обоих модулей прямые голоса на REAL хуже 50%.
Веса и история — center2.json (свечи до 30.12), бот их сам не меняет.
"""
import json
import math
import os

import numpy as np

TREND = ("STRONG_TREND", "WEAK_TREND", "VOL_EXPANSION", "NEWS_SHOCK")
BACK = {"боковик: против края", "CHoCH M1", "CHoCH M15", "CHoCH M30", "снятие ликвидности", "ложный пробой",
        "уровень M30 (поддержка/сопротивление)", "микроуровень M1", "зона спроса/предложения M5", "зона спроса/предложения M15",
        "пин-бар (отвержение тенью)", "против импульсной свечи ≥ 2 ATR", "Momentum Shift", "Exhaustion (затухание)", "z-score откат",
        "против аномальной свечи", "автокорреляция", "ранг цены за час", "перекупленность: откат (RSI/стохастик/Боллинджер, 2 из 3)"}
LEVEL_PRIOR = 200            # история весит как столько живых сделок
LEVEL_MIN = 100              # «сильный» — не раньше стольких живых сделок в этой ситуации
LEVEL_STRONG = 0.53


def load():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "center2.json"), encoding="utf-8") as fh:
        return json.load(fh)


def voices(votes):
    """{модуль: {метод: массив голосов}} (исходные, без переворота) → {"модуль|ход" / "модуль|разворот": массив −1 / 0 / +1}."""
    out = {}
    for mk, methods in votes.items():
        for name, back in (("ход", False), ("разворот", True)):
            x = [np.asarray(v, float) for n, v in methods.items() if (n in BACK) == back]
            if x:
                s, n = np.sum(x, axis=0), np.sum([v != 0 for v in x], axis=0)
                out[f"{mk}|{name}"] = np.where((n > 0) & (3 * np.abs(s) >= n - 1e-9), np.sign(s), 0.0)   # |за − против| ≥ n/3 ↔ за ≥ 2/3
    return out


def market(regime):
    return "тренд" if regime in TREND else "без тренда"


def tuned(x):
    """01.01: голоса «Импульса» и «Ликвидности» по силе движения, x — признаки свечи. REAL 07–21 UTC, последние 40% времени:
    «Импульс» 50,7% WIN (был 49,7), в каждом из пяти отрезков выше 50%; «Ликвидность» 50,2%. На OTC пользы нет, весов там нет.
    Импульс — против сильного хода: свеча ≥ 0,7 ATR, ROC3 ≥ 0,8, ROC3 на M30 ≥ 1,9, наклон EMA20 на M5 ≥ 0,8; при двух голосах вес больше.
    Ликвидность — против микроуровня M1 и против снятия ликвидности, если цена не у края часа."""
    def v(name):
        a = float(x.get(name, 0.0) if x.get(name) is not None else 0.0)
        return a if math.isfinite(a) else 0.0

    def far(name, k):
        return (v(name) > 0) - (v(name) < 0) if abs(v(name)) >= k else 0

    def sign(a):
        return (a > 0) - (a < 0)

    mom = -(far("impulse_size", 0.7) + far("roc3", 0.8) + far("q30_roc3", 1.9) + far("m5_sl_ema20", 0.8))
    sweep = sign(v("sweep_l") - v("sweep_h")) if abs(v("pct_rank60")) < 0.45 else 0
    liq = -(far("m1_lv_side", 0.5) + sweep)
    return {"momentum|выдох": sign(mom), "momentum|выдох 2+": sign(mom) if abs(mom) >= 2 else 0, "liquidity|возврат": sign(liq)}


def decide(model, votes, regime, otc, x=None):
    """→ {"p": P(BUY) или None (голосов с весом нет), "voices", "pull": вклад модулей в логитах, "market"}."""
    v = {k: float(np.ravel(a)[-1]) for k, a in voices(votes).items()}
    if x is not None:                                       # перенастроенные голоса; без x решение прежнее
        v.update({k: float(a) for k, a in tuned(x).items()})
    w = model["w"]["OTC" if otc else "REAL"][market(regime)]
    pull = {mk: 0.0 for mk in votes}
    for k, a in v.items():
        pull[k.split("|")[0]] += w.get(k, 0.0) * a
    z = sum(pull.values())
    return {"p": round(1 / (1 + math.exp(-z)), 4) if abs(z) > 1e-9 else None, "side": "BUY" if z > 1e-9 else "SELL" if z < -1e-9 else None,
            "voices": {k: int(a) for k, a in v.items() if a}, "pull": {k: round(a, 5) for k, a in pull.items()}, "market": market(regime)}


def level(model, otc, regime, live=None, ci=None):
    """Уровень силы по доле WIN в этой ситуации. live — (WIN, LOSE) новой стороны вживую, ci(win, n) → границы 95% в процентах."""
    w0, n0 = model["base"]["OTC" if otc else "REAL"].get(str(regime), (1, 2))
    w, n = (live[0], live[0] + live[1]) if live else (0, 0)
    p0 = w0 / n0 if n0 >= 500 else 0.5                      # истории мало — считаем, что её нет
    p = (w + LEVEL_PRIOR * p0) / (n + LEVEL_PRIOR)
    strong = n >= LEVEL_MIN and p >= LEVEL_STRONG and ci is not None and ci(w, n)[0] > 50
    return {"grade": "сильный" if strong else "слабый" if p < 0.5 else "средний", "acc": round(p, 4), "n": n}
