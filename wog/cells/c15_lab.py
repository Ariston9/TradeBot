# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 15) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# ЛАБОРАТОРИЯ WOG (wog_ai 0.10). Отдельная ячейка ПОСЛЕ «AI ENGINE» (и после PATCH v11, если он есть),
# перед «СТАБИЛЬНЫЙ ЗАПУСК ДЛЯ COLAB». Ничего в сигналах не меняет, кроме одного: может ВЫКЛЮЧИТЬ сетап,
# который уверенно работает ниже безубыточности (LAB_AUTO_DISABLE). Включаете обратно только вы.
#
# Что делает сама, пока бот работает:
#   • раз в час — проверка сетапов бота (signals_v7.csv), правил AI Engine (журнал) и архива свечей;
#     о НОВОЙ проблеме сразу пишет в Telegram (отдельным сообщением, не в дайджест автосканера);
#   • раз в сутки (LAB_DAILY_HOUR_UTC) — полная сводка;
#   • после каждого исследования AI Engine — короткий отчёт лаборатории: воронка, что допущено/снято,
#     был ли свежий сейф.
#
# Команды (при остановленном боте):
#   print(lab_check())                 # полная проверка сейчас
#   print(lab_registry())              # реестр гипотез: статусы, сколько проверок за всё время
#   print(lab_hypothesis("R_roc3_fade_REAL_q80_3m"))   # история одной гипотезы по запускам
#   lab_note("ID", "что проверяли", "результат", "вывод")   # записать ручное исследование в архив
# ======================================================================
import os, json, asyncio, importlib, threading
import pandas as pd
import wog_ai
from wog_ai import lab_monitor as _lab, registry as _reg
importlib.reload(_lab); importlib.reload(_reg)

LAB_ENABLED         = True
LAB_AUTO_DISABLE    = True      # выключать сетап, только если он УВЕРЕННО ниже безубыточности (CUSUM + интервал Уилсона, ≥100 сделок)
LAB_PAYOUT          = PAYOUT    # 18.12: выплата по рынку (c04): реальные 85% → безубыток 54,1%, OTC 92% → 52,1%
LAB_CHECK_EVERY_MIN = 120
LAB_DAILY_HOUR_UTC  = 6
LAB_SIGNAL_DAYS     = 30        # окно лога сигналов

LAB_CANDLES = os.path.join(_PO_DIR, "candles")
LAB_RESEARCH_DIR = os.path.join(AI_DIR, "research")
if "_LAB" not in globals():
    _LAB = {"alarms": set(), "disabled": [], "daily": None, "research_seen": None, "last": None}


def _lab_pay(mkt):
    """Выплата рынка 0..1 (LAB_PAYOUT — словарь по рынкам; старое число из настроек — для обоих)."""
    return float(LAB_PAYOUT.get(mkt, PAYOUT[mkt])) if isinstance(LAB_PAYOUT, dict) else float(LAB_PAYOUT)


def _lab_signals(log):
    """18.12: здоровье сетапов — реальные пары против безубытка реальных, OTC — против безубытка OTC."""
    if log is None or log.empty or "pair" not in log:
        return []
    otc = log["pair"].astype(str).str.endswith(" OTC")
    return (_lab.signals_health(log[~otc], _lab_pay("REAL"), LAB_SIGNAL_DAYS)
            + _lab.signals_health(log[otc], _lab_pay("OTC"), LAB_SIGNAL_DAYS))


def _lab_report(sig, jr, dq, **kw):
    """Отчёт лаборатории; в шапке — безубыток обоих рынков."""
    txt = _lab.format_report(sig, jr, dq, _lab_pay("REAL"), **kw)
    r, o = _lab.breakeven(_lab_pay("REAL")) * 100, _lab.breakeven(_lab_pay("OTC")) * 100
    return txt.replace(f"Безубыточность {r:.1f}%", f"Безубыточность: реальные {r:.1f}%, OTC {o:.1f}%", 1)



def _lab_collect():
    try:
        log = _with_outcome(_stats_log())
    except Exception as e:
        print("⚠️ Лаборатория: лог сигналов не прочитан:", e)
        log = None
    sig = _lab_signals(log)
    try:
        jr = _lab.journal_health(AI_J.frame(), AI.book, _lab_pay("REAL"))   # журнал правил — общий: по строгому безубытку
    except Exception as e:
        print("⚠️ Лаборатория: журнал AI не прочитан:", e)
        jr = []
    if not _LAB.get("dates_ok"):                          # 22.12: один раз за запуск — даты без времени в архиве
        try:
            _pog_fix_dates()
            _LAB["dates_ok"] = True
        except Exception as e:
            print("⚠️ Лаборатория: даты архива не исправлены:", e)
    dq = _lab.data_quality(LAB_CANDLES)
    return sig, jr, dq


def _lab_apply(sig):
    """Выключить сетапы с вердиктом ❌ (и ни одного рынка, где он в норме при достаточной выборке)."""
    off = []
    if not LAB_AUTO_DISABLE:
        return off
    by = {}
    for r in sig:
        by.setdefault(r["setup"], []).append(r)
    for s, rs in by.items():
        if s not in ENABLED_SETUPS or not ENABLED_SETUPS.get(s):
            continue
        bad = any(r["disable"] for r in rs)
        fine = any(r["verdict"] == "ok" and r["n"] >= _lab.MIN_N for r in rs)
        if bad and not fine:
            ENABLED_SETUPS[s] = False
            off.append(s)
            _LAB["disabled"].append(s)
    return off


def lab_check(only_problems=False, apply=False):
    sig, jr, dq = _lab_collect()
    off = _lab_apply(sig) if apply else []
    _LAB["last"] = (sig, jr, dq)
    return _lab_report(sig, jr, dq, disabled=off or None, only_problems=only_problems)


def lab_registry():
    sm = _reg.Registry(LAB_RESEARCH_DIR).summary()
    st = sm["status"]
    L = [f"Реестр гипотез: уникальных {sm['unique']}, проверок за всё время {sm['total_tests']}, запусков {len(sm['runs'])}.",
         f"В работе {st.get('допущена', 0)}, ждут сейфа {st.get('ждёт сейфа', 0)}, проверяются {st.get('проверяется', 0)}, "
         f"отвергнуты {st.get('отвергнута', 0)}, сняты {st.get('снята', 0)}."]
    if len(sm["runs"]):
        r = sm["runs"].iloc[-1]
        L.append(f"Последний запуск: {str(r['at'])[:16].replace('T', ' ')}, сейф: "
                 + ("свежий" if r["fresh"] else "отложен (свежих данных меньше суток)"))
    if len(sm["pending"]):
        L.append("Ждут свежего сейфа:\n" + "\n".join(f"• {d}" for d in sm["pending"]["descr"]))
    return "\n".join(L)


def lab_hypothesis(key):
    h = _reg.Registry(LAB_RESEARCH_DIR).history(key)
    if h.empty:
        return f"Гипотезы {key} в реестре нет."
    h["поиск"] = (h.w0 / h.n0.clip(lower=1) * 100).round(1).astype(str) + "% / " + h.n0.astype(str)
    h["проверка"] = (h.w1 / h.n1.clip(lower=1) * 100).round(1).astype(str) + "% / " + h.n1.astype(str)
    h["сейф"] = (h.w2 / h.n2.clip(lower=1) * 100).round(1).astype(str) + "% / " + h.n2.astype(str)
    h["ступень"] = h.stage.map(_reg.STAGES)
    return h[["run_id", "at", "поиск", "проверка", "сейф", "ступень"]].to_string(index=False)


def lab_note(id_, what, result, verdict, date=None):
    _reg.Registry(LAB_RESEARCH_DIR).add_manual({"id": id_, "date": date or pd.Timestamp.now(tz="UTC").strftime("%d.%m.%Y"),
                                                "what": what, "result": result, "verdict": verdict})
    print("📒 Записано в архив ручных исследований:", id_)


def _lab_research_note():
    """Короткий отчёт после нового исследования (или None, если нового не было)."""
    try:
        st = json.load(open(os.path.join(LAB_RESEARCH_DIR, "state.json"), encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if not st.get("last_run") or st["last_run"] == _LAB["research_seen"]:
        return None
    first = _LAB["research_seen"] is None
    _LAB["research_seen"] = st["last_run"]
    if first:                                            # при запуске ячейки старое исследование не пересылаем
        return None
    f = st.get("funnel", {})
    try:
        disc = json.load(open(os.path.join(LAB_RESEARCH_DIR, "discovered_rules.json"), encoding="utf-8"))
        fresh = (disc.get("history") or [{}])[-1].get("fresh_vault", True)
    except (FileNotFoundError, ValueError):
        fresh = True
    return (f"🔬 Исследование завершено ({st['last_run'][:16].replace('T', ' ')} UTC)\n"
            f"Гипотез: {f.get('tested', 0)} → поиск {f.get('discovery', 0)} → проверка {f.get('validation', 0)} → сейф {f.get('vault', 0)}"
            + (f" (пропущено отвергнутых {f['skipped']})" if f.get("skipped") else "") + "\n"
            + ("Сейф: свежий.\n" if fresh else "Сейф отложен: свежих данных меньше суток — решений нет.\n")
            + f"Допущено: {', '.join(st.get('added', [])) or 'нет'}. Снято: {', '.join(st.get('retired', [])) or 'нет'}.\n"
            "Подробно: print(ai_research_report())")


async def _lab_send(text):
    for i in range(0, len(text), 3900):
        await _po_notify(text[i:i + 3900])


async def _lab_loop():
    await asyncio.sleep(120)
    while True:
        try:
            if LAB_ENABLED:
                sig, jr, dq = await asyncio.to_thread(_lab_collect)
                off = _lab_apply(sig)
                _LAB["last"] = (sig, jr, dq)
                alarms = {r["name"] for r in sig + jr if r["alarm"]} | {f"data:{a}" for a, fl in zip(dq.get("asset", []), dq.get("flags", [])) if fl}
                new = alarms - _LAB["alarms"]
                _LAB["alarms"] = alarms
                if new or off:
                    await _lab_send(_lab_report(sig, jr, dq, disabled=off or None, only_problems=True))
                today = pd.Timestamp.now(tz="UTC")
                if today.hour >= LAB_DAILY_HOUR_UTC and _LAB["daily"] != today.date():
                    _LAB["daily"] = today.date()
                    await _lab_send(_lab_report(sig, jr, dq))
                note = await asyncio.to_thread(_lab_research_note)
                if note:
                    await _lab_send(note)
        except Exception as e:
            print("⚠️ Лаборатория:", e)
        await asyncio.sleep(LAB_CHECK_EVERY_MIN * 60)


_LAB_BASE_AUTOSCAN = getattr(autoscan_loop, "_lab_base", autoscan_loop)


async def autoscan_loop():
    t = globals().get("_LAB_TASK")
    if t is None or t.done():                            # лаборатория стартует вместе с ботом
        globals()["_LAB_TASK"] = asyncio.create_task(_lab_loop())
    await _LAB_BASE_AUTOSCAN()

autoscan_loop._lab_base = _LAB_BASE_AUTOSCAN

_LAB["research_seen"] = None
_lab_research_note()                                     # запомнить последнее исследование, чтобы не пересылать его
print(f"✅ Лаборатория подключена (wog_ai {wog_ai.__version__}). Проверка раз в {LAB_CHECK_EVERY_MIN} мин, сводка в "
      f"{LAB_DAILY_HOUR_UTC:02d}:00 UTC, автоотключение {'ВКЛ' if LAB_AUTO_DISABLE else 'ВЫКЛ'}. Команды: lab_check(), lab_registry()")
