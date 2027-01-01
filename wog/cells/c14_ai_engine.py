# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 14) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# AI ENGINE (этап 8, режим SHADOW). Отдельная ячейка СРАЗУ ПОСЛЕ «Pocket Option Feed»
# (и после ячейки теста сетапов, если она есть), перед «СТАБИЛЬНЫЙ ЗАПУСК ДЛЯ COLAB».
#
# Папку wog_ai из архива положите на Google Drive в ту же папку, где лежит signals_v7.csv.
# SHADOW: бот работает как раньше; AI Engine на каждой свече анализируемой пары считает своё решение
# и пишет его в ai_journal.sqlite3 с живым исходом через 1, 2 и 3 мин. В Telegram ничего не уходит.
#
#   print(ai_status())         # работает ли движок: сколько свечей проверено, почему нет записей
#   print(ai_stats())          # фактическая проходимость против оценки
#   print(ai_last())           # последние решения
#   print(ai_signal_features())      # 18.12: какие методы центра были ЗА выигрышные / проигрышные сигналы бота
#   print(ai_signal_explain(10))     # последние сигналы: методы ЗА / ПРОТИВ, модули, режим
#   ai_signal_rules_train()    # 18.12: правила «брать / не брать» по журналу сигналов (и само раз в сутки)
#   print(ai_signal_rules_report())  # отчёт: что найдено, экзамен в сейфе, что допущено
#   ai_update_rulebook()       # (книга правил выключена: AI_ENGINE_RULES = False) пересчитать книгу правил
#   ai_rollback()              # вернуть предыдущую книгу правил
#
# ИССЛЕДОВАНИЯ (бот сам ищет закономерности, проверяет их на независимых данных и решает, что допустить):
#   ai_research()              # запустить исследование сейчас (в отдельном процессе, бот не тормозит; ~1–3 мин)
#   print(ai_research_report())  # отчёт последнего исследования
#   ai_research_rollback()     # отменить решения последнего исследования
#   Автоматически — раз в AI_RESEARCH_EVERY_DAYS дней ночью (AI_RESEARCH_AUTO = True).
#
# ЦЕНТР РЕШЕНИЙ (16.12, режим SHADOW; код — wog/ai_center.py): на каждой свече анализируемой пары 6 модулей
# (состояние рынка, структура, сила движения, ликвидность/уровни/спрос-предложение, свечи и микроцена, статистика)
# дают оценки; центр переводит их в откалиброванные P(BUY)/P(SELL) на 1/2/3 мин с учётом режима рынка и пары
# и решает BUY / SELL / NO TRADE. Каждое решение — в ai_votes.sqlite3 с живым исходом через 1, 2 и 3 мин.
# В Telegram ничего не уходит. Обучение — в еженедельном исследовании; сразу — ai_center_train().
#   print(ai_votes_report())   # таблицы: сторона центра, модули, вероятность, большинство методов, экзамены (days=3, full=True)
# ======================================================================
import os, sys, threading, importlib, subprocess, json, time
import numpy as np
import pandas as pd

AI_ENGINE_MODE = "SHADOW"          # "SHADOW" — только журнал; "OFF" — выключить. "LIVE" — после этапа 9
AI_DIR = os.path.join(os.path.dirname(LOG_FILE), "wog_ai")
AI_RULEBOOK = os.path.join(AI_DIR, "rulebook.json")
AI_JOURNAL = os.path.join(os.path.dirname(LOG_FILE), "ai_journal.sqlite3")
AI_HISTORY_BARS = 6000              # свечей M1 (архив + живой поток): 6000 = 200 свечей M30. 13.12: было 30000 — лишняя задержка входа
AI_RESEARCH_DAYS = 45              # 13.12: исследование — по последним N дням архива (весь архив не помещался в память, код −9)
AI_SPLIT_MARKETS = True            # 13.12: IF25 — отдельная статистика для OTC (IF25_OTC) и реальных пар (IF25_REAL)
AI_SIDEWAYS_FIX = True             # 17.12: боковик — только при слабом наклоне EMA21 (wog/ai_fix.py, п. 6)
AI_MTF_QUANT = True                # 16.12: количественный модуль ещё и на M5/M30 (признаки q5_*, q30_*; wog/ai_fix.py, п. 4)
AI_RESEARCH_AUTO = True            # автоматическое исследование по расписанию
AI_RESEARCH_EVERY_DAYS = 7         # как часто
AI_RESEARCH_HOURS_UTC = (0, 6)     # в какие часы UTC можно запускать (ночью, когда реальный рынок спит)
AI_CENTER = True                   # 16.12: центр решений (wog/ai_center.py): новые признаки + 6 модулей + вероятностный центр
AI_ENGINE_RULES = False            # 18.12: книга правил AI Engine выключена (анализ, журнал, поиск правил по свечам).
                                   # Центр решений, фильтр режима FORCED и пакет wog_ai (признаки) работают. True — вернуть.
AI_CENTER_MODE = "LIVE"            # 17.12: "LIVE" — сигналы центра (CENTER) и фильтр FORCED в работе, но ТОЛЬКО по тому,
                                   # что прошло экзамен в сейфе (рынок × экспирация); остальное — журнал. "SHADOW" — только журнал; "OFF"
AI_CENTER_BARS = 3000              # 17.12: свечей M1 для решения центра в момент анализа (M30-тренд FORCED — нужно ≥ 1800)
SIGNAL_RULES = True                # 18.12: правила «брать / не брать» по журналу сигналов (wog/signal_rules.py), часть центра
SIGNAL_RULES_EVERY_HOURS = 24      # пересчёт по журналу в фоне раз в N часов (и командой ai_signal_rules_train())
SIGNAL_RULES_MIN_DATE = "2026-12-17 18:00"   # раньше — индикаторы считались по испорченной истории
AI_CENTER_AUTO_TRAIN = True        # если модели центра ещё нет — обучить сразу после запуска (в отдельном процессе)
AI_CENTER_RETRAIN_HOURS = 24       # 18.12: переобучать центр раз в N часов (архив растёт) и сразу, если сменился список
                                   # перевёрнутых методов; экзамен в сейфе сам включает торговлю, когда центр его пройдёт
AI_SIGNAL_MODELS_HOURS = 24        # 23.12: показатели сигнала по моделям (wog/signal_models.py) — переобучать раз в N часов; 0 — только вручную
AI_ARGS_HOURS = 24                 # 24.12: доводы (wog/arguments.py) — новые веса и поиск новых сочетаний раз в N часов; 0 — только вручную
AI_VOTES = os.path.join(os.path.dirname(LOG_FILE), "ai_votes.sqlite3")

if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)
import wog_ai
for _m in list(sys.modules):        # при перезапуске ячейки — свежий код пакета
    if _m.startswith("wog_ai"):
        importlib.reload(sys.modules[_m])
from wog_ai.ai_engine import AIEngine
from wog_ai import model_monitor as _mm
from wog_ai import research as _rs
from wog_ai import ensemble_engine as _ee
import wog.ai_center as _aic                                     # 16.12: центр решений (wog/ai_center.py)
import wog.center_exam as _cex                                   # 23.12: замена модели центра и допуск (две сдачи подряд)
importlib.reload(_cex)
importlib.reload(_aic)
_aic.FORCED_H = int(globals().get("FORCED_EXPIRY_MIN", _aic.FORCED_H))   # 17.12: экспирация FORCED из настроек бота (c06)
import wog.signal_models as _sgm                                 # 23.12: точность, уверенность и стабильность сигнала по моделям (только показ)
importlib.reload(_sgm)
import wog.arguments as _arg                                     # 24.12: веса доводов и поиск новых сочетаний (тень)
importlib.reload(_arg)
import wog.signal_methods as _smt                                # 24.12: повторяется ли разница методов на других данных (только отчёт)
importlib.reload(_smt)
import wog.ai_fix as _aifix                                      # 13.12: исправления поверх пакета (wog/ai_fix.py)
importlib.reload(_aifix)
_aifix.apply(split_markets=AI_SPLIT_MARKETS, mtf_quant=AI_MTF_QUANT, center=AI_CENTER, sideways_fix=AI_SIDEWAYS_FIX)


def _ai_make():
    """AI Engine с книгой правил: её статистика (пересчитанная без разрывов) главнее старой статистики исследования.
    Правила без статистики в книге не участвуют, пока не выполнен ai_update_rulebook()."""
    eng = AIEngine(AI_RULEBOOK)
    base = _ee.RuleBook.load(AI_RULEBOOK)
    for attr in ("stats", "daily", "draws"):
        getattr(eng.book, attr).update(getattr(base, attr, {}))
    missing = [r for r in eng.book.rules if r not in eng.book.stats]
    eng.book.rules = {k: v for k, v in eng.book.rules.items() if k in eng.book.stats}
    if missing:
        print(f"⚠️ AI Engine: нет статистики для {', '.join(missing)} — выполните ai_update_rulebook() (бот можно не останавливать)")
    return eng


AI = _ai_make()
if "delay_sec" not in _mm.COLS:                                 # 13.12: через сколько секунд после закрытия свечи был вход
    _mm.COLS.append("delay_sec")
AI_J = _mm.Journal(AI_JOURNAL)
_AI_LAST = {}
_AI_LOCK = threading.Lock()
_AI_CNT = {"calls": 0, "no_data": 0, "no_rule": 0, "logged": 0, "errors": 0, "last_err": "",
           "short": {}, "top": [], "since": pd.Timestamp.now(tz="UTC"), "delays": []}


def _ai_history(pair):
    df, err = _fetch_hist(pair, "1min", AI_HISTORY_BARS)          # архив свечей + живой поток
    if df is None:
        return None
    return _closed_only(df, 1)


def _ai_shadow(pair):
    m1 = _ai_history(pair)
    if m1 is None or len(m1) < 1000:
        _AI_CNT["no_data"] += 1
        _AI_CNT["short"][pair] = 0 if m1 is None else len(m1)
        return
    bc = pd.Timestamp(m1["dt_utc"].iloc[-1]) + pd.Timedelta(minutes=1)
    with _AI_LOCK:
        if _AI_LAST.get(pair) == bc:                                # одна свеча — одно решение
            return
        _AI_LAST[pair] = bc
    px, ts = _po_live_price(pair)
    pay = PO.payout(pair)
    if AI_ENGINE_RULES:
        res = AI.analyze(pair, m1, payout_pct=pay, live_price=px, now=pd.Timestamp.now(tz="UTC"))
    else:                                                           # 18.12: книга правил выключена — только центр
        res = {"pair": pair, "bar_close": bc.tz_convert(None) if bc.tzinfo else bc, "direction": None, "reasons": []}
    _AI_CNT["calls"] += 1
    if AI_CENTER and AI_CENTER_MODE in ("SHADOW", "LIVE"):
        try:
            _ai_center_step(pair, m1, res, px, ts, pay)
        except Exception as e:
            _AI_CNT["last_err"] = f"центр решений {pair}: {type(e).__name__}: {e}"
    if ts is not None:                                              # задержка входа после закрытия свечи
        res["delay_sec"] = round((pd.Timestamp(ts) - bc).total_seconds(), 1)
        _AI_CNT["delays"] = (_AI_CNT["delays"] + [res["delay_sec"]])[-500:]
    imp = res.get("impulse_atr")
    if imp == imp and imp is not None:                              # самые сильные свечи за сессию — для ai_status()
        _AI_CNT["top"] = sorted(_AI_CNT["top"] + [(abs(imp), pair, str(res["bar_close"])[11:16])], reverse=True)[:5]
    if not AI_ENGINE_RULES:
        return
    if res["direction"] is None:                                    # ни одно правило не сработало — в журнал не пишем
        _AI_CNT["no_rule"] += 1
        return
    _AI_CNT["logged"] += 1
    rowid = AI_J.log(res)
    if rowid and px is not None:
        if pair in PAIR_MAP:
            PO.last_use[PAIR_MAP[pair][0]] = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=3, seconds=10)).timestamp()
        _mm.track(AI_J, rowid, res, _po_live_price, pd.Timestamp(ts))
    est = "" if res["p"] is None else f"оценка {res['p'] * 100:.0f}% (L {res['lo'] * 100:.0f}%)"
    print(f"🤖 AI [{pair}] {res['action']} {res['direction']} {res['expiry'] or '-'} мин {est} {','.join(res['reasons'])}")


# ---------------- центр решений (16.12): 6 модулей → вероятности → BUY / SELL / NO TRADE ----------------
class _VoteJournal:
    COLS = ["ts", "pair", "otc", "bar_close", "direction", "net", "n_for", "n_against", "modes", "mregime",
            "entry_price", "payout", "delay_sec", "mods", "mod_p", "p1", "p2", "p3", "decision", "c_expiry", "reason",
            "sl21", "adx", "bodies", "f_dir", "f_ok", "f_lean", "f_pwin", "f_verdict", "inv", "pull", "c2"]

    def __init__(self, path):
        import sqlite3
        self.path, self.lock, self._sql = path, threading.Lock(), sqlite3
        with self._con() as c:
            c.execute(f"CREATE TABLE IF NOT EXISTS votes ({', '.join(self.COLS)}, r1 TEXT, r2 TEXT, r3 TEXT, "
                      "px1 REAL, px2 REAL, px3 REAL, UNIQUE(pair, bar_close))")
            have = {r[1] for r in c.execute("PRAGMA table_info(votes)")}
            for col in self.COLS:                                       # журнал прежней версии — добавить колонки
                if col not in have:
                    c.execute(f"ALTER TABLE votes ADD COLUMN {col}")

    def _con(self):
        return self._sql.connect(self.path, timeout=30)

    def log(self, row):
        with self.lock, self._con() as c:
            cur = c.execute(f"INSERT OR IGNORE INTO votes ({', '.join(self.COLS)}) VALUES ({', '.join('?' * len(self.COLS))})",
                            [row.get(k) for k in self.COLS])
            return cur.lastrowid if cur.rowcount else None

    def set_outcome(self, rowid, h, price, result):
        with self.lock, self._con() as c:
            c.execute(f"UPDATE votes SET r{h} = ?, px{h} = ? WHERE rowid = ?", (result, price, rowid))

    def frame(self):
        with self._con() as c:
            return _vj_normalize(pd.read_sql("SELECT rowid AS id, * FROM votes", c))


# 18.12: журнал голосов. modes — исходные голоса методов; inv — список перевёрнутых методов, с которым считались mods.
# Строки с 18.12 20:20 UTC до этой правки записаны с перевёрнутыми modes и без inv — при чтении приводятся к исходным.
VJ_INVERT_SINCE = "2026-12-18 20:20"


def _vj_normalize(df):
    if df is None or df.empty or "modes" not in df:
        return df
    cur = json.dumps(_aic.candidate_signature(), ensure_ascii=False)   # тогда переворачивался весь список кандидатов
    inv = df["inv"] if "inv" in df else pd.Series([None] * len(df), index=df.index, dtype=object)
    t = pd.to_datetime(df["bar_close"], errors="coerce", utc=True)
    legacy = inv.isna() & (t >= pd.Timestamp(VJ_INVERT_SINCE, tz="UTC"))
    if legacy.any():
        keys = {f"{mk}: {n}" for mk, n in getattr(_aic, "INVERT_METHODS", set())}
        df.loc[legacy, "modes"] = [json.dumps({k: (-v if k in keys else v) for k, v in json.loads(m).items()}, ensure_ascii=False)
                                   if isinstance(m, str) else m for m in df.loc[legacy, "modes"]]
    df["inv"] = [i if isinstance(i, str) else (cur if lg else "[]") for i, lg in zip(inv, legacy)]
    return df


AI_VJ = _VoteJournal(AI_VOTES)
_AI_CM = {"model": None, "mtime": None}


def _center_model():
    """Модель центра (перечитывается, когда обучение записало новый файл)."""
    path = os.path.join(AI_DIR, "research", _aic.MODEL_FILE)
    mt = os.path.getmtime(path) if os.path.exists(path) else None
    if mt != _AI_CM["mtime"]:
        _AI_CM.update(model=_aic.load_model(AI_DIR), mtime=mt)
    return _AI_CM["model"]


_AI_NOW = {}                       # 17.12: решение центра по (пара, свеча) — одно на свечу для анализа, сигналов и журнала
_AI_NOW_LOCK = threading.Lock()


def _bkey(t):
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# 31.12: центр 2 (wog/center2.py): две группы методов, один голос группы в модуле, прямое чтение, REAL и OTC отдельно. Только 1 минута.
# "LIVE" — сторону даёт он, а когда он молчит — прежний центр; "SHADOW" — сторону даёт прежний, новый пишется в журнал; "OFF" — выключен.
CENTER2 = "LIVE"
# 01.01: состояния рынка (wog/market_state.py), где сторону даёт прежний центр, а новый пишется рядом. Отправленные сигналы OTC с 31.12
# 17:49, новый / прежний на них же: без тренда 15 / 24 и 23 / 16, общий тренд 26 / 38 и 39 / 25, начало тренда 12 / 17 и 16 / 13, затухание
# 14 / 17 и 20 / 11. На свечах 39 пар OTC центры равны (около 50%), поэтому сверять: print(center2_report()). () — новый центр везде.
CENTER2_OLD_STATES = {"REAL": (), "OTC": ("DRIFT", "TREND", "TREND_START", "TREND_FADE")}
# 01.01: перенастроенные «Импульс» и «Ликвидность» (center2.tuned): голос против сильного хода. False — как было до 01.01.
CENTER2_TUNED = {"REAL": True, "OTC": False}
import wog.center2 as _c2
importlib.reload(_c2)
_C2_MODEL = _c2.load()
_C2_LIVE = {"at": 0.0, "n": {}}


def _center2_apply(dec, votes, regime, pair, state=None, x=None, phase=None):
    """Решение центра 2 на этой свече: dec["c2"]; в режиме LIVE его вероятность и влияние модулей заменяют прежние на 1 мин."""
    if CENTER2 not in ("LIVE", "SHADOW") or dec["p"].get(1) is None:
        return
    try:
        inv = getattr(_aic, "ACTIVE_INVERT", set())
        raw = {mk: {n: (-v if (mk, n) in inv else v) for n, v in vv.items()} for mk, vv in votes.items()}
        mkt, otc = "OTC" if pair.endswith(" OTC") else "REAL", pair.endswith(" OTC")
        c = _c2.decide(_C2_MODEL, raw, regime, otc)
        # правило PART_BACK (c10) проверено на стороне прежней настройки и разворачивает её — там настройку не меняем
        part = state == "PARTIAL" and phase in ("RUN", "NONE") and globals().get("PART_BACK", {}).get(mkt) == "flip"
        if CENTER2_TUNED.get(mkt) and x is not None and not part:
            plain = float(dec["p"][1]) if c["p"] is None else c["p"]         # молчит — сторону давал прежний центр
            c = dict(_c2.decide(_C2_MODEL, raw, regime, otc, x), plain=plain)
    except Exception as e:                                       # ошибка нового центра сигналу не мешает: сторону даёт прежний
        print(f"⚠️ центр 2 [{pair}]:", type(e).__name__, e)
        return
    old = float(dec["p"][1])
    keep = CENTER2 == "LIVE" and state in CENTER2_OLD_STATES.get("OTC" if pair.endswith(" OTC") else "REAL", ())
    live = CENTER2 == "LIVE" and c["p"] is not None and not keep
    dec["c2"] = dict(c, old=old, live=live, mode="OLD_STATE" if keep else CENTER2)
    if live:
        dec["p"][1], dec["pull"] = c["p"], dict(c["pull"], base=0.0)


def _center2_level(pair, regime):
    """Уровень силы: доля WIN новой стороны в этой же ситуации (рынок × режим), история и журнал голосов. Счёт обновляется раз в 5 минут."""
    if time.time() - _C2_LIVE["at"] > 300:
        with AI_VJ.lock, AI_VJ._con() as c:
            rows = c.execute("SELECT otc, mregime, SUM(r1 = 'WIN'), SUM(r1 = 'LOSE') FROM votes WHERE c2 LIKE '%\"mode\": \"LIVE\"%' "
                             "AND r1 IN ('WIN', 'LOSE') GROUP BY otc, mregime").fetchall()
        _C2_LIVE.update(at=time.time(), n={(int(o), str(r)): (int(w), int(l)) for o, r, w, l in rows})
    otc = pair.endswith(" OTC")
    return _c2.level(_C2_MODEL, otc, regime, _C2_LIVE["n"].get((int(otc), str(regime))), _ci)


def _center_eval(pair, m1, pay):
    """Признаки, голоса и решение центра по закрытым свечам m1 (dt_utc/open/high/low/close)."""
    from wog_ai.ai_engine import stitch, _to_m1
    from wog_ai.feature_engineering import latest_features
    from wog_ai.signal_filter import data_anomalies
    m1s, steps = stitch(_to_m1(m1))
    with CALC_LOCK:                                              # 23.12: по одной паре — так вся пачка считается быстрее
        x = latest_features(m1s, window=1000)
        votes = _aic.module_votes(x.to_frame().T)
    dec = _aic.decide(_center_model(), x, pair, pay, votes)
    regime = _regime_from(x, m1s, "PRICE_STEP_RECENT" in data_anomalies(m1s, step_flags=steps))   # для _ai_regime (c10)
    _center2_apply(dec, votes, x.get("mregime"), pair, (regime["ms"] or {}).get("state"), x, (regime["ms"] or {}).get("phase"))
    return {"x": x, "votes": votes, "dec": dec, "regime": regime}


import wog.signal_rules as _sr                                   # 18.12: правила по журналу сигналов
importlib.reload(_sr)
_SR = globals().get("_SR") or {"model": None, "mtime": None, "running": False, "last": 0.0, "txt": ""}


def _sr_model():
    path = os.path.join(AI_DIR, "research", _sr.RULES_FILE)
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    if _SR["mtime"] != mt:
        _SR.update(model=_sr.load(os.path.join(AI_DIR, "research")), mtime=mt)
    return _SR["model"]


def _sr_asset(pair):
    if pair in PAIR_MAP:
        return PAIR_MAP[pair][0]
    a = pair.replace(" OTC", "").replace("/", "")
    return a + "_otc" if pair.endswith(" OTC") else a


def ai_signal_rules_train(wait=False):
    """18.12: пересчитать правила «брать / не брать» по журналу сигналов (фоном; wait=True — дождаться и показать отчёт)."""
    if _SR["running"]:
        print("⏳ Правила по журналу уже считаются.")
        return

    def job():
        _SR["running"] = True
        try:
            rd = globals().get("_read_log_all") or _read_log
            _, txt = _sr.train(rd(), os.path.join(_PO_DIR, "candles"), _sr_asset, os.path.join(AI_DIR, "research"),
                               min_date=SIGNAL_RULES_MIN_DATE)
            _SR["txt"] = txt
            print(txt)
        except Exception as e:
            print("⚠️ Правила по журналу:", type(e).__name__, e)
        finally:
            _SR.update(running=False, last=time.time())

    t = threading.Thread(target=job, daemon=True)
    t.start()
    if wait:
        t.join()
    else:
        print("⏳ Правила по журналу: расчёт запущен в фоне, отчёт появится в выводе.")


def ai_signal_rules_report():
    """Последний отчёт правил по журналу и что сейчас допущено."""
    m = _sr_model()
    if not m:
        return "📒 Правил по журналу ещё нет — ai_signal_rules_train()."
    txt = _SR["txt"]
    if not txt:
        d = os.path.join(AI_DIR, "research")
        fs = sorted(f for f in os.listdir(d) if f.startswith("signal_rules_report_"))
        txt = open(os.path.join(d, fs[-1]), encoding="utf-8").read() if fs else ""
    ok = [k for k, g in m.get("groups", {}).items() if g.get("approved")]
    return txt + "\n\nДопущено к работе: " + (", ".join(ok) if ok else "ничего — сетапы идут как есть")


def ai_signal_rule(pair, bar_close, setup, direction, row, wait=True):
    """18.12: вердикт правила по журналу для живого сигнала сетапа: TAKE / SKIP (допущено), SHADOW_TAKE / SHADOW_SKIP,
    NO_RULE, NO_DATA (нужны признаки центра, а их нет — сигнал не трогаем)."""
    if not SIGNAL_RULES or direction not in ("BUY", "SELL"):
        return None
    m = _sr_model()
    otc = int(str(pair).endswith(" OTC"))
    g = ((m or {}).get("groups") or {}).get(f"{setup}|{'OTC' if otc else 'REAL'}")
    if not g or not g.get("rule"):
        return "NO_RULE"
    d = 1.0 if direction == "BUY" else -1.0
    feats = _sr.journal_features(row, d)
    need_x = any(str(c[0]).startswith(("a_", "v_")) for c in g["rule"]["conds"])   # 19.12: v_ — голоса методов центра
    c = ai_center_now(pair, bar_close, wait) if need_x else None
    if need_x and c is None:
        return "NO_DATA"
    feats.update(_sr.archive_features(c["x"] if c else {}, d))
    return _sr.verdict(m, setup, otc, feats)


def ai_center_need(pair):
    """True — решение центра нужно анализу СРАЗУ: режим LIVE и для рынка пары что-то допущено в сейфе
    (сигналы центра или фильтр FORCED). Иначе анализ не ждёт центр (он считается в фоне, только журнал)."""
    if not AI_CENTER or AI_CENTER_MODE != "LIVE":
        return False
    m = _center_model() or {}
    otc = 1 if str(pair).endswith(" OTC") else 0
    sr = _sr_model() if SIGNAL_RULES else None
    return (any(v for (mk, _), v in (m.get("approved") or {}).items() if mk == otc)
            or any(mk == otc for mk, _ in (m.get("always") or {}))      # 19.12: направление и уровень уверенности по запросу
            or bool(((m.get("forced") or {}).get(otc) or {}).get("approved"))
            or any(g.get("approved") and k.endswith("|OTC" if otc else "|REAL") for k, g in ((sr or {}).get("groups") or {}).items()))


def ai_center_now(pair, bar_close, wait=True):
    """17.12: решение центра в момент анализа пары (вызывает c10 до выбора сигнала). → {"x", "votes", "dec", "mode"}
    или None: центр выключен, нет модели/данных, история не дошла до этой свечи. Одна свеча — один расчёт.
    wait=False — только готовое решение (если уже посчитано), без расчёта."""
    if not AI_CENTER or AI_CENTER_MODE not in ("SHADOW", "LIVE") or bar_close is None:
        return None
    key = (pair, _bkey(bar_close))
    with _AI_NOW_LOCK:
        if key in _AI_NOW or not wait:
            return _AI_NOW.get(key)
    out = None
    try:
        df, _ = _fetch_hist(pair, "1min", AI_CENTER_BARS)
        m1 = _upto_bar(_closed_only(df, 1), bar_close) if df is not None else None
        if m1 is not None and len(m1) >= 1000:
            last = pd.Timestamp(m1["dt_utc"].iloc[-1]) + pd.Timedelta(minutes=1)
            if _bkey(last) == key[1]:                                           # история дошла до той же свечи, что у анализа бота
                out = dict(_center_eval(pair, m1, PO.payout(pair)), mode=AI_CENTER_MODE)
    except Exception as e:
        _AI_CNT["last_err"] = f"центр (анализ) {pair}: {type(e).__name__}: {e}"
    with _AI_NOW_LOCK:
        if len(_AI_NOW) > 400:
            _AI_NOW.clear()
        _AI_NOW[key] = out
    return out


def ai_center_forced(pair, bar_close, direction, lean=None, wait=True):
    """17.12: вердикт центра по сигналу FORCED: {"verdict": TAKE/SKIP/SHADOW_TAKE/SHADOW_SKIP/NO_MODEL, "p_win", "approved"}."""
    c = ai_center_now(pair, bar_close, wait)
    if c is None:
        return None
    return _aic.decide_forced(_center_model(), c["x"], pair, direction, lean)


def ai_center_always(pair, bar_close, expiry, forced_dir, wait=True, force=False):
    """19.12: направление по запросу и уровень уверенности (ai_center.decide_always): кто даёт направление — центр
    (сдал экзамен против FORCED, или всегда при force=True) или FORCED; уровень и его точность в сейфе.
    None — нет модели / решения центра."""
    c = ai_center_now(pair, bar_close, wait)
    if c is None:
        return None
    dec = c.get("dec") or {}
    out = _aic.decide_always(_center_model(), dec.get("p") or {}, pair, expiry, forced_dir, force=force)
    if out and out["source"] == "CENTER" and int(expiry) == 1 and (dec.get("c2") or {}).get("mode") == "LIVE":
        try:                                                    # 31.12: уровень — по настоящим итогам в такой же ситуации
            lv = _center2_level(pair, dec.get("mregime"))
            out.update(grade=lv["grade"], acc=lv["acc"], n=lv["n"])
        except Exception as e:
            print(f"⚠️ уровень силы [{pair}]:", type(e).__name__, e)
    return out


_SGM = {"model": None, "mtime": None, "tried": 0.0}


def _signal_models():
    """Модели показателей сигнала (перечитываются, когда обучение записало новый файл)."""
    path = os.path.join(AI_DIR, "research", _sgm.MODEL_FILE)
    mt = os.path.getmtime(path) if os.path.exists(path) else None
    if mt != _SGM["mtime"]:
        _SGM.update(model=_sgm.load_model(AI_DIR), mtime=mt)
    return _SGM["model"]


def ai_signal_score(pair, bar_close, expiry, direction, payout=None):
    """23.12: точность, уверенность и стабильность сигнала по 20 моделям — справка для панели, на сигнал не влияет.
    Нет моделей или данных — {"kind": "models", "note": причина}."""
    from wog_ai.ai_engine import stitch, _to_m1
    miss = lambda why: {"kind": "models", "note": why}
    model = _signal_models()
    if not model:
        return miss("Модели ещё обучаются: показатели появятся после первого обучения.")
    c = ai_center_now(pair, bar_close)
    df, _ = _fetch_hist(pair, "1min", AI_CENTER_BARS)
    if c is None or df is None:
        return miss("Для расчёта по моделям не хватает свечей.")
    m1 = stitch(_to_m1(_closed_only(df, 1)))[0]
    m1 = m1[m1.index < _bkey(bar_close).tz_localize(None)]           # та же свеча, что у сигнала, и ничего позже
    if not len(m1) or m1.index[-1] + pd.Timedelta(minutes=1) != _bkey(bar_close).tz_localize(None):
        return miss("Для расчёта по моделям не хватает свечей.")
    votes = _aic.module_votes(c["x"].to_frame().T, invert=set())      # исходные голоса, как при обучении
    out = _sgm.score(model, _sgm._f.features(m1).iloc[-1], votes, pair.endswith(" OTC"), expiry, direction, payout)
    return out or miss("Для этой пары и срока прогноза моделей пока нет.")


def _ai_center_step(pair, m1, res, px, ts, pay):
    """Модули и решение центра по последней закрытой свече → журнал с живым исходом через 1, 2 и 3 мин."""
    if px is None or ts is None or res.get("bar_close") is None:
        return
    with _AI_NOW_LOCK:
        hit = _AI_NOW.get((pair, _bkey(res["bar_close"])))
    c = hit or _center_eval(pair, m1, pay)                          # 17.12: то же решение, что видел анализ бота
    x, votes, dec = c["x"], c["votes"], c["dec"]
    inv = getattr(_aic, "ACTIVE_INVERT", set())                  # 18.12: в журнал — исходные голоса методов (до переворота),
    flat = {f"{mk}: {name}": int(v[0]) * (-1 if (mk, name) in inv else 1)   # mods — оценки модулей, как их видел центр
            for mk, vv in votes.items() for name, v in vv.items() if v[0]}
    n_for, n_against = sum(v > 0 for v in flat.values()), sum(v < 0 for v in flat.values())
    p_ref = dec["p"].get(dec["expiry"] or 1)
    d = dec["decision"] if dec["decision"] != "NO_TRADE" else (("BUY" if p_ref >= 0.5 else "SELL") if p_ref is not None
                                                               else ("BUY" if n_for >= n_against else "SELL"))
    bc = pd.Timestamp(res["bar_close"])
    bc_utc = bc.tz_localize("UTC") if bc.tzinfo is None else bc
    row = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "pair": pair, "otc": int(pair.endswith(" OTC")), "bar_close": str(bc),
           "direction": d, "net": n_for - n_against if d == "BUY" else n_against - n_for, "n_for": n_for if d == "BUY" else n_against,
           "n_against": n_against if d == "BUY" else n_for, "modes": json.dumps(flat, ensure_ascii=False),
           "mregime": x.get("mregime"), "entry_price": px, "payout": pay,
           "delay_sec": round((pd.Timestamp(ts) - bc_utc).total_seconds(), 1),
           "mods": json.dumps(dec["scores"]), "mod_p": json.dumps(dec["mod_p"]),
           "pull": json.dumps(dec["pull"]) if dec.get("pull") else None,     # 31.12: куда каждый модуль тянул P(BUY) на 1 мин
           "c2": json.dumps(dec["c2"], ensure_ascii=False) if dec.get("c2") else None,   # 31.12: центр 2 и сторона прежнего
           "p1": dec["p"].get(1), "p2": dec["p"].get(2), "p3": dec["p"].get(3),
           "decision": dec["decision"], "c_expiry": dec["expiry"], "reason": dec["reason"],
           "inv": json.dumps(_aic.invert_signature(), ensure_ascii=False),   # 18.12: с какими перевёрнутыми методами считались mods
           # 16.12: для проверки входов на откате после рывка — наклон EMA21 (ATR), ADX, цвет 3 последних свечей (старая → новая)
           "sl21": round(float(x.get("sl21") or 0.0), 3), "adx": round(float(x.get("adx") or 0.0), 1),
           "bodies": "".join("+" if v > 0 else "-" if v < 0 else "0" for v in (m1["close"].values[-3:] - m1["open"].values[-3:]))}
    try:                                                            # 17.12: FORCED на этой свече и вердикт фильтра центра
        fl = float(x.get("forced_lean"))
        if fl == fl and fl != 0:
            fd = "BUY" if fl > 0 else "SELL"
            fv = _aic.decide_forced(_center_model(), x, pair, fd)
            row.update(f_dir=fd, f_ok=int(x.get("forced_ok") == 1), f_lean=int(abs(fl)), f_pwin=fv["p_win"], f_verdict=fv["verdict"])
    except Exception:
        pass
    rowid = AI_VJ.log(row)
    if rowid:      # 17.12: поток пары НЕ удерживается (раньше +3 мин на каждой свече — не хватало потоков для сигналов бота)
        _mm.track(AI_VJ, rowid, {"pair": pair, "entry_price": px, "direction": d}, _po_live_price, pd.Timestamp(ts))


def _wl_cells(r):
    """Итоги → ячейки «WIN / LOSE», «WIN %», «95%»; меньше 20 итогов — без процента."""
    w, n = int((r == "WIN").sum()), int(r.isin(["WIN", "LOSE"]).sum())
    if n < 20:
        return [f"{w} / {n - w}" if n else "—", "—", "—"]
    return [f"{w} / {n - w}", f"{w / n * 100:.1f}%", "{:.0f}–{:.0f}%".format(*_ci(w, n))]


def _center_exam_tables(model):
    """Экзамены модели, которая сейчас в работе: таблица из самой модели (center_model.pkl)."""
    if not model:
        return ["", "Центр ещё не обучался: ai_center_train()"]
    from wog import center_exam as _ce
    body = {0: [], 1: []}
    for (kind, m, h), hist in sorted((model.get("periods") or {}).items(), key=lambda x: (x[0][1], x[0][0], x[0][2])):
        if hist:
            q = hist[-1]
            body[m].append([f"{'OTC' if m else 'REAL'}, {_ce.KIND_RU[kind]}, {h or model['forced_h']} мин", f"{pd.Timestamp(q['to']):%d.%m}",
                            str(q["n"]), f"{q['acc'] * 100:.1f}%", f"{q['lo'] * 100:.1f}%", f"{_aic.BREAKEVEN[m] * 100:.1f}%",
                            "сдан" if q["ok"] else "нет", "да" if _ce.twice(hist) else "нет"])
    out = ["", f"ЭКЗАМЕНЫ ЦЕНТРА — модель от {str(model.get('trained_at'))[:16].replace('T', ' ')} UTC"]
    if not (body[0] or body[1]):
        return out + ["  экзаменовать нечего: на проверке ни один порог не прошёл"]
    return out + _text_table(["Экзамен", "Свечи по", "Сделок", "WIN %", "Нижняя граница", "Нужно больше", "Сдан", "Допущен"], [body[0], body[1]])


def ai_center_report(days=None, full=False):
    """print(ai_votes_report()) — таблицы центра по живому журналу, REAL и OTC отдельно, и экзамены модели в работе.
    days=3 — только последние 3 дня; full=True — добавить полный текст последнего обучения."""
    df, out = AI_VJ.frame(), []
    if len(df) and days:
        df = df[pd.to_datetime(df.ts, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    if df.empty:
        out.append("ЦЕНТР РЕШЕНИЙ: в живом журнале записей нет" + (f" за {days} дн." if days else "."))
    else:
        out.append(f"ЦЕНТР РЕШЕНИЙ — живой журнал: {len(df)} свечей, {str(df.ts.min())[:16].replace('T', ' ')} — {str(df.ts.max())[:16].replace('T', ' ')} UTC")
        G = [(name, g) for name, g in (("REAL", df[df.otc == 0]), ("OTC", df[df.otc == 1])) if len(g)]
        done = lambda r: r.isin(["WIN", "LOSE"])

        # 1) сторона центра на каждом сроке — своя: p1, p2, p3. В журнале direction и r1–r3 записаны для стороны одной минуты, и на 2 и 3 мин
        # прогноз центра часто другой: тогда итог для него обратный (01.01, раньше строки 2 и 3 мин показывали сторону одной минуты)
        swap = {"WIN": "LOSE", "LOSE": "WIN"}

        def own(g, h):
            g = g[g[f"p{h}"].notna()]
            side = pd.Series(np.where(g[f"p{h}"].astype(float) >= 0.5, "BUY", "SELL"), index=g.index)
            return side, g[f"r{h}"].where(side == g.direction, g[f"r{h}"].replace(swap))

        body = [[[f"{name}, {h} мин", *_wl_cells(r), *[_wl_cells(r[s == d])[0] for d in ("BUY", "SELL")]]
                 for h in (1, 2, 3) for s, r in (own(g, h),)] for name, g in G]
        out += ["", "1. СТОРОНА ЦЕНТРА — выигрывала ли она"] + _text_table(["Рынок и срок", "WIN / LOSE", "WIN %", "95%", "BUY", "SELL"], body)
        for name, g in G:                                  # решения с допуском (экзамен сдан) — отдельной строкой
            dec = g[g.decision.isin(["BUY", "SELL"])]
            res = "; ".join(f"{h} мин {_wl_cells(s[f'r{h}'])[0]}" for h, s in ((h, dec[dec.c_expiry == h]) for h in (1, 2, 3)) if len(s))
            why = ", ".join(f"{_aic.REASON_RU.get(k, k)} ({v})" for k, v in g.reason.value_counts().items())
            out.append(f"{name}: решений с допуском {len(dec)}" + (f" — {res}" if len(dec) else f". Причина: {why}" if why else ""))

        # 2) модули: знак оценки против итога 1 мин, только строки с текущим переворотом методов (18.12)
        acc = {}
        for name, g in G:
            g = g[(g["inv"] == json.dumps(_aic.invert_signature(), ensure_ascii=False)) & g.mods.notna() & done(g.r1)]
            up = (g.r1 == "WIN") == (g.direction == "BUY")
            M = pd.DataFrame([json.loads(m) for m in g.mods], index=g.index)
            for mk in _aic.MOD_KEYS:
                v = M[mk].astype(float) if mk in M else pd.Series(0.0, index=g.index)
                m = v.abs() > 0
                acc[name, mk] = _wl_cells(((v[m] > 0) == up[m]).map({True: "WIN", False: "LOSE"}))
        out += ["", "2. МОДУЛИ — чаще правы или ошибаются (1 мин)"] + _text_table(
            ["Модуль"] + [f"{name} {c}" for name, _ in G for c in ("прав / ошибся", "%", "95%")],
            [[[MODULE_SHORT.get(mk, mk)] + [c for name, _ in G for c in acc[name, mk]] for mk in _aic.MOD_KEYS]])

        # 3) калибровка: обещанная P(BUY) против доли роста через минуту
        edges = [0, .45, .48, .5, .52, .55, 1]
        names = ["до 45%", "45–48%", "48–50%", "50–52%", "52–55%", "от 55%"]
        body = []
        for name, g in G:
            q = g[g.p1.notna() & done(g.r1)]
            up, b = (q.r1 == "WIN") == (q.direction == "BUY"), pd.cut(q.p1.astype(float), edges, labels=names)
            body.append([[f"{name}, {k}", str(int(m.sum())), f"{q.p1[m].astype(float).mean() * 100:.1f}%", f"{up[m].mean() * 100:.1f}%"]
                         for k, m in ((k, b == k) for k in names) if m.sum() >= 20])
        if any(body):
            out += ["", "3. ВЕРОЯТНОСТЬ РОСТА — обещанная и настоящая (1 мин)"] + _text_table(["Вероятность BUY", "Свечей", "Обещал", "Вышло"], body)

        # 4) простое большинство методов — для сравнения. net записан по направлению центра: net < 0 — методы за другую
        # сторону, и итог для них обратный (23.12)
        body = []
        for name, g in G:
            rows = []
            for lo in (4, 8, 12, 16):
                s = g[g.net.abs() >= lo]
                if len(s) >= 20:
                    r1, r3 = (s[c].where(s.net > 0, s[c].replace(swap)) for c in ("r1", "r3"))
                    rows.append([f"{name}, перевес от {lo}", *_wl_cells(r1), *_wl_cells(r3)])
            body.append(rows)
        if any(body):
            out += ["", "4. БОЛЬШИНСТВО МЕТОДОВ БЕЗ ЦЕНТРА — если просто считать голоса"] + _text_table(
                ["Перевес голосов", "1 мин WIN / LOSE", "WIN %", "95%", "3 мин WIN / LOSE", "WIN %", "95%"], body)
    out += _center_exam_tables(_center_model())
    if full:
        d = os.path.join(AI_DIR, "research")
        rep = sorted(f for f in (os.listdir(d) if os.path.isdir(d) else []) if f.startswith("center_report_"))
        out += ["", open(os.path.join(d, rep[-1]), encoding="utf-8").read() if rep else "Отчёта обучения нет."]
    return "\n".join(out)


ai_votes_report = ai_center_report


def center2_report():
    """31.12: print(center2_report()) — новый центр против прежнего на одних и тех же свечах (1 мин, живая цена) и уровни силы."""
    d = AI_VJ.frame()
    d = d[d["c2"].notna() & d["r1"].isin(["WIN", "LOSE"])] if len(d) else d
    if d.empty:
        return "Центр 2: итогов пока нет."
    q = [json.loads(x) for x in d["c2"]]
    up = ((d["r1"] == "WIN") == (d["direction"] == "BUY")).to_numpy()
    old = np.array([x["old"] >= 0.5 for x in q])
    new = np.array([x["side"] == "BUY" if x["side"] else x["old"] >= 0.5 for x in q])
    otc, quiet = d["otc"].astype(int).to_numpy() == 1, np.array([x["side"] is None for x in q])
    mode = np.array([x.get("mode", "") for x in q])
    cells = lambda side, m: _wl_cells(pd.Series(np.where((side == up)[m], "WIN", "LOSE")))
    out = [f"ЦЕНТР 2 против прежнего, режим {CENTER2}: {len(d)} свечей с итогом"]
    out += _text_table(["Рынок", "Новый WIN / LOSE", "WIN %", "95%", "Прежний WIN / LOSE", "WIN %", "95%"], [
        [[f"{nm}{t}", *cells(new, m), *cells(old, m)] for t, m in (("", k), (", стороны разошлись", k & (new != old)), (", состояния прежнего центра", k & (mode == "OLD_STATE")))
          if not t or m.any()]
        for nm, k in (("REAL", ~otc), ("OTC", otc)) if k.any()])
    k = np.array([x.get("plain") is not None for x in q])                # 01.01: перенастройка «Импульса» и «Ликвидности»
    was = np.array([x.get("plain") is not None and x["plain"] >= 0.5 for x in q])
    if k.any():
        out += ["", "Перенастройка «Импульса» и «Ликвидности», REAL"] + _text_table(["Сторона", "WIN / LOSE", "WIN %", "95%"], [
            [["с настройкой", *cells(new, k)], ["без неё", *cells(was, k)]]
            + ([["с настройкой, где сторона другая", *cells(new, k & (new != was))]] if (k & (new != was)).any() else [])])
    out += [f"Новый молчал (сторону дал прежний): REAL {int((quiet & ~otc).sum())}, OTC {int((quiet & otc).sum())}."]
    if (mode == "OLD_STATE").any():
        out.append("Состояния прежнего центра (CENTER2_OLD_STATES): сторону сигнала там даёт прежний, новый только записан рядом.")
    out += ["", "Уровни силы: ситуация и доля WIN в ней (только свечи, где работал новый центр)"]
    reg, body = d["mregime"].astype(str).to_numpy(), []
    for nm, k in (("REAL", False), ("OTC", True)):
        rows = []
        for r, (w0, n0) in _C2_MODEL["base"][nm].items():
            m = (otc == k) & (reg == r) & (mode == "LIVE")          # 01.01: тот же счёт, что у уровня в сигнале (_center2_level)
            w, n = int((new == up)[m].sum()), int(m.sum())
            rows.append([f"{nm}, {r}", f"{w0 / n0 * 100:.1f}%" if n0 >= 500 else "мало", f"{w} / {n - w}" if n else "—",
                         _c2.level(_C2_MODEL, k, r, (w, n - w), _ci)["grade"]])
        body.append(rows)
    return "\n".join(out + _text_table(["Рынок и режим", "История", "Живые WIN / LOSE", "Уровень"], body)
                     + [f"Сильный — от {_c2.LEVEL_MIN} живых итогов, WIN от {_c2.LEVEL_STRONG * 100:.0f}% и не случайно (95%). Слабый — история и живые итоги вместе ниже 50%; "
                        f"история весит как {_c2.LEVEL_PRIOR} живых сделок, поэтому первые живые итоги уровень почти не меняют."])


# ---------------- 18.12: сигналы бота глазами центра — какие методы были «за» выигрыши и проигрыши ----------------
def _votes_frame():
    """Журнал центра (ai_votes): t — время закрытия свечи (UTC), одна строка на пару и свечу."""
    V = AI_VJ.frame()
    if V.empty:
        return V
    V["t"] = pd.to_datetime(V["bar_close"], errors="coerce")
    V["t"] = V["t"].dt.tz_localize("UTC") if V["t"].dt.tz is None else V["t"].dt.tz_convert("UTC")
    return V.drop_duplicates(["pair", "t"], keep="last")


def _sig_center_join(days=None):
    """Сигналы из signals (итог по живой цене) + голоса всех методов центра на той же свече той же пары (ai_votes)."""
    rd = globals().get("_read_log_all") or _read_log
    log = _with_outcome(rd())                                  # 23.12: итог — как в «Статистике» (_outcome)
    log = log[log["result"].isin(["WIN", "LOSE"]) & log["direction"].isin(["BUY", "SELL"])].copy()
    log["t"] = pd.to_datetime(log["timestamp_utc"], utc=True, errors="coerce")
    if days:
        log = log[log.t >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    V = _votes_frame()
    if log.empty or V.empty:
        return log.iloc[0:0], 0
    V = V[["pair", "t", "modes", "mods", "mregime", "p1", "p2", "p3", "decision", "inv"] + [c for c in ("pull", "c2") if c in V]]
    J = log.merge(V.rename(columns={"mregime": "c_mregime", "p1": "c_p1", "p2": "c_p2", "p3": "c_p3", "decision": "c_decision"}),
                  on=["pair", "t"], how="inner")
    J["d"] = np.where(J["direction"] == "BUY", 1, -1)
    J["win"] = (J["result"] == "WIN").astype(int)
    J["fam"] = J["setup"].astype(str)
    return J, len(log)


def ai_signal_features(setup=None, days=None, min_n=15, top=8):
    """18.12: по каждому сигналу бота (AI_DIR, FORCED, A/B…) — голоса всех методов центра на той же свече.
    Для каждого метода: выигрыш сигналов, когда метод был ЗА направление сигнала, и когда ПРОТИВ.
    24.12: под каждым методом — повторилась ли разница в половинах периода, в остальном журнале центра и на архиве (signal_methods).
    setup — один сетап (например "FORCED"), иначе все по отдельности; days — за последние N дней."""
    J, n_all = _sig_center_join(days)
    if J.empty:
        return ("📊 Сигналы глазами центра: нет совпадений сигналов с журналом центра (ai_votes). Центр пишет свечу, "
                "если у пары ≥ 1000 свечей истории; подождите, пока накопится.")
    lines = [f"📊 СИГНАЛЫ ГЛАЗАМИ ЦЕНТРА: {len(J)} из {n_all} сигналов с итогом нашлись в журнале центра "
             f"({J.t.min():%d.%m %H:%M} — {J.t.max():%d.%m %H:%M} UTC). «ЗА» — метод голосовал в сторону сигнала."]
    fams = [setup] if setup else [f for f, g in J.groupby("fam") if len(g) >= 2 * min_n]
    V, arch, used, n_yes = _votes_frame(), _smt.load(AI_DIR), pd.MultiIndex.from_frame(J[["pair", "t"]]), 0
    for fam in fams:
        g = J[J.fam == fam].sort_values("t")
        if g.empty:
            continue
        base = g.win.mean()
        lines.append(f"\n■ {fam}: {len(g)} сигналов, выигрыш {base * 100:.1f}%")
        rows = []
        votes = [json.loads(m) if isinstance(m, str) else {} for m in g.modes]
        names = sorted({k for v in votes for k in v})
        win, d = g.win.to_numpy(), g.d.to_numpy()
        h = int(pd.to_numeric(g["expiry_min"], errors="coerce").mode().iloc[0])
        otc = g["pair"].astype(str).str.endswith(" OTC").mean()
        share = {0: 1.0 - otc, 1: otc}
        n_j, jour = _smt.journal_check(V, h, used) if fam == "AI_DIR" and h in (1, 2, 3) else (0, {})   # направление центра — только у AI_DIR
        arc = {int(m): x for m, x in ((arch or {}).get("h", {}).get(str(h)) or {}).items()} if fam == "AI_DIR" else {}
        for nm in names:
            a = np.array([v.get(nm, 0) for v in votes]) * d
            fo, ag = a > 0, a < 0
            if fo.sum() < min_n or ag.sum() < min_n:
                continue
            wf, wa = win[fo].mean(), win[ag].mean()
            k, half = len(a) // 2, lambda s: (lambda x: None if min(x[1], x[3]) < 5 else x[0] / x[1] - x[2] / x[3])(_smt.groups(win[s], a[s]))
            other = [_smt.diff({m: x.get(nm) for m, x in t.items()}, share) for t in (jour, arc)]
            rows.append((wf - wa, nm, wf, int(fo.sum()), wa, int(ag.sum()), half(slice(None, k)), half(slice(k, None)), *other))
        if not rows:
            lines.append(f"  мало данных: нет методов с ≥ {min_n} голосами и «за», и «против»")
        else:
            rows.sort(reverse=True)
            pt = lambda v: "мало" if v is None else f"{v * 100:+.0f}"
            pe = lambda v: "мало" if v is None else f"{v[0] * 100:+.1f} ±{v[1] * 100:.1f}"

            def fmt(r):
                txt = f"  {r[1]}: ЗА {r[2] * 100:.0f}% ({r[3]}) · ПРОТИВ {r[4] * 100:.0f}% ({r[5]}) · разница {r[0] * 100:+.0f} п."
                parts = f"\n      половины периода {pt(r[6])} / {pt(r[7])}"
                if fam != "AI_DIR":
                    return txt + parts
                return (txt + f" → {_smt.verdict([_smt.repeats(r[0], x) for x in r[8:10]])}" + parts
                        + f" · журнал центра {pe(r[8])} · архив {pe(r[9])}")
            big = sum(abs(r[0]) >= 0.08 for r in rows)
            sides = np.array([[v.get(r[1], 0) for r in rows] for v in votes]) * d[:, None]
            yes = [r[1] for r in rows if _smt.verdict([_smt.repeats(r[0], x) for x in r[8:10]]).startswith("✅")]
            n_yes += len(yes)
            lines.append(f"  разница 8 п. и больше: {big} из {len(rows)} методов, при случайных итогах было бы около {_smt.by_chance(win, sides, min_n):.0f}")
            if fam != "AI_DIR":
                lines.append("  на других данных проверяются только сигналы AI_DIR (направление центра), здесь — лишь половины периода")
            else:
                lines.append("  повторилась на других данных: " + (", ".join(yes) or "ни у одного метода"))
                lines.append(f"  другие данные: журнал центра — {n_j} свечей вне отчёта; архив — "
                             + (f"свечи после обучения модели, до {pd.Timestamp(arch['to']):%d.%m %H:%M}" if arc else "появится после ближайшего обучения центра"))
            lines.append("  помогали (сигнал чаще выигрывал, когда метод был ЗА):")
            lines += [fmt(r) for r in rows[:top] if r[0] > 0]
            lines.append("  мешали (сигнал чаще выигрывал, когда метод был ПРОТИВ):")
            lines += [fmt(r) for r in sorted(rows)[:top] if r[0] < 0]
        mods = [json.loads(m) if isinstance(m, str) else {} for m in g.mods]
        same = (g["inv"] == json.dumps(_aic.invert_signature(), ensure_ascii=False)).to_numpy() if "inv" in g else True
        mline = []                                         # 18.12: оценки модулей — только при текущем списке переворота
        for mk in _aic.MOD_KEYS:
            sc = np.array([float(m.get(mk, 0) or 0) for m in mods]) * d
            fo, ag = (sc > 0.2) & same, (sc < -0.2) & same
            if fo.sum() >= min_n and ag.sum() >= min_n:
                mline.append(f"{_aic.MODULES[mk][0]}: ЗА {win[fo].mean() * 100:.0f}% ({int(fo.sum())}) / ПРОТИВ {win[ag].mean() * 100:.0f}% ({int(ag.sum())})")
        if mline:
            lines.append("  модули (оценка > 0,2 в сторону сигнала / против): " + "; ".join(mline))
        for reg, gg in g.groupby("c_mregime"):
            if len(gg) >= min_n:
                lines.append(f"  режим {reg}: {gg.win.mean() * 100:.0f}% ({len(gg)})")
    lines.append("\nКак читать: ✅ — на других данных разница той же стороны, не меньше 3 п. и больше погрешности; ❌ — там её нет или она обратная; "
                 "❔ — данных пока мало. " + ("Методы с ✅ стоит проверить экзаменом, менять по ним сигналы сразу нельзя."
                                            if n_yes else "Выбирать методы по этому отчёту сейчас не стоит."))
    return "\n".join(lines)


def ai_signal_explain(n=10, setup=None):
    """18.12: последние сигналы с итогом: сколько методов центра было ЗА и ПРОТИВ, какие модули, режим, решение центра."""
    J, _ = _sig_center_join()
    if setup:
        J = J[J.fam == setup]
    if J.empty:
        return "Нет сигналов с журналом центра."
    out = []
    for r in J.sort_values("t").tail(n).itertuples():
        v = json.loads(r.modes) if isinstance(r.modes, str) else {}
        fo = [k.split(": ", 1)[-1] for k, x in v.items() if x * r.d > 0]
        ag = [k.split(": ", 1)[-1] for k, x in v.items() if x * r.d < 0]
        m = json.loads(r.mods) if isinstance(r.mods, str) else {}
        ms = ", ".join(f"{_aic.MODULES[k][0][:12]} {float(m.get(k, 0)) * r.d:+.2f}" for k in _aic.MOD_KEYS if k in m)
        out.append(f"{r.t:%d.%m %H:%M} {r.pair} {r.direction} {r.fam} → {r.result} | режим {r.c_mregime} | "
                   f"ЗА {len(fo)}, ПРОТИВ {len(ag)}\n   модули (по ходу сделки): {ms}\n   против: {', '.join(ag[:8]) or '—'}")
    return "\n".join(out)


MODULE_SHORT = {"state": "Состояние", "structure": "Структура", "momentum": "Импульс", "liquidity": "Ликвидность", "candles": "Свечи", "stats": "Статистика"}


def modules_report(n=20, setup="AI_DIR"):
    """31.12: print(modules_report()) — как модули центра выбирали направление: последние n сигналов и итоги по каждому модулю.
    Влияние — куда модуль сдвинул P(BUY) центра, в процентных пунктах. Старые строки без записи влияния считаются по нынешней
    модели, и только если она даёт ту же P(BUY), что была в журнале (то есть решал тот же центр)."""
    J, _ = _sig_center_join()
    J = J[J.fam == setup].sort_values("t") if len(J) else J
    s = _with_outcome(_stats_log())
    total = int(((s["setup"].astype(str) == setup) & s["result"].isin(["WIN", "LOSE"])).sum()) if len(s) else 0
    if J.empty:
        return "Модули центра: сигналов с журналом центра пока нет."
    keys, model, rows = _aic.MOD_KEYS, _center_model(), []
    for r in J.itertuples():
        s = json.loads(r.mods) if isinstance(r.mods, str) else {}
        q = json.loads(r.pull) if isinstance(getattr(r, "pull", None), str) else None
        if q is None and s and r.c_p1 is not None and r.inv == json.dumps(_aic.invert_signature(), ensure_ascii=False):
            q = _aic.pulls(model, s, r.c_mregime, r.pair)
            if q and abs(_aic._sig(sum(q.values())) - float(r.c_p1)) > 0.0002:
                q = None
        if q and isinstance(getattr(r, "c2", None), str) and json.loads(r.c2).get("live"):
            s = q                                                # 31.12: центр 2 читает голоса только прямо
        if q:
            rows.append((r, s, q))
    head = f"Как модули центра выбирали направление: {len(rows)} из {total} сигналов {setup} с итогом"
    if total > len(J):                                           # 01.01: раньше шапка писала «1362 из 1362», хотя части сигналов в журнале центра нет
        head += f"\nОстальные не посчитаны: {total - len(J)} нет в журнале центра (он начат {J.t.min():%d.%m %H:%M} UTC)" + (
            f", у {len(J) - len(rows)} нет записи влияния" if len(J) > len(rows) else "")
    if not rows:
        return head + "\n  центр недавно переобучен, записи влияния появятся с новыми сигналами"
    side = lambda v: "BUY" if v > 0 else "SELL"

    def cell(v, s):                                                   # * — методы модуля голосовали за другую сторону
        return "—" if abs(v) < 0.0002 else f"{side(v)} {abs(v) * 25:.2f}{'*' if v * s < 0 else ' '}"

    last = []
    for r, s, q in rows[-n:]:
        p, flip = float(r.c_p1), getattr(r, "flip_from", None)
        last.append([f"{r.t:%d.%m %H:%M} {r.pair}", *[cell(q[k], float(s.get(k, 0) or 0)) for k in keys],
                     f"{'BUY' if p >= 0.5 else 'SELL'} {max(p, 1 - p) * 100:.1f}%", r.direction + (" (разв.)" if flip in ("BUY", "SELL") and flip != r.direction else ""), r.result])
    out = [head, "", f"Последние {len(last)} (время UTC)"] + _text_table(
        ["Сигнал", *[MODULE_SHORT.get(k, k) for k in keys], "Центр", "Отправлен", "Итог"], [last])
    wl = lambda g: f"{sum(g)} / {len(g) - sum(g)}" if g else "—"
    for mkt in ("REAL", "OTC"):
        R = [x for x in rows if x[0].pair.endswith(" OTC") == (mkt == "OTC")]
        if not R:
            continue
        # итог для стороны центра: у развёрнутых сигналов он обратный
        won = [(r.result == "WIN") == ((float(r.c_p1) >= 0.5) == (r.direction == "BUY")) for r, _, _ in R]
        body = []
        for k in keys:
            fo, ag, top, rev, act = [], [], 0, 0, 0
            for (r, s, q), w in zip(R, won):
                v, sg = q[k], float(s.get(k, 0) or 0)
                if abs(v) < 0.0002:
                    continue
                act, rev = act + 1, rev + (v * sg < 0)
                (fo if (v > 0) == (float(r.c_p1) >= 0.5) else ag).append(int(w))
                top += abs(v) >= max(abs(q[m]) for m in keys)
            ok, m = sum(fo) + len(ag) - sum(ag), len(fo) + len(ag)
            body.append([MODULE_SHORT.get(k, k), str(act), wl(fo), wl(ag), f"{ok / m * 100:.1f}%" if m else "—",
                         "{:.0f}–{:.0f}%".format(*_ci(ok, m)) if m else "—", str(top), f"{rev / act * 100:.0f}%" if act else "—"])
        out += ["", mkt] + _text_table(["Модуль", "Голосовал", "За центр", "Против центра", "Был прав", "95%", "Сильнее всех", "Наоборот"],
                                       [body, [["Центр", str(len(R)), wl([int(w) for w in won]), "", f"{sum(won) / len(won) * 100:.1f}%", "{:.0f}–{:.0f}%".format(*_ci(sum(won), len(won))), "", ""]]])
    out += ["", "BUY 0.50 — модуль сдвинул центр на 0,5 п. к BUY. * и «Наоборот» — методы модуля голосовали за другую сторону: по истории центр читает их наоборот.",
            "За центр и Против центра — WIN / LOSE стороны центра, развороты правил не учтены.",
            "Сильнее всех — сколько раз модуль сдвинул центр больше остальных."]
    return "\n".join(out)


def _ai_safe(pair):
    try:
        _ai_shadow(pair)
    except Exception as e:
        _AI_CNT["errors"] += 1
        _AI_CNT["last_err"] = f"{pair}: {type(e).__name__}: {e}"
        print(f"⚠️ AI Engine [{pair}]:", e)


if not getattr(analyze_pair_every_candle, "_ai_wrapped", False):
    _apec_before_ai = analyze_pair_every_candle

    def analyze_pair_every_candle(pair):
        out = _apec_before_ai(pair)
        if AI_ENGINE_MODE in ("SHADOW", "LIVE"):
            threading.Thread(target=_ai_safe, args=(pair,), daemon=True).start()   # не задерживает сигнал бота
        return out

    analyze_pair_every_candle._ai_wrapped = True


def ai_stats():
    df = AI_J.frame()
    txt = _mm.stats(df)
    deg = _mm.degradation(df)
    if deg:
        txt += (f"\nКонтроль: последние 200 сделок {deg['acc'] * 100:.1f}% при ожидаемой нижней границе "
                f"{deg['expected_lo'] * 100:.1f}%" + ("  ⚠️ УХУДШЕНИЕ — проверьте и при необходимости ai_rollback()" if deg["alarm"] else " — норма"))
    age = (pd.Timestamp.now() - pd.Timestamp(os.path.getmtime(AI_RULEBOOK), unit="s")).days
    if age >= 7:
        txt += f"\nКнига правил обновлялась {age} дн. назад — запустите ai_update_rulebook()"
    return txt


def ai_status():
    c = _AI_CNT
    mins = max(1, int((pd.Timestamp.now(tz="UTC") - c["since"]).total_seconds() // 60))
    lines = [f"AI Engine {wog_ai.__version__}, режим {AI_ENGINE_MODE}, работает {mins} мин",
             f"Проверено свечей: {c['calls']} | правило сработало: {c['logged']} | без правила: {c['no_rule']}",
             f"Мало истории (<1000 свечей M1): {c['no_data']} | ошибок: {c['errors']}"]
    if c["short"]:
        lines.append("  пары с короткой историей: " + ", ".join(f"{p} ({n})" for p, n in sorted(c["short"].items())))
    if c["last_err"]:
        lines.append("  последняя ошибка: " + c["last_err"])
    if c["delays"]:
        lines.append(f"Задержка входа после закрытия свечи: медиана {pd.Series(c['delays']).median():.1f} с, "
                     f"макс {max(c['delays']):.1f} с (книга правил считает вход по открытию следующей свечи)")
    if c["top"]:
        lines.append("Самые сильные свечи (порог правила 2,5 ATR, реальные пары 2,0): "
                     + ", ".join(f"{p} {t} — {v:.1f} ATR" for v, p, t in c["top"]))
    lines.append(f"Записей в журнале всего: {len(AI_J.frame())}")
    st = _ai_research_state()
    lines.append(f"Исследование: последнее {st.get('last_run', 'ещё не было')[:16].replace('T', ' ')}; найденных правил в работе: "
                 f"{len(AI.discovered.get('rules', []))}, исключений: {sum(len(v) for v in AI.discovered.get('filters', {}).values())}"
                 + (" — идёт сейчас" if _AI_RS["running"] else ""))
    if c["calls"] == 0 and c["no_data"] == 0 and c["errors"] == 0:
        lines.append("⚠️ Движок ещё ни разу не вызывался: запустите ячейку AI Engine до «СТАБИЛЬНЫЙ ЗАПУСК» или нажмите пару в Telegram.")
    return "\n".join(lines)


def ai_last(n=10):
    df = AI_J.frame().tail(n)
    return df[["bar_close", "pair", "action", "direction", "expiry", "rule", "p", "lo", "r1", "r2", "r3", "reasons"]].to_string(index=False)


def ai_update_rulebook():
    """Новая книга по архиву свечей → сравнение с текущей → замена, если правила не ухудшились.
    13.12: без свечей с разрывом в окне; найденные исследованием правила пересчитываются вместе с книгой."""
    global AI
    cand = _aifix.rulebook_from_archive(os.path.join(_PO_DIR, "candles"), discovered=AI.discovered)
    path = _mm.save_version(cand, os.path.join(AI_DIR, "versions"))
    base_rules = [r for r in _ee.RULES if r in cand.stats]
    ok, cmp = _mm.compare_books(cand, AI.book, rules=base_rules)
    print("Нижние границы, встроенные правила (было → стало):", {r: f"{b * 100:.1f}% → {a * 100:.1f}%" for r, (b, a) in cmp.items()})
    for r in cand.stats:
        best = max((1, 2, 3), key=lambda h: cand.posterior(r, h)["lo"])
        q = cand.posterior(r, best)
        old = AI.book.posterior(r, best) if r in AI.book.stats else None
        print(f"  {r}: {best} мин — {q['raw'] * 100:.1f}% на {q['n']} сделках, нижняя граница {q['lo'] * 100:.1f}%"
              + (f" (было {old['raw'] * 100:.1f}% на {old['n']})" if old else " (новое)")
              + (f", устойчивость {cand.stability(r, best):.0f}/100" if cand.stability(r, best) is not None else ""))
    if ok:
        _mm.promote(path, AI_RULEBOOK)
        AI = _ai_make()
        print("✅ Книга правил обновлена.")
    else:
        print("⏸ Новая книга хуже текущей больше чем на 3 п. — оставлена старая. Файл кандидата:", path)


def ai_rollback():
    global AI
    if _mm.rollback(AI_RULEBOOK):
        AI = _ai_make()
        print("↩️ Возвращена предыдущая книга правил.")
    else:
        print("Предыдущей версии нет.")


# ----------------------------- ИССЛЕДОВАНИЯ ------------------------------------------------------
_AI_RS = globals().get("_AI_RS") or {"running": False, "log": []}


def _ai_research_state():
    try:
        return json.load(open(os.path.join(AI_DIR, "research", "state.json"), encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def _ai_research_run(what="research"):
    """what="research" — исследование (+ обучение центра решений, если AI_CENTER); "center" — только обучение центра."""
    global AI
    if what in ("center", "methods", "impulse", "features", "quant", "fable", "signal", "args", "args_replay") and not AI_CENTER:
        print("Центр решений выключен (AI_CENTER = False).")
        return
    code = ("import sys, gc, wog.ai_fix as f; f.apply(split_markets=%r, research_days=%r, mtf_quant=%r, center=%r, sideways_fix=%r); "
            % (AI_SPLIT_MARKETS, None if what in ("impulse", "args", "args_replay") else AI_RESEARCH_DAYS, AI_MTF_QUANT, AI_CENTER, AI_SIDEWAYS_FIX))      # 13.12: с теми же исправлениями, что и бот
    if what == "research":
        code += "from wog_ai import research as r; r.research_cycle(sys.argv[1], sys.argv[2]); gc.collect(); "
    if what == "methods":                                        # 22.12: оценка методов — только отчёт, модель центра не меняется
        code += "import wog.method_intel as m; m.run(sys.argv[1], sys.argv[2])"
    elif what == "impulse":                                      # 22.12: экзамен правила — весь архив, пары считаются по одной
        code += "import wog.impulse_exam as m; m.run(sys.argv[1], sys.argv[2])"
    elif what == "features":                                     # 22.12: экзамен числовых признаков — только отчёт
        code += "import wog.cont_exam as m; m.run(sys.argv[1], sys.argv[2])"
    elif what == "quant":                                        # 23.12: условные вероятности сочетаний — только отчёт
        code += "import wog.quant_prob as m; m.run(sys.argv[1], sys.argv[2])"
    elif what == "fable":                                        # 23.12: Fable-only, свои признаки и модель — только отчёт
        code += "import wog.fable_core as m; m.run(sys.argv[1], sys.argv[2])"
    elif what == "signal":                                       # 23.12: модели показателей сигнала — только показ в панели
        code += "import wog.signal_models as m; m.run(sys.argv[1], sys.argv[2])"
    elif what in ("args", "args_replay"):                        # 24.12: доводы — весь архив: находка должна держаться месяцами
        code += f"import wog.arguments as m; m.run(sys.argv[1], sys.argv[2], with_replay={what == 'args_replay'})"
    elif AI_CENTER:
        code += ("import wog.ai_center as c; c.FORCED_H = %d; c.train_from_archive(sys.argv[1], sys.argv[2])"
                 % int(globals().get("FORCED_EXPIRY_MIN", 2)))           # 17.12: фильтр FORCED — на экспирации FORCED
    cmd = [sys.executable, "-u", "-c", code, os.path.join(_PO_DIR, "candles"), AI_DIR]
    repo = os.path.dirname(os.path.dirname(os.path.abspath(_aifix.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([AI_DIR, repo, os.environ.get("PYTHONPATH", "")]))
    _AI_RS.update(running=True, log=[])
    try:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             preexec_fn=lambda: os.nice(15))          # низкий приоритет: бот не тормозит
        for line in p.stdout:
            _AI_RS["log"].append(line.rstrip())
            print("🔬", line.rstrip())
        p.wait()
        if p.returncode == 0 and what == "center":
            print("🧠 Центр решений обучен. Отчёт: print(ai_center_report())")
        elif p.returncode == 0 and what == "methods":
            print("🔬 Оценка методов готова. Отчёт: print(ai_methods_report())")
        elif p.returncode == 0 and what == "impulse":
            print("🔬 Экзамен правила готов. Отчёт: print(ai_impulse_report())")
        elif p.returncode == 0 and what == "features":
            print("🔬 Экзамен признаков готов. Отчёт: print(ai_features_report())")
        elif p.returncode == 0 and what == "quant":
            print("🔬 Quant готов. Отчёт: print(ai_quant_report())")
        elif p.returncode == 0 and what == "fable":
            print("🔬 Fable-only готов. Отчёт: print(ai_fable_report())")
        elif p.returncode == 0 and what == "signal":
            print("📊 Модели сигнала обучены. Отчёт: print(ai_signal_models_report())")
        elif p.returncode == 0 and what in ("args", "args_replay"):
            print("⚖️ Доводы взвешены, поиск новых закончен. Отчёт: print(ai_arguments_report())")
        elif p.returncode == 0:
            AI = _ai_make()                                  # новые правила и фильтры — сразу в работу
            st = _ai_research_state()
            print(f"🔬 Исследование завершено. Добавлено правил: {len(st.get('added', []))}, снято: {len(st.get('retired', []))}, "
                  f"исключений: {sum(len(v) for v in st.get('filters', {}).values())}. Отчёт: print(ai_research_report())")
        else:
            print(f"⚠️ Исследование завершилось с ошибкой (код {p.returncode}). Последние строки:", *_AI_RS["log"][-5:], sep="\n")
    except Exception as e:
        print("⚠️ Исследование:", e)
    finally:
        _AI_RS["running"] = False


def ai_research(wait=False):
    """Запустить исследование сейчас. wait=True — дождаться окончания в этой ячейке."""
    if _AI_RS["running"]:
        print("Исследование уже идёт.")
        return
    th = threading.Thread(target=_ai_research_run, daemon=True)
    th.start()
    print("🔬 Исследование запущено в отдельном процессе (1–3 мин). Бот продолжает работать.")
    if wait:
        th.join()


def _center_stale():
    """18.12: почему центр пора переобучить (None — не пора)."""
    path = os.path.join(AI_DIR, "research", _aic.MODEL_FILE)
    if not os.path.exists(path):
        return "модели ещё нет"
    m = _center_model() or {}
    if m.get("invert_candidate") != _aic.candidate_signature():  # 18.12: переворот — только через экзамен при обучении
        return "сменился список кандидатов на переворот методов (или модель обучена без экзамена переворота)"
    if "always" not in m:                                        # 19.12: модель без экзамена «направление всегда»
        return "в модели нет экзамена «центр против FORCED» и уровней уверенности"
    if m.get("sym") != getattr(_aic, "SYMMETRIC", None):           # 19.12: обучение с зеркалом (центр без перекоса BUY/SELL)
        return "модель обучена без зеркала — давала перекос в одну сторону"
    if AI_CENTER_RETRAIN_HOURS and time.time() - os.path.getmtime(path) > AI_CENTER_RETRAIN_HOURS * 3600:
        return f"прошло {AI_CENTER_RETRAIN_HOURS} ч, архив пополнился"
    return None


def ai_center_train(wait=False):
    """Обучить центр решений сейчас по архиву свечей (в отдельном процессе, ~2–5 мин; бот работает)."""
    if _AI_RS["running"]:
        print("Уже идёт исследование или обучение.")
        return
    th = threading.Thread(target=_ai_research_run, args=("center",), daemon=True)
    th.start()
    print("🧠 Обучение центра решений запущено в отдельном процессе. Отчёт потом: print(ai_center_report())")
    if wait:
        th.join()


def ai_methods_train(wait=False):
    """22.12: оценить каждый метод центра отдельно (в отдельном процессе; на сигналы не влияет)."""
    if _AI_RS["running"]:
        print("Уже идёт исследование или обучение.")
        return
    th = threading.Thread(target=_ai_research_run, args=("methods",), daemon=True)
    th.start()
    print("🔬 Оценка методов запущена в отдельном процессе. Отчёт потом: print(ai_methods_report())")
    if wait:
        th.join()


def _ai_last_report(prefix, empty):
    d = os.path.join(AI_DIR, "research")
    fs = sorted(f for f in (os.listdir(d) if os.path.isdir(d) else []) if f.startswith(prefix))
    return open(os.path.join(d, fs[-1]), encoding="utf-8").read() if fs else empty


def ai_methods_report():
    return _ai_last_report("method_report_", "Оценки методов ещё не было: ai_methods_train()")


def ai_impulse_exam(wait=False):
    """22.12: экзамен правила «против импульсной свечи ≥ 2 ATR» на реальных парах (на сигналы не влияет)."""
    if _AI_RS["running"]:
        print("Уже идёт исследование или обучение.")
        return
    th = threading.Thread(target=_ai_research_run, args=("impulse",), daemon=True)
    th.start()
    print("🔬 Экзамен правила запущен в отдельном процессе. Отчёт потом: print(ai_impulse_report())")
    if wait:
        th.join()


def ai_impulse_report():
    return _ai_last_report("impulse_report_", "Экзамена ещё не было: ai_impulse_exam()")


def ai_features_exam(wait=False):
    """22.12: помогают ли числовые признаки (сила, давность, расстояние, статистика) голосам методов; на сигналы не влияет."""
    if _AI_RS["running"]:
        print("Уже идёт исследование или обучение.")
        return
    th = threading.Thread(target=_ai_research_run, args=("features",), daemon=True)
    th.start()
    print("🔬 Экзамен признаков запущен в отдельном процессе. Отчёт потом: print(ai_features_report())")
    if wait:
        th.join()


def ai_features_report():
    return _ai_last_report("features_report_", "Экзамена признаков ещё не было: ai_features_exam()")


def ai_quant_exam(wait=False):
    """23.12: как часто выигрывали сочетания методов и держится ли это на новых данных; на сигналы не влияет."""
    if _AI_RS["running"]:
        print("Уже идёт исследование или обучение.")
        return
    th = threading.Thread(target=_ai_research_run, args=("quant",), daemon=True)
    th.start()
    print("🔬 Quant запущен в отдельном процессе. Отчёт потом: print(ai_quant_report())")
    if wait:
        th.join()


def ai_quant_report():
    return _ai_last_report("quant_report_", "Расчёта Quant ещё не было: ai_quant_exam()")


def ai_fable_exam(wait=False):
    """23.12: Fable-only — свои признаки из котировок и своя модель, без голосов WOG; на сигналы не влияет."""
    if _AI_RS["running"]:
        print("Уже идёт исследование или обучение.")
        return
    th = threading.Thread(target=_ai_research_run, args=("fable",), daemon=True)
    th.start()
    print("🔬 Fable-only запущен в отдельном процессе. Отчёт потом: print(ai_fable_report())")
    if wait:
        th.join()


def ai_fable_report():
    return _ai_last_report("fable_core_report_", "Расчёта Fable-only ещё не было: ai_fable_exam()")


def ai_signal_models_train(wait=False):
    """23.12: обучить модели показателей сигнала сейчас (сами обучаются раз в AI_SIGNAL_MODELS_HOURS часов)."""
    if _AI_RS["running"]:
        print("Уже идёт исследование или обучение.")
        return
    _SGM["tried"] = time.time()
    th = threading.Thread(target=_ai_research_run, args=("signal",), daemon=True)
    th.start()
    print("📊 Обучение моделей сигнала запущено в отдельном процессе. Отчёт потом: print(ai_signal_models_report())")
    if wait:
        th.join()


def ai_signal_models_report():
    return _ai_last_report("signal_models_report_", "Обучения ещё не было: ai_signal_models_train()")


_ARG = {"model": None, "mtime": None, "tried": 0.0}


def _arg_model():
    """Веса доводов и сочетания на экзамене (перечитываются, когда обучение записало новый файл)."""
    path = os.path.join(AI_DIR, "research", _arg.MODEL_FILE)
    mt = os.path.getmtime(path) if os.path.exists(path) else None
    if mt != _ARG["mtime"]:
        _ARG.update(model=_arg.load_model(AI_DIR), mtime=mt)
    return _ARG["model"]


def ai_arguments_now(pair, bar_close, expiry):
    """24.12: доводы за и против на свече сигнала с весами → словарь для журнала (колонка args) или None. На сигнал не влияет."""
    from wog_ai.ai_engine import stitch, _to_m1
    model = _arg_model()
    c = ai_center_now(pair, bar_close, wait=False) if model else None
    if c is None:
        return None
    df, _ = _fetch_hist(pair, "1min", AI_CENTER_BARS)
    m1 = stitch(_to_m1(_closed_only(df, 1)))[0]
    t = _bkey(bar_close).tz_localize(None) - pd.Timedelta(minutes=1)  # сигнальная свеча: время открытия, как в архиве
    m1 = m1[m1.index <= t]
    if not len(m1) or m1.index[-1] != t:
        return None
    votes = _aic.module_votes(c["x"].to_frame().T, invert=set())
    return _arg.now(model, _arg._f.features(m1).iloc[-1], votes, pair.endswith(" OTC"), expiry, t)


def ai_arguments_exam(wait=False):
    """24.12: взвесить доводы и поискать новые сейчас, с повтором на прошлом (сам — раз в AI_ARGS_HOURS часов)."""
    if _AI_RS["running"]:
        print("Уже идёт исследование или обучение.")
        return
    _ARG["tried"] = time.time()
    th = threading.Thread(target=_ai_research_run, args=("args_replay",), daemon=True)
    th.start()
    print("⚖️ Взвешивание доводов и поиск новых запущены в отдельном процессе. Отчёт потом: print(ai_arguments_report())")
    if wait:
        th.join()


def _arg_journal():
    """Сигналы журнала: как выигрывали те, где взвешенные доводы согласны с направлением, и те, где против."""
    d = _with_outcome(_stats_log())
    if d.empty or "args" not in d:
        return "Сигналов с доводами в журнале ещё нет."
    d = d[d["result"].isin(["WIN", "LOSE"]) & d["args"].notna() & ~d["setup"].astype(str).str.endswith("_OFF")]
    L = ["## Сигналы бота и доводы"]
    a = d["args"].map(json.loads)
    side, strong = a.map(lambda x: x["side"]), a.map(lambda x: bool(x["strong"]))
    rule = a.map(lambda x: x["rules"][0][2] if x["rules"] else None)
    for nm, k in (("доводы за направление", side == d["direction"]), ("доводы против", side.notna() & (side != d["direction"])),
                  ("уверенно за", strong & (side == d["direction"])), ("уверенно против", strong & side.notna() & (side != d["direction"])),
                  ("новое сочетание за", rule == d["direction"]), ("новое сочетание против", rule.notna() & (rule != d["direction"]))):
        for m, on in (("REAL", ~d["pair"].str.endswith(" OTC")), ("OTC", d["pair"].str.endswith(" OTC"))):
            g = d[k & on]
            if len(g):
                L.append(f"- {m}, {nm}: {(g['result'] == 'WIN').mean() * 100:.1f}% из {len(g)}")
    return "\n".join(L + ["Меньше 300 сигналов в строке — рано судить."])


def ai_arguments_report():
    return _ai_last_report("arguments_report_", "Расчёта ещё не было: ai_arguments_exam()") + "\n\n" + _arg_journal()


def ai_research_report():
    path = _ai_research_state().get("report")
    if not path or not os.path.exists(path):
        return "Исследований ещё не было: ai_research()"
    return open(path, encoding="utf-8").read()


def ai_research_rollback():
    global AI
    if _rs.rollback(AI_DIR):
        AI = _ai_make()
        print("↩️ Решения последнего исследования отменены.")
    else:
        print("Предыдущей версии нет.")


def _ai_research_tick():
    """Один проход планировщика: что пора переобучить — обучить."""
    try:
        if AI_CENTER and AI_CENTER_AUTO_TRAIN and not _AI_RS["running"]:
            why = _center_stale()
            if why:
                print(f"🧠 Центр решений: переобучение — {why}")
                _ai_research_run("center")              # нет модели / сменился список перевёрнутых методов / пора
        if AI_CENTER and AI_SIGNAL_MODELS_HOURS and not _AI_RS["running"]:
            _signal_models()                            # 23.12: модели показателей сигнала; после ошибки — не раньше чем через срок
            if time.time() - max(_SGM["tried"], _SGM["mtime"] or 0) > AI_SIGNAL_MODELS_HOURS * 3600:
                _SGM["tried"] = time.time()
                _ai_research_run("signal")
        if AI_CENTER and AI_ARGS_HOURS and not _AI_RS["running"]:
            _arg_model()                                # 24.12: веса доводов и поиск новых сочетаний
            if time.time() - max(_ARG["tried"], _ARG["mtime"] or 0) > AI_ARGS_HOURS * 3600:
                _ARG["tried"] = time.time()
                _ai_research_run("args")
        if (SIGNAL_RULES and SIGNAL_RULES_EVERY_HOURS and not _SR["running"]
                and time.time() - max(_SR["last"], _SR["mtime"] or 0) > SIGNAL_RULES_EVERY_HOURS * 3600):
            _sr_model()
            if time.time() - max(_SR["last"], _SR["mtime"] or 0) > SIGNAL_RULES_EVERY_HOURS * 3600:
                ai_signal_rules_train()                 # 18.12: правила по журналу — раз в сутки, в фоне
        if AI_ENGINE_RULES and AI_RESEARCH_AUTO and not _AI_RS["running"]:
            last = _ai_research_state().get("last_run")
            age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(last)).days if last else 10 ** 6
            h = pd.Timestamp.now(tz="UTC").hour
            if age >= AI_RESEARCH_EVERY_DAYS and AI_RESEARCH_HOURS_UTC[0] <= h < AI_RESEARCH_HOURS_UTC[1]:
                _ai_research_run()
    except Exception as e:
        print("⚠️ Планировщик исследований:", e)


def _ai_research_scheduler(gen):
    """Раз в 30 минут — один проход. 23.12: после повторного запуска ячеек без перезапуска сеанса старый поток останавливается,
    а новый работает по свежему коду (раньше оставался поток с прежним кодом: новые задачи планировщика не запускались)."""
    pause = 60
    while True:
        time.sleep(pause)
        if _AI_RS_GEN is not gen:
            return
        _ai_research_tick()
        pause = 1740 + 60


_AI_RS_GEN = object()
_AI_RS_SCHED = threading.Thread(target=_ai_research_scheduler, args=(_AI_RS_GEN,), daemon=True, name="ai-scheduler")
_AI_RS_SCHED.start()


print(f"🧠 Центр решений: {AI_CENTER_MODE if AI_CENTER else 'OFF'}; модель "
      + (f"обучена {(_center_model() or {}).get('trained_at', '')[:16].replace('T', ' ')} UTC" if _center_model()
         else ("ещё нет — обучение начнётся через минуту" if AI_CENTER and AI_CENTER_AUTO_TRAIN else "ещё нет — ai_center_train()")))
print("   Переворот методов (кандидатов " + str(len(_aic.INVERT_METHODS)) + "): "
      + ("в бою — сдал экзамен при обучении" if _aic.ACTIVE_INVERT else "в тени — центр работает на исходных голосах; "
         "в бой — только если при обучении с переворотом в сейфе допущено больше"))
print("⏸ Книга правил AI Engine выключена (AI_ENGINE_RULES = False); пакет wog_ai — признаки для центра и фильтра FORCED."
      if not AI_ENGINE_RULES else f"✅ AI Engine {wog_ai.__version__} подключён. Режим: {AI_ENGINE_MODE}. Книга правил: "
      + "; ".join(f"{r} 2м {AI.book.posterior(r, 2)['p'] * 100:.0f}% (L {AI.book.posterior(r, 2)['lo'] * 100:.0f}%, n {AI.book.posterior(r, 2)['n']})"
                  for r in AI.book.stats))
