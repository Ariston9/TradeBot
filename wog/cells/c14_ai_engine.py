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
#   ai_update_rulebook()       # пересчитать книгу правил по архиву свечей (раз в неделю, при остановленном боте)
#   ai_rollback()              # вернуть предыдущую книгу правил
#
# ИССЛЕДОВАНИЯ (бот сам ищет закономерности, проверяет их на независимых данных и решает, что допустить):
#   ai_research()              # запустить исследование сейчас (в отдельном процессе, бот не тормозит; ~1–3 мин)
#   print(ai_research_report())  # отчёт последнего исследования
#   ai_research_rollback()     # отменить решения последнего исследования
#   Автоматически — раз в AI_RESEARCH_EVERY_DAYS дней ночью (AI_RESEARCH_AUTO = True).
#
# ЦЕНТР РЕШЕНИЙ (16.12, режим SHADOW): на каждой свече анализируемой пары голосуют режимы анализа
# (AI_VOTE_MODES: тренды M1–M30, откаты, импульсы, Smart Money, боковик). При перевесе голосов ≥ AI_VOTE_LOG_MIN
# решение пишется в ai_votes.sqlite3 с живым исходом через 1, 2 и 3 мин. В Telegram ничего не уходит.
#   print(ai_votes_report())   # выигрыш по силе согласия, по рынкам и по каждому режиму
# ======================================================================
import os, sys, threading, importlib, subprocess, json, time
import pandas as pd

AI_ENGINE_MODE = "SHADOW"          # "SHADOW" — только журнал; "OFF" — выключить. "LIVE" — после этапа 9
AI_DIR = os.path.join(os.path.dirname(LOG_FILE), "wog_ai")
AI_RULEBOOK = os.path.join(AI_DIR, "rulebook.json")
AI_JOURNAL = os.path.join(os.path.dirname(LOG_FILE), "ai_journal.sqlite3")
AI_HISTORY_BARS = 6000              # свечей M1 (архив + живой поток): 6000 = 200 свечей M30. 13.12: было 30000 — лишняя задержка входа
AI_RESEARCH_DAYS = 45              # 13.12: исследование — по последним N дням архива (весь архив не помещался в память, код −9)
AI_SPLIT_MARKETS = True            # 13.12: IF25 — отдельная статистика для OTC (IF25_OTC) и реальных пар (IF25_REAL)
AI_MTF_QUANT = True                # 16.12: количественный модуль ещё и на M5/M30 (признаки q5_*, q30_*; wog/ai_fix.py, п. 4)
AI_RESEARCH_AUTO = True            # автоматическое исследование по расписанию
AI_RESEARCH_EVERY_DAYS = 7         # как часто
AI_RESEARCH_HOURS_UTC = (0, 6)     # в какие часы UTC можно запускать (ночью, когда реальный рынок спит)
AI_VOTE_MODE = "SHADOW"            # центр решений: "SHADOW" — голосование режимов только в журнал; "OFF" — выключить
AI_VOTE_LOG_MIN = 4                # писать в журнал, если перевес голосов (за − против) не меньше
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
import wog.ai_fix as _aifix                                      # 13.12: исправления поверх пакета (wog/ai_fix.py)
importlib.reload(_aifix)
_aifix.apply(split_markets=AI_SPLIT_MARKETS, mtf_quant=AI_MTF_QUANT)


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
    res = AI.analyze(pair, m1, payout_pct=pay, live_price=px, now=pd.Timestamp.now(tz="UTC"))
    _AI_CNT["calls"] += 1
    if AI_VOTE_MODE == "SHADOW":
        try:
            _ai_vote(pair, m1, res, px, ts, pay)
        except Exception as e:
            _AI_CNT["last_err"] = f"голосование {pair}: {type(e).__name__}: {e}"
    if ts is not None:                                              # задержка входа после закрытия свечи
        res["delay_sec"] = round((pd.Timestamp(ts) - bc).total_seconds(), 1)
        _AI_CNT["delays"] = (_AI_CNT["delays"] + [res["delay_sec"]])[-500:]
    imp = res.get("impulse_atr")
    if imp == imp and imp is not None:                              # самые сильные свечи за сессию — для ai_status()
        _AI_CNT["top"] = sorted(_AI_CNT["top"] + [(abs(imp), pair, str(res["bar_close"])[11:16])], reverse=True)[:5]
    if res["direction"] is None:                                    # ни одно правило не сработало — в журнал не пишем
        _AI_CNT["no_rule"] += 1
        return
    _AI_CNT["logged"] += 1
    rowid = AI_J.log(res)
    if rowid and px is not None:
        if pair in TV_MAP:
            PO.last_use[TV_MAP[pair][0]] = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=3, seconds=10)).timestamp()
        _mm.track(AI_J, rowid, res, _po_live_price, pd.Timestamp(ts))
    est = "" if res["p"] is None else f"оценка {res['p'] * 100:.0f}% (L {res['lo'] * 100:.0f}%)"
    print(f"🤖 AI [{pair}] {res['action']} {res['direction']} {res['expiry'] or '-'} мин {est} {','.join(res['reasons'])}")


# ---------------- центр решений: голосование режимов анализа (16.12) ----------------
def _vthr(v, k):
    return 0 if v != v or abs(v) < k else (1 if v > 0 else -1)


def _vsg(v):
    return 0 if v != v or v == 0 else (1 if v > 0 else -1)


def _vflag(x, up, dn):
    return _vsg(float(x.get(up) or 0) - float(x.get(dn) or 0))


# Режим анализа: функция(признаки последней закрытой свечи AI Engine) → +1 BUY, −1 SELL, 0 — воздерживается.
# Новый режим — одна строка. Голоса сравниваются по журналу: ai_votes_report() показывает точность каждого.
AI_VOTE_MODES = {
    "тренд M1": lambda x: _vsg(x["sl_ema20"]),
    "тренд M5": lambda x: _vsg(x["m5_sl_ema20"]),
    "тренд M15": lambda x: _vsg(x["m15_sl_ema20"]),
    "тренд M30": lambda x: _vsg(x["m30_sl_ema20"]),
    "структура M30": lambda x: _vsg(x["m30_struct"]),
    "направление режима": lambda x: _vsg(x["mr_dir"]),
    "RSI откат": lambda x: -_vthr(x["rsi14"] - 50, 20),
    "Боллинджер откат": lambda x: -_vthr(x["bb_pos"] - 0.5, 0.45),
    "стохастик откат": lambda x: -_vthr(x["stoch_k"] - 50, 35),
    "импульс M1": lambda x: _vthr(x["roc3"], 1.0),
    "импульс M5": lambda x: _vthr(x.get("q5_roc3", float("nan")), 1.0),
    "импульс M30": lambda x: _vthr(x.get("q30_roc3", float("nan")), 1.0),
    "против импульсной свечи": lambda x: -_vthr(x["impulse_size"], 2.0),
    "свеча": lambda x: _vsg(x["body"]),
    "MACD": lambda x: _vsg(x["macd_hist"]),
    "DI": lambda x: _vsg(x["di_diff"]),
    "SMC: BOS": lambda x: _vflag(x, "bos_up5", "bos_dn5"),
    "SMC: CHoCH": lambda x: _vflag(x, "choch_up", "choch_dn"),
    "SMC: снятие ликвидности": lambda x: _vflag(x, "sweep_l", "sweep_h"),
    "SMC: FVG": lambda x: _vflag(x, "fvg_up5", "fvg_dn5"),
    "боковик: против края": lambda x: -_vthr(x["bb_pos"] - 0.5, 0.45) if x.get("mregime") == "SIDEWAYS" else 0,
}


class _VoteJournal:
    COLS = ["ts", "pair", "otc", "bar_close", "direction", "net", "n_for", "n_against", "modes", "mregime",
            "entry_price", "payout", "delay_sec"]

    def __init__(self, path):
        import sqlite3
        self.path, self.lock, self._sql = path, threading.Lock(), sqlite3
        with self._con() as c:
            c.execute(f"CREATE TABLE IF NOT EXISTS votes ({', '.join(self.COLS)}, r1 TEXT, r2 TEXT, r3 TEXT, "
                      "px1 REAL, px2 REAL, px3 REAL, UNIQUE(pair, bar_close))")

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
            return pd.read_sql("SELECT rowid AS id, * FROM votes", c)


AI_VJ = _VoteJournal(AI_VOTES)


def _ai_vote(pair, m1, res, px, ts, pay):
    """Голосование режимов по последней закрытой свече; при перевесе ≥ AI_VOTE_LOG_MIN — в журнал с живым исходом."""
    if px is None or ts is None or res.get("bar_close") is None:
        return
    from wog_ai.ai_engine import stitch, _to_m1
    from wog_ai.feature_engineering import latest_features
    x = latest_features(stitch(_to_m1(m1))[0], window=1000)
    votes = {}
    for name, fn in AI_VOTE_MODES.items():
        try:
            votes[name] = int(fn(x))
        except Exception:
            votes[name] = 0
    n_for, n_against = sum(v > 0 for v in votes.values()), sum(v < 0 for v in votes.values())
    net = n_for - n_against
    if abs(net) < AI_VOTE_LOG_MIN:
        return
    d = "BUY" if net > 0 else "SELL"
    bc = pd.Timestamp(res["bar_close"])
    row = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "pair": pair, "otc": int(pair.endswith(" OTC")), "bar_close": str(bc),
           "direction": d, "net": abs(net), "n_for": n_for if net > 0 else n_against, "n_against": n_against if net > 0 else n_for,
           "modes": json.dumps({k: v for k, v in votes.items() if v}, ensure_ascii=False), "mregime": x.get("mregime"),
           "entry_price": px, "payout": pay, "delay_sec": round((pd.Timestamp(ts) - pd.Timestamp(bc, tz="UTC")).total_seconds(), 1)
           if bc.tzinfo is None else round((pd.Timestamp(ts) - bc).total_seconds(), 1)}
    rowid = AI_VJ.log(row)
    if rowid:
        if pair in TV_MAP:
            PO.last_use[TV_MAP[pair][0]] = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=3, seconds=10)).timestamp()
        _mm.track(AI_VJ, rowid, {"pair": pair, "entry_price": px, "direction": d}, _po_live_price, pd.Timestamp(ts))


def ai_votes_report(days=None):
    """Центр решений по живому журналу: выигрыш по силе согласия режимов, по рынкам и точность каждого режима."""
    df = AI_VJ.frame()
    if df.empty:
        return "Центр решений: в журнале пока нет записей."
    if days:
        df = df[pd.to_datetime(df.ts, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    lines = [f"🧠 ЦЕНТР РЕШЕНИЙ AI Engine — {len(df)} решений, {str(df.ts.min())[:16]} — {str(df.ts.max())[:16]} UTC"]
    for otc, g in df.groupby("otc"):
        be = 52.1 if otc else 54.1
        lines.append(f"\n{'OTC' if otc else 'Реальные пары'} (безубыток ~{be}%): выигрыш по силе согласия (перевес голосов), 1 / 2 / 3 мин")
        for lo in (4, 6, 8, 10, 12, 14):
            s = g[g.net >= lo]
            parts = []
            for h in (1, 2, 3):
                r = s[f"r{h}"]
                r = r[r.isin(["WIN", "LOSE"])]
                if len(r) >= 20:
                    w, n = int((r == "WIN").sum()), len(r)
                    lb = _mm.wilson(w, n)[0] if hasattr(_mm, "wilson") else None
                    parts.append(f"{w / n * 100:.1f}% ({n}{', нижн. ' + format(lb, '.0f') + '%' if lb is not None else ''})")
                else:
                    parts.append("—")
            if any(p != "—" for p in parts):
                lines.append(f"  перевес ≥ {lo:2d}: " + " | ".join(parts))
        acc = []
        for name in AI_VOTE_MODES:
            v = g.modes.map(lambda m: json.loads(m or "{}").get(name, 0))
            r = g["r1"]
            m = (v != 0) & r.isin(["WIN", "LOSE"])
            if m.sum() >= 30:
                ok = ((r[m] == "WIN") == (v[m] == g.direction[m].map({"BUY": 1, "SELL": -1})))
                acc.append((ok.mean() * 100, name, int(m.sum())))
        if acc:
            lines.append("  точность каждого режима (его голос против итога 1 мин): "
                         + ", ".join(f"{n} {a:.0f}% ({k})" for a, n, k in sorted(acc, reverse=True)))
    return "\n".join(lines)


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


def _ai_research_run():
    global AI
    code = ("import sys, wog.ai_fix as f; f.apply(split_markets=%r, research_days=%r, mtf_quant=%r); from wog_ai import research as r; "
            "r.research_cycle(sys.argv[1], sys.argv[2])" % (AI_SPLIT_MARKETS, AI_RESEARCH_DAYS, AI_MTF_QUANT))    # 13.12: с теми же исправлениями, что и бот
    cmd = [sys.executable, "-c", code, os.path.join(_PO_DIR, "candles"), AI_DIR]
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
        if p.returncode == 0:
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


def _ai_research_scheduler():
    while True:
        time.sleep(60)
        try:
            if AI_RESEARCH_AUTO and not _AI_RS["running"]:
                last = _ai_research_state().get("last_run")
                age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(last)).days if last else 10 ** 6
                h = pd.Timestamp.now(tz="UTC").hour
                if age >= AI_RESEARCH_EVERY_DAYS and AI_RESEARCH_HOURS_UTC[0] <= h < AI_RESEARCH_HOURS_UTC[1]:
                    _ai_research_run()
        except Exception as e:
            print("⚠️ Планировщик исследований:", e)
        time.sleep(1740)


if not globals().get("_AI_RS_SCHED"):
    _AI_RS_SCHED = threading.Thread(target=_ai_research_scheduler, daemon=True)
    _AI_RS_SCHED.start()


print(f"✅ AI Engine {wog_ai.__version__} подключён. Режим: {AI_ENGINE_MODE}. Книга правил: "
      + "; ".join(f"{r} 2м {AI.book.posterior(r, 2)['p'] * 100:.0f}% (L {AI.book.posterior(r, 2)['lo'] * 100:.0f}%, n {AI.book.posterior(r, 2)['n']})"
                  for r in AI.book.stats))
