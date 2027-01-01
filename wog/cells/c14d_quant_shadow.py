# ======================================================================
# QUANT, седьмой модуль, ТЕНЬ (31.12): проверяет сторону сигнала расчётом (wog/quant_check.py), сам BUY / SELL не голосует.
#   1. Вероятность выигрыша стороны при таком сочетании голосов шести модулей (архив, REAL и OTC отдельно).
#   2. Справедливая цена по соседним парам, только REAL: EUR/JPY против EUR/USD × USD/JPY. Пара дороже соседей → расчёт за SELL.
# На сигналы, панель и статистику не влияет: свой журнал quant_shadow.sqlite3. Параллельно раз в минуту расчёт по соседним парам
# проверяется сам по себе на живых ценах всех открытых реальных пар (вход на 5-й секунде, срок 1 мин) — так ответ придёт быстрее.
#   print(quant_check_report())   # WIN / LOSE, когда Quant за сигнал и когда против
#   QUANT_CHECK = False           # остановить (можно в любой ячейке)
# ======================================================================
import os, time, json, sqlite3, threading, importlib
import numpy as np, pandas as pd
import wog.quant_check as _qc
importlib.reload(_qc)

QUANT_CHECK = True
QUANT_NEAR = 0.3            # отклонение меньше — цена рядом со справедливой, расчёт молчит
QUANT_TEST_FROM = 0.6       # с такого отклонения идёт самостоятельная проверка раз в минуту
QUANT_TEST_SEC = 5          # на какой секунде минуты её вход
QUANT_EXAM_N = 1000         # экзамен один раз, на первых N входах с итогом WIN или LOSE
QUANT_AGE = 3               # цена старше N секунд в расчёт не берётся
QUANT_LEGS = True           # открывать потоки недостающих соседних пар, только в свободные места; нужны боту — закроются первыми
QUANT_DB = os.path.join(os.path.dirname(LOG_FILE), "quant_shadow.sqlite3")
_QUANT_TABLE = _qc.load()
_QUANT_BAD = {}             # актив → до какого времени его поток не открывать
_QUANT_HOUR = {}            # актив → (когда, сколько закрытых минут из последних 60 было в расчёте)
_QUANT_ASKED = {}           # актив → когда запрошены свежие свечи


def _quant_db():
    con = sqlite3.connect(QUANT_DB, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS checks (ts TEXT, pair TEXT, bar_close TEXT, direction TEXT, mregime TEXT, scores TEXT, p_mod REAL, "
                "dev REAL, legs INTEGER, UNIQUE(pair, bar_close, direction))")
    con.execute("CREATE TABLE IF NOT EXISTS fair (ts TEXT, pair TEXT, direction TEXT, dev REAL, legs INTEGER, entry REAL, exit REAL, result TEXT)")
    return con


def _quant_write(sql, rows):
    con = _quant_db()
    try:
        with con:
            con.executemany(sql, rows)
    finally:
        con.close()


def _quant_closes(a, st):
    """Закрытия пары за последний час {минута UTC: цена}. 01.01: одного потока мало. После каждого подключения в нём 2 часа пустоты
    (время сервера +2 ч), а потоки бот открывает и закрывает по кругу. Поэтому архив → свежие свечи брокера → поток → живые минуты.
    Сети и ожидания диска здесь нет: расчёт идёт в момент сигнала."""
    since, out = int(time.time() // 60) * 60 - 60 * (_qc.FAIR_BARS + 5), {}
    hit = _POG["fresh"].get(a)
    for df in (PO.arch.get(a), None if a in getattr(PO, "hist_wrong", ()) else hit and hit[1]):
        if df is not None and len(df):
            d = df["close"].iloc[-400:]
            out.update((int(m), float(c)) for m, c in zip(d.index.values.astype("datetime64[s]").astype("int64"), d) if m >= since)
    for r in st[1][-(_qc.FAIR_BARS + 5):]:
        out[int(float(r.get("time", r.get("timestamp"))))] = float(r["close"])
    out.update((m, float(v[3])) for m, v in list((_POG["live"].get(a) or {}).items())[-(_qc.FAIR_BARS + 5):])
    return out


def _quant_fair():
    """Отклонение от справедливой цены сейчас по всем реальным парам с живым потоком. → ({пара: (отклонение, пар в расчёте)}, цены)."""
    now, t = {}, time.time()
    minute, rows = int(t // 60) * 60, {}
    for p in list(PAIR_MAP):
        a = PAIR_MAP[p][0]
        st = None if _is_otc(p) else PO.store.get(a)
        # первый ответ потока бывает с неверными ценами, bad — цены разошлись с history
        if not st or not isinstance(st[2], dict) or t - st[0] > QUANT_AGE or PO.nupd.get(a, 0) < 2 or a in PO.bad:
            continue
        try:
            px, have = float(st[2]["close"]), _quant_closes(a, st)
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
        hour = np.array([have.get(minute - 60 * k, np.nan) for k in range(_qc.FAIR_BARS, 0, -1)])
        _QUANT_HOUR[a] = (t, int(np.isfinite(hour).sum()))
        if _QUANT_HOUR[a][1] >= _qc.FAIR_MIN:                      # пара с дырами не портит расчёт остальным
            now[p], rows[p] = px, hour
    return _qc.fair(rows, now), now


def _quant_on_signal(pair, res):
    """Проверка готового сигнала: расчёт в тот же момент, что и сигнал; запись в журнал — отдельным потоком."""
    d, bc = res.get("dir"), res.get("bar_close")
    if d not in ("BUY", "SELL") or bc is None:
        return
    otc, c = _is_otc(pair), ai_center_now(pair, bc, wait=False) or {}
    dec = c.get("dec") or {}
    p = _qc.p_side(_QUANT_TABLE, dec.get("scores"), dec.get("mregime"), otc, d)
    dev, legs = (None, 0) if otc else _quant_fair()[0].get(pair, (None, 0))
    row = (pd.Timestamp.now(tz="UTC").isoformat(), pair, _bkey(bc).isoformat(), d, dec.get("mregime"), json.dumps(dec.get("scores") or {}), p, dev, legs)
    threading.Thread(target=_quant_save, args=(row,), daemon=True).start()


def _quant_save(row):
    try:
        _quant_write("INSERT OR IGNORE INTO checks VALUES (?,?,?,?,?,?,?,?,?)", [row])
    except Exception as e:
        print("⚠️ Quant (тень), журнал:", type(e).__name__, e)


if not getattr(analyze_pair_every_candle, "_quant_wrapped", False):
    _apec_before_quant = analyze_pair_every_candle

    def analyze_pair_every_candle(pair):
        out = _apec_before_quant(pair)
        try:
            if QUANT_CHECK and out and out[0]:
                _quant_on_signal(pair, out[0])
        except Exception as e:                                     # ошибка тени сигналу не мешает
            print(f"⚠️ Quant (тень) [{pair}]:", type(e).__name__, e)
        return out

    analyze_pair_every_candle._quant_wrapped = True
    analyze_pair_every_candle._ai_wrapped = True                   # обёртка AI Engine (c14) уже внутри


def _quant_leg(need, opened, able):
    """Какой поток открыть, чтобы у одной из пар need появилась расчётная цена: недостающая сторона самого короткого треугольника."""
    best = None
    for p in need:
        if _qc.way(p, tuple(sorted(q for q in opened if q != p))) is not None:
            continue
        a, b = p.split("/")
        name = lambda x, y: next((q for q in able | opened if q in (f"{x}/{y}", f"{y}/{x}")), None)
        for x in {c for q in able | opened for c in q.split("/")} - {a, b}:
            legs = (name(a, x), name(x, b))
            miss = [q for q in legs if q and q not in opened]
            if None not in legs and miss and (best is None or (len(miss), x != "USD", x) < best[0]):
                best = ((len(miss), x != "USD", x), miss[0])
    return best[1] if best else None


def _quant_open_leg():
    """Открыть поток одной соседней пары, если есть свободное место. last_use не продлеваем: понадобится место — закроется первым."""
    t, real = time.time(), {p for p in _PO_REAL_PAIRS if p in PAIR_MAP}
    active = {a for a, k in list(PO.tasks.items()) if not k.done()}
    opened = {p for p in real if PAIR_MAP[p][0] in active}
    need = sorted((p for p in opened if t - PO.last_use.get(PAIR_MAP[p][0], 0) < 300), key=lambda p: -PO.last_use.get(PAIR_MAP[p][0], 0))
    able = {p for p in real - opened if max(_QUANT_BAD.get(PAIR_MAP[p][0], 0), PO.fail_until.get(PAIR_MAP[p][0], 0)) < t}
    leg = _quant_leg(need, opened, able) if need and len(active) < PO_MAX_STREAMS - 1 else None
    if leg is None:
        return None
    a = PAIR_MAP[leg][0]
    with getattr(PO, "slock", PO.alock):
        k = PO.tasks.get(a)
        if (k is None or k.done()) and sum(not x.done() for x in PO.tasks.values()) < PO_MAX_STREAMS - 1:
            PO.last_use[a] = min(PO.last_use.get(a, 1.0), t - 130)
            PO.tasks[a] = PO._run(PO._spawn(a), 10)
            _QUANT_BAD[a] = t + 1800                               # не ответит или закроют — снова не раньше чем через 30 минут
    return leg


def _quant_fill():
    """Свежие свечи брокера для открытой реальной пары, у которой за час меньше FAIR_MIN минут (соседей, открытых для расчёта, бот сам
    не анализирует). По одной паре, не чаще раза в 5 минут на пару, отдельным потоком: проверка на 5-й секунде ответа не ждёт."""
    t, real = time.time(), {PAIR_MAP[p][0] for p in _PO_REAL_PAIRS if p in PAIR_MAP}
    for a, (at, n) in sorted(_QUANT_HOUR.items(), key=lambda x: _QUANT_ASKED.get(x[0], 0)):
        if a in real and a in PO.store and t - at < 90 and n < _qc.FAIR_MIN and t - _QUANT_ASKED.get(a, 0) >= 300:
            _QUANT_ASKED[a] = t
            threading.Thread(target=_pog_fresh_df, args=(a,), daemon=True, name="quant-fill").start()
            return a
    return None


def _quant_pairs_now():
    """Строки для quant_check_report(): какие реальные пары расчёт видит прямо сейчас."""
    f, rows = _quant_fair()[0], []
    for p in _PO_REAL_PAIRS:
        a = PAIR_MAP[p][0] if p in PAIR_MAP else None
        st = PO.store.get(a)
        if st:
            at, n = _QUANT_HOUR.get(a, (0, 0))
            rows.append([p, f"{time.time() - st[0]:.0f} с", f"{n} из 60" if time.time() - at < 5 else "—", f"{f[p][0]:+.2f} ({f[p][1]})" if p in f else "нет"])
    if not rows:
        return ["", "Соседние пары сейчас: открытых реальных пар нет."]
    return ["", "Соседние пары сейчас"] + _text_table(["Пара", "Возраст цены", "Минут за час", "Отклонение (пар)"], [rows])


def _quant_test(state, now):
    """Раз в минуту: вход по расчёту на всех парах с отклонением от QUANT_TEST_FROM; выход через 60 с по живой цене."""
    done, minute = [], int(now // 60)
    if [t for t in state["live"] if now >= t["at"] + 60]:
        for t in [t for t in state["live"] if now >= t["at"] + 60]:
            state["live"].remove(t)
            px, ts = _po_live_price(t["pair"])
            if px is None or now - t["at"] - 60 > 5 or now - ts.timestamp() > QUANT_AGE:
                continue                                           # поток закрылся — входа не считаем
            m = px - t["entry"]
            res = "DRAW" if abs(m) < 1e-12 else "WIN" if (m > 0) == (t["direction"] == "BUY") else "LOSE"
            done.append((pd.Timestamp(t["at"], unit="s", tz="UTC").isoformat(), t["pair"], t["direction"], t["dev"], t["legs"], t["entry"], px, res))
    if state["minute"] != minute and now % 60 >= QUANT_TEST_SEC:
        state["minute"] = minute
        if now % 60 < QUANT_TEST_SEC + 5 and _po_real_open():
            f, px = _quant_fair()
            for p, (dev, legs) in f.items():
                if abs(dev) >= QUANT_TEST_FROM:
                    state["live"].append(dict(pair=p, at=now, direction="SELL" if dev > 0 else "BUY", dev=dev, legs=legs, entry=px[p]))
    return done


def _quant_loop(gen):
    state, said, leg_at = {"minute": None, "live": []}, 0.0, 0.0
    while globals().get("_QUANT_GEN") == gen:                      # ячейку запустили заново — старый поток выходит
        try:
            if QUANT_CHECK:
                rows = _quant_test(state, time.time())
                if rows:
                    _quant_write("INSERT INTO fair VALUES (?,?,?,?,?,?,?,?)", rows)
                if QUANT_LEGS and time.time() - leg_at >= 10 and getattr(PO, "state", "") == "ok" and _po_real_open():
                    leg_at = time.time()
                    _quant_open_leg()
                    _quant_fill()
        except Exception as e:
            if time.time() - said > 600:
                said = time.time()
                print("⚠️ Quant (тень):", type(e).__name__, e)
        time.sleep(0.25)


def quant_check_report():
    """31.12: print(quant_check_report()) — WIN / LOSE отправленных сигналов, когда Quant за них и когда против, и отдельная
    проверка расчёта по соседним парам. Живая цена, REAL и OTC отдельно."""
    con = _quant_db()
    try:
        q, f = pd.read_sql("SELECT * FROM checks", con), pd.read_sql("SELECT * FROM fair ORDER BY ts", con)
    finally:
        con.close()
    out = ["Quant в тени: проверяет сторону сигнала, на сигналы не влияет"]
    head = ["Мнение Quant", "Сделок", "WIN", "LOSE", "% WIN", "95%"]

    def row(name, res):
        w, n = int((res == "WIN").sum()), int(res.isin(["WIN", "LOSE"]).sum())
        if not n:
            return [name, "0", "0", "0", "—", "—"]
        p, lo, hi = _qc.ci(w, n)
        return [name, str(n), str(w), str(n - w), f"{p:.1f}%", f"{lo:.0f}–{hi:.0f}%"]

    s = _with_outcome(_stats_log())
    if len(q) and len(s) and "setup" in s.columns:
        s = s[s["setup"].astype(str).isin(["AI_DIR", "FORCED"]) & s["result"].isin(["WIN", "LOSE"])].copy()
        s["t"], q["t"] = pd.to_datetime(s["timestamp_utc"], utc=True, errors="coerce"), pd.to_datetime(q["bar_close"], utc=True, errors="coerce")
        s = s.merge(q[["pair", "t", "direction", "p_mod", "dev"]], on=["pair", "t", "direction"], how="inner")
    else:
        s = s.iloc[:0].assign(p_mod=[], dev=[]) if "result" in s.columns else pd.DataFrame(columns=["pair", "direction", "result", "p_mod", "dev"])
    pm, dev = pd.to_numeric(s["p_mod"], errors="coerce"), pd.to_numeric(s["dev"], errors="coerce")
    fav = -dev * np.where(s["direction"] == "BUY", 1, -1)           # «+» — соседние пары за сторону сигнала
    otc = s["pair"].astype(str).str.endswith(" OTC")
    for mkt, m in (("REAL", ~otc), ("OTC", otc)):
        r = s["result"]
        blocks = [[row("Шесть модулей: за", r[m & (pm > .5)]), row("Шесть модулей: против", r[m & (pm < .5)])]]
        if mkt == "REAL":
            blocks.append([row("Соседние пары: за", r[m & (fav >= QUANT_NEAR)]), row("Соседние пары: против", r[m & (fav <= -QUANT_NEAR)]),
                           row("Соседние пары: цена рядом", r[m & (fav.abs() < QUANT_NEAR)]), row("Соседние пары: нет данных", r[m & fav.isna()])])
        out += ["", f"{mkt}, сигналы бота"] + _text_table(head, blocks + [[row("Всего проверено", r[m])]])
    out += ["", f"REAL, расчёт по соседним парам сам по себе (вход на {QUANT_TEST_SEC}-й секунде минуты, 1 мин)"]
    a, w = f["dev"].abs(), f[f["result"].isin(["WIN", "LOSE"])]
    out += _text_table(["Отклонение", *head[1:]], [[row(f"{lo:g}–{hi:g}" if hi < 99 else f"от {lo:g}", f.loc[(a >= lo) & (a < hi), "result"])
                                                    for lo, hi in ((QUANT_TEST_FROM, 1), (1, 1.5), (1.5, 99))], [row("Всего", f["result"])]])
    x = w.head(QUANT_EXAM_N)
    if len(x) < QUANT_EXAM_N:
        out.append(f"Экзамен: {len(x)} из {QUANT_EXAM_N} входов.")
    else:                                                          # погрешность — по часам: пары ходят вместе
        win = (x["result"] == "WIN").astype(float)
        g = win.groupby(pd.to_datetime(x["ts"], utc=True, format="mixed").dt.floor("h"))
        p = win.mean()
        e = 196 * float(((g.sum() - p * g.size()) ** 2).sum()) ** .5 / len(x)
        out.append(f"Экзамен, первые {QUANT_EXAM_N}: {100 * p:.1f}% ± {e:.1f} — " + ("пройден, выше 50% не случайно" if 100 * p - e > 50 else
                   "не пройден" if p <= .5 else "выше 50%, но ещё может быть случайностью"))
    out += _quant_pairs_now()                                      # 01.01: есть ли у расчёта данные
    out += ["", f"За и против — от отклонения {QUANT_NEAR:g} обычного минутного хода. На истории (свечи Pocket Option 17–30.12) расчёт по соседним парам",
            "давал 54,1% ± 1,4 от 0,6 хода; вероятность по шести модулям на истории стороны не различала (50,2% REAL, 49,5% OTC)."]
    return "\n".join(out)


_quant_db().close()
_QUANT_GEN = globals().get("_QUANT_GEN", 0) + 1
threading.Thread(target=_quant_loop, args=(_QUANT_GEN,), daemon=True, name="quant-shadow").start()
print("✅ Quant (седьмой модуль) в тени: шесть модулей и соседние пары, print(quant_check_report())"
      + ("" if _QUANT_TABLE else " ⚠️ нет wog/quant_table.json"))
