# ======================================================================
# ОТСТАВАНИЕ ЦЕНЫ, ТЕНЬ (31.12): Pocket Option против живой цены Swissquote, только REAL. Сделок не открывает, сигналов не шлёт.
# На тиках EUR/USD 16–29.12 вход в сторону источника давал 66% WIN мгновенно, 56% через 0,3 с и 52–53% через 1 с. Здесь то же меряется
# вживую: сколько WIN остаётся при входе через 0; 0,3; 0,5; 1; 2; 3 с. Расчёт — wog/lead.py, журнал — lead_shadow.sqlite3.
#   print(lead_report())   # WIN / LOSE по задержке входа
#   LEAD_ON = False        # остановить (можно в любой ячейке)
# ======================================================================
import os, time, json, sqlite3, threading, importlib
import numpy as np, pandas as pd, requests
import wog.lead as _ld
importlib.reload(_ld)

LEAD_ON = True
LEAD_PAIRS = 4              # не больше стольких реальных пар сразу — из уже открытых ботом потоков
LEAD_POLL_SEC = 0.5         # как часто спрашивать цену источника по паре
LEAD_LEVEL = 0.5            # отставание от стольких обычных минутных ходов
LEAD_EXAM_N = 1000          # экзамен один раз, на первых N случаях
LEAD_URL = "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/"
LEAD_DB = os.path.join(os.path.dirname(LOG_FILE), "lead_shadow.sqlite3")
_LEAD = {}                  # пара → расчёт
_LEAD_INFO = {"err": None, "err_n": 0, "lag": {}, "ping": {}}


def _lead_db():
    con = sqlite3.connect(LEAD_DB, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS cases (ts REAL, pair TEXT, direction TEXT, dev REAL, age_po REAL, age_ref REAL, ref_lag REAL, "
                "px_in TEXT, px_out TEXT, results TEXT, UNIQUE(ts, pair))")
    return con


def _lead_parse(js):
    """Ответ источника → (середина цены, время котировки, с): самая свежая площадка, самый узкий спред."""
    best = None
    for x in js if isinstance(js, list) else []:
        for q in x.get("spreadProfilePrices") or []:
            b, a = float(q["bid"]), float(q["ask"])
            if a >= b > 0:
                k = (float(x.get("ts") or 0) / 1000, -(a - b))
                if best is None or k > best[0]:
                    best = (k, (a + b) / 2)
    return None if best is None else (best[1], best[0][0])


def _lead_ref_loop(gen, pair):
    """Один поток на пару: спрашивает цену источника; при ошибках спрашивает реже."""
    s, wait = requests.Session(), LEAD_POLL_SEC
    while globals().get("_LEAD_GEN") == gen and pair in _LEAD:
        t = time.time()
        try:
            r = s.get(LEAD_URL + pair, timeout=3)
            r.raise_for_status()
            got, now = _lead_parse(r.json()), time.time()
            if got is None:
                raise ValueError("нет цены в ответе")
            _LEAD_INFO["ping"][pair], _LEAD_INFO["lag"][pair] = now - t, now - got[1] if got[1] else None
            if pair in _LEAD:
                _LEAD[pair]["ref"] = (now, got[0])
            wait = LEAD_POLL_SEC
        except Exception as e:
            _LEAD_INFO.update(err=f"{type(e).__name__}: {str(e)[:120]}", err_n=_LEAD_INFO["err_n"] + 1)
            wait = min(max(wait, 1) * 2, 60)
        time.sleep(max(0.05, wait - (time.time() - t)))


def _lead_save(rows):
    con = _lead_db()
    try:
        with con:
            con.executemany("INSERT OR IGNORE INTO cases VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    finally:
        con.close()


def _lead_choose(gen):
    """Держать до LEAD_PAIRS реальных пар с живым потоком; закрылся поток — место отдаётся другой паре."""
    t = time.time()
    have = {p for p in PAIR_MAP if not _is_otc(p) and (PO.store.get(PAIR_MAP[p][0]) or [0])[0] > t - 30 and PAIR_MAP[p][0] not in PO.bad}
    for p in [p for p in _LEAD if p not in have and not _LEAD[p]["calc"].live]:
        del _LEAD[p]
    for p in sorted(have - set(_LEAD), key=lambda p: -PO.last_use.get(PAIR_MAP[p][0], 0))[:max(0, LEAD_PAIRS - len(_LEAD))]:
        _LEAD[p] = {"calc": _ld.Lead(level=LEAD_LEVEL), "ref": None, "seen_po": 0.0, "seen_ref": 0.0}
        threading.Thread(target=_lead_ref_loop, args=(gen, p), daemon=True, name=f"lead-{p}").start()


def _lead_tick(now):
    """Новые цены — в расчёт, готовые случаи — в строки журнала. ~20 раз в секунду."""
    rows = []
    for p, z in list(_LEAD.items()):
        st, ref, c = PO.store.get(PAIR_MAP[p][0]), z["ref"], z["calc"]
        if ref and ref[0] != z["seen_ref"]:
            z["seen_ref"] = ref[0]
            c.on_ref(*ref)
        if st and isinstance(st[2], dict) and st[2].get("close") is not None and st[0] != z["seen_po"]:
            z["seen_po"] = st[0]
            c.on_po(st[0], st[2]["close"])
        new = c.step(now)
        if new:
            new["ref_lag"] = _LEAD_INFO["lag"].get(p)
        for x in c.take():
            rows.append((x["at"], p, x["side"], x["dev"], x["age_po"], x["age_ref"], x.get("ref_lag"),
                         json.dumps(x["in"]), json.dumps(x["out"]), json.dumps(_ld.results(x))))
    return rows


def _lead_loop(gen):
    said, choose = 0.0, 0.0
    while globals().get("_LEAD_GEN") == gen:                       # ячейку запустили заново — старый поток выходит
        try:
            if LEAD_ON and _po_real_open():
                now = time.time()
                if now - choose > 10:
                    choose = now
                    _lead_choose(gen)
                rows = _lead_tick(now)
                if rows:
                    threading.Thread(target=_lead_save, args=(rows,), daemon=True).start()   # Диск не задерживает замер
            else:
                _LEAD.clear()
                time.sleep(2)
        except Exception as e:
            if time.time() - said > 600:
                said = time.time()
                print("⚠️ Отставание цены (тень):", type(e).__name__, e)
        time.sleep(0.05)


def lead_report():
    """31.12: print(lead_report()) — сколько WIN остаётся при входе через 0–3 с после того, как Pocket Option отстала от источника."""
    con = _lead_db()
    try:
        d = pd.read_sql("SELECT * FROM cases ORDER BY ts", con)
    finally:
        con.close()
    ready = [p for p, z in list(_LEAD.items()) if z["calc"].base is not None and z["calc"].move]
    out = ["Отставание цены Pocket Option от Swissquote, REAL, 1 мин (тень: сделок и сигналов нет)",
           f"Пары сейчас: {', '.join(_LEAD) or 'нет'}; считаются: {len(ready)} (первые {_ld.WARM // 60} минут идёт прогрев)"]
    if _LEAD_INFO["ping"]:
        out.append(f"Ответ источника: {1000 * float(np.median(list(_LEAD_INFO['ping'].values()))):.0f} мс")
    if _LEAD_INFO["err"]:
        out.append(f"Ошибок источника: {_LEAD_INFO['err_n']}, последняя — {_LEAD_INFO['err']}")
    res = pd.DataFrame([json.loads(x) for x in d["results"]], columns=[f"{x:g}" for x in _ld.DELAYS]) if len(d) else pd.DataFrame(columns=[f"{x:g}" for x in _ld.DELAYS])

    def row(name, r):
        w, n = int((r == "WIN").sum()), int(r.isin(["WIN", "LOSE"]).sum())
        lo, hi = _ci(w, n) if n else (0, 100)
        return [name, str(n), str(w), str(n - w), f"{w / n * 100:.1f}%" if n else "—", f"{lo:.0f}–{hi:.0f}%" if n else "—"]
    head = ["Вход", "Случаев", "WIN", "LOSE", "% WIN", "95%"]
    out += _text_table(head, [[row("мгновенно" if x == 0 else f"через {x:g} с", res[f"{x:g}"]) for x in _ld.DELAYS]])
    if len(d):
        out += ["", "По парам, вход через 0,5 с"] + _text_table(["Пара", *head[1:]], [[row(p, res.loc[d["pair"] == p, "0.5"]) for p in sorted(d["pair"].unique())]])
    r = res["0.5"][res["0.5"].isin(["WIN", "LOSE"])].head(LEAD_EXAM_N)
    if len(r) < LEAD_EXAM_N:
        out.append(f"Экзамен (вход через 0,5 с): {len(r)} из {LEAD_EXAM_N}.")
    else:
        w = int((r == "WIN").sum())
        out.append(f"Экзамен, первые {LEAD_EXAM_N}: {w} WIN / {LEAD_EXAM_N - w} LOSE — " + ("пройден: от 55%" if w >= .55 * LEAD_EXAM_N else "не пройден: меньше 55%"))
    return "\n".join(out)


_lead_db().close()
_LEAD.clear()
_LEAD_GEN = globals().get("_LEAD_GEN", 0) + 1
threading.Thread(target=_lead_loop, args=(_LEAD_GEN,), daemon=True, name="lead-shadow").start()
print("✅ Отставание цены (тень): Pocket Option против Swissquote, print(lead_report())")
