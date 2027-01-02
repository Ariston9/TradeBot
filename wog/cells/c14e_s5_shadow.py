# ======================================================================
# S5_FADE, ТЕНЬ (02.01): M1 и S5 идут в одну сторону → вход против хода на 1 минуту.
# M1: фаза «ход» по закрытым свечам (правило _m1_phase, c10). S5: за 5 последних пятисекундных свечей цена прошла в ту же сторону
# от S5_MOVE обычных ходов. Вход через S5_DELAY_SEC секунд, не чаще раза в минуту на пару.
# Архив Exness, REAL, 07:00–21:00 UTC: сентябрь–декабрь, 10 пар 52,6% WIN из 12,8 тыс. (здесь выбрана граница); проверка на новых данных —
# июль–август 55,1% из 6,6 тыс., 8 других пар, октябрь–декабрь 52,3% из 7,8 тыс. OTC: тиков мало, 51,9% из 77 — не доказано.
# Здесь правило считается по живым ценам Pocket Option. Сигналов нет, сторону и отбор сигналов бота не меняет, свой журнал s5_shadow.sqlite3.
#   print(s5_report())      # WIN / LOSE, экзамен на первых S5_EXAM_N сделках REAL и OTC отдельно
#   S5_ON = False           # остановить (можно в любой ячейке)
# ======================================================================
import os, time, sqlite3, threading
import numpy as np, pandas as pd

S5_ON = True
S5_MOVE = 3.0               # ход S5, в обычных ходах за 5 свечей (среднее тело × √5)
S5_DELAY_SEC = 5
S5_HOURS_UTC = (7, 21)      # REAL: часы, на которых проверено; OTC — всегда
S5_EXAM_N = 800             # экзамен один раз: при 53,5% WIN столько сделок отличают правило от случайности
S5_DB = os.path.join(os.path.dirname(LOG_FILE), "s5_shadow.sqlite3")
_S5_LATE_SEC = 5            # цена входа или выхода взята позже срока больше чем на столько секунд — сделка не считается


def _s5_move(ticks, end):
    """Ход S5 к секунде end (кратна 5), в обычных ходах, со знаком. ticks — [(время мс, цена)] по возрастанию. None — тиков мало."""
    if not ticks:
        return None
    t, x = np.array([k[0] for k in ticks], float) / 1000, np.array([k[1] for k in ticks], float)
    at = end - 5 * np.arange(65, -1, -1)                         # границы 65 свечей S5
    i = np.searchsorted(t, at, "left") - 1                       # последняя цена до границы
    c = np.where((i >= 0) & (at - t[np.maximum(i, 0)] <= 60), x[np.maximum(i, 0)], np.nan)
    a = np.abs(np.diff(c))[:60]
    if np.isfinite(a).sum() < 50 or not np.isfinite(c[[60, 65]]).all():
        return None
    unit = float(np.nanmean(a)) * 5 ** 0.5
    return float(c[65] - c[60]) / unit if unit > 0 else None


def _s5_m1_run(st, minute):
    """Сторона хода M1 (1 / -1) к началу минуты minute по закрытым свечам, 0 — хода нет, None — последней закрытой свечи ещё нет."""
    rows = {}
    for r in ((st[1] or [])[-75:] + ([st[2]] if isinstance(st[2], dict) else [])) if st else []:
        try:
            rows[int(float(r.get("time", r.get("timestamp"))))] = (float(r["open"]), float(r["close"]))
        except (TypeError, ValueError, KeyError, AttributeError):
            pass
    got = [rows.get(minute - 60 * k) for k in range(67, 0, -1)]
    if got[-1] is None:
        return None
    if None in got:
        return 0
    phase, side = _m1_phase(pd.DataFrame(got, columns=["open", "close"]))
    return (1 if side == "BUY" else -1) if phase == "RUN" else 0


class S5Shadow:
    """Правило без привязки к боту: step() получает время и данные, отдаёт завершённые сделки."""

    def __init__(self):
        self.seen, self.runs, self.done, self.wait, self.live = {}, {}, {}, [], []

    def step(self, now, pairs, run_of, ticks_of, price_of):
        out, end, hour = [], int(now // 5) * 5, time.gmtime(now).tm_hour
        minute = end // 60 * 60
        for p in pairs:
            if self.seen.get(p) == end or self.done.get(p) == minute:
                continue
            if not p.endswith(" OTC") and not S5_HOURS_UTC[0] <= hour < S5_HOURS_UTC[1]:
                continue
            if self.runs.get(p, (None,))[0] != minute:
                run = run_of(p, minute)
                if run is None:                                  # закрытая свеча приходит с задержкой — подождём
                    continue
                self.runs[p] = (minute, run)
            self.seen[p] = end
            run = self.runs[p][1]
            z = _s5_move(ticks_of(p), end) if run else None
            if z is not None and run * z >= S5_MOVE:
                self.done[p] = minute
                self.wait.append(dict(pair=p, ts=end, run=run, move=run * z, direction="SELL" if run > 0 else "BUY"))
        for t in [t for t in self.wait if now >= t["ts"] + S5_DELAY_SEC]:
            self.wait.remove(t)
            px = price_of(t["pair"])
            if px is not None and now - t["ts"] - S5_DELAY_SEC <= _S5_LATE_SEC:
                self.live.append(dict(t, entry_ts=now, entry=px))
        for t in [t for t in self.live if now >= t["entry_ts"] + 60]:
            self.live.remove(t)
            px = None if now - t["entry_ts"] - 60 > _S5_LATE_SEC else price_of(t["pair"])
            d = None if px is None else px - t["entry"]
            t["exit"], t["result"] = px, ("NO_LIVE" if d is None else "DRAW" if abs(d) < 1e-12 else
                                          "WIN" if (d > 0) == (t["direction"] == "BUY") else "LOSE")
            out.append(t)
        return out


def _s5_rule():
    return f"S5 от {S5_MOVE:g}, {S5_DELAY_SEC} с, 1 мин"


def _s5_db():
    con = sqlite3.connect(S5_DB, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS s5 (id INTEGER PRIMARY KEY, utc TEXT, pair TEXT, direction TEXT, move REAL, entry REAL, "
                "entry_utc TEXT, exit REAL, result TEXT, rule TEXT)")
    return con


def _s5_save(t):
    iso, con = lambda s: pd.Timestamp(s, unit="s", tz="UTC").isoformat(), _s5_db()
    try:
        with con:
            con.execute("INSERT INTO s5 (utc, pair, direction, move, entry, entry_utc, exit, result, rule) VALUES (?,?,?,?,?,?,?,?,?)",
                        (iso(t["ts"]), t["pair"], t["direction"], round(t["move"], 2), t["entry"], iso(t["entry_ts"]), t["exit"], t["result"], _s5_rule()))
    finally:
        con.close()


def _s5_loop(gen):
    J, said = S5Shadow(), 0.0
    asset, price = lambda p: PAIR_MAP[p][0], lambda p: _po_live_price(p)[0]
    while globals().get("_S5_GEN") == gen:                       # ячейку запустили заново — старый поток выходит
        try:
            if S5_ON:
                pairs = [p for p in list(PAIR_MAP) if price(p) is not None and not _po_frozen(asset(p))]
                for t in J.step(time.time(), pairs, lambda p, m: _s5_m1_run(PO.store.get(asset(p)), m),
                                lambda p: list(_PO_TICK_LAST.get(asset(p)) or ()), price):
                    _s5_save(t)
                for t in J.live:                                 # поток пары не закрывать до исхода
                    PO.last_use[asset(t["pair"])] = max(PO.last_use.get(asset(t["pair"]), 0), t["entry_ts"] + 65)
        except Exception as e:
            if time.time() - said > 600:
                said = time.time()
                print("⚠️ S5_FADE (тень):", type(e).__name__, e)
        time.sleep(0.25)


def s5_report():
    """print(s5_report()) — теневые входы против хода M1 + S5: WIN / LOSE и экзамен, REAL и OTC отдельно."""
    con = _s5_db()
    try:
        d = pd.read_sql("SELECT * FROM s5 WHERE rule = ? ORDER BY entry_utc", con, params=(_s5_rule(),))
    finally:
        con.close()
    head = f"S5_FADE, тень: вход против хода, когда M1 и S5 идут в одну сторону ({_s5_rule()})"
    d = d[d["result"].isin(["WIN", "LOSE"])]
    if d.empty:
        return head + "\nСделок с итогом ещё нет."

    def row(name, g):
        w, n = int((g["result"] == "WIN").sum()), len(g)
        lo, hi = _ci(w, n)
        return [name, f"{w} / {n - w}", f"{w / n * 100:.1f}%", f"{lo:.0f}–{hi:.0f}%"], lo, hi

    out, otc = [head], d["pair"].str.endswith(" OTC")
    for mkt, g in (("REAL", d[~otc]), ("OTC", d[otc])):
        if g.empty:
            continue
        ex, lo, hi = row("Экзамен", g.head(S5_EXAM_N))
        pairs = [row(p, x)[0] for p, x in sorted(g.groupby("pair"), key=lambda k: -len(k[1]))]
        out += ["", mkt] + _text_table(["Сделки", "WIN / LOSE", "WIN %", "95%"], [[ex, row("Все", g)[0]], pairs])
        out.append(f"Экзамен: {len(g)} из {S5_EXAM_N}, вывод рано делать." if len(g) < S5_EXAM_N else
                   "Экзамен пройден: выше 50% не случайно." if lo > 50 else "Экзамен не пройден.")
    return "\n".join(out)


_S5_GEN = globals().get("_S5_GEN", 0) + 1
threading.Thread(target=_s5_loop, args=(_S5_GEN,), daemon=True, name="s5-shadow").start()
print(f"✅ S5_FADE в тени: против хода M1 + S5 ({_s5_rule()}), REAL и OTC, print(s5_report())")
