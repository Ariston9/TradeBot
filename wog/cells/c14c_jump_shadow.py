# ======================================================================
# JUMP_FADE, ТЕНЬ (27.12): вход против резкого хода цены на реальных парах.
# Цена за минуту ушла на 3 ATR и больше от цены начала минуты → через 5 с вход в обратную сторону на 1 минуту.
# Архив Exness, 18 пар, 07:00–21:00 UTC, 1 мин: ноябрь–декабрь 55,2% WIN, сентябрь–октябрь 52,5%, июль–август (экзамен) 57,5% из 4621.
# Здесь то же правило считается по живым ценам Pocket Option. Сигналов в Telegram и панель нет, на WOG, Fable и
# статистику бота не влияет: свой поток и свой журнал jump_shadow.sqlite3 (поток цен пары держится открытым до исхода,
# около минуты). В бой сам не переходит.
#   print(jump_report())     # доля WIN, экзамен на первых 200 сделках
#   JUMP_ON = False          # остановить (можно в любой ячейке)
# Видны только пары с открытым потоком (до PO_MAX_STREAMS), поэтому случаев меньше, чем в архиве.
# ======================================================================
import os, time, math, sqlite3, threading
import pandas as pd

JUMP_ON = True
JUMP_ATR = 3.0              # ход от цены начала минуты, в ATR
JUMP_DELAY_SEC = 5          # вход через столько секунд после хода
JUMP_EXPIRY_MIN = 1
JUMP_HOURS_UTC = (7, 21)    # часы, на которых правило проверено
JUMP_EXAM_N = 200           # экзамен один раз, на первых N сделках с итогом WIN или LOSE
JUMP_DB = os.path.join(os.path.dirname(LOG_FILE), "jump_shadow.sqlite3")
_JUMP_LATE_SEC = 5          # цена входа или выхода взята позже срока больше чем на столько секунд — сделка не считается


class JumpShadow:
    """Правило без привязки к боту: step() получает время и цены, отдаёт завершённые сделки."""

    def __init__(self):
        self.last = {}      # пара → (цена, время)
        self.base = {}      # пара → (минута, цена её начала)
        self.done = {}      # пара → минута, в которую ход уже был: один вход на минуту
        self.wait = []      # ждут входа
        self.live = []      # ждут исхода

    def step(self, now, quotes, atr_of):
        """quotes: {пара: (цена, время обновления)}; atr_of(пара, начало минуты) → ATR или None."""
        out, minute = [], int(now // 60) * 60
        hour = time.gmtime(now).tm_hour
        for pair, (px, ts) in quotes.items():
            old = self.last.get(pair)
            if self.base.get(pair, (None,))[0] != minute:
                # цена начала минуты — последняя до её начала; потока не было — ход этой минуты не измерить
                ok = old is not None and minute - 60 <= old[1]
                self.base[pair] = (minute, old[0] if ok else None)
            self.last[pair] = (px, ts)
            start = self.base[pair][1]
            if (start is None or ts < minute or now - ts > 2 or self.done.get(pair) == minute or px == start
                    or not JUMP_HOURS_UTC[0] <= hour < JUMP_HOURS_UTC[1]):
                continue
            atr = atr_of(pair, minute)
            if atr and abs(px - start) >= JUMP_ATR * atr:
                self.done[pair] = minute
                self.wait.append(dict(pair=pair, jump_ts=now, minute=minute, start=start, jump_px=px, atr=atr, move_atr=(px - start) / atr,
                                      direction="SELL" if px > start else "BUY"))
        for t in [t for t in self.wait if now >= t["jump_ts"] + JUMP_DELAY_SEC]:
            self.wait.remove(t)
            q = quotes.get(t["pair"])
            if q is None or now - t["jump_ts"] - JUMP_DELAY_SEC > _JUMP_LATE_SEC:
                continue                                         # цены нет — входа не было
            t.update(entry_ts=now, entry=q[0])
            self.live.append(t)
        for t in [t for t in self.live if now >= t["entry_ts"] + 60 * JUMP_EXPIRY_MIN]:
            self.live.remove(t)
            q = quotes.get(t["pair"])
            late = now - t["entry_ts"] - 60 * JUMP_EXPIRY_MIN > _JUMP_LATE_SEC
            t["exit"] = None if q is None or late else q[0]
            d = None if t["exit"] is None else t["exit"] - t["entry"]
            t["result"] = "NO_LIVE" if d is None else "DRAW" if abs(d) < 1e-12 else "WIN" if (d > 0) == (t["direction"] == "BUY") else "LOSE"
            out.append(t)
        return out


def _jump_db():
    con = sqlite3.connect(JUMP_DB, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS jumps (id INTEGER PRIMARY KEY, jump_utc TEXT, pair TEXT, direction TEXT, move_atr REAL, atr REAL, "
                "start REAL, jump_px REAL, entry REAL, entry_utc TEXT, exit REAL, result TEXT, payout REAL, rule TEXT)")
    return con


def _jump_rule():
    return f"{JUMP_ATR:g} ATR, {JUMP_DELAY_SEC} с, {JUMP_EXPIRY_MIN} мин"


def _jump_save(t):
    iso = lambda s: pd.Timestamp(s, unit="s", tz="UTC").isoformat()
    pay = (PO.pay[0] or {}).get(PAIR_MAP[t["pair"]][0])           # последние известные выплаты, без запроса к брокеру
    con = _jump_db()
    try:
        with con:
            con.execute("INSERT INTO jumps (jump_utc, pair, direction, move_atr, atr, start, jump_px, entry, entry_utc, exit, result, payout, rule) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (iso(t["jump_ts"]), t["pair"], t["direction"], round(t["move_atr"], 3), t["atr"], t["start"], t["jump_px"], t["entry"],
                         iso(t["entry_ts"]), t["exit"], t["result"], pay, _jump_rule()))
    finally:
        con.close()


def _jump_quotes():
    out = {}
    for p in list(PAIR_MAP):
        if not _is_otc(p):
            px, ts = _po_live_price(p)
            if px is not None:
                out[p] = (px, ts.timestamp())
    return out


def _jump_atr(pair, minute):
    """Средний размах 14 закрытых минут до минуты minute; None — свечей не хватает или есть разрыв."""
    st = PO.store.get(PAIR_MAP[pair][0])
    rows = {}
    for r in (st[1] if st else [])[-20:]:
        try:
            rows[int(float(r.get("time", r.get("timestamp"))))] = float(r["high"]) - float(r["low"])
        except (TypeError, ValueError, KeyError, AttributeError):
            pass
    last = minute - 60 if minute - 60 in rows else minute - 120     # последняя закрытая минута приходит с задержкой
    got = [rows.get(last - 60 * k) for k in range(14)]
    return sum(got) / 14 if None not in got else None


def _jump_loop(gen):
    J, said = JumpShadow(), 0.0
    while globals().get("_JUMP_GEN") == gen:                      # ячейку запустили заново — старый поток выходит
        try:
            if JUMP_ON:
                now = time.time()
                for t in J.step(now, _jump_quotes(), _jump_atr):
                    _jump_save(t)
                for t in J.live:                                  # поток пары не закрывать до исхода
                    a = PAIR_MAP[t["pair"]][0]
                    PO.last_use[a] = max(PO.last_use.get(a, 0), t["entry_ts"] + 60 * JUMP_EXPIRY_MIN + 5)
        except Exception as e:
            if time.time() - said > 600:
                said = time.time()
                print("⚠️ JUMP_FADE (тень):", type(e).__name__, e)
        time.sleep(0.25)


def jump_report():
    """Доля WIN теневых входов против резкого хода. Экзамен — первые JUMP_EXAM_N сделок нынешнего правила."""
    con = _jump_db()
    try:
        d = pd.read_sql("SELECT * FROM jumps WHERE rule = ? ORDER BY entry_utc", con, params=(_jump_rule(),))
    finally:
        con.close()
    w = d[d.result.isin(["WIN", "LOSE"])]
    L = [f"JUMP_FADE, тень: против хода {_jump_rule()}",
         f"Сделок {len(d)}: WIN {(d.result == 'WIN').sum()}, LOSE {(d.result == 'LOSE').sum()}, ничья {(d.result == 'DRAW').sum()}, без цены {(d.result == 'NO_LIVE').sum()}"]
    if not len(w):
        return "\n".join(L + ["Итогов ещё нет."])

    def share(x):
        n, p, z = len(x), (x.result == "WIN").mean(), 1.96
        c, h = p + z * z / 2 / n, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
        return p, (c - h) / (1 + z * z / n), f"{100 * p:.1f}% WIN из {n} (вероятный диапазон {100 * (c - h) / (1 + z * z / n):.0f}–{100 * (c + h) / (1 + z * z / n):.0f}%)"

    ex = w.head(JUMP_EXAM_N)
    p, low, text = share(ex)
    if len(ex) < JUMP_EXAM_N:
        L.append(f"Экзамен: {len(ex)} из {JUMP_EXAM_N}, пока {text}")
    else:
        L.append(f"Экзамен, первые {JUMP_EXAM_N}: {text} — " + ("пройден, выше 50% не случайно" if low > .5 else "не пройден" if p <= .5 else
                 "выше 50%, но ещё может быть случайностью"))
        L.append(f"Все сделки: {share(w)[2]}")
    g = w.groupby("pair").result.agg(lambda x: (x == "WIN").sum()).to_frame("win").join(w.groupby("pair").size().rename("n")).sort_values("n", ascending=False)
    L += [f"  {pair}: {r.win} из {r.n}" for pair, r in g.iterrows()]
    return "\n".join(L)


_JUMP_GEN = globals().get("_JUMP_GEN", 0) + 1
threading.Thread(target=_jump_loop, args=(_JUMP_GEN,), daemon=True, name="jump-shadow").start()
print(f"✅ JUMP_FADE в тени: против хода {_jump_rule()}, реальные пары, print(jump_report())")
