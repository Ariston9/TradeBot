# ==================== РУЧНЫЕ ПАРЫ: СВОИ ПОТОКИ, ПРОГРЕВ, ТИКИ В ПАМЯТИ (18.12.2026) ====================
# Поверх c12 (Pocket Option Feed): c12 больше 64 КБ, поэтому изменения — отдельной ячейкой, как c12c.
# 1) Пары, выбранные вручную (панель / Telegram), получают свои потоки сверх PO_MAX_STREAMS (PO_MANUAL_STREAMS),
#    поток держится за парой PO_MANUAL_HOLD_SEC; автосканер его не забирает.
# 2) Новый поток ручной пары: ждать свежую минуту (до закрытия ближайшей, ≤ PO_MANUAL_FRESH_WAIT с),
#    а не брать через 8 с снимок history(), который отстаёт на 6–9 мин («Нет свежих котировок»).
# 3) po_prewarm(pair): открыть поток в фоне при выборе пары в панели (c16) — к нажатию «Получить сигнал» он свежий.
# 4) Тики в памяти: последние PO_TICK_MEM обновлений цены каждого открытого потока (на Диск не пишутся; фоновый опрос
#    PO.store 10 раз в секунду, как c12b — поток c12c не меняется);
#    po_tick_features(pair, direction, atr_abs) — признаки для журнала сигналов (c10).
import time, threading, collections

PO_MANUAL_STREAMS = 2       # потоки для ручных пар сверх PO_MAX_STREAMS (лимит Pocket Option ~10)
PO_MANUAL_HOLD_SEC = 300    # поток ручной пары держится за ней N секунд после последнего запроса
PO_MANUAL_FRESH_WAIT = 25   # ручной запрос (панель / Telegram) ждёт свежий поток не дольше N секунд, потом —
                            # «поток прогревается, повторите» (без медленного снимка history: панель не зависает)
PO_WARM_MSG = "⏳ Поток пары прогревается — повторите через 20–40 с"
PO_PREWARM = True           # выбор пары в панели сразу открывает ей поток в фоне
PO_TICK_MEM = 600           # сколько последних обновлений цены потока держать в памяти (≈ 2–10 мин)

def _close(self, asset):
    t = self.tasks.pop(asset, None)
    if t is not None and not t.done():
        self.loop.call_soon_threadsafe(t.cancel)
    self.store.pop(asset, None)
    getattr(self, "tbuf", {}).pop(asset, None)                # тики закрытого потока не нужны



def _live_steps(self, asset, t0, marks):
    def mark(name, since):
        marks.append((name, time.time() - since))
        return time.time()

    self.last_use[asset] = time.time()
    _ac = globals().get("_PO_AUTOSCAN")
    auto = bool(_ac is not None and _ac.get())                   # 18.12: запрос автосканера или ручной (панель / Telegram)
    man = getattr(self, "manual", None)
    if man is None:
        man = self.manual = {}
    if not auto:
        man[asset] = time.time()
    bg = bool(getattr(_PO_BG, "on", False))                  # фоновый прогрев: ждёт сколько нужно, без снимка history
    inter = not auto and not bg                              # ручной запрос, пользователь ждёт ответа
    t_end = time.time() + PO_MANUAL_FRESH_WAIT
    if self.fail_until.get(asset, 0) > time.time() and asset not in self.store:
        return None
    task, st = self.tasks.get(asset), self.store.get(asset)
    stale = st is not None and time.time() - st[0] > 180
    if task is None or task.done() or stale:
        busy = False
        with getattr(self, "slock", self.alock):             # пары открывают потоки по очереди, ждут ответа — параллельно
            self._close(asset)
            active = [a for a, t in self.tasks.items() if not t.done()]
            held = {a for a, t_ in man.items() if time.time() - t_ < PO_MANUAL_HOLD_SEC and a != asset}
            if auto:                                         # автосканер: свои 8 потоков, ручные пары не трогает
                pool, limit = [a for a in active if a not in held], PO_MAX_STREAMS
            else:                                            # 18.12: ручная пара — ещё PO_MANUAL_STREAMS сверху
                pool, limit = active, PO_MAX_STREAMS + PO_MANUAL_STREAMS
            if len(pool) >= limit:                           # лимит: закрываем самый давно не нужный поток
                idle = sorted(pool, key=lambda a: self.last_use.get(a, 0))[0]
                if auto and time.time() - self.last_use.get(idle, 0) < 120:
                    busy = True
                else:                                        # ручной запрос важнее: поток автосканера откроется снова
                    self._close(idle)
            if not busy:
                self.tasks[asset] = self._run(self._spawn(asset), 10)
                self.errors.pop(asset, None)
        if busy:
            t = time.time()
            snap = self._snapshot(asset)                     # все потоки заняты: разовый снимок через history()
            mark("снимок history (потоки заняты)", t)
            return snap
        t = time.time()
        full_until = time.time() + (PO_TIMEOUT if st is None else 15)
        wait_until = min(full_until, t_end) if inter else full_until
        while asset not in self.store and asset not in self.errors and time.time() < wait_until:
            time.sleep(0.2)
        mark("первый ответ потока" if asset in self.store else "поток не ответил", t)
        if asset not in self.store:
            if inter and asset not in self.errors and time.time() < full_until:
                raise RuntimeError(PO_WARM_MSG)              # поток ещё открывается — не закрываем, ответ «повторите»
            self.fail_until[asset] = time.time() + 300
            self._close(asset)
    if inter and self.store.get(asset) is None and self.tasks.get(asset) is not None and not self.tasks[asset].done():
        while self.store.get(asset) is None and asset not in self.errors and time.time() < t_end:
            time.sleep(0.2)                                  # поток открывает прогрев — ждём его первый ответ
        if self.store.get(asset) is None and asset not in self.errors:
            raise RuntimeError(PO_WARM_MSG)
    st = self.store.get(asset)
    if st is not None and not self._fresh(st):              # поток отдал старую историю (бывает в первом ответе)
        t = time.time()
        # 18.12: ручной запрос ждёт закрытия ближайшей минуты — тогда в потоке появляется свежая свеча
        # (раньше через 8 с брался снимок history, который отстаёт на 6–9 мин, → «Нет свежих котировок»)
        end = time.time() + 8 if auto else (t_end if inter else time.time() + 130)   # прогрев ждёт до 2 мин
        while time.time() < end and not self._fresh(self.store.get(asset) or st):
            time.sleep(0.2)
        st = self.store.get(asset)
        t = mark("ожидание свежей свечи", t)
        if st is None or not self._fresh(st):
            if inter:
                raise RuntimeError(PO_WARM_MSG)              # 18.12: не снимок history (отстаёт на 6–9 мин и бывает долгим)
            if bg:
                return st
            snap = self._snapshot(asset)                     # свежие свечи через history()
            mark("снимок history (свежей нет)", t)
            return snap
    task = self.tasks.get(asset)
    vt = getattr(self, "vtime", None)
    if vt is None:
        vt = self.vtime = {}
    recheck = asset in self.bad and time.time() - vt.get(asset, 0) >= PO_REVERIFY_SEC
    if st is not None and (self.checked.get(asset) is not task or recheck):
        t = time.time()
        end = time.time() + 6                                # новый поток: ждём второй ответ (первый бывает неверным)
        while self.nupd.get(asset, 0) < 2 and time.time() < end and asset in self.store:
            time.sleep(0.2)
        st = self.store.get(asset) or st
        t = mark("второй ответ" if self.nupd.get(asset, 0) >= 2 else "второй ответ (не дождались)", t)
        self.checked[asset] = task                           # и один раз сверяем цены с history()
        vt[asset] = time.time()
        if asset in self.bad:                                # цены уже расходились: сверка до ответа, как раньше
            snap = self._verify(asset, st)
            mark("сверка с history", t)
            if snap is not None:
                return snap
        else:                                                # 13.12: обычно — в фоне, ответ не ждёт брокера
            threading.Thread(target=self._verify_bg, args=(asset, st), daemon=True, name="po-verify").start()
    return st



_PO_BG = globals().get("_PO_BG") or threading.local()   # флаг потока фонового прогрева
if not getattr(_POFeed._snapshot, "_c12d", False):
    _POFeed._c12d_base_snapshot = _POFeed._snapshot


def _snapshot_c12d(self, asset, archive=True):
    """18.12: ручной запрос по паре, которая прогревается, — без медленного history() (график берёт архив)."""
    _ac = globals().get("_PO_AUTOSCAN")
    if asset in _PO_WARMING and not (_ac is not None and _ac.get()) and not getattr(_PO_BG, "on", False):
        raise RuntimeError(PO_WARM_MSG)
    return _POFeed._c12d_base_snapshot(self, asset, archive)


_snapshot_c12d._c12d = True
_POFeed._snapshot = _snapshot_c12d
_POFeed._close = _close
_POFeed._live_steps = _live_steps
del _close, _live_steps


def _po_tick_mem_poll():
    """10 раз в секунду: новое обновление живого потока → (время, цена) в PO.tbuf[актив]; закрытые потоки — убрать."""
    seen = {}
    while True:
        try:
            store, tb = PO.store, PO.__dict__.setdefault("tbuf", {})
            for a, st in list(store.items()):
                if not st or st[0] == seen.get(a):
                    continue
                seen[a] = st[0]
                try:
                    px = float(st[2].get("close")) if isinstance(st[2], dict) else None
                except Exception:
                    px = None
                if px is None or px != px:
                    continue
                q = tb.get(a)
                if q is None:
                    q = tb[a] = collections.deque(maxlen=PO_TICK_MEM)
                q.append((st[0], px))
            for a in [a for a in tb if a not in store]:
                tb.pop(a, None)
                seen.pop(a, None)
        except Exception:
            pass
        time.sleep(0.1)


if not globals().get("_PO_TICK_MEM_THREAD"):
    _PO_TICK_MEM_THREAD = threading.Thread(target=_po_tick_mem_poll, daemon=True, name="po-tick-mem")
    _PO_TICK_MEM_THREAD.start()


_PO_WARMING = globals().get("_PO_WARMING") or set()


def po_ready(pair):
    """18.12: у пары есть живой поток со свежей последней закрытой минутой."""
    asset = TV_MAP.get(pair, (None,))[0]
    st = PO.store.get(asset) if asset else None
    return bool(st is not None and PO._fresh(st))


def po_prewarm(pair):
    """18.12: открыть поток пары в фоне, не дожидаясь (как ручной запрос: свой поток, ждёт свежую свечу).
    True — поток уже свежий; False — прогрев запущен или идёт."""
    if not PO_PREWARM:
        return po_ready(pair)
    asset = TV_MAP.get(pair, (None,))[0]
    if not asset:
        return False
    if po_ready(pair):
        PO.last_use[asset] = time.time()
        PO.__dict__.setdefault("manual", {})[asset] = time.time()
        return True
    if asset in _PO_WARMING:
        return False
    _PO_WARMING.add(asset)

    def _warm():
        _PO_BG.on = True
        try:
            PO._live(asset)
        except Exception as e:
            print(f"⚠️ прогрев {pair}: {type(e).__name__}: {e}")
        finally:
            _PO_WARMING.discard(asset)

    threading.Thread(target=_warm, daemon=True, name="po-prewarm").start()
    return False


def po_tick_features(pair, direction=None, atr_abs=None):
    """18.12: признаки по тикам в памяти (обновления цены живого потока) на текущий момент.
    tk_sec — сколько секунд тиков есть (до 60); tk_n30 — обновлений за 30 с; tk_ch10 / tk_ch30 — сдвиг цены за 10 / 30 с
    в ATR, по ходу сделки (+ — цена уже идёт в сторону сделки); tk_up30 — доля шагов по ходу сделки за 30 с (0..1)."""
    asset = TV_MAP.get(pair, (None,))[0]
    q = list(getattr(PO, "tbuf", {}).get(asset) or ()) if asset else []
    if len(q) < 2:
        return None
    now = time.time()
    q = [(t, p) for t, p in q if now - t <= 60]
    if len(q) < 2:
        return None
    s = 1 if direction == "BUY" else -1 if direction == "SELL" else 1
    last = q[-1][1]

    def at(sec):
        old = [p for t, p in q if now - t >= sec]
        return old[-1] if old else None

    def ch(sec):
        p0 = at(sec)
        if p0 is None or not atr_abs:
            return None
        return round((last - p0) / atr_abs * s, 3)

    w = [p for t, p in q if now - t <= 30]
    steps = [b - a for a, b in zip(w, w[1:]) if b != a]
    return {"tk_sec": round(min(60.0, now - q[0][0]), 1), "tk_n30": len(w), "tk_ch10": ch(10), "tk_ch30": ch(30),
            "tk_up30": round(sum(1 for x in steps if x * s > 0) / len(steps), 3) if steps else None}


print(f"✅ Ручные пары: +{PO_MANUAL_STREAMS} потока сверх {PO_MAX_STREAMS}, прогрев {'вкл' if PO_PREWARM else 'выкл'}, "
      f"тики в памяти (последние {PO_TICK_MEM} обновлений потока)")
