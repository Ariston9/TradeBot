# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 12) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# POCKET OPTION FEED v7 — реальные пары + OTC, котировки Pocket Option, обновление SSID из Telegram
# Вставить ОТДЕЛЬНОЙ ЯЧЕЙКОЙ последней перед «СТАБИЛЬНЫЙ ЗАПУСК ДЛЯ COLAB»
# (после v7, v7.2, v8, v9.1, v10). Нужен секрет Colab PO_SSID = строка 42["auth",{...}].
#
# • Источник ВСЕХ котировок (анализ, оценка сделок, обучение, тест сетапов) — Pocket Option.
# • OTC-пары добавляются как отдельные пары «EUR/USD OTC»: в логе и статистике не смешиваются с реальными.
# • Telegram: два раздела — «Реальный рынок» и «OTC», на кнопках выплата.
# • SSID: бот сам сообщает в Telegram, если данные пропали; новый SSID — командой /ssid, без перезапуска.
#   Статус в Telegram: /po. Обе команды работают только для PO_ADMIN_IDS.
# • Ограничения Pocket Option: ~5,5 ч истории и ~10 потоков. Поэтому живой поток M1 только у
#   анализируемых пар (топ по выплате), M5/M15 строятся из M1, архив по всем парам копится на Диске.
# ======================================================================
import asyncio, threading, time, os, re, inspect, warnings, json, hashlib, contextvars, collections
import pandas as pd
from google.colab import userdata
from BinaryOptionsToolsV2.pocketoption import PocketOptionAsync
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, WebAppInfo

# ---------------------------- НАСТРОЙКИ -------------------------------
PO_REAL          = True     # анализировать реальные пары из вашего списка
PO_OTC           = "ALL"   # "ALL" — все валютные OTC-пары брокера, "SAME" — OTC-версии ваших пар, "OFF" — без OTC
PO_OTC_EXCLUDE   = {"SYPUSD_otc", "XAGUSD_otc", "XNGUSD_otc", "XPDUSD_otc", "XPTUSD_otc"}   # OTC-активы, которых нет в аккаунте
PO_MIN_PAYOUT    = 70       # пары с выплатой ниже, %, не анализируются. Безубыточность = 100 / (100 + выплата)
PO_MAX_STREAMS   = 8        # пар у автосканера (живых потоков); лимит Pocket Option ~10. Ручной выбор пары не ограничен
PO_ARCHIVE_EVERY = 30       # сбор архива по всем парам раз в N минут (история PO ~5,5 ч, так что без потерь)
PO_ARCHIVE_ROWS  = 100000   # предел архива на пару: ~70 суток M1, ~5,5 МБ; старые свечи удаляются
PO_TIMEOUT       = 60       # сколько ждать первый ответ Pocket Option, сек
PO_REVERIFY_SEC  = 300      # пара с расхождением потока и history сверяется не чаще раза в N секунд (13.12)
PO_PAYOUT_TTL    = 30       # как часто обновлять выплаты, сек
PO_ADMIN_IDS     = {SIGNAL_CHAT_ID}   # кому можно /ssid и /po и кому приходят уведомления о связи
PO_ALERT_AFTER   = 6        # уведомить, если данных от Pocket Option нет N минут
PO_ALERT_REPEAT  = 3        # повторять уведомление раз в N часов, пока связь не восстановится
PO_STEP_ATR      = 4        # «ступенька»: разрыв между закрытием свечи и открытием следующей больше N средних диапазонов
PO_STEP_BLOCK_MIN = 0       # после ступеньки сигналов по паре нет N минут (данные сшиты приблизительно)
PO_LIVE_MAX_AGE  = 10       # живая цена из потока считается текущей, если ей не больше N секунд
PO_S5_ENTRY      = False     # вход по S5: сигнал выдаётся в момент точки входа на 5-секундных свечах
PO_S5_PULLBACK_ATR = 0.2    # нужный откат против сигнала от закрытия сигнальной свечи, в долях ATR M1
PO_S5_CONFIRM    = True     # True — после отката ждать S5-свечу в сторону сигнала; False — вход сразу на откате
PO_S5_WAIT_SEC   = 10        # сколько секунд ждать точку входа; не дождались — сигнал по текущей цене в конце ожидания

if "_PO_REAL_PAIRS" not in globals() or not any(str(p).endswith(" OTC") for p in EVERY_CANDLE_PAIRS):
    _PO_REAL_PAIRS = [p for p in EVERY_CANDLE_PAIRS if not p.endswith(" OTC")]   # ваш список реальных пар (из ячейки v7.2)
_PO_DIR = os.path.dirname(LOG_FILE)                      # папка TradeBot_logs/PO (из ячейки настроек)
os.makedirs(os.path.join(_PO_DIR, "candles"), exist_ok=True)
TV_DELAY = 0.0

_PO_FEED_VERSION = 15   # 15: потоки пар открываются параллельно (13.12); 14: исправление времени свечей (сдвиг сервера +2 ч)
_PO_SSID_FILE = os.path.join(_PO_DIR, ".po_ssid.json")    # SSID из /ssid (переживает перезапуск Colab)


def _po_secret():
    try:
        return userdata.get("PO_SSID") or ""
    except Exception:
        return ""


def _po_hash(s):
    return hashlib.sha256((s or "").encode()).hexdigest()


def _po_current_ssid():
    """SSID из /ssid, если секрет PO_SSID с тех пор не меняли; иначе — секрет Colab."""
    secret = _po_secret()
    try:
        saved = json.load(open(_PO_SSID_FILE, encoding="utf-8"))
        if saved.get("ssid") and saved.get("secret_hash") == _po_hash(secret):
            return saved["ssid"], "команда /ssid"
    except Exception:
        pass
    return secret, "секрет PO_SSID"


def _po_save_ssid(ssid):
    with open(_PO_SSID_FILE, "w", encoding="utf-8") as f:
        json.dump({"ssid": ssid, "secret_hash": _po_hash(_po_secret()), "saved_at": time.time()}, f)
_PO_CRYPTO = {"BTC", "ETH", "LTC", "XRP", "BCH", "DOG", "TON", "LNK", "SOL", "ADA", "DOT", "BNB", "TRX", "AVA", "MAT", "SHI"}


def _is_otc(pair):
    return str(pair).endswith(" OTC")


# ---- время свечей: источник со временем сервера (метки «из будущего» на целые часы) приводится к UTC ----
if "_PO_TIME_SHIFT" not in globals():
    _PO_TIME_SHIFT = {"history": None, "stream": None}     # секунды, которые надо вычесть; None — ещё не измерено


def _po_rows_time(r):
    return pd.to_numeric(r.get("time", r.get("timestamp")), errors="coerce")


def _po_measure_shift(rows, forming=None):
    """Сдвиг в секундах (кратный часу), если метки свечей «из будущего»; 0 — если время верное; None — не понять."""
    ts = [_po_rows_time(r) for r in list(rows or []) + ([forming] if isinstance(forming, dict) else []) if isinstance(r, dict)]
    ts = [float(t) for t in ts if t == t]
    if not ts:
        return None
    ahead = max(ts) - time.time()
    if ahead > 1800:                                        # больше получаса «в будущем» — время сервера
        return int(round(ahead / 3600.0)) * 3600
    if ahead > -600:                                        # последняя свеча свежая и не из будущего — время верное
        return 0
    return None                                             # старые данные (рынок закрыт) — сдвиг не определить


def _po_shift_rows(rows, sec):
    if not sec:
        return rows
    out = []
    for r in rows or []:
        if isinstance(r, dict):
            r = dict(r)
            for k in ("time", "timestamp"):
                if k in r and r[k] is not None:
                    r[k] = float(pd.to_numeric(r[k], errors="coerce")) - sec
        out.append(r)
    return out


def _po_fix(source, rows, forming=None):
    m = _po_measure_shift(rows, forming)
    if m is not None and m != _PO_TIME_SHIFT.get(source):
        if _PO_TIME_SHIFT.get(source) is not None or m:
            print(f"🕒 Pocket Option: время источника «{source}» — сдвиг {m / 3600:+.0f} ч, исправляю")
        _PO_TIME_SHIFT[source] = m
    sec = _PO_TIME_SHIFT.get(source) or 0
    return _po_shift_rows(rows, sec), (_po_shift_rows([forming], sec)[0] if isinstance(forming, dict) else forming)


def _po_frame(rows, period=60):
    """Свечи Pocket Option (поток: time, история: timestamp, цены строкой) → только закрытые, индекс UTC."""
    rows = [r for r in (rows or []) if isinstance(r, dict)]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    tcol = "time" if "time" in df.columns else "timestamp"
    t = pd.to_numeric(df[tcol], errors="coerce")
    df = df[(t + period) <= time.time()].copy()                  # свеча закрыта по времени
    if df.empty:
        return None
    df["datetime"] = pd.to_datetime(pd.to_numeric(df[tcol], errors="coerce"), unit="s")
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["volume"] = 0.0
    df = df.dropna(subset=["datetime", "close"]).drop_duplicates("datetime", keep="last").sort_values("datetime")
    return df.set_index("datetime")[["open", "high", "low", "close", "volume"]]


class _POFeed:
    """Подключение к Pocket Option в отдельном потоке. Интерфейс get_hist как у tvdatafeed."""
    _PERIOD = {Interval.in_1_minute: 60, Interval.in_5_minute: 300, Interval.in_15_minute: 900}

    def __init__(self):
        self._ver = _PO_FEED_VERSION
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="po-feed").start()
        self.client, self.store, self.tasks, self.errors = None, {}, {}, {}
        self.last_use, self.fail_until, self.pay = {}, {}, ({}, 0.0)
        self.arch, self.saved, self.alock, self.snap = {}, {}, threading.Lock(), {}
        self.slock = threading.Lock()                            # 13.12: выбор/открытие потока — по одному (лимит потоков)
        self.checked, self.bad = {}, set()                     # сверка нового потока с history()
        self.frows = {}                                          # сколько свечей в файле архива
        self.nupd, self.first = {}, {}                           # номер ответа потока; первый ответ — для сверки
        self.step_at, self.step_logged = {}, set()               # последняя «ступенька» цены по активу
        self.collect = {"last": None, "ok": {}, "err": {}, "cycle_ok": None}
        self.ssid, self.ssid_src = _po_current_ssid()
        self.state, self.fails, self.last_ok, self.ssid_at = "подключение...", 0, None, time.time()
        try:
            self._run(self._connect(self.ssid), PO_TIMEOUT + 30)
            data = self._run(self._call("payouts"), 30) or {}
            if not data:
                raise RuntimeError("SSID не принят: нет списка активов (истёк или неверный)")
            self.state, self.last_ok, self.pay = "ok", time.time(), (data, time.time())
        except Exception as e:                                   # бот всё равно запустится и попросит /ssid
            self.state = f"нет подключения: {type(e).__name__}: {str(e)[:120]}"
            print(f"⚠️ Pocket Option: {self.state}. Пришлите новый SSID боту командой /ssid")
        threading.Thread(target=self._collector, daemon=True, name="po-archive").start()

    def _run(self, coro, timeout=PO_TIMEOUT):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _call(self, name, *args):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            r = getattr(self.client, name)(*args)
            return await r if inspect.isawaitable(r) else r

    async def _connect(self, ssid):
        c = PocketOptionAsync(ssid=ssid)
        if hasattr(c, "__aenter__"):
            c = (await c.__aenter__()) or c
        if hasattr(c, "wait_for_assets"):
            try:
                r = c.wait_for_assets()
                await asyncio.wait_for(r, 60) if inspect.isawaitable(r) else None
            except Exception:
                pass
        self.client = c

    def reconnect(self, ssid):
        """Переподключение с новым SSID без перезапуска. Если не вышло — остаётся старое подключение."""
        old = self.client
        self._run(self._connect(ssid), PO_TIMEOUT + 30)
        try:
            data = self._run(self._call("payouts"), 30) or {}
        except Exception:
            data = {}
        if not data:
            self.client = old
            raise RuntimeError("Pocket Option не принял SSID (нет списка активов)")
        for a in list(self.tasks):                               # потоки старого подключения закрываем
            self._close(a)
        self.store.clear(); self.errors.clear(); self.fail_until.clear()
        self.pay = (data, time.time())
        self.ssid, self.ssid_src, self.ssid_at = ssid, "команда /ssid", time.time()
        self.state, self.fails, self.last_ok = "ok", 0, time.time()
        if old is not None and old is not self.client and hasattr(old, "__aexit__"):
            try:
                self._run(old.__aexit__(None, None, None), 10)
            except Exception:
                pass
        return data

    def health(self):
        """Есть ли живые данные от Pocket Option (проверка раз в 2 минуты)."""
        ok = self.client is not None
        if ok:
            try:
                ok = bool(self._run(self._call("payouts"), 20))
            except Exception:
                ok = False
        if ok and hasattr(self.client, "is_connected"):
            try:
                ok = self._run(self._call("is_connected"), 10) is not False
            except Exception:
                pass
        used = [st for a, st in list(self.store.items()) if time.time() - self.last_use.get(a, 0) < 300]
        if ok and used:                                          # нужные боту потоки должны обновляться
            ok = any(time.time() - st[0] < 300 for st in used)
        if ok and self.collect.get("cycle_ok") == 0:             # последний сбор архива не дал ни одной пары
            ok = False
        if ok:
            self.fails, self.last_ok, self.state = 0, time.time(), "ok"
        else:
            self.fails += 1
            if self.state == "ok":
                self.state = "нет данных"
        return ok

    # ---- выплаты ----
    def payouts(self):
        data, ts = self.pay
        if time.time() - ts > PO_PAYOUT_TTL:
            try:
                data = self._run(self._call("payouts"), 20) or {}
                self.pay = (data, time.time())
            except Exception:
                pass
        return data

    def payout(self, pair):
        data = self.payouts()
        if not data:
            return -1.0                                          # выплаты неизвестны — не блокируем
        v = data.get(TV_MAP[pair][0]) if pair in TV_MAP else None
        return float(v) if v is not None else None

    # ---- архив свечей M1 на Диске ----
    def _arch_path(self, asset):
        return os.path.join(_PO_DIR, "candles", f"{asset}_60.csv")

    def _arch_get(self, asset):
        with self.alock:
            if asset not in self.arch:
                p = self._arch_path(asset)
                try:
                    df = pd.read_csv(p, index_col="datetime", parse_dates=["datetime"]) if os.path.exists(p) else None
                    if df is not None and len(df) > PO_ARCHIVE_ROWS:
                        df = df.tail(PO_ARCHIVE_ROWS)
                        df.to_csv(p, index_label="datetime")            # обрезаем файл до предела
                except Exception:
                    df = None
                self.arch[asset] = df
                self.frows[asset] = 0 if df is None else len(df)
            return self.arch[asset]

    def _archive(self, asset, rows):
        df = _po_frame(rows)
        if df is None:
            return 0
        old = self._arch_get(asset)
        with self.alock:
            new = df if old is None or old.empty else df[df.index > old.index.max()]
            if new.empty:
                return 0
            p = self._arch_path(asset)
            new.to_csv(p, mode="a", header=not os.path.exists(p), index_label="datetime")
            self.arch[asset] = (new if old is None else pd.concat([old, new])).tail(PO_ARCHIVE_ROWS)
            self.frows[asset] = self.frows.get(asset, 0) + len(new)
            if self.frows[asset] > PO_ARCHIVE_ROWS * 1.1:           # раз в ~7 суток переписываем файл без старых свечей
                self.arch[asset].to_csv(p, index_label="datetime")
                self.frows[asset] = len(self.arch[asset])
            return len(new)

    async def _history(self, asset):
        name = "history" if hasattr(self.client, "history") else "candles"
        return _po_fix("history", list(await self._call(name, asset, 60) or []))[0]

    def refresh_archive(self, asset):
        rows = self._run(self._history(asset), 120)
        if asset in getattr(self, "hist_wrong", ()):             # 13.12: history этой пары сдвинута — в архив не пишем
            return 0
        return self._archive(asset, rows)

    def _collector(self):
        """Фон: раз в PO_ARCHIVE_EVERY минут пополняет архив по всем парам бота через history()."""
        time.sleep(10)
        while True:
            n_ok = 0
            for pair in list(EVERY_CANDLE_PAIRS):
                if pair not in TV_MAP:
                    continue
                asset = TV_MAP[pair][0]
                try:
                    self.collect["ok"][asset] = (time.time(), self.refresh_archive(asset))
                    self.collect["err"].pop(asset, None)
                    n_ok += 1
                except Exception as e:
                    self.collect["err"][asset] = f"{type(e).__name__}: {str(e)[:100]}"
                time.sleep(1)
            self.collect["last"], self.collect["cycle_ok"] = time.time(), n_ok
            time.sleep(PO_ARCHIVE_EVERY * 60)

    # ---- живой поток M1 одной пары ----
    async def _stream(self, asset):
        while True:
            try:
                n = 0
                async for closed, forming in self.client.get_candles_live(asset, period=60, hours=6, max_rows=400):
                    if not closed:                               # история ещё не пришла — ждём следующий ответ
                        continue
                    closed, forming = _po_fix("stream", list(closed), forming)   # время сервера → UTC
                    n += 1
                    self.store[asset] = (time.time(), list(closed), forming)
                    self.nupd[asset] = n
                    self.errors.pop(asset, None)
                    if n == 1:                                   # первый ответ бывает с неверными ценами:
                        self.first[asset] = (list(closed), forming)   # не архивируем, сверим со вторым
                        continue
                    if n == 2:
                        self._log_first(asset, closed, forming)
                    if closed[-1].get("time") != self.saved.get(asset):
                        self.saved[asset] = closed[-1].get("time")
                        self._archive(asset, closed)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.errors[asset] = f"{type(e).__name__}: {e}"
            await asyncio.sleep(5)                               # поток оборвался — переподключаемся

    async def _spawn(self, asset):
        return asyncio.ensure_future(self._stream(asset))

    def _close(self, asset):
        t = self.tasks.pop(asset, None)
        if t is not None and not t.done():
            self.loop.call_soon_threadsafe(t.cancel)
        self.store.pop(asset, None)

    def _live(self, asset):
        t0, marks = time.time(), []                              # 13.12: сколько занял каждый шаг открытия потока
        try:
            return self._live_steps(asset, t0, marks)
        finally:
            if marks:
                total = time.time() - t0
                log = getattr(self, "open_log", None)
                if log is None:
                    log = self.open_log = collections.deque(maxlen=300)
                log.append((time.time(), asset, total, list(marks)))
                if total > globals().get("FETCH_SLOW_SEC", 5):
                    print(f"⏱ поток {asset}: {total:.1f} с — " + ", ".join(f"{k} {v:.1f} с" for k, v in marks))

    def _live_steps(self, asset, t0, marks):
        def mark(name, since):
            marks.append((name, time.time() - since))
            return time.time()

        self.last_use[asset] = time.time()
        if self.fail_until.get(asset, 0) > time.time() and asset not in self.store:
            return None
        task, st = self.tasks.get(asset), self.store.get(asset)
        stale = st is not None and time.time() - st[0] > 180
        if task is None or task.done() or stale:
            busy = False
            with getattr(self, "slock", self.alock):             # пары открывают потоки по очереди, ждут ответа — параллельно
                self._close(asset)
                active = [a for a, t in self.tasks.items() if not t.done()]
                if len(active) >= PO_MAX_STREAMS:                # лимит: закрываем самый давно не нужный поток
                    idle = sorted(active, key=lambda a: self.last_use.get(a, 0))[0]
                    if time.time() - self.last_use.get(idle, 0) < 120:
                        busy = True
                    else:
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
            wait_until = time.time() + (PO_TIMEOUT if st is None else 15)
            while asset not in self.store and asset not in self.errors and time.time() < wait_until:
                time.sleep(0.2)
            mark("первый ответ потока" if asset in self.store else "поток не ответил", t)
            if asset not in self.store:
                self.fail_until[asset] = time.time() + 300
                self._close(asset)
        st = self.store.get(asset)
        if st is not None and not self._fresh(st):              # поток отдал старую историю (бывает в первом ответе)
            t = time.time()
            end = time.time() + 8
            while time.time() < end and not self._fresh(self.store.get(asset) or st):
                time.sleep(0.2)
            st = self.store.get(asset)
            t = mark("ожидание свежей свечи", t)
            if st is None or not self._fresh(st):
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

    def _verify_bg(self, asset, st):
        """Сверка нового потока с history() в фоне. За 05–13.12 она 792 раза из 799 оставила поток
        (ошибалась history) и 7 раз взяла history. Если расхождение найдено — пара помечается,
        и следующие запросы по ней сверяются до ответа."""
        try:
            if self._verify(asset, st) is not None:
                print(f"⚠️ {asset}: цены нового потока расходятся с history — следующие запросы по паре возьмут history")
        except Exception:
            pass

    def _log_first(self, asset, closed, forming):
        """Пишет в po_price_check.log, если первый ответ потока разошёлся со вторым больше чем на 3 ATR."""
        try:
            f_closed, f_forming = self.first.pop(asset, ([], None))
            cl = lambda rows: {int(pd.to_numeric(r.get("time", r.get("timestamp")))): float(r["close"])
                               for r in rows if isinstance(r, dict) and r.get("close") is not None}
            a, b = cl(f_closed), cl(closed)
            common = sorted(set(a) & set(b))[-5:]
            rng = [float(r["high"]) - float(r["low"]) for r in closed[-30:] if isinstance(r, dict) and "high" in r]
            atr = sum(rng) / len(rng) if rng else 0.0
            diff = max((abs(a[t] - b[t]) for t in common), default=0.0)
            if atr > 0 and diff > 3 * atr:
                hm = lambda t: time.strftime("%H:%M", time.gmtime(t))
                with open(os.path.join(_PO_DIR, "po_price_check.log"), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "asset": asset,
                                         "case": "first_vs_second", "atr": atr, "diff": diff,
                                         "first": {hm(t): a[t] for t in common}, "second": {hm(t): b[t] for t in common},
                                         "first_last": [hm(max(a)), a[max(a)]] if a else None,
                                         "first_forming": f_forming, "second_forming": forming},
                                        ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass

    def _verify(self, asset, st):
        """Сравнивает последние закрытия потока и history(). Если они расходятся больше 3 ATR,
        берёт тот источник, чьё закрытие ближе к текущей цене, и пишет случай в po_price_check.log."""
        try:
            snap = self._snapshot(asset, archive=False)
        except Exception:
            return None
        cl = lambda rows: {int(pd.to_numeric(r.get("time", r.get("timestamp")))): float(r["close"])
                           for r in rows if isinstance(r, dict) and r.get("close") is not None
                           and pd.to_numeric(r.get("time", r.get("timestamp"))) + 60 <= time.time()}
        s_rows = list(st[1] or []) + ([st[2]] if isinstance(st[2], dict) else [])
        a, b = cl(s_rows), cl(snap[1])
        common = sorted(set(a) & set(b))[-5:]
        rng = [float(r["high"]) - float(r["low"]) for r in snap[1][-30:] if isinstance(r, dict) and "high" in r]
        atr = sum(rng) / len(rng) if rng else 0.0
        hw = getattr(self, "hist_wrong", None)
        if hw is None:
            hw = self.hist_wrong = set()
        if not common or atr <= 0:
            self.bad.discard(asset)
            hw.discard(asset)
            return None
        diff = max(abs(a[t] - b[t]) for t in common)
        if diff <= 3 * atr:
            self.bad.discard(asset)
            hw.discard(asset)
            return None
        self.bad.add(asset)
        f = st[2] if isinstance(st[2], dict) else None
        now_px = float(f["close"]) if f and f.get("close") is not None else None
        use_hist = now_px is not None and abs(b[common[-1]] - now_px) < abs(a[common[-1]] - now_px)
        (hw.discard if use_hist else hw.add)(asset)              # 13.12: неверная history не пишется в архив
        try:
            with open(os.path.join(_PO_DIR, "po_price_check.log"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "asset": asset,
                                     "atr": atr, "diff": diff, "now": now_px, "used": "history" if use_hist else "stream",
                                     "stream": {time.strftime("%H:%M", time.gmtime(t)): a[t] for t in common},
                                     "history": {time.strftime("%H:%M", time.gmtime(t)): b[t] for t in common}},
                                    ensure_ascii=False) + "\n")
        except Exception:
            pass
        return snap if use_hist else None

    def _stitch(self, asset, df):
        """История, которую Pocket Option отдаёт при открытии потока, бывает сдвинута по уровню,
        а живые тики верные (сверено с графиком 29.11, CAD/CHF OTC). Ищем ступеньки — разрыв между
        закрытием свечи и открытием следующей больше PO_STEP_ATR средних диапазонов — и подтягиваем
        всё, что до ступеньки, к уровню после неё. Ступенька перед формирующейся свечой тоже ловится."""
        if df is None or len(df) < 10:
            return df
        rng = (df["high"] - df["low"]).rolling(30, min_periods=5).median()
        gap = df["open"] - df["close"].shift()
        cons = df.index.to_series().diff() == pd.Timedelta(minutes=1)
        step = cons & (gap.abs() > PO_STEP_ATR * rng) & (rng > 0)
        st = self.store.get(asset)
        f = st[2] if st and isinstance(st[2], dict) else None
        end_gap, end_t = 0.0, None
        try:                                                     # закрытая свеча ↔ открытие формирующейся
            ft = pd.to_datetime(pd.to_numeric(f.get("time", f.get("timestamp"))), unit="s") if f else None
            if ft is not None and ft - df.index[-1] == pd.Timedelta(minutes=1) and rng.iloc[-1] > 0:
                g0 = float(f["open"]) - float(df["close"].iloc[-1])
                if abs(g0) > PO_STEP_ATR * rng.iloc[-1]:
                    end_gap, end_t = g0, ft
        except Exception:
            pass
        if not step.any() and end_t is None:
            return df
        seg = (~cons).cumsum()
        g = gap.where(step, 0.0)
        shift = g[::-1].groupby(seg[::-1]).cumsum()[::-1] - g    # сумма ступенек ПОСЛЕ свечи в её куске
        if end_t is not None:
            shift = shift + end_gap * (seg == seg.iloc[-1])
        df = df.copy()
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] + shift
        found = [(t, float(gap[t]), float(rng[t])) for t in df.index[step]]
        if end_t is not None:
            found.append((end_t, end_gap, float(rng.iloc[-1])))
        newest = max(t for t, _, _ in found)
        if newest > self.step_at.get(asset, pd.Timestamp(0)):
            self.step_at[asset] = newest
        fresh = pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(minutes=30)
        for t, gp, r in found:
            if t >= fresh and (asset, t) not in self.step_logged:
                self.step_logged.add((asset, t))
                try:
                    with open(os.path.join(_PO_DIR, "po_price_check.log"), "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "asset": asset,
                                             "case": "step", "at": t.strftime("%H:%M"), "gap": gp, "atr": r,
                                             "where": "forming" if t == end_t else "history"}, ensure_ascii=False) + "\n")
                except Exception:
                    pass
        return df

    @staticmethod
    def _fresh(st):
        """Есть ли в данных последняя закрытая минута (с запасом 3 с после смены минуты)."""
        rows = list(st[1] or []) + ([st[2]] if isinstance(st[2], dict) else [])
        ts = [pd.to_numeric(r.get("time", r.get("timestamp")), errors="coerce") for r in rows if isinstance(r, dict)]
        ts = [t for t in ts if t == t and t + 60 <= time.time()]
        if not ts:
            return False
        now = time.time()
        need = (now // 60) * 60 - 60 - (60 if now % 60 < 3 else 0)
        return max(ts) >= need

    def _snapshot(self, asset, archive=True):
        """Свечи без живого потока (когда все потоки заняты): history(), кэш до конца текущей минуты.
        archive=False — для сверки: её history ещё не проверена и в архив не пишется."""
        ts, rows = self.snap.get(asset, (0, None))
        if rows is None or int(ts // 60) != int(time.time() // 60):
            rows = self._run(self._history(asset), 120)
            if archive and asset not in getattr(self, "hist_wrong", ()):
                self._archive(asset, rows)
            ts = time.time()
            self.snap[asset] = (ts, rows)
        return (ts, rows, None)

    # ---- то, что вызывает бот (как tvdatafeed.get_hist) ----
    def get_hist(self, symbol, exchange=None, interval=None, n_bars=300, **kw):
        period = self._PERIOD.get(interval, 60)
        asset, live = symbol, None
        if n_bars <= 200:                                        # анализ пары — нужен свежий поток
            st = self._live(asset)
            if st is None:
                raise RuntimeError(self.errors.get(asset, f"Pocket Option не отдал свечи {asset} (рынок закрыт или актив недоступен)"))
            live = _po_frame(st[1] + ([st[2]] if isinstance(st[2], dict) else []))
        elif asset in self.store:                                # оценка сделок / обучение: поток, если он есть
            st = self.store[asset]
            live = _po_frame(st[1] + ([st[2]] if isinstance(st[2], dict) else []))
        else:                                                    # иначе освежаем архив через history()
            arch = self._arch_get(asset)
            if arch is None or arch.empty or (pd.Timestamp.now(tz="UTC").tz_localize(None) - arch.index.max()).total_seconds() > 150:
                try:
                    self.refresh_archive(asset)
                except Exception:
                    pass
        arch = self._arch_get(asset)
        if arch is not None and not arch.empty:
            df = arch if live is None else pd.concat([arch[arch.index < live.index.min()], live])
        else:
            df = live
        if df is None or df.empty:
            return None
        if live is not None and n_bars <= 300:                   # анализ: сшиваем ступеньки цены (M15 запрашивается по 240)
            df = self._stitch(asset, df.tail(n_bars * max(1, period // 60) + 40))
        if period > 60:                                          # M5/M15 из M1
            df = df.resample(f"{period // 60}min", label="left", closed="left").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        return df.tail(n_bars)


_old_po = globals().get("PO")
if getattr(_old_po, "_ver", 0) != _PO_FEED_VERSION:              # новая версия кода — новое подключение
    if hasattr(_old_po, "loop"):
        _old_po.loop.call_soon_threadsafe(_old_po.loop.stop)
    PO = _POFeed()
else:
    PO.__class__ = _POFeed                                       # та же версия: новый код методов без переподключения
tv = PO                                                          # все функции бота теперь читают Pocket Option

# ---------------------- список пар: реальные + OTC --------------------
_PO_LOOKALIKE = str.maketrans("АВСЕНКМОРТХУ", "ABCEHKMOPTXY")   # кириллица, похожая на латиницу


def _po_check_real_pairs():
    """Пара из списка, которой нет в TV_MAP, добавляется сама; кириллица в названии исправляется."""
    fixed = []
    for p in _PO_REAL_PAIRS:
        q = str(p).strip().upper().translate(_PO_LOOKALIKE).replace(" ", "")
        if q != p and p not in TV_MAP:
            print(f"⚠️ Пара {p!r} написана с ошибкой (кириллица или пробелы), исправлено на {q!r}")
        p = q if p not in TV_MAP else p
        if p not in TV_MAP:
            if not re.fullmatch(r"[A-Z]{3}/[A-Z]{3}", p):
                print(f"⚠️ Пара {p!r} пропущена: название должно быть вида EUR/CHF")
                continue
            TV_MAP[p] = (p.replace("/", ""), "PO")
        if p not in fixed:
            fixed.append(p)
    _PO_REAL_PAIRS[:] = fixed


def _po_build_pairs():
    global EVERY_CANDLE_PAIRS, _otc_pairs
    _po_check_real_pairs()
    _otc_pairs = []
    if PO_OTC != "OFF":
        if PO_OTC == "SAME":
            assets = [TV_MAP[p][0] + "_otc" for p in _PO_REAL_PAIRS if p in TV_MAP]
        else:
            assets = sorted(a for a in PO.payouts()
                            if re.fullmatch(r"[A-Z]{6}_otc", a) and a[:3] not in _PO_CRYPTO and a[3:6] not in _PO_CRYPTO
                            and a not in PO_OTC_EXCLUDE)
        for a in assets:
            p = f"{a[:3]}/{a[3:6]} OTC"
            TV_MAP[p] = (a, "PO")
            _otc_pairs.append(p)
    EVERY_CANDLE_PAIRS = (list(_PO_REAL_PAIRS) if PO_REAL else []) + _otc_pairs

_po_build_pairs()

# ---- OTC торгуется круглосуточно: фильтр торговой сессии к нему не применяется ----
_PO_BASE_DECIDE = getattr(_decide, "_po_base", _decide)


def _po_step_recent(pair, bar_close):
    """Была ли по паре ступенька цены за последние PO_STEP_BLOCK_MIN минут до закрытия сигнальной свечи."""
    t = PO.step_at.get(TV_MAP[pair][0]) if pair in TV_MAP else None
    if t is None or bar_close is None:
        return False
    bc = pd.Timestamp(bar_close)
    bc = bc.tz_convert("UTC").tz_localize(None) if bc.tzinfo else bc
    return bc - t < pd.Timedelta(minutes=PO_STEP_BLOCK_MIN)


def _decide(pair, *args, **kwargs):
    if _is_otc(pair):
        kwargs["ignore_session"] = True
    res = _PO_BASE_DECIDE(pair, *args, **kwargs)
    if res.get("bar_close") is not None and _po_step_recent(pair, res["bar_close"]):
        res.update(dir="NONE", expiry=None, setup=None, reasons=["PRICE_STEP"])
    return res

_decide._po_base = _PO_BASE_DECIDE

REASON_TRANSLATE_RU.update({"PRICE_STEP": "Скачок цены в данных Pocket Option — сигнал пропущен (несколько минут)"})


# ---- живая цена: вход «по текущей» и результат по живой цене на момент экспирации ----
def _po_live_price(pair):
    """(цена, время UTC) последнего обновления живого потока; (None, None), если потока нет или он старше PO_LIVE_MAX_AGE."""
    asset = TV_MAP[pair][0] if pair in TV_MAP else None
    st = PO.store.get(asset) if asset else None
    if not st or not isinstance(st[2], dict) or st[2].get("close") is None or time.time() - st[0] > PO_LIVE_MAX_AGE:
        return None, None
    return float(st[2]["close"]), datetime.fromtimestamp(st[0], timezone.utc)

_LIVE_TALLY = {}     # живые результаты, завершившиеся с прошлого вывода «Оценено»

def _po_track_live(pair, direction, expiry_min, setup, bar_close, entry, entry_ts):
    """Через expiry_min минут после живого входа берёт живую цену и пишет result_live в signals_v7.csv.
    Старые колонки (entry_price, result) не трогает — они считаются по закрытиям свечей, как в бэктесте."""
    if entry is None or entry_ts is None or not expiry_min:
        return
    key = (bar_close.isoformat(), str(pair), str(direction), str(int(expiry_min)), str(setup or ""))
    exit_at = entry_ts + timedelta(minutes=int(expiry_min))
    if pair in TV_MAP:
        PO.last_use[TV_MAP[pair][0]] = exit_at.timestamp() + 5     # не закрывать поток до экспирации

    def _done():
        px, ts = _po_live_price(pair)
        if px is None:
            res = "NO_LIVE"
        elif abs(px - entry) < 1e-12:
            res = "DRAW"
        else:
            res = "WIN" if (px > entry) == (direction == "BUY") else "LOSE"
        try:
            with CSV_LOCK:
                cur = _read_log()
                for c in ("price_live_at_expiry", "exit_live_utc", "result_live"):
                    if c not in cur.columns:
                        cur[c] = None
                for j in range(len(cur)):
                    if _row_key(cur.loc[j]) == key:
                        cur.at[j, "price_live_at_expiry"] = px
                        cur.at[j, "exit_live_utc"] = ts.isoformat() if ts else None
                        cur.at[j, "result_live"] = res
                cur.to_csv(LOG_FILE, index=False)
        except Exception as e:
            print("⚠️ result_live:", e)
        _LIVE_TALLY[res] = _LIVE_TALLY.get(res, 0) + 1

    t = threading.Timer(max(0.0, (exit_at - datetime.now(timezone.utc)).total_seconds()), _done)
    t.daemon = True
    t.start()


# ---- вход по S5: 5-секундные свечи из живого потока M1 ----
def _po_set_cols(key, values, only_empty=None):
    """Записать значения колонок в строку signals_v7.csv с ключом key (_row_key)."""
    try:
        with CSV_LOCK:
            cur = _read_log()
            for c in values:
                if c not in cur.columns:
                    cur[c] = None
            for j in range(len(cur)):
                if _row_key(cur.loc[j]) == key:
                    if only_empty and pd.notna(cur.at[j, only_empty]) and str(cur.at[j, only_empty]) != "":
                        continue
                    for c, v in values.items():
                        cur.at[j, c] = v
            cur.to_csv(LOG_FILE, index=False)
    except Exception as e:
        print("⚠️ s5:", e)


async def _po_s5_entry(pair, res):
    """Ждёт точку входа по S5: откат против сигнала на PO_S5_PULLBACK_ATR·ATR от закрытия сигнальной свечи,
    затем (если PO_S5_CONFIRM) 5-секундная свеча в сторону сигнала. Возвращает (цена, время UTC),
    None — точки входа не было, "NO_LIVE" — нет живой цены (S5 построить нельзя)."""
    px, ts = _po_live_price(pair)
    if px is None:
        return "NO_LIVE"
    sgn = 1 if res["dir"] == "BUY" else -1
    c0 = float(res["entry_price"])
    atr = float(res.get("atr_pct") or 0) / 100 * c0
    if atr <= 0:
        return px, ts
    wait = PO_S5_WAIT_SEC
    if res.get("bar_close") is not None:                     # не дольше, чем сигнал считается свежим
        age = (datetime.now(timezone.utc) - res["bar_close"].to_pydatetime()).total_seconds()
        wait = max(0.0, min(wait, SIGNAL_MAX_AGE_SEC - age))
    t0, pulled, b_idx, b_open, last = time.time(), False, None, None, None
    while time.time() - t0 <= wait:
        px, ts = _po_live_price(pair)
        if px is not None:
            idx = int((time.time() - t0) // 5)               # номер 5-секундной свечи
            if idx != b_idx:
                if pulled and last is not None and b_open is not None and (last - b_open) * sgn > 0:
                    return px, ts                            # закрылась S5-свеча в сторону сигнала — вход
                b_idx, b_open = idx, px
            last = px
            if (c0 - px) * sgn >= PO_S5_PULLBACK_ATR * atr:  # откат против сигнала
                pulled = True
                if not PO_S5_CONFIRM:
                    return px, ts
        await asyncio.sleep(0.25)
    return None


def _po_track_s5(res, entry, entry_ts, kind):
    """Через экспирацию после входа берёт живую цену и пишет s5_* в строку сигнала.
    kind: S5 — вход по точке на S5; TIMEOUT — точки не было, вход по текущей цене в конце ожидания."""
    key = (res["bar_close"].isoformat(), str(res["pair"]), str(res["dir"]), str(int(res["expiry"])), str(res.get("setup") or ""))
    exit_at = entry_ts + timedelta(minutes=int(res["expiry"]))
    if res["pair"] in TV_MAP:
        PO.last_use[TV_MAP[res["pair"]][0]] = max(PO.last_use.get(TV_MAP[res["pair"]][0], 0), exit_at.timestamp() + 5)

    def _done():
        px, ts = _po_live_price(res["pair"])
        out = ("NO_LIVE" if px is None else "DRAW" if abs(px - entry) < 1e-12
               else "WIN" if (px > entry) == (res["dir"] == "BUY") else "LOSE")
        _po_set_cols(key, {"s5_type": kind, "s5_entry": entry, "s5_entry_utc": entry_ts.isoformat(), "s5_price_at_expiry": px,
                           "s5_exit_utc": ts.isoformat() if ts else None, "s5_result": out})

    t = threading.Timer(max(0.0, (exit_at - datetime.now(timezone.utc)).total_seconds()), _done)
    t.daemon = True
    t.start()


async def _po_apply_s5(pair, res):
    """Сигнал BUY/SELL выдаётся в момент точки входа на S5. Точки не было за PO_S5_WAIT_SEC —
    сигнал всё равно выдаётся, по текущей цене в конце ожидания (s5_type = TIMEOUT)."""
    if not PO_S5_ENTRY or not res or res.get("dir") not in ("BUY", "SELL") or res.get("bar_close") is None:
        return res
    got = await _po_s5_entry(pair, res)
    key = (res["bar_close"].isoformat(), str(pair), str(res["dir"]), str(int(res["expiry"] or 0)), str(res.get("setup") or ""))
    if got == "NO_LIVE":                                     # живой цены нет — сигнал как раньше, без S5
        if res.get("is_new"):
            await asyncio.to_thread(_po_set_cols, key, {"s5_type": "NO_LIVE"}, "s5_type")
        return res
    kind = "S5"
    if got is None:                                          # точки входа не было — вход по текущей цене
        got, kind = _po_live_price(pair), "TIMEOUT"
        if got[0] is None:
            return res
    px, ts = got
    res["entry_live"] = px
    res["age_sec"] = (datetime.now(timezone.utc) - res["bar_close"].to_pydatetime()).total_seconds()
    if res.get("is_new"):
        _po_track_s5(dict(res), px, ts, kind)
    return res


# ---- выбор пар для анализа: выплата не ниже порога, не больше PO_MAX_STREAMS лучших ----
_PO_ALLOWED = {"t": 0.0, "set": set()}


def _po_real_open():
    """Сессия реальных пар (SESSION_UTC, пн–пт). Вне её автосканер смотрит только OTC."""
    g = time.gmtime()
    return g.tm_wday < 5 and SESSION_UTC[0] <= g.tm_hour < SESSION_UTC[1]


def _po_allowed():
    if time.time() - _PO_ALLOWED["t"] > 60:
        real_open = _po_real_open()
        ok = [(p, PO.payout(p)) for p in EVERY_CANDLE_PAIRS
              if (real_open or _is_otc(p))                                   # реальные — только в сессию
              and PO.fail_until.get(TV_MAP.get(p, ("",))[0], 0) <= time.time()]   # и не те, что сейчас не отдают свечи
        ok = sorted([(p, v) for p, v in ok if v is not None and (v < 0 or v >= PO_MIN_PAYOUT)],
                    key=lambda x: (_is_otc(x[0]), -x[1]))               # сначала реальные пары, потом OTC
        _PO_ALLOWED.update(t=time.time(), set={p for p, _ in ok[:PO_MAX_STREAMS]})
    return _PO_ALLOWED["set"]


_PO_BASE_ANALYZE = getattr(analyze_pair_for_user, "_po_base", analyze_pair_for_user)
_PO_AUTOSCAN = contextvars.ContextVar("po_autoscan", default=False)   # True внутри автосканера


async def analyze_pair_for_user(user_id, pair):
    p = await asyncio.to_thread(PO.payout, pair)
    if p is None:
        return None, f"⚠️ {pair}: нет на Pocket Option или рынок закрыт"
    if 0 <= p < PO_MIN_PAYOUT:
        return None, f"⏸ {pair}: выплата {p:.0f}% < {PO_MIN_PAYOUT}%, пропуск"
    if _PO_AUTOSCAN.get() and pair not in await asyncio.to_thread(_po_allowed):   # ограничение только у автосканера
        return None, f"⏸ {pair}: автосканер сейчас занят другими парами (максимум {PO_MAX_STREAMS}), пропуск"
    _QUANT_MARKET.set("OTC" if _is_otc(pair) else "REAL")      # квант-модель своего рынка
    res, err = await _PO_BASE_ANALYZE(user_id, pair)
    return await _po_apply_s5(pair, res), err

analyze_pair_for_user._po_base = _PO_BASE_ANALYZE


# ---------------------- Telegram: два раздела ------------------------
def kb_main(pair_selected=None):
    def btn(p, mark):
        v = PO.payout(p)
        name = p[:-4] if _is_otc(p) else p
        tail = f" {v:.0f}%" if v is not None and v >= 0 else (" —" if v is None else "")
        return InlineKeyboardButton(text=f"{'🔹' if p == pair_selected else mark} {name}{tail}", callback_data=f"PAIR|{p}")

    rows = []
    real = [p for p in EVERY_CANDLE_PAIRS if not _is_otc(p)]
    otc = [p for p in EVERY_CANDLE_PAIRS if _is_otc(p) and ((PO.payout(p) or 0) >= PO_MIN_PAYOUT or p == pair_selected)]
    otc.sort(key=lambda p: -(PO.payout(p) or 0))
    if real:
        rows.append([InlineKeyboardButton(text="®️ РЕАЛЬНЫЙ РЫНОК", callback_data="ACT|NOP")])
        rows += [[btn(p, "▪️") for p in real[i:i + 3]] for i in range(0, len(real), 3)]
    if otc:
        rows.append([InlineKeyboardButton(text=f"©️ OTC (выплата от {PO_MIN_PAYOUT}%)", callback_data="ACT|NOP")])
        rows += [[btn(p, "▫️") for p in otc[i:i + 3]] for i in range(0, len(otc), 3)]
    if pair_selected and not _is_otc(pair_selected):             # у OTC нет графика на TradingView
        rows.append([InlineKeyboardButton(text="📈 Открыть график TradingView", web_app=WebAppInfo(
            url=f"https://ariston9.github.io/TradeBot/chart.html?symbol={pair_selected.replace('/', '')}"))])
    rows.append([
        InlineKeyboardButton(text="🔄 Обновить", callback_data="ACT|REFRESH"),
        InlineKeyboardButton(text="📊 Статистика", callback_data="ACT|STATS"),
        InlineKeyboardButton(text="📱 Открыть панель", web_app=WebAppInfo(
            url=_panel_url())),                                   # ссылка с адресом API и паролем (c16_panel_api.py)
    ])
    rows.append([InlineKeyboardButton(text="♻️ Перезапуск", callback_data="ACT|RESTART")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


if not globals().get("_PO_NOP_REGISTERED"):                      # заголовки разделов — просто подписи
    @dp.callback_query(lambda c: c.data == "ACT|NOP")
    async def _po_nop(cb):
        await cb.answer()
    _PO_NOP_REGISTERED = True


# ---------------------- связь с Pocket Option: уведомления, /ssid, /po --
_PO_ALERT = {"at": 0.0}
_PO_SSID_HELP = (
    "Как обновить SSID:\n"
    "1) На компьютере откройте pocketoption.com (демо-счёт), нажмите F12 → Network → фильтр Socket, обновите страницу (F5).\n"
    "2) Нажмите на соединение socket.io → вкладка Messages → найдите сообщение 42[\"auth\",...] → правой кнопкой → Copy message.\n"
    "3) Отправьте боту: /ssid и через пробел вставленную строку (или просто вставьте строку сообщением).\n"
    "Сообщение со строкой бот сразу удалит из чата.")


async def _po_notify(text):
    for uid in PO_ADMIN_IDS:
        try:
            await bot.send_message(uid, text)
        except Exception as e:
            print("⚠️ Уведомление не отправлено:", e)


async def _po_health_loop():
    await asyncio.sleep(60)
    while True:
        try:
            ok = await asyncio.to_thread(PO.health)
            bad_min = PO.fails * 2
            if not ok and bad_min >= PO_ALERT_AFTER and time.time() - _PO_ALERT["at"] > PO_ALERT_REPEAT * 3600:
                await _po_notify(f"⚠️ Pocket Option: данных нет уже ~{bad_min} мин ({PO.state}).\n"
                                 "Скорее всего, истёк SSID (или сейчас закрыты все рынки).\n\n" + _PO_SSID_HELP)
                _PO_ALERT["at"] = time.time()
            elif ok and _PO_ALERT["at"]:
                await _po_notify("✅ Связь с Pocket Option восстановлена.")
                _PO_ALERT["at"] = 0.0
        except Exception as e:
            print("⚠️ Проверка связи:", e)
        await asyncio.sleep(120)


_PO_BASE_AUTOSCAN = getattr(autoscan_loop, "_po_base", autoscan_loop)


async def autoscan_loop():
    _PO_AUTOSCAN.set(True)                                       # дальше в этой задаче — ограничения автосканера
    t = getattr(PO, "_health_task", None)
    if t is None or t.done():                                    # проверка связи стартует вместе с ботом
        PO._health_task = asyncio.create_task(_po_health_loop())
    await _PO_BASE_AUTOSCAN()

autoscan_loop._po_base = _PO_BASE_AUTOSCAN


def _po_is_admin(m):
    return getattr(getattr(m, "from_user", None), "id", None) in PO_ADMIN_IDS


def _po_extract_ssid(text):
    t = (text or "").strip()
    if t.lower().startswith("/ssid"):
        parts = t.split(None, 1)
        t = parts[1].strip() if len(parts) > 1 else ""
    for a in ("“", "”", "„", "«", "»"):                          # «умные» кавычки телефона → обычные
        t = t.replace(a, '"')
    return t


async def _po_ssid_handler(message):
    if not _po_is_admin(message):
        return
    ssid = _po_extract_ssid(message.text)
    try:
        await message.delete()                                   # строка = доступ к аккаунту, в чате не оставляем
    except Exception:
        pass
    if not ssid:
        await message.answer(_PO_SSID_HELP)
        return
    if not (ssid.startswith('42["auth"') and '"session"' in ssid):
        await message.answer('❌ Это не похоже на SSID: нужна строка целиком, от 42["auth" до последней ].\n\n' + _PO_SSID_HELP)
        return
    demo = '"isDemo":1' in ssid.replace(" ", "")
    await message.answer("⏳ Проверяю SSID и переподключаюсь к Pocket Option...")
    try:
        data = await asyncio.to_thread(PO.reconnect, ssid)
    except Exception as e:
        await message.answer(f"❌ Не получилось: {type(e).__name__}: {str(e)[:200]}\n"
                             "Старое подключение оставлено. Возьмите строку заново и пришлите ещё раз.")
        return
    await asyncio.to_thread(_po_save_ssid, ssid)
    await asyncio.to_thread(_po_build_pairs)
    _PO_ALERT["at"], _PO_ALLOWED["t"] = 0.0, 0.0
    await message.answer(f"✅ Подключено к Pocket Option ({'демо-счёт' if demo else '⚠️ РЕАЛЬНЫЙ счёт'}), активов: {len(data)}.\n"
                         "SSID сохранён: он будет использоваться и после перезапуска Colab.")


def _po_short_status():
    now = time.time()
    arch = [PO._arch_get(TV_MAP[p][0]) for p in EVERY_CANDLE_PAIRS if p in TV_MAP]
    hours = [(d.index.max() - d.index.min()).total_seconds() / 3600 for d in arch if d is not None and not d.empty]
    last = f"{int((now - PO.last_ok) / 60)} мин назад" if PO.last_ok else "ещё не было"
    return (f"📡 Pocket Option: {'✅ на связи' if PO.state == 'ok' else '⚠️ ' + PO.state}\n"
            f"Последние данные: {last}\n"
            f"SSID: {PO.ssid_src}, обновлён {int((now - PO.ssid_at) / 3600)} ч назад\n"
            f"Пары: реальных {sum(not _is_otc(p) for p in EVERY_CANDLE_PAIRS)}, OTC {sum(_is_otc(p) for p in EVERY_CANDLE_PAIRS)}; "
            f"автосканер: {len(_po_allowed())} пар, потоков {len(PO.store)}/{PO_MAX_STREAMS}\n"
            f"Модели: реальный рынок — {'есть' if _QUANT['obj'] else 'нет'}, OTC — {'есть' if _QUANT['otc'] else 'нет'}\n"
            f"Архив: " + (f"от {min(hours):.1f} до {max(hours):.1f} ч (M15 работает с 15 ч)" if hours else "пока пуст"))


async def _po_status_handler(message):
    if _po_is_admin(message):
        await message.answer(await asyncio.to_thread(_po_short_status))


if not globals().get("_PO_SSID_REGISTERED"):
    dp.message(Command("ssid"))(_po_ssid_handler)
    dp.message(lambda m: not (getattr(m, "text", None) or "").lstrip().startswith("/")
               and _po_extract_ssid(getattr(m, "text", None)).startswith('42["auth"'))(_po_ssid_handler)
    dp.message(Command("po"))(_po_status_handler)
    _PO_SSID_REGISTERED = True


# ---------------------- статистика по рынкам -------------------------
def stats_markets():
    """print(stats_markets()) — stats_by_setup() отдельно для реального рынка и OTC."""
    base, out = _read_log, []
    for title, keep in (("РЕАЛЬНЫЙ РЫНОК", lambda d: d[~d["pair"].astype(str).str.endswith(" OTC")]),
                        ("OTC", lambda d: d[d["pair"].astype(str).str.endswith(" OTC")])):
        globals()["_read_log"] = lambda keep=keep: keep(base())
        try:
            out.append(f"===== {title} =====\n{stats_by_setup()}")
        finally:
            globals()["_read_log"] = base
    return "\n\n".join(out)


def po_status():
    """print(po_status()) — живые потоки, архив, ошибки, выплаты, какие пары сейчас анализируются."""
    now = time.time()
    lines = [f"Pocket Option: {'на связи' if PO.state == 'ok' else PO.state} | SSID: {PO.ssid_src} | папка данных: {_PO_DIR}",
             f"Пары: реальных {sum(not _is_otc(p) for p in EVERY_CANDLE_PAIRS)}, OTC {sum(_is_otc(p) for p in EVERY_CANDLE_PAIRS)}",
             f"Автосканер (выплата ≥ {PO_MIN_PAYOUT}%, сначала реальные, максимум {PO_MAX_STREAMS}): " + (", ".join(sorted(_po_allowed())) or "нет"),
             f"Квант-модели: реальный рынок — {'есть' if _QUANT['obj'] else 'нет'}, OTC — {'есть' if _QUANT['otc'] else 'нет'}",
             f"Живые потоки M1 ({len(PO.store)} из {PO_MAX_STREAMS}): " + (", ".join(sorted(PO.store)) or "нет")]
    last = PO.collect["last"]
    lines.append("Архив M1 (сбор по всем парам " + (f"был {int((now - last) / 60)} мин назад" if last else "идёт, ещё не завершён") + "):")
    for pair in EVERY_CANDLE_PAIRS:
        asset = TV_MAP[pair][0]
        df = PO._arch_get(asset)
        v = PO.payout(pair)
        pay = "нет" if v is None else ("?" if v < 0 else f"{v:.0f}%")
        if df is not None and not df.empty:
            hours = (df.index.max() - df.index.min()).total_seconds() / 3600
            lines.append(f"  {pair:<13} выплата {pay:>4} | {len(df):>6} свечей, {hours:5.1f} ч, до {df.index.max()}")
        else:
            lines.append(f"  {pair:<13} выплата {pay:>4} | " + (f"⚠️ {PO.collect['err'][asset]}" if asset in PO.collect["err"] else "архив пока пуст"))
    lines.append("M15 заработает, когда в архиве пары будет ≥15 ч (полностью — 30 ч).")
    return "\n".join(lines)


# время history(): измеряем сразу по OTC-паре (OTC торгуется и в выходные)
_otc_assets = [TV_MAP[p][0] for p in EVERY_CANDLE_PAIRS if p in TV_MAP and str(p).endswith(" OTC")]
for _a in _otc_assets[:3]:
    try:
        PO._run(PO._history(_a), 120)
        if _PO_TIME_SHIFT["history"] is not None:
            break
    except Exception as _e:
        print("⚠️ проверка времени history():", _e)
_otc = _otc_assets


def po_time_check(pair=None):
    """Сравнить время последней свечи history() и потока с текущим временем UTC."""
    asset = TV_MAP[pair][0] if pair else (_otc[0] if _otc else None)
    if asset is None:
        return "Нет OTC-пары для проверки."
    name = "history" if hasattr(PO.client, "history") else "candles"
    raw = PO._run(PO._call(name, asset, 60), 120) or []
    th = max(float(_po_rows_time(r)) for r in raw if isinstance(r, dict))
    now = time.time()
    lines = [f"{asset}: сейчас UTC {pd.to_datetime(now, unit='s'):%d.%m %H:%M}",
             f"  history() без исправления: последняя свеча {pd.to_datetime(th, unit='s'):%d.%m %H:%M} ({(th - now) / 3600:+.1f} ч)"]
    st = PO.store.get(asset)
    if st:
        ts = max(float(_po_rows_time(r)) for r in st[1] if isinstance(r, dict))
        lines.append(f"  поток после исправления: последняя закрытая {pd.to_datetime(ts, unit='s'):%d.%m %H:%M}")
    lines.append(f"  применяемый сдвиг: history {(_PO_TIME_SHIFT['history'] or 0) / 3600:+.0f} ч, "
                 f"поток {(_PO_TIME_SHIFT['stream'] or 0) / 3600:+.0f} ч")
    return "\n".join(lines)


print(f"✅ Pocket Option Feed v{_PO_FEED_VERSION}: реальных пар {sum(not _is_otc(p) for p in EVERY_CANDLE_PAIRS)}, "
      f"OTC {len(_otc_pairs)}. Данные: {_PO_DIR}")
print("   Проверка: print(po_status())  |  Статистика по рынкам: print(stats_markets())")
print("   Telegram: /po — статус связи, /ssid <строка> — новый SSID без перезапуска (только для PO_ADMIN_IDS)")
