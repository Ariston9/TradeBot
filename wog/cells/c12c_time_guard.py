# ==================== ЗАЩИТА ВРЕМЕНИ СВЕЧЕЙ POCKET OPTION (17.12.2026) ====================
# Выполняется ПОСЛЕ c12_po_feed.py и c12b_po_ticks.py (c12 больше 64 КБ — правки здесь).
#
# Что найдено 17.12: закрытые свечи, которые Pocket Option отдаёт пачкой (history() и начальная часть живого потока),
# подписаны на 2 часа позже реального: в свече с меткой 12:58 — цены 10:58. Проверено по живым тикам (они совпадают
# с межбанком Dukascopy: корреляция 0,966) — 9 сверок из 11 в po_price_check.log совпали с тиками точно при сдвиге 2 ч.
# Защита _po_fix ловила только метки «из будущего», а эти метки не опережают текущее время. Отсюда «ступеньки цены»
# на стыке пачки и живых свечей, испорченный архив с 7.12 и анализ свежеоткрытой пары по свечам двухчасовой давности.
#
# Что делает ячейка:
#  1. Живые свечи: формирующаяся свеча каждого открытого потока опрашивается 5 раз в секунду; закончившаяся минута
#     пишется в архив свечей. Это единственные данные, которым архив доверяет без проверки (тики = живая цена).
#  2. Сдвиг пачек: раз в PO_GUARD_LEARN_MIN минут history() пар с долгим живым потоком сравнивается с живыми свечами
#     при сдвиге от −4 до +4 ч; найденный сдвиг запоминается (po_time_shift.json). Пока он не проверен — берётся
#     PO_GUARD_ASSUMED_SHIFT (наблюдаемые 2 ч), но такие свечи в архив НЕ пишутся.
#  3. Пачки свечей (history() и начальная часть потока) перемаркировываются на этот сдвиг до анализа и архива.
#     Начальная часть потока = свечи с меткой раньше минуты подключения; свечи после подключения — живые, верные.
#  4. Архив: живые свечи + пачки только с проверенным сдвигом. Старые свечи вставляются по времени (не только в конец).
#  5. Анализ пары (до 300 свечей): если в последних PO_GUARD_MIN_CONT минутах есть разрыв (пара только открылась,
#     а последних 2 ч у брокера в истории нет) — пара пропускается, пока не наберётся непрерывная история.
#
#   print(po_time_guard_status())   # сдвиг, проверен ли, сколько свечей исправлено/записано по парам
#   po_archive_reset()              # испорченный архив → папка candles_bad_<дата>, сбор начинается заново
# ======================================================================
import glob, os, re, json, time, threading, collections, shutil
import numpy as np
import pandas as pd

PO_GUARD_ASSUMED_SHIFT = 7200     # сек: метка пачки − реальное время (наблюдалось 17.12), пока сдвиг не проверен
PO_GUARD_LEARN_MIN = 10           # как часто проверять сдвиг по history() пар с живым потоком, мин
PO_GUARD_MIN_OVERLAP = 20         # минимум общих минут пачки и живых свечей для проверки сдвига
PO_GUARD_MAX_DEV_ATR = 0.25       # медианное расхождение закрытий при верном сдвиге, в долях среднего диапазона минуты
PO_GUARD_MIN_CONT = 60            # анализ пары — только при непрерывных последних N минутах (0 — не проверять)
PO_GUARD_FILE = os.path.join(_PO_DIR, "po_time_shift.json")
PO_GUARD_LIVE_KEEP = 1500         # живых минут в памяти на пару (для проверки сдвига)
PO_GUARD_FRESH_TTL = 45           # свежие свечи get_candles_advanced по паре — не чаще раза в N секунд
PO_GUARD_MAX_GAP_MIN = 10         # допустимый разрыв внутри последних PO_GUARD_MIN_CONT минут, мин

_POG = globals().get("_POG") or {
    "shift": None, "verified": False, "at": 0.0, "src": "",            # текущий сдвиг пачек, сек
    "live": {}, "cur": {}, "conn": {}, "seen": {},                     # живые свечи, текущая минута, минута подключения
    "n_live": collections.Counter(), "n_fixed": collections.Counter(), "n_arch": collections.Counter(),
    "n_skip": collections.Counter(), "learn": {}, "blocked": collections.Counter(), "err": "",
}
_POG["srv"] = None                                                         # время сервера меряется заново при каждой загрузке
if str(_POG.get("src", "")).startswith(("ручная", "временно")):                # ручные установки из отладки 17.12 — сброс
    _POG.update(shift=None, verified=False, at=0.0, src="")
_POG.setdefault("fresh", {})
_POG.setdefault("srv_check", {})


# ----------------------------- чистые функции (проверены на тиках 16–17.12) -----------------------------
def _pog_t(r):
    return pd.to_numeric(r.get("time", r.get("timestamp")), errors="coerce")


def _pog_relabel(rows, shift, before=None):
    """Сдвинуть метки пачки на −shift сек. before — сдвигать только свечи с меткой раньше этого времени (начальная часть
    потока); остальные (после подключения) — живые, верные. Сдвинутые свечи помечаются _shifted."""
    out = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        t = _pog_t(r)
        if t != t:
            continue
        if before is not None and t >= before:
            out.append(r)
            continue
        r = dict(r)
        for k in ("time", "timestamp"):
            if k in r and r[k] is not None and shift:
                r[k] = float(pd.to_numeric(r[k], errors="coerce")) - shift
        r["_shifted"] = True
        out.append(r)
    return out


def _pog_estimate(batch_close, live_close, max_h=4, min_overlap=PO_GUARD_MIN_OVERLAP, max_dev=PO_GUARD_MAX_DEV_ATR, atr=None):
    """Сдвиг (сек), при котором закрытия пачки {метка: цена} совпадают с живыми {минута: цена}; None — не понять.
    Сдвиг = метка пачки − реальное время. Проверяются сдвиги от −max_h до +max_h часов с шагом 1 мин."""
    if not batch_close or not live_close:
        return None, None
    lv = pd.Series(live_close).sort_index()
    bt = pd.Series(batch_close).sort_index()
    if atr is None:
        d = lv.diff().abs().dropna()
        atr = float(d.median()) if len(d) else 0.0
    if not atr > 0:
        return None, None
    best = []
    for sh in range(-max_h * 3600, max_h * 3600 + 1, 60):
        idx = bt.index - sh
        m = np.isin(idx, lv.index)
        if m.sum() < min_overlap:
            continue
        dev = np.median(np.abs(bt.values[m] - lv.reindex(idx[m]).values)) / atr
        best.append((dev, sh, int(m.sum())))
    if not best:
        return None, None
    best.sort()
    dev, sh, n = best[0]
    second = next((b for b in best[1:] if abs(b[1] - sh) > 120), None)
    if dev <= max_dev and (second is None or second[0] >= 3 * max(dev, 0.02)):
        return sh, {"dev": round(dev, 3), "n": n, "second": None if second is None else round(second[0], 3)}
    return None, {"dev": round(dev, 3), "n": n, "best_shift": sh}


# ----------------------------- живые свечи из формирующейся свечи -----------------------------
def _pog_poll_once(now=None):
    po = globals().get("PO")
    store = dict(getattr(po, "store", {}) or {})
    now = time.time() if now is None else now
    for a, st in store.items():
        if not st or st[0] == _POG["seen"].get(a) or not isinstance(st[2], dict):
            continue
        _POG["seen"][a] = st[0]
        f = st[2]
        m = int(st[0] // 60) * 60                                      # минута получения (наши часы, UTC)
        ft = _pog_t(f)
        try:
            c = float(f["close"])
            if ft == ft and int(ft // 60) * 60 == m:                    # метка текущая — берём OHLC формирующейся свечи
                o, h, l = float(f["open"]), float(f["high"]), float(f["low"])
            else:                                                       # иначе свеча строится по живой цене
                o = h = l = c
        except Exception:
            continue
        cur = _POG["cur"].get(a)
        if cur is not None and cur[0] != m:                             # минута закончилась → живая закрытая свеча
            _pog_close_minute(a, cur)
            cur = None
        if a not in _POG["conn"]:
            _POG["conn"][a] = m + 60                                    # первая полная минута после подключения
        if cur is None:
            cur = [m, o, h, l, c]
        else:
            cur[2], cur[3], cur[4] = max(cur[2], h, c), min(cur[3], l, c), c
        _POG["cur"][a] = cur
    for a in list(_POG["cur"]):                                         # поток закрыт или молчит больше 3 мин:
        if a not in store or now - _POG["cur"][a][0] > 180:             # последняя минута могла быть неполной — не пишется
            _POG["cur"].pop(a, None)
            _POG["conn"].pop(a, None)


def _pog_poll():
    while True:
        try:
            _pog_poll_once()
        except Exception as e:
            _POG["err"] = f"poll: {type(e).__name__}: {e}"
        time.sleep(0.2)


def _pog_close_minute(a, cur):
    m, o, h, l, c = cur
    if m < _POG["conn"].get(a, 0):                                          # неполная минута подключения
        return
    if _po_frozen(a):                                                       # 26.12: рынок закрыт, цена стоит (c12b)
        return
    lv = _POG["live"].setdefault(a, collections.OrderedDict())
    lv[m] = (o, h, l, c)
    while len(lv) > PO_GUARD_LIVE_KEEP:
        lv.popitem(last=False)
    _POG["n_live"][a] += 1
    try:
        _pog_write(a, pd.DataFrame([[o, h, l, c, 0.0]], columns=["open", "high", "low", "close", "volume"],
                                   index=pd.to_datetime([m], unit="s")))
    except Exception as e:
        _POG["err"] = f"archive {a}: {type(e).__name__}: {e}"


# ----------------------------- архив: вставка по времени -----------------------------
def _pog_write(asset, new):
    """Добавить свечи в архив; существующие минуты не перезаписываются. Старые свечи — вставкой с перезаписью файла."""
    po = PO
    new = new[~new.index.duplicated(keep="last")].sort_index()
    old = po._arch_get(asset)
    with po.alock:
        if old is not None and not old.empty:
            new = new[~new.index.isin(old.index)]
        if new.empty:
            return 0
        p = po._arch_path(asset)
        if old is None or old.empty or new.index.min() > old.index.max():
            new.to_csv(p, mode="a", header=not os.path.exists(p), index_label="datetime",
                      date_format="%Y-%m-%d %H:%M:%S")   # 22.12: иначе свеча 00:00 пишется без времени
            merged = new if old is None or old.empty else pd.concat([old, new])
            po.frows[asset] = po.frows.get(asset, 0) + len(new)
            if po.frows[asset] > PO_ARCHIVE_ROWS * 1.1:                       # как в c12: раз в ~7 суток файл без старых свечей
                merged = merged.tail(PO_ARCHIVE_ROWS)
                merged.to_csv(p, index_label="datetime")
                po.frows[asset] = len(merged)
        else:
            merged = pd.concat([old, new]).sort_index()
            merged = merged[~merged.index.duplicated(keep="first")].tail(PO_ARCHIVE_ROWS)
            merged.to_csv(p, index_label="datetime")
            po.frows[asset] = len(merged)
        merged.index.name = "datetime"                                   # 17.12: иначе после склейки имя терялось (ошибка 'datetime' на M5/M15)
        po.arch[asset] = merged.tail(PO_ARCHIVE_ROWS)
        _POG["n_arch"][asset] += len(new)
        return len(new)


def _pog_fix_dates():
    """22.12: старые записи «2026-12-20,…» (свеча 00:00 без времени) → «2026-12-20 00:00:00,…», иначе pandas читает все даты
    файла как текст и пакет wog_ai на Диске (лаборатория, исследование) падает. Цены не меняются. Возвращает исправленные активы."""
    bad, fixed = re.compile(rb"(?m)^(\d{4}-\d\d-\d\d),"), []
    for p in sorted(glob.glob(os.path.join(_PO_DIR, "candles", "*_60.csv"))):
        with open(p, "rb") as f:
            if not bad.search(f.read()):
                continue
        with PO.alock:                                                       # пока файл правится, бот его не дописывает
            with open(p, "rb") as f:
                new = bad.sub(rb"\1 00:00:00,", f.read())
            with open(p + ".tmp", "wb") as f:
                f.write(new)
            os.replace(p + ".tmp", p)
        fixed.append(os.path.basename(p)[:-7])
    if fixed:
        print(f"🛠 Архив: дописано время 00:00 в {len(fixed)} файлах: {', '.join(fixed)}")
    return fixed


def _pog_archive(self, asset, rows):
    """Замена _POFeed._archive: из пачек — только перемаркированные свечи с проверенным сдвигом
    (свечи после подключения потока пишет _pog_poll из живых обновлений)."""
    keep = [r for r in (rows or []) if isinstance(r, dict) and r.get("_shifted")]
    if not keep or not _POG["verified"]:
        _POG["n_skip"][asset] += len(keep)
        return 0
    df = _po_frame([{k: v for k, v in r.items() if k != "_shifted"} for r in keep])
    if df is None or df.empty:
        return 0
    lv = _POG["live"].get(asset)
    if lv:                                                                   # пачка не заходит на живые минуты
        df = df[df.index < pd.to_datetime(min(lv), unit="s")]
    return _pog_write(asset, df) if not df.empty else 0


# ----------------------------- перемаркировка пачек -----------------------------
def _pog_shift():
    """Сдвиг меток пачек, сек: измеренное время сервера → проверенный по живым свечам → наблюдаемый 2 ч."""
    if _POG.get("srv") is not None:
        return _POG["srv"]
    s = _POG["shift"]
    return PO_GUARD_ASSUMED_SHIFT if s is None else s


async def _pog_adv(self, asset, span=6 * 3600):
    """17.12 (v2): СВЕЖИЕ свечи. Сервер PO считает время в UTC+2: запрос «до сейчас» отдаёт свечи до «2 ч назад».
    get_candles_advanced с концом «сейчас + время сервера» отдаёт свечи до текущих минут; метки → UTC."""
    sh = _pog_shift()
    raw = list(await self._call("get_candles_advanced", asset, 60, span, int(time.time() + sh + 600)) or [])
    raw = [r for r in raw if isinstance(r, dict) and r.get("is_closed", True) is not False]
    return _pog_relabel(raw, sh)


async def _pog_history(self, asset):
    if hasattr(self.client, "get_candles_advanced"):
        try:
            rows = await _pog_adv(self, asset)
            if rows:
                _POG["n_fixed"][asset] += len(rows)
                return rows
        except Exception as e:
            _POG["err"] = f"advanced {asset}: {type(e).__name__}: {e}"
    name = "history" if hasattr(self.client, "history") else "candles"
    rows = _po_fix("history", list(await self._call(name, asset, 60) or []))[0]
    _POG["n_fixed"][asset] += len(rows)
    return _pog_relabel(rows, _pog_shift())


def _pog_fresh_df(asset):
    """Свежие свечи пары (UTC, только закрытые) с кэшем PO_GUARD_FRESH_TTL; None — не получилось."""
    hit = _POG["fresh"].get(asset)
    if hit and time.time() - hit[0] < PO_GUARD_FRESH_TTL:
        return hit[1]
    df = None
    try:
        if hasattr(PO.client, "get_candles_advanced"):
            rows = PO._run(_pog_adv(PO, asset, 4 * 3600), 30)
            df = _po_frame([{k: v for k, v in r.items() if k != "_shifted"} for r in rows]) if rows else None
    except Exception as e:
        _POG["err"] = f"fresh {asset}: {type(e).__name__}: {e}"
    _POG["fresh"][asset] = (time.time(), df)
    return df


def _pog_measure_server():
    """Время сервера PO: запрос свечей с концом «сейчас + 4 ч» — последняя метка показывает «сейчас» сервера.
    Проверка: свежие свечи после поправки совпадают с живыми (если по паре есть живые минуты)."""
    po, now = PO, time.time()
    assets = [a for a in _POG["live"] if len(_POG["live"][a]) >= 5] + ["EURUSD_otc", "AUDCAD_otc", "EURUSD"]
    for a in dict.fromkeys(assets):
        try:
            raw = list(po._run(po._call("get_candles_advanced", a, 60, 4 * 3600, int(now + 4 * 3600)), 30) or [])
        except Exception as e:
            _POG["err"] = f"server {a}: {type(e).__name__}: {e}"
            continue
        ts = [t for t in (_pog_t(r) for r in raw if isinstance(r, dict)) if t == t]
        if not ts:
            continue
        ahead = max(ts) - now
        off = int(round(ahead / 1800) * 1800) if ahead > 900 else 0
        if not 0 <= off <= 5 * 3600:
            continue
        fresh_age = now - (max(ts) - off)                                    # насколько свежа последняя свеча после поправки
        lv = _POG["live"].get(a) or {}
        bc = {int(t - off): float(r["close"]) for r in raw if isinstance(r, dict) for t in [_pog_t(r)] if t == t}
        common = [m for m in lv if m in bc]
        dev = None
        if len(common) >= 5:
            rng = [v[1] - v[2] for v in lv.values()]
            atr = float(np.median(rng)) if rng else 0.0
            dev = float(np.median([abs(bc[m] - lv[m][3]) for m in common]) / atr) if atr > 0 else None
        ok = fresh_age < 20 * 60 and (dev is None or dev <= PO_GUARD_MAX_DEV_ATR)
        _POG["srv_check"] = {"at": now, "asset": a, "offset": off, "fresh_age_min": round(fresh_age / 60, 1),
                             "dev_vs_live": None if dev is None else round(dev, 3), "common": len(common)}
        if ok:
            if off != _POG.get("srv"):
                print(f"🕒 Pocket Option: время сервера {off / 3600:+.2f} ч — свежие свечи берутся с этой поправкой "
                      f"(проверка {a}: последняя свеча {fresh_age / 60:.0f} мин назад"
                      + (f", совпадение с живыми {dev:.2f} диапазона на {len(common)} мин)" if dev is not None else ")"))
            _POG.update(srv=off, shift=off, verified=True, at=now,
                        src=f"время сервера {a}" + (", совпадает с живыми свечами" if dev is not None else ""))
            try:
                json.dump({"shift": off, "at": now, "src": "server"}, open(PO_GUARD_FILE, "w"))
            except Exception:
                pass
            return off
    return None


async def _pog_stream(self, asset):
    """Копия _POFeed._stream (c12) + перемаркировка начальной части потока (свечи до минуты подключения)."""
    while True:
        try:
            n = 0
            conn = int(time.time() // 60) * 60
            async for closed, forming in self.client.get_candles_live(asset, period=60, hours=6, max_rows=400):
                if not closed:
                    continue
                closed, forming = _po_fix("stream", list(closed), forming)
                sh = _pog_shift()
                if sh:
                    before = len([r for r in closed if isinstance(r, dict) and _pog_t(r) < conn])
                    closed = _pog_relabel(closed, sh, before=conn)
                    closed.sort(key=lambda r: _pog_t(r))
                    if n == 0:
                        _POG["n_fixed"][asset] += before
                n += 1
                self.store[asset] = (time.time(), list(closed), forming)
                self.nupd[asset] = n
                self.errors.pop(asset, None)
                if n == 1:
                    self.first[asset] = (list(closed), forming)
                    continue
                if n == 2:
                    self._log_first(asset, closed, forming)
                    self._archive(asset, closed)                         # перемаркированная история — если сдвиг проверен
                if closed[-1].get("time") != self.saved.get(asset):
                    self.saved[asset] = closed[-1].get("time")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.errors[asset] = f"{type(e).__name__}: {e}"
        await asyncio.sleep(5)


# ----------------------------- проверка сдвига по history() -----------------------------
def _pog_learn_content():
    """Сверка history() с живыми свечами (запасной способ, если get_candles_advanced нет): нужна 2+ ч живого потока."""
    po = PO
    res = {}
    for a, lv in list(_POG["live"].items()):
        if len(lv) < PO_GUARD_MIN_OVERLAP + 5:
            continue
        try:
            raw = po._run(po._call("history" if hasattr(po.client, "history") else "candles", a, 60), 120)
            raw = _po_fix("history", list(raw or []))[0]
        except Exception as e:
            _POG["err"] = f"learn {a}: {type(e).__name__}: {e}"
            continue
        bc = {int(_pog_t(r)): float(r["close"]) for r in raw if isinstance(r, dict) and _pog_t(r) == _pog_t(r)
              and r.get("close") is not None}
        live_c = {m: v[3] for m, v in lv.items()}
        rng = [v[1] - v[2] for v in lv.values()]
        atr = float(np.median(rng)) if rng else None
        sh, info = _pog_estimate(bc, live_c, atr=atr)
        _POG["learn"][a] = {"at": time.time(), "shift": sh, **(info or {})}
        if sh is not None:
            res[a] = sh
        time.sleep(1)
    if res:
        vals = collections.Counter(res.values())
        sh, k = vals.most_common(1)[0]
        if k >= max(1, len(res) // 2 + (len(res) > 1)):                      # большинство пар согласны
            if sh != _POG["shift"]:
                print(f"🕒 Pocket Option: сдвиг меток пачек свечей {sh / 3600:+.2f} ч (проверено по живым свечам, пар: {k})")
            _POG.update(shift=sh, verified=True, at=time.time(), src=f"проверено по живым свечам, пар: {k}")
            try:
                json.dump({"shift": sh, "at": time.time(), "pairs": res}, open(PO_GUARD_FILE, "w"))
            except Exception:
                pass


def _pog_learn_once():
    """Раз в PO_GUARD_LEARN_MIN минут: время сервера (get_candles_advanced), иначе — сверка history() с живыми свечами."""
    if hasattr(PO.client, "get_candles_advanced") and _pog_measure_server() is not None:
        return
    _pog_learn_content()


def _pog_learner():
    time.sleep(60)
    while True:
        try:
            _pog_learn_once()
        except Exception as e:
            _POG["err"] = f"learner: {type(e).__name__}: {e}"
        time.sleep(PO_GUARD_LEARN_MIN * 60)


# ----------------------------- анализ: без разрывов в последних минутах -----------------------------
if not getattr(_POFeed.get_hist, "_pog", False):                         # исходный get_hist из c12 (после перезапуска c12 — новый)
    _POFeed._pog_base_get_hist = _POFeed.get_hist


def _pog_m1(self, symbol, exchange, n_bars, **kw):
    """M1 из всех источников: свечи брокера (точные OHLC, отстают на 6–9 мин) → поток/архив из c12 →
    живые минуты из формирующейся свечи (до последней закрытой минуты) → архив. Только закрытые минуты."""
    cols = ["open", "high", "low", "close", "volume"]
    try:
        df = self._pog_base_get_hist(symbol, exchange, Interval.in_1_minute, n_bars, **kw)
    except Exception as e:
        df, err = None, e
    else:
        err = None
    parts = []
    fr = _pog_fresh_df(symbol)
    if fr is not None and not fr.empty:
        parts.append(fr)
    if df is not None and not df.empty:
        parts.append(df)
    lv = _POG["live"].get(symbol)
    if lv:
        parts.append(pd.DataFrame([list(v) + [0.0] for v in list(lv.values())], columns=cols,
                                  index=pd.to_datetime(list(lv.keys()), unit="s")))
    ar = self._arch_get(symbol)
    if ar is not None and not ar.empty:
        parts.append(ar.tail(n_bars + 300))
    if not parts:
        if err is not None:
            raise err
        return None
    comb = pd.concat([p.reindex(columns=cols) for p in parts])
    comb.index = pd.DatetimeIndex(comb.index)
    if comb.index.tz is not None:
        comb.index = comb.index.tz_convert(None)
    comb = comb[~comb.index.duplicated(keep="first")].sort_index()
    comb = comb[comb.index <= pd.Timestamp.utcnow().tz_localize(None).floor("min") - pd.Timedelta(minutes=1)]
    comb.index.name = "datetime"                                     # бот читает df.reset_index()["datetime"]
    return comb.tail(n_bars)


def _pog_get_hist(self, symbol, exchange=None, interval=None, n_bars=300, **kw):
    """v4 (17.12): M1 — склейка всех источников (_pog_m1). M5/M15 — из той же склеенной M1, иначе старшие
    таймфреймы брались из начальной пачки потока и отставали на часы («Нет свежих котировок» на M15)."""
    period = self._PERIOD.get(interval, 60)
    k = max(1, period // 60)
    df = _pog_m1(self, symbol, exchange, n_bars * k + k, **kw)
    if df is None or df.empty:
        return df
    if k == 1:
        if PO_GUARD_MIN_CONT and n_bars <= 300:
            tail = df.index[-PO_GUARD_MIN_CONT:]
            if len(tail) < PO_GUARD_MIN_CONT or (tail.to_series().diff() > pd.Timedelta(minutes=PO_GUARD_MAX_GAP_MIN)).any():
                _POG["blocked"][symbol] += 1
                raise RuntimeError(f"Pocket Option: по {symbol} нет {PO_GUARD_MIN_CONT} мин непрерывной истории")
        return df.tail(n_bars)
    rs = df.resample(f"{k}min", label="left", closed="left")
    out = rs.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    cnt = rs["close"].count().reindex(out.index)
    for _ in range(2):        # 19.12: последние свечи M5/M15 — только полные (все k минут): формирующаяся и та, чья
        if len(out) and cnt.iloc[len(out) - 1] < k:   # последняя минута ещё не пришла, не попадают в анализ
            out, cnt = out.iloc[:-1], cnt.iloc[:-1]
    out.index.name = "datetime"
    return out.tail(n_bars)


# ----------------------------- подключение -----------------------------
try:                                                                         # сдвиг, проверенный в прошлом запуске (≤ 24 ч)
    _j = json.load(open(PO_GUARD_FILE))
    if _POG["shift"] is None and time.time() - float(_j.get("at", 0)) < 86400:
        _POG.update(shift=int(_j["shift"]), verified=True, at=float(_j["at"]), src="из прошлого запуска")
except Exception:
    pass

_POFeed._archive = _pog_archive
_POFeed._history = _pog_history
_POFeed._stream = _pog_stream
_pog_fr = _POFeed.__dict__.get("_fresh")
if not getattr(getattr(_pog_fr, "__func__", _pog_fr), "_pog", False):
    _POFeed._pog_base_fresh = _POFeed.__dict__["_fresh"]


def _pog_fresh_st(st):
    """v3: закрытые свечи потока PO — только начальная пачка (не растут после подключения), живая только формирующаяся.
    Поток свежий, если по нему есть живая свеча последней закрытой минуты (собирается из формирующейся)."""
    base = _POFeed._pog_base_fresh
    base = base.__func__ if isinstance(base, staticmethod) else base
    if base(st):
        return True
    a = next((k for k, v in list(PO.store.items()) if v is st), None)
    if a is None or st is None or time.time() - st[0] > 15:
        return False
    now = time.time()
    need = int(now // 60) * 60 - 60 - (60 if now % 60 < 3 else 0)
    lv = _POG["live"].get(a)
    return bool(lv) and max(lv) >= need


_pog_fresh_st._pog = True
_POFeed._fresh = staticmethod(_pog_fresh_st)
_pog_get_hist._pog = True
_POFeed.get_hist = _pog_get_hist
_POFeed._pog_ver = 4
if not globals().get("_POG_THREADS"):
    threading.Thread(target=_pog_poll, daemon=True, name="po-guard-poll").start()
    threading.Thread(target=_pog_learner, daemon=True, name="po-guard-learn").start()
    _POG_THREADS = True


def _pog_first_check():
    time.sleep(3)
    try:
        _pog_learn_once()
    except Exception as e:
        _POG["err"] = f"first check: {type(e).__name__}: {e}"


threading.Thread(target=_pog_first_check, daemon=True, name="po-guard-first").start()
for _a in list(getattr(PO, "tasks", {}) or {}):                             # открытые потоки — заново, уже с новой логикой
    try:
        PO._close(_a)
    except Exception:
        pass


def po_time_guard_status():
    s = _POG["shift"]
    sc = _POG.get("srv_check") or {}
    lines = [f"🕒 Защита времени свечей PO: сдвиг пачек {(_pog_shift()) / 3600:+.2f} ч — "
             + (f"ПРОВЕРЕН ({_POG['src']}, {time.strftime('%d.%m %H:%M', time.gmtime(_POG['at']))} UTC)" if _POG["verified"]
                else "НЕ проверен (принят наблюдаемый; пачки в архив не пишутся, проверка — когда живой поток пары идёт > 2 ч)"),
             f"Живых свечей записано: {sum(_POG['n_live'].values())} | свечей пачек перемаркировано: {sum(_POG['n_fixed'].values())} "
             f"| записано в архив: {sum(_POG['n_arch'].values())} | не записано (сдвиг не проверен): {sum(_POG['n_skip'].values())}",
             f"Анализ пропущен (нет {PO_GUARD_MIN_CONT} мин непрерывной истории): {sum(_POG['blocked'].values())} раз"]
    if sc:
        lines.append(f"  время сервера ({time.strftime('%H:%M', time.gmtime(sc['at']))}, {sc['asset']}): {sc['offset'] / 3600:+.2f} ч, "
                     f"последняя свежая свеча {sc['fresh_age_min']} мин назад, совпадение с живыми "
                     + (f"{sc['dev_vs_live']} диапазона на {sc['common']} мин" if sc['dev_vs_live'] is not None else "— (нет общих минут)"))
    for a, r in sorted(_POG["learn"].items()):
        lines.append(f"  проверка {a} {time.strftime('%H:%M', time.gmtime(r['at']))}: "
                     + (f"сдвиг {r['shift'] / 3600:+.2f} ч (расхождение {r.get('dev')} диапазона, общих минут {r.get('n')})"
                        if r.get("shift") is not None else f"не определён ({ {k: v for k, v in r.items() if k not in ('at', 'shift')} })"))
    if _POG["err"]:
        lines.append("  последняя ошибка: " + _POG["err"])
    return "\n".join(lines)


def po_archive_reset():
    """Испорченный архив свечей → PO/candles_bad_<дата время> (не удаляется — удалите сами, когда убедитесь),
    сбор начинается заново: живые свечи сразу, пачки history — после проверки сдвига."""
    src = os.path.join(_PO_DIR, "candles")
    dst = os.path.join(_PO_DIR, f"candles_bad_{time.strftime('%Y%m%d_%H%M', time.gmtime())}")
    with PO.alock:
        if os.path.isdir(src):
            shutil.move(src, dst)
        os.makedirs(src, exist_ok=True)
        PO.arch.clear()
        PO.frows.clear()
    print(f"🗑 Архив свечей перенесён в {dst}. Сбор начат заново. Центр решений и исследования — после накопления истории "
          f"(центру нужно ≥ 1000 свечей M1 по паре, ≈ 17 ч живого потока).")


print(f"🕒 Защита времени свечей PO подключена: сдвиг пачек {_pog_shift() / 3600:+.2f} ч "
      f"({'проверен' if _POG['verified'] else 'не проверен — пачки в архив не пишутся'}), "
      f"анализ — при {PO_GUARD_MIN_CONT} мин непрерывной истории. print(po_time_guard_status())")
