# ==================== ЗАПИСЬ ТИКОВ POCKET OPTION (16.12.2026) ====================
# Данные для квант-модели с тиковыми признаками (проверка на тиках Dukascopy: +3,5 пункта к точности).
# Каждое обновление живого потока M1 выбранных пар = тик: время получения (UTC, мс) и текущая цена.
# Потоки этих пар держатся открытыми всегда и занимают место в PO_MAX_STREAMS (c12),
# поэтому автосканер берёт на столько же пар меньше (иначе часть его сигналов остаётся без живой цены и result_live).
# Файлы: PO/ticks_po/{АКТИВ}_{ГГГГММДД}.csv; прошедшие дни сжимаются в .csv.gz (примерно в 7 раз меньше).
# 24.12: в памяти держатся последние минуты тиков всех открытых потоков (снимок Fable, c14b), в файл пишутся только PO_TICK_PAIRS.
# print(po_ticks_status()) — сколько тиков записано. Запись идёт только пока бот работает.
import os, time, threading, collections, gzip, shutil

PO_TICK_PAIRS = ["EUR/USD", "EUR/USD OTC", "AUD/CAD OTC"]   # [] — запись выключена; 22.12: включена для проверки микродвижений
PO_FROZEN_SEC = 300                # 26.12: цена реальной пары стоит дольше — рынок закрыт: ни тики, ни свечи в архив не пишутся
PO_TICK_DIR   = os.path.join(os.path.dirname(LOG_FILE), "ticks_po")

_PO_TICK_BUF = globals().get("_PO_TICK_BUF") or {}               # актив → очередь (время мс, цена) до записи на Диск
_PO_TICK_LAST = globals().get("_PO_TICK_LAST") or {}              # 24.12: последние минуты тиков в памяти — для снимка Fable (c14b)
_PO_TICK_N = globals().get("_PO_TICK_N") or {}                    # сколько тиков записано по активу с запуска
_PO_TICK_SEEN = globals().get("_PO_TICK_SEEN") or {}              # время последнего записанного обновления потока
_PO_TICK_MOVE = globals().get("_PO_TICK_MOVE") or {}              # актив → (цена, с какого времени она не меняется)


def _po_frozen(asset, now=None):
    """Рынок реальной пары закрыт: цена не меняется дольше PO_FROZEN_SEC. Pocket Option и в выходные шлёт последнюю цену,
    из неё получались «плоские» свечи: они скрывали перерыв в торгах от признаков и обучения. OTC торгуется всегда."""
    mv = _PO_TICK_MOVE.get(asset)
    return mv is not None and not asset.endswith("_otc") and (time.time() if now is None else now) - mv[1] > PO_FROZEN_SEC


def _po_tick_assets():
    return {PAIR_MAP[p][0] for p in PO_TICK_PAIRS if p in globals().get("PAIR_MAP", {})}


def _po_tick_poll():
    """10 раз в секунду: новое обновление открытого потока → тик в память, у PO_TICK_PAIRS — ещё и в очередь на Диск."""
    while True:
        try:
            po = globals().get("PO")
            store = getattr(po, "store", {}) if po is not None else {}
            to_file = _po_tick_assets()
            for a, st in list(store.items()):
                if not st or st[0] == _PO_TICK_SEEN.get(a):
                    continue
                _PO_TICK_SEEN[a] = st[0]
                forming = st[2]
                try:
                    px = float(forming.get("close"))
                except Exception:
                    continue
                if _PO_TICK_MOVE.get(a, (None,))[0] != px:
                    _PO_TICK_MOVE[a] = (px, st[0])
                tick = (int(st[0] * 1000), px)
                if a in to_file and not _po_frozen(a, st[0]):
                    _PO_TICK_BUF.setdefault(a, collections.deque()).append(tick)
                _PO_TICK_LAST.setdefault(a, collections.deque(maxlen=3000)).append(tick)   # не меньше 5 минут
        except Exception:
            pass
        time.sleep(0.1)


def _po_tick_flush():
    os.makedirs(PO_TICK_DIR, exist_ok=True)
    for a, buf in list(_PO_TICK_BUF.items()):
        rows = []
        while buf:
            rows.append(buf.popleft())
        by_day = {}
        for ms, px in rows:
            by_day.setdefault(time.strftime("%Y%m%d", time.gmtime(ms / 1000)), []).append(f"{ms},{px}")
        for day, lines in by_day.items():
            f = os.path.join(PO_TICK_DIR, f"{a}_{day}.csv")
            new = not os.path.exists(f)
            with open(f, "a") as fh:
                fh.write(("ts_ms,price\n" if new else "") + "\n".join(lines) + "\n")
        _PO_TICK_N[a] = _PO_TICK_N.get(a, 0) + len(rows)


def _po_tick_pack():
    """Файлы прошедших дней (UTC) сжимаются в .csv.gz, исходный .csv удаляется. Файл текущего дня не трогается."""
    today = time.strftime("%Y%m%d", time.gmtime())
    if not os.path.isdir(PO_TICK_DIR):
        return
    for name in os.listdir(PO_TICK_DIR):
        if not name.endswith(".csv") or name[-12:-4] >= today:
            continue
        src = os.path.join(PO_TICK_DIR, name)
        dst = src + ".gz"
        try:
            if os.path.exists(dst):                              # архив за этот день уже есть — дописываем без заголовка
                with gzip.open(dst, "ab") as fo, open(src, "rb") as fi:
                    next(fi, None)
                    shutil.copyfileobj(fi, fo)
            else:
                with open(src, "rb") as fi, gzip.open(dst + ".part", "wb", compresslevel=6) as fo:
                    shutil.copyfileobj(fi, fo)
                os.replace(dst + ".part", dst)
            os.remove(src)
        except Exception as e:
            print(f"⚠️ ticks: не удалось сжать {name}: {e}")


def _po_tick_loop():
    """Раз в 30 с: держит потоки PO_TICK_PAIRS открытыми, дописывает тики на Диск, сжимает прошедшие дни."""
    while True:
        try:
            po = globals().get("PO")
            if po is not None and getattr(po, "state", "") == "ok":
                for a in _po_tick_assets():
                    # рынок закрыт: место в PO_MAX_STREAMS не держим, поток отдаётся другой паре; закрылся — раз в 30 мин проверяем рынок
                    if _po_frozen(a) and (a in po.store or time.time() - _PO_TICK_SEEN.get(a, 0) < 1800):
                        continue
                    po.last_use[a] = time.time() + 600           # не закрывать как простаивающий
                    t = po.tasks.get(a)
                    if t is None or t.done() or a not in po.store:
                        try:
                            po._live(a)
                        except Exception:
                            pass
            _po_tick_flush()
            _po_tick_pack()
        except Exception as e:
            print("⚠️ ticks:", e)
        time.sleep(30)


def po_ticks_status():
    """print(po_ticks_status()) — сколько тиков записано по каждой паре с запуска."""
    if not PO_TICK_PAIRS:
        return "Запись тиков выключена (PO_TICK_PAIRS = [])"
    store = getattr(globals().get("PO"), "store", {})
    lines = [f"Тики Pocket Option → {PO_TICK_DIR}"]
    for p in PO_TICK_PAIRS:
        a = PAIR_MAP[p][0] if p in globals().get("PAIR_MAP", {}) else None
        lines.append(f"  {p} ({a}): {_PO_TICK_N.get(a, 0)} тиков с запуска, {'поток открыт' if a in store else 'потока нет'}")
    return "\n".join(lines)


# 16.12: лимит PO_MAX_STREAMS общий — пары для тиков, которых нет в списке автосканера, отнимают у него места.
_PO_ALLOWED_BASE = getattr(_po_allowed, "_base", _po_allowed)


def _po_allowed():
    s = _PO_ALLOWED_BASE()
    extra = [p for p in PO_TICK_PAIRS if p not in s]
    order = sorted(s, key=lambda p: (_is_otc(p), -(PO.payout(p) or 0)))     # сначала реальные, потом по выплате
    if extra:
        order = order[:max(0, PO_MAX_STREAMS - len(extra))]
    # 17.12: пара берётся в автосканер, только если у неё есть живой поток или для него есть место. Иначе при смене набора
    # пар (07:00 — открытие реальных, смена выплат) новые пары шли по разовому снимку истории: сигнал без живой цены
    # и без итога (result_live). Теперь новая пара ждёт, пока старый поток освободится (не нужен 120 с).
    tasks = getattr(PO, "tasks", {}) or {}
    now = time.time()
    active = {a for a, t in list(tasks.items()) if not t.done()}
    free = PO_MAX_STREAMS - len(active) + sum(1 for a in active if now - PO.last_use.get(a, 0) >= 120)
    out = []
    hold = now + 60 * int(globals().get("SCAN_EVERY_MIN", 1) or 1)     # 17.12: до следующего прохода автосканера
    for p in order:
        a = PAIR_MAP.get(p, (None,))[0]
        if a in active:
            out.append(p)
            # автосканер смотрит пару раз в SCAN_EVERY_MIN минут, а поток считается ненужным через 120 с —
            # без этого между проходами потоки пар автосканера закрывались под другие пары и открывались заново
            # (сигнал без живой цены и без result_live)
            PO.last_use[a] = max(PO.last_use.get(a, 0), hold)
        elif free > 0:
            out.append(p)
            free -= 1
    return set(out)

_po_allowed._base = _PO_ALLOWED_BASE


for _name, _target in (("po-ticks-rec", _po_tick_poll), ("po-ticks", _po_tick_loop)):
    if not any(t.name == _name and t.is_alive() for t in threading.enumerate()):
        threading.Thread(target=_target, daemon=True, name=_name).start()
print(f"✅ Тики: в памяти — все открытые потоки, в файл — {', '.join(PO_TICK_PAIRS) or 'ничего'}" + (f" → {PO_TICK_DIR}" if PO_TICK_PAIRS else ""))
