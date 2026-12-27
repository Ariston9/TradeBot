# ======================================================================
# FABLE RUNTIME (24.12): сигнал Claude Fable 5.2 по кнопке в Telegram. Расчёт — wog/fable_center.py.
# Под списком пар — раздел «🧠 FABLE»: частые пары (FABLE_PAIRS), «📋 Все пары» — весь список WOG, и срок сделки 1, 2, 3 или 5 мин. Нажатие на пару = один платный запрос:
# снимок рынка → ответ модели (покупать / продавать) → предел цены входа и срок сигнала, пометка слабых сигналов кодом → сообщение → исход по живой цене в журнал
# fable_runtime.sqlite3. Сама модель ничего не запускает: без нажатия запросов нет. На сигналы WOG и автосканер не влияет.
#
# Ключ: Colab → слева «🔑 Секреты» → ANTHROPIC_API_KEY (доступ для ноутбука — включить).
#   fable_ping()                # проверить ключ одним коротким запросом (~$0.001)
#   print(fable_status())       # сколько ответов, расход сегодня, последняя ошибка
#   print(fable_report())       # итоги против безубытка
#   print(fable_last(5))        # последние ответы с причинами
# ======================================================================
import os, threading, importlib, time, json, asyncio
import pandas as pd

FABLE_MODEL = "claude-fable-5-2"
FABLE_PAIRS = ["EUR/USD", "EUR/USD OTC", "AUD/CAD OTC"]   # частые пары: кнопки сразу под списком WOG; остальные — под «📋 Все пары»
FABLE_EXPIRY_MIN = None            # срок сделки: 1, 2, 3 или 5 мин, меняется кнопкой; None — как у сигналов бота (FORCED_EXPIRY_MIN)
FABLE_DAILY_USD = 3.0              # лимит расхода в сутки (UTC); при ~$0.04 за ответ ≈ 75 ответов
FABLE_EFFORT = "high"              # глубина размышления: low / medium / high (меньше — быстрее и дешевле)
FABLE_TIMEOUT_SEC = 25
FABLE_BARS = 2400                  # свечей M1 для снимка: 40 ч, чтобы хватило на тренд M30
FABLE_HIST_BARS = 100000           # 27.12: свечей M1 из архива для дальних уровней и статистики похожих ситуаций
FABLE_PEERS = 4                    # 27.12: реальные пары — до стольких других пар на каждую валюту
FABLE_PEERS_SEC = 4                # и сколько секунд их ждать
FABLE_VOTES = os.path.join(os.path.dirname(LOG_FILE), "fable_runtime.sqlite3")     # старый fable_votes.sqlite3 (4 ответа) не трогается

import wog.fable_center as _fb
importlib.reload(_fb)
_fb.CFG["min_payout"] = PO_MIN_PAYOUT
FABLE_J = _fb.FableJournal(FABLE_VOTES)
_FB_CNT = {"asked": 0, "ok": 0, "errors": 0, "last_err": "", "since": pd.Timestamp.now(tz="UTC")}
_FB_CLIENT = {"c": None, "err": ""}
_FB_RUN = set()                    # пары, по которым ждём ответ модели


def _fable_client():
    if _FB_CLIENT["c"] is None:
        _FB_CLIENT["err"] = ""                                      # ключ могли добавить после прошлой попытки
        try:
            try:
                import anthropic
            except ImportError:
                import subprocess, sys
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "anthropic"], check=True)
                import anthropic
            key = ""
            try:
                from google.colab import userdata
                key = userdata.get("ANTHROPIC_API_KEY") or ""
            except Exception:
                key = os.environ.get("ANTHROPIC_API_KEY", "")
            if not key:
                _FB_CLIENT["err"] = "нет секрета ANTHROPIC_API_KEY в Colab"
            else:
                _FB_CLIENT["c"] = anthropic.Anthropic(api_key=key, timeout=FABLE_TIMEOUT_SEC, max_retries=0)
        except Exception as e:
            _FB_CLIENT["err"] = f"{type(e).__name__}: {e}"
    return _FB_CLIENT["c"]


def _fable_expiry():
    """Срок сделки. Не 1, 2, 3 или 5 мин — None: молча подменять его нельзя."""
    h = FABLE_EXPIRY_MIN or globals().get("FORCED_EXPIRY_MIN") or 1
    return int(h) if h in _fb.EXPIRIES else None


def _fable_all():
    """Все пары WOG: реальные и OTC (список строит c12)."""
    return [p for p in EVERY_CANDLE_PAIRS if p in PAIR_MAP]


def _fable_m1(pair):
    """(закрытые свечи M1, время закрытия последней). (None, None) — последней свечи ещё нет или в последнем часе разрыв."""
    for _ in range(3):
        time.sleep(max(0.0, 3 - time.time() % 60))                  # первые 3 с минуты поток ещё может отдать прошлую свечу
        df, _err = _fetch_hist(pair, "1min", FABLE_BARS)
        df = _closed_only(df, 1)
        if df is not None and len(df) >= 400:
            t = pd.to_datetime(df["dt_utc"], utc=True)
            bar_close = t.iloc[-1] + pd.Timedelta(minutes=1)
            if 0 <= time.time() - bar_close.timestamp() < 62:
                return (df, bar_close) if t.iloc[-1] - t.iloc[-60] <= pd.Timedelta(minutes=64) else (None, None)
        time.sleep(1.5)
    return None, None


def _fable_peers_start(pair):
    """Реальная пара: в фоне собирает закрытые свечи M1 других пар с теми же валютами. → (потоки, {пара: свечи})."""
    got, th = {}, []
    if _is_otc(pair):
        return th, got
    pairs = [p for p in _fable_all() if not _is_otc(p) and p != pair]
    pairs.sort(key=lambda p: PAIR_MAP[p][0] not in PO.store)         # сначала пары с открытым потоком: их свечи уже есть
    take = list(dict.fromkeys(p for cur in pair.split("/") for p in [q for q in pairs if cur in q.split("/")][:FABLE_PEERS]))

    def one(p):
        try:
            asset = PAIR_MAP[p][0]
            if asset in PO.bad:                                     # цены потока и history расходятся
                return
            st = PO.store.get(asset)
            if not st or time.time() - st[0] > 10:
                st = PO._snapshot(asset, archive=False)
            df = _po_frame(st[1])
            if df is not None:
                got[p] = df.tail(300).tz_localize("UTC")
        except Exception as e:
            _FB_CNT["extra_err"] = f"{p}: {type(e).__name__}: {e}"[:200]
    for p in take:
        th.append(threading.Thread(target=one, args=(p,), daemon=True, name="fable-peer"))
        th[-1].start()
    return th, got


def _fable_extra(pair, m1, bar_close, expiry, peers):
    """Дальние уровни, похожие ситуации и движение валют. Не успело или не посчиталось — null, запрос идёт без них."""
    t0 = time.time()
    hist, _err = _fetch_hist(pair, "1min", FABLE_HIST_BARS)
    for t in peers[0]:
        t.join(max(0.0, FABLE_PEERS_SEC - (time.time() - t0)))
    atr = float(_fb._atr(_fb._stitch(m1)).iloc[-1])
    if hist is None or not atr > 0:
        hist = m1
    out, err = _fb.extra_block(pair, hist, atr if atr > 0 else 1e-9, expiry, dict(peers[1]), bar_close)
    if err:
        _FB_CNT["extra_err"] = f"{pair}: {'; '.join(err)}"[:200]
    print(f"🧠 {pair}: доп. данные за {time.time() - t0:.1f} с, есть: {', '.join(k for k, v in out.items() if v) or 'ничего'}" + (f" | {err}" if err else ""))
    return out


def _fable_hold(pair, until):
    """Поток пары не закрывать до until (с)."""
    a = PAIR_MAP[pair][0]
    PO.last_use[a] = max(PO.last_use.get(a, 0), until + 5)


def _fable_price_at(pair, when):
    """Живая цена в момент when (с). None — поток молчит."""
    time.sleep(max(0.0, when - time.time()))
    return _po_live_price(pair)[0]


# ---------------------- текст сообщений ------------------------------
_FB_SIDE = {"BUY": "🔼 ПОКУПАТЬ 🟢", "SELL": "🔽 ПРОДАВАТЬ 🔴"}


def _fable_title(pair, expiry):
    return f"🧠 FABLE · {pair} · {expiry} мин"


def _fable_text(row):
    """Сообщение по ответу модели: всегда сторона; слабый сигнал — с пометкой."""
    p = max(row["p_up"], 1 - row["p_up"]) * 100
    be = _fb._mk.breakeven(row["pair"], row["payout"]) * 100
    buy = row["side"] == "BUY"
    limit = row["max_entry_price"] if buy else row["min_entry_price"]
    until = f"{pd.Timestamp(row['valid_until']):%H:%M:%S} UTC"
    if row["final"] == "REJECTED":
        L = ["⛔ СДЕЛКА ОТКЛОНЕНА", f"Почему: {_fb.REJECT_RU[row['blocks'].split(',')[0]]}", f"Прогноз: {_FB_SIDE[row['side']]}",
             f"Цена анализа: {_fmt_px(row['reference_price'])}", f"{'Максимальная цена BUY' if buy else 'Минимальная цена SELL'}: {_fmt_px(limit)}",
             f"Текущая цена: {_fmt_px(row['price'])}", f"Сигнал действовал до {until}"]
        return _fable_title(row["pair"], row["expiry"]) + "\n\n" + "\n".join(L)
    L = [_FB_SIDE[row["side"]], f"💵 Цена: {_fmt_px(row['price'])} (цена анализа {_fmt_px(row['reference_price'])})",
         f"🚧 Входить не {'дороже' if buy else 'дешевле'} {_fmt_px(limit)} и до {until}",
         f"📊 Оценка модели: {'рост' if row['side'] == 'BUY' else 'падение'} {round(p, 1):g}%, для безубытка нужно больше {be:.1f}%"]
    if row["blocks"]:
        L.append("⚠️ Слабый сигнал: " + ", ".join(_fb.BLOCK_RU[b] for b in row["blocks"].split(",")))
    L.append(f"💬 {row['reason']}")
    return _fable_title(row["pair"], row["expiry"]) + "\n\n" + "\n".join(L)


_FB_RES = {"WIN": "✅ Плюс", "LOSE": "❌ Минус", "DRAW": "➖ Возврат, цена не изменилась", "NO_LIVE": "❔ Итога нет: поток цены прервался"}


# ---------------------- один запрос ----------------------------------
def _fable_cycle(pair, expiry, say, free=lambda: None):
    """Снимок → ответ → проверка → сообщение → исход. say(текст, **поля) — заменить текст сообщения,
    поля (row, note, result, exit) — для веб-панели (c16); free() — по паре можно спрашивать снова."""
    t0 = time.time()
    no = lambda why: say(f"{_fable_title(pair, expiry)}\n\n⚠️ {why}")
    pay = PO.payout(pair)
    if pay is None:
        return no("Пары нет на Pocket Option или рынок закрыт")
    pay = pay if pay > 0 else None                                  # выплата неизвестна — считается обычной для рынка
    if pay is not None and pay < _fb.CFG["min_payout"]:
        return no(f"Выплата {pay:.0f}% ниже {_fb.CFG['min_payout']}%")
    if FABLE_J.spent_today() >= FABLE_DAILY_USD:
        return no(f"Дневной лимит расхода ${FABLE_DAILY_USD:.2f} исчерпан, новый день — в 00:00 UTC")
    client = _fable_client()
    if client is None:
        return no(_FB_CLIENT["err"])
    peers = _fable_peers_start(pair)                                # свечи других пар с теми же валютами: собираются, пока готовятся свои
    m1, bar_close = _fable_m1(pair)
    extra = _fable_extra(pair, m1, bar_close, expiry, peers) if m1 is not None else {}
    px_ask, _ = _po_live_price(pair)                                # цена анализа — после всей подготовки
    if m1 is None or px_ask is None:
        full = PAIR_MAP[pair][0] not in PO.store and len(PO.store) >= PO_MAX_STREAMS
        return no(f"Заняты все {PO_MAX_STREAMS} потоков цен, попробуйте через 2–3 минуты" if full else
                  "Нет свежих свечей" if m1 is None else "Нет живой цены, попробуйте через минуту")
    st = PO.store.get(PAIR_MAP[pair][0])
    live = st[2] if st and isinstance(st[2], dict) else {}
    t_ask = time.time()
    payload, atr = _fb.build_payload(pair, m1, px_ask, t_ask - bar_close.timestamp(), pay, expiry, live,
                                    list(_PO_TICK_LAST.get(PAIR_MAP[pair][0], ())), t_ask * 1000)
    payload.update(extra)
    _FB_CNT["asked"] += 1
    d, u, lat = _fb.ask(client, payload, model=FABLE_MODEL, effort=FABLE_EFFORT)

    now = time.time()                                               # цена входа — когда ответ уже получен
    px, _ = _po_live_price(pair)
    delay = now - t_ask
    shown = lambda v: float(_fmt_px(v))                             # сверяем цены такими, какими их видит человек
    lim = {k: v if k == "valid_until" else shown(v) for k, v in _fb.entry_limits(d, px_ask, atr, t_ask).items()}
    bad = "NO_LIVE" if px is None else _fb.rejected(d["side"], lim, shown(px), now)       # модель повторно не спрашиваем
    blocks = ([bad] if bad else []) + _fb.check(d, pair, pay)
    final = "BLOCKED" if px is None else "REJECTED" if bad else "TRADE"
    iso = pd.Timestamp(now, unit="s", tz="UTC").isoformat()
    row = {"ts": iso, "pair": pair, "otc": int(pair.endswith(" OTC")), "bar_close": bar_close.isoformat(), "expiry": expiry, "model": FABLE_MODEL,
           "version": _fb.version(FABLE_EFFORT, FABLE_MODEL), "p_up": d["p_up"], "action": d["action"], "side": d["side"], "reason": d["reason"], **lim,
           "valid_until": pd.Timestamp(lim["valid_until"], unit="s", tz="UTC").isoformat(), "payout": pay, "atr": atr, "ask_price": px_ask, "delay_sec": round(delay, 1),
           "latency_sec": round(lat, 2), "price": px, "price_ts": iso, "final": final, "blocks": ",".join(blocks) or None,
           "in_tok": u.input_tokens, "out_tok": u.output_tokens, "cache_r": u.cache_read_input_tokens or 0,
           "cache_w": u.cache_creation_input_tokens or 0, "cost_usd": round(_fb.cost_usd(u), 5), "payload": json.dumps(payload, ensure_ascii=False)}
    text = _fable_text(row) if px is not None else f"{_fable_title(pair, expiry)}\n\n⚠️ Пока модель отвечала, живая цена пропала. Попробуйте ещё раз"
    say(text, row=row)                                              # сначала сообщение: вход ждёт, журнал — нет
    rowid = FABLE_J.log(row)
    _FB_CNT["ok"] += 1
    print(f"🧠 FABLE [{pair}] {d['action']} {expiry} мин, рост {d['p_up'] * 100:.0f}% · {final}"
          + (f" ⚠️ {', '.join(_fb.BLOCK_RU[b] for b in blocks)}" if blocks else "") + f" · от нажатия {now - t0:.0f} с")
    free()

    end = now + expiry * 60
    _fable_hold(pair, end)
    note = ""
    while final == "TRADE" and not note:                            # пока сигнал действует, следим за допуском: вход делает человек
        time.sleep(0.2)
        t, (p, _) = time.time(), _po_live_price(pair)
        why = "EXPIRED" if t > lim["valid_until"] else p is not None and _fb.rejected(d["side"], lim, shown(p), t)
        if why:
            note = ("⌛ Срок сигнала вышел, больше не входить" if why == "EXPIRED" else f"⛔ Больше не входить: цена {_fmt_px(p)} вышла за предел")
            say(f"{text}\n\n{note}", note=note)
    x = _fable_price_at(pair, end)
    res = _fb.result(d["side"], px, x)
    FABLE_J.update(rowid, exit_price=x, result=res)
    if final == "TRADE":
        say(f"{text}\n\n{note}\n\n{_FB_RES[res]}" + (f": {_fmt_px(px)} → {_fmt_px(x)}" if x is not None else ""), result=res, exit=x)


def _fable_safe(pair, expiry, say):
    """Проход в своём потоке. Ошибка — в журнал и в чат."""
    try:
        _fable_cycle(pair, expiry, say, lambda: _FB_RUN.discard(pair))
    except Exception as e:
        _FB_CNT["errors"] += 1
        _FB_CNT["last_err"] = f"{pair}: {type(e).__name__}: {e}"[:300]
        u = getattr(e, "usage", None)
        FABLE_J.log_error(pair, f"{type(e).__name__}: {e}", _fb.cost_usd(u) if u is not None else 0.0)
        say(f"{_fable_title(pair, expiry)}\n\n❌ Ответа нет: {type(e).__name__}: {str(e)[:200]}")
    finally:
        _FB_RUN.discard(pair)


def _fable_start(pair, expiry, say):
    """Проход в фоне: один на пару, кто бы ни нажал — Telegram или веб-панель."""
    threading.Thread(target=_fable_safe, args=(pair, expiry, say), daemon=True, name="fable-cycle").start()


# ---------------------- Telegram --------------------------------------
def _fable_rows(src="F", pair=""):
    """Кнопки Fable. src: M — в общем списке пар (kb_main, c12), F — под сообщением Fable (pair — его пара), L — все пары WOG."""
    def btn(p):
        v = PO.payout(p)
        return InlineKeyboardButton(text=f"🧠 {p}" + (f" {v:.0f}%" if v is not None and v >= 0 else " —" if v is None else ""), callback_data=f"FBL|P|{p}")

    def grid(ps, n):
        return [[btn(p) for p in ps[k:k + n]] for k in range(0, len(ps), n)]
    h, every = _fable_expiry(), _fable_all()
    if src == "L":
        otc = sorted((p for p in every if _is_otc(p) and (PO.payout(p) or 0) >= PO_MIN_PAYOUT), key=lambda p: -PO.payout(p))
        rows = grid([p for p in every if not _is_otc(p)] + otc, 2)
    else:
        rows = grid([p for p in dict.fromkeys([pair, *FABLE_PAIRS]) if p in every], 2)
        rows.append([InlineKeyboardButton(text="📋 Все пары", callback_data="FBL|L")])
    return rows + [[InlineKeyboardButton(text=f"{'✅ ' if e == h else ''}{e} мин", callback_data=f"FBL|E|{e}|{src}|{pair}") for e in _fb.EXPIRIES]]


async def _fable_press(cb):
    """Нажатие кнопки Fable: пара — запрос, срок — только выбор."""
    global FABLE_EXPIRY_MIN
    if not _po_is_admin(cb):                                        # запросы платные
        return await cb.answer("Нет доступа", show_alert=True)
    _, what, arg, src, pair = (cb.data.split("|") + ["", "", ""])[:5]
    if what == "L":
        await cb.answer()
        return await cb.message.answer(f"🧠 FABLE · все пары (OTC — с выплатой от {PO_MIN_PAYOUT}%)\n\nНажатие на пару — один платный запрос. Сначала проверьте срок в нижнем ряду.",
                                       reply_markup=InlineKeyboardMarkup(inline_keyboard=_fable_rows("L")))
    if what == "E":
        FABLE_EXPIRY_MIN = int(arg)
        await cb.answer(f"Fable: срок {arg} мин")
        kb = kb_main(SESS.get(cb.from_user.id, {}).get("pair")) if src == "M" else InlineKeyboardMarkup(inline_keyboard=_fable_rows(src or "F", pair))
        try:
            await cb.message.edit_reply_markup(reply_markup=kb)
        except TelegramBadRequest:                                  # тот же срок — менять нечего
            pass
        return
    expiry = _fable_expiry()
    if arg not in _fable_all() or expiry is None:
        return await cb.answer("Пара недоступна" if expiry else "Сначала выберите срок: 1, 2, 3 или 5 мин", show_alert=True)
    if arg in _FB_RUN:
        return await cb.answer("По этой паре Fable ещё думает", show_alert=True)
    _FB_RUN.add(arg)
    try:
        await cb.answer()
        msg = await cb.message.answer(f"{_fable_title(arg, expiry)}\n\n⏳ Анализирую рынок...")
    except Exception:
        _FB_RUN.discard(arg)
        raise
    loop = asyncio.get_running_loop()

    def say(text, **_):                                                # сбой Telegram не должен оборвать расчёт исхода
        kb = InlineKeyboardMarkup(inline_keyboard=_fable_rows("F", arg))
        try:
            asyncio.run_coroutine_threadsafe(_safe_edit(msg, text, reply_markup=kb), loop).result(20)
        except Exception as e:
            print("⚠️ FABLE: сообщение не отправлено:", type(e).__name__, e)

    _fable_start(arg, expiry, say)


async def _fable_cb(cb):
    await _fable_press(cb)


if not getattr(dp, "_fable_registered", False):                     # метка на самом dp: повторный запуск ячейки 3 создаёт новый dp
    dp.callback_query(lambda c: (c.data or "").startswith("FBL|"))(_fable_cb)
    dp._fable_registered = True


def fable_ping():
    """Проверить ключ и доступ к модели одним коротким запросом."""
    _FB_CLIENT["err"] = ""
    cl = _fable_client()
    if cl is None:
        print("❌ FABLE:", _FB_CLIENT["err"])
        return
    try:
        m = cl.messages.create(model=FABLE_MODEL, max_tokens=5, messages=[{"role": "user", "content": "Ответь: ок"}])
        print(f"✅ FABLE: ключ работает, модель {FABLE_MODEL} отвечает ({_fb.cost_usd(m.usage):.5f} $)")
    except Exception as e:
        print(f"❌ FABLE: {type(e).__name__}: {e}")


def fable_status():
    c = _FB_CNT
    mins = max(1, int((pd.Timestamp.now(tz="UTC") - c["since"]).total_seconds() // 60))
    lines = [f"FABLE {FABLE_MODEL}: сигнал по кнопке «🧠» в Telegram",
             f"Пары: все {len(_fable_all())} пар WOG, частые: {', '.join(FABLE_PAIRS)}; срок {_fable_expiry() or 'не 1, 2, 3 или 5'} мин",
             f"За {mins} мин с запуска ячеек: запросов {c['asked']}, ответов {c['ok']}, ошибок {c['errors']}",
             f"Расход сегодня: ${FABLE_J.spent_today():.2f} из ${FABLE_DAILY_USD:.2f}"]
    if _FB_CLIENT["err"] or c["last_err"]:
        lines.append("Последняя ошибка: " + (_FB_CLIENT["err"] or c["last_err"]))
    if c.get("extra_err"):
        lines.append("Доп. данные, последняя ошибка (запрос идёт без них): " + c["extra_err"])
    return "\n".join(lines)


def fable_report(days=None):
    df, er = FABLE_J.frame(), FABLE_J.frame(table="errors")
    if days:
        since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)).isoformat()
        df, er = df[df.ts >= since], er[er.ts >= since]
    return _fb.report(df, er)


def fable_last(n=5):
    out = []
    for r in FABLE_J.frame().tail(n).itertuples():
        out.append(f"{r.ts[:16]} {r.pair} {r.action} {r.expiry} мин, рост {r.p_up * 100:.0f}% · {r.final} · "
                   f"{'итог' if r.final == 'TRADE' else 'если бы вошли'}: {r.result or ('ещё нет' if r.side else 'стороны нет')} · {r.reason}")
    return "\n".join(out) or "записей нет"


print("🧠 FABLE Runtime: сигнал по кнопке «🧠» в Telegram, без нажатия запросов нет")
