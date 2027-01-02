# ======================================================================
# API ДЛЯ ПАНЕЛИ (кнопка «📱 Запустить WOG» в Telegram → app_v4.html на GitHub Pages)
#
# Бот в Colab открывает маленький веб-сервер и публикует его через ngrok.
# Панель берёт оттуда: список пар, сигнал по паре, ленту сигналов, статистику и свечи M1.
# Торговать, менять настройки или видеть SSID через API нельзя. Единственное действие — платный запрос к Fable (24.12, режим «Fable»
# в панели): его может сделать только PO_ADMIN_IDS, открыв панель кнопкой в Telegram (подпись Telegram проверяется).
#
# Секреты Colab (значок ключа слева):
#   NGROK_AUTHTOKEN — токен ngrok (dashboard.ngrok.com → Your Authtoken). Без него панель не работает.
#   NGROK_DOMAIN    — ваш бесплатный постоянный домен ngrok (например xxx.ngrok-free.dev);
#                     если не задан, берётся домен из API_URL, а если и его нет — случайный адрес.
#   PANEL_KEY       — пароль панели (любая строка); если не задан, создаётся сам и хранится на Диске.
# ======================================================================
import os, re, json, math, time, secrets, asyncio
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from aiohttp import web

PANEL_ENABLED = True
PANEL_PORT = 8000
PANEL_PAGE = "https://ariston9.github.io/TradeBot/app_v4.html"
PANEL_SIGNAL_CACHE_SEC = 15        # один и тот же анализ пары не чаще раза в 15 с
PANEL_FEED_ROWS = 60


def _secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name) or ""
    except Exception:                                          # секрета нет или нет доступа
        return os.environ.get(name, "")


def _panel_key():
    k = _secret("PANEL_KEY")
    if k:
        return k
    path = os.path.join(_PO_DIR, "panel_key.txt")
    try:
        with open(path) as f:
            k = f.read().strip()
    except FileNotFoundError:
        k = ""
    if not k:
        k = secrets.token_urlsafe(12)
        with open(path, "w") as f:
            f.write(k)
    return k


PANEL_KEY = _panel_key()


def _panel_url():
    """Ссылка для кнопки «📱 Запустить WOG»."""
    from urllib.parse import quote
    return f"{PANEL_PAGE}?api={quote(str(API_URL), safe=':/')}&key={quote(PANEL_KEY)}"


# ---------------------------- JSON -----------------------------------
def _js(v):
    if isinstance(v, dict):
        return {str(k): _js(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_js(x) for x in v]
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if v is pd.NaT or (not isinstance(v, (str, bytes, int, float, bool, type(None))) and pd.isna(v) is True):
        return None
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    return str(v)


_CORS = {"Access-Control-Allow-Origin": "*",
         "Access-Control-Allow-Headers": "ngrok-skip-browser-warning, x-key, x-tg-init, content-type",
         "Access-Control-Allow-Methods": "GET, POST, OPTIONS"}


def _ok(data, status=200):
    return web.json_response(_js(data), status=status, headers=_CORS,
                             dumps=lambda o: json.dumps(o, ensure_ascii=False))


@web.middleware
async def _panel_mw(request, handler):
    if request.method == "OPTIONS":
        return web.Response(status=204, headers=_CORS)
    if request.path != "/health":
        key = request.query.get("key") or request.headers.get("x-key", "")
        if not secrets.compare_digest(key, PANEL_KEY):
            return _ok({"error": "Нет доступа: откройте панель кнопкой в Telegram"}, 403)
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except Exception as e:
        print("⚠️ API панели:", request.path, type(e).__name__, e)
        return _ok({"error": f"{type(e).__name__}: {str(e)[:200]}"}, 500)


def _pair_arg(request):
    p = (request.query.get("pair") or "").strip().replace("_", " ")
    if p in EVERY_CANDLE_PAIRS:
        return p
    raise web.HTTPBadRequest(text=json.dumps({"error": f"Неизвестная пара: {p}"}, ensure_ascii=False),
                             content_type="application/json", headers=_CORS)


def _panel_outcome(df):
    """Итог сделки — то же правило, что у «Статистики» в Telegram (_outcome, c04): вход S5 (цена из сигнала) → result_live.
    22.12: раньше панель брала только result_live, и у части сделок итог не совпадал с Telegram. Нет цены — NO_LIVE."""
    out = _outcome(df).astype("string")
    if "result_live" in df.columns:
        out = out.where(out != "", df["result_live"].astype("string").fillna(""))
    return out


_shadow_or_off = _shadow_setup                                 # 22.12: одно определение shadow на проект (c04)


def _be_mix(pairs):
    """Безубыток группы, %: OTC и реальные пары — каждая со своим, по числу сделок."""
    otc = pairs.astype(str).str.endswith(" OTC").mean() if len(pairs) else 0.0
    return round((BREAKEVEN["OTC"] * otc + BREAKEVEN["REAL"] * (1 - otc)) * 100, 1)


# ---------------------------- обработчики -----------------------------
async def _h_health(request):
    return _ok({"ok": True, "time": datetime.now(timezone.utc), "po": getattr(PO, "state", None)})


async def _h_pairs(request):
    rows = []
    for p in EVERY_CANDLE_PAIRS:
        v = await asyncio.to_thread(PO.payout, p)
        rows.append({"pair": p, "otc": _is_otc(p), "payout": v})
    return _ok({"pairs": rows, "min_payout": PO_MIN_PAYOUT, "po": PO.state})


def _reason_ru(code):
    """Код причины → русский текст; в «IMPULSE_2.8ATR» размер импульса записан прямо в коде."""
    m = re.fullmatch(r"IMPULSE_([\d.]+)ATR", str(code))
    return f"Размер импульса: {m[1]} ATR" if m else REASON_TRANSLATE_RU.get(code, code)


_PANEL_CACHE = {}

# Архив журнала: старые signals_v7.csv, перенесённые в папку signals_archive рядом с журналом
# (любые *.csv). Точность/уверенность/стабильность и вкладка «Статистика» считают и по ним,
# поэтому перенос журнала в архив статистику не обнуляет. Лента сигналов — только текущий файл.
SIGNALS_ARCHIVE_DIR = os.path.join(os.path.dirname(LOG_FILE), "signals_archive")
_ARCH_CACHE = {"key": None, "df": None}
_LOG_KEY = ["timestamp_utc", "pair", "direction", "expiry_min", "setup"]


def _read_log_all():
    """Текущий журнал + архив без повторов (одна и та же сделка берётся из текущего файла)."""
    cur = _read_log()
    try:
        files = sorted(os.path.join(SIGNALS_ARCHIVE_DIR, f) for f in os.listdir(SIGNALS_ARCHIVE_DIR)
                       if f.lower().endswith(".csv"))
    except FileNotFoundError:
        files = []
    if not files:
        return cur
    key = tuple((f, os.path.getmtime(f)) for f in files)
    if _ARCH_CACHE["key"] != key:                              # архив перечитывается, только если файлы изменились
        parts = []
        for f in files:
            try:
                parts.append(pd.read_csv(f, dtype={"result": "string"}))
            except Exception as e:
                print(f"⚠️ архив журнала {os.path.basename(f)}: {type(e).__name__}")
        _ARCH_CACHE.update(key=key, df=pd.concat(parts, ignore_index=True) if parts else None)
    arch = _ARCH_CACHE["df"]
    if arch is None or arch.empty:
        return cur
    d = pd.concat([arch, cur], ignore_index=True)
    k = [c for c in _LOG_KEY if c in d.columns]
    return d.drop_duplicates(subset=k, keep="last").reset_index(drop=True) if k else d


async def _h_signal(request):
    pair, t0 = _pair_arg(request), time.time()
    hit = _PANEL_CACHE.get(pair)
    bc = hit[1].get("bar_close") if hit else None                # 31.12: закрылась новая свеча — прежний ответ устарел
    old = bc is not None and ENTRY_MAX_AGE_SEC is not None and time.time() - pd.Timestamp(bc).timestamp() > ENTRY_MAX_AGE_SEC
    if hit and not old and time.time() - hit[0] < PANEL_SIGNAL_CACHE_SEC:
        return _ok({**hit[1], "now": datetime.now(timezone.utc)})
    res, err = await analyze_pair_for_user(0, pair)
    ready = datetime.now(timezone.utc)
    if err or not res:
        out = {"pair": pair, "error": err or "Нет данных"}
    else:
        keep = ("pair", "dir", "prob", "expiry", "entry_price", "entry_live", "setup", "grade", "agree",
                "atr_pct", "trend_m1", "trend_m5", "trend_m15", "trend_m30", "bar_close", "age_sec", "reasons")
        out = {k: res.get(k) for k in keep}
        if res.get("entry_logged") is not None:                   # 27.12: цена входа — та же, что «Открытие» в ленте (сделка одна на свечу)
            out["entry_live"] = res["entry_logged"]
        out["entry_time"] = res.get("entry_logged_utc") or ready  # 29.12: от него панель ведёт полосу отсчёта до экспирации
        out["reasons_ru"] = [_reason_ru(r) for r in res.get("reasons", []) if not str(r).endswith("_HELD")]   # 02.01: правило на проверке — только для журнала
        out["advisory"] = bool(res.get("advisory"))               # 19.12: направление по запросу, фильтры против входа
        if out["advisory"]:
            out["reasons_ru"].insert(0, "Фильтры против входа — направление показано по запросу, для справки")
        out["grade"] = out.get("grade") or (_grade(res["prob"]) if res.get("dir") in ("BUY", "SELL") else None)
        out["payout"] = await asyncio.to_thread(PO.payout, pair)
        if res.get("dir") in ("BUY", "SELL"):
            try:                                                  # 23.12: точность, уверенность, стабильность — по моделям (c14)
                out["track"] = await asyncio.to_thread(ai_signal_score, pair, res.get("bar_close"), res.get("expiry"),
                                                       res["dir"], out["payout"])
            except Exception as e:                                # справка: её ошибка сигнал не отменяет
                print(f"⚠️ показатели сигнала [{pair}]:", type(e).__name__, e)
    out["updated"] = datetime.now(timezone.utc)
    _PANEL_CACHE[pair] = (time.time(), out)
    print(f"⏱ сигнал {pair}: ответ панели готов за {time.time() - t0:.1f} с")
    return _ok({**out, "now": datetime.now(timezone.utc)})       # часы бота: у телефона они могут отличаться


def _panel_reasons(raw):
    """Причины сигнала из CSV (JSON-список кодов) → русский текст, как в Telegram."""
    if not raw:
        return []
    try:
        codes = json.loads(raw) if isinstance(raw, str) else list(raw)
    except Exception:
        codes = [str(raw)]
    return [_reason_ru(c) for c in codes if c and not str(c).endswith("_HELD")]


# ---------------------------- Fable (24.12) ---------------------------
_FB_JOBS = {}                                                  # пара → последний запрос к Fable из панели


def _panel_admin(request):
    """Панель открыта из Telegram тем, кому можно тратить деньги. Пароль панели для этого мал: он есть в ссылке у любого, кто пишет боту."""
    from aiogram.utils.web_app import safe_parse_webapp_init_data
    try:
        d = safe_parse_webapp_init_data(BOT_TOKEN, request.headers.get("x-tg-init", ""))
    except ValueError:
        return False
    return d.user is not None and d.user.id in PO_ADMIN_IDS and time.time() - d.auth_date.timestamp() < 86400


def _panel_fable(pair, admin):
    """Состояние режима Fable для пары: последний запрос из панели, расход за день, сколько секунд тиков уже накоплено."""
    now, job = time.time(), _FB_JOBS.get(pair)
    t = [x[0] / 1000 for x in list(_PO_TICK_LAST.get(PAIR_MAP[pair][0], ())) if x[0] / 1000 >= now - 125]
    out = {"pair": pair, "now": datetime.now(timezone.utc), "admin": admin, "busy": pair in _FB_RUN, "spent": FABLE_J.spent_today(), "limit": FABLE_DAILY_USD,
           "tick_sec": min(120, int(now - t[0])) if t and now - t[-1] < 30 else 0, "expiries": list(_fb.EXPIRIES), "expiry": _fable_expiry(), "job": None}
    if job is not None and now - job["t"] < 3600:
        r = job.get("row") or {}
        out["job"] = {k: job.get(k) for k in ("id", "expiry", "text", "note", "result", "exit")}
        if r:
            buy = r["side"] == "BUY"
            out["job"].update({k: r[k] for k in ("side", "final", "price", "reference_price", "valid_until", "reason", "price_ts")},
                              limit_price=r["max_entry_price"] if buy else r["min_entry_price"], p=max(r["p_up"], 1 - r["p_up"]) * 100,
                              breakeven=_fb._mk.breakeven(pair, r["payout"]) * 100, warn=[_fb.BLOCK_RU[b] for b in (r["blocks"] or "").split(",") if b])
    return out


async def _h_fable(request):
    """GET — состояние, бесплатно. POST — один платный запрос к модели (?expiry=), ответ приходит следующими GET."""
    pair, admin = _pair_arg(request), _panel_admin(request)
    if request.method == "POST":
        h = request.query.get("expiry", "")
        if not admin:
            return _ok({"error": "Запрос к Fable платный: откройте панель заново кнопкой «📱 Запустить WOG» в своём Telegram"}, 403)
        if h not in map(str, _fb.EXPIRIES):
            return _ok({"error": "Срок сделки: 1, 2, 3 или 5 мин"}, 400)
        if pair in _FB_RUN:
            return _ok({"error": "По этой паре Fable ещё думает"}, 409)
        _FB_RUN.add(pair)
        job = _FB_JOBS[pair] = {"id": secrets.token_hex(4), "expiry": int(h), "t": time.time()}
        head = _fable_title(pair, int(h))
        _fable_start(pair, int(h), lambda text, **kw: job.update(kw, text=text.removeprefix(head).strip()))
    return _ok(await asyncio.to_thread(_panel_fable, pair, admin))


def _fable_trades(final=("TRADE",)):
    """Журнал Fable (общий с Telegram) в столбцах статистики панели."""
    df = FABLE_J.frame()
    df = df[df["final"].isin(final) & df["side"].isin(["BUY", "SELL"])].copy()
    df["timestamp_utc"], df["direction"], df["_o"] = df["ts"], df["side"], df["result"].fillna("").astype(str)
    df["setup"] = np.where(df["blocks"].isna(), "С перевесом", "Fable")
    return df


def _fable_feed(n):
    now, rows = pd.Timestamp.now("UTC"), []
    for r in _fable_trades(("TRADE", "REJECTED")).tail(n).iloc[::-1].itertuples():
        due = pd.Timestamp(r.price_ts) + pd.Timedelta(minutes=int(r.expiry))
        no = r.final == "REJECTED"
        why = [_fb.BLOCK_RU[b] for b in (r.blocks or "").split(",") if b]
        rows.append({"id": r.id, "time": r.bar_close, "pair": r.pair, "dir": r.side, "expiry": r.expiry, "prob": None, "setup": "Отклонён" if no else r.setup,
                     "entry": r.price, "entry_time": r.price_ts, "exit": r.exit_price, "exit_time": due if pd.notna(r.exit_price) else None,
                     "result": "REJECTED" if no else r.result if pd.notna(r.result) else "PENDING" if now < due + pd.Timedelta(minutes=1) else "",
                     "reasons_ru": [f"Оценка модели: {'рост' if r.side == 'BUY' else 'падение'} {max(r.p_up, 1 - r.p_up) * 100:.0f}%", *why, r.reason]})
    return rows


async def _h_feed(request):
    n = min(int(request.query.get("n", PANEL_FEED_ROWS)), 200)
    if request.query.get("src") == "fable":
        return _ok({"rows": await asyncio.to_thread(_fable_feed, n)})
    df = await asyncio.to_thread(_read_log)
    if df.empty:
        return _ok({"rows": []})
    df = df[df["direction"].isin(["BUY", "SELL"])]
    if "setup" in df.columns:
        df = df[~_shadow_or_off(df["setup"])]
    df = df.tail(n).iloc[::-1]
    out = _panel_outcome(df)
    def val(r, k):
        v = r.get(k)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) in ("", "nan", "None") else v

    rows = []
    for i, r in df.iterrows():
        live_in = val(r, "entry_live") is not None
        live_out = val(r, "price_live_at_expiry") is not None
        wait = _S5_PENDING.get(_row_key(r))                    # 22.12: вход S5 есть, итога ещё нет
        s5 = wait is not None or val(r, "s5_result") in ("WIN", "LOSE", "DRAW")
        if s5:                                                 # цены и время — того же входа, по которому считается итог
            e_px, e_t = wait if wait is not None else (val(r, "s5_entry"), val(r, "s5_entry_utc"))
            x_px, x_t = (None, None) if wait is not None else (val(r, "s5_price_at_expiry"), val(r, "s5_exit_utc"))
        rows.append({"time": r.get("timestamp_utc"), "pair": r.get("pair"), "dir": r.get("direction"),
                     "expiry": r.get("expiry_min"), "prob": r.get("probability"), "setup": r.get("setup"),
                     "entry": e_px if s5 else val(r, "entry_live") if live_in else val(r, "entry_price"),
                     "entry_time": e_t if s5 else val(r, "entry_live_utc") if live_in else r.get("timestamp_utc"),
                     "entry_src": "s5" if s5 else "live" if live_in else "candle",
                     "exit": x_px if s5 else val(r, "price_live_at_expiry") if live_out else val(r, "price_at_expiry"),
                     "exit_time": x_t if s5 else val(r, "exit_live_utc") if live_out else None,
                     "exit_src": "live" if s5 or live_out else ("candle" if val(r, "price_at_expiry") is not None else None),
                     "result": "PENDING" if wait is not None else out.loc[i] or ("PENDING" if not r.get("evaluated") else ""),
                     "result_candle": val(r, "result"),
                     "reasons_ru": _panel_reasons(val(r, "reasons"))})
    return _ok({"rows": rows})


def _stats_rows(d, col):
    rows = []
    for key, g in d.groupby(col):
        w, n = int((g["_o"] == "WIN").sum()), int(g["_o"].isin(["WIN", "LOSE"]).sum())
        lo, hi = _ci(w, n) if n else (0, 0)
        rows.append({"name": str(key), "n": n, "wins": w, "be": _be_mix(g.loc[g["_o"].isin(["WIN", "LOSE"]), "pair"]), "winrate": round(w / n * 100, 1) if n else None,
                     "ci_low": round(lo, 1), "ci_high": round(hi, 1),
                     "draws": int((g["_o"] == "DRAW").sum())})
    return sorted(rows, key=lambda r: -r["n"])


async def _h_stats(request):
    days = int(request.query.get("days", 7))
    fable = request.query.get("src") == "fable"
    df = await asyncio.to_thread(_fable_trades if fable else _read_log_all)
    if df.empty:
        return _ok({"days": days, "total": None, "markets": [], "setups": [], "pairs": []})
    if not fable:
        df["_o"] = _panel_outcome(df)
    if days > 0:
        ts = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
        df = df[ts >= pd.Timestamp.now("UTC") - pd.Timedelta(days=days)]
    df = df[df["direction"].isin(["BUY", "SELL"]) & df["_o"].isin(["WIN", "LOSE", "DRAW"])]
    if "setup" in df.columns:
        df = df[~_shadow_or_off(df["setup"])]
    else:
        df["setup"] = "?"
    df["market"] = np.where(df["pair"].astype(str).str.endswith(" OTC"), "OTC", "Реальный рынок")
    df["_all"] = "Всего"
    return _ok({"days": days, "breakeven": round(BREAKEVEN["REAL"] * 100, 1),
                "breakeven_otc": round(BREAKEVEN["OTC"] * 100, 1),
                "total": (_stats_rows(df, "_all") or [None])[0],
                "markets": _stats_rows(df, "market"), "setups": _stats_rows(df, "setup"),
                "pairs": _stats_rows(df, "pair")[:20]})


def _panel_candles_fallback(pair, n):
    """Запасной путь для графика: разовый снимок history() или архив на Диске (без живого потока)."""
    asset = PAIR_MAP[pair][0] if pair in PAIR_MAP else None
    if asset is None:
        return None
    try:
        df = _po_frame(PO._snapshot(asset)[1])
    except Exception:
        df = None
    if df is None or df.empty:
        df = PO._arch_get(asset)
    return None if df is None or df.empty else df.tail(n)


def _panel_secs(ts):
    return (pd.to_datetime(ts, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)


async def _h_candles(request):
    pair = _pair_arg(request)
    n = max(30, min(int(request.query.get("n", 120)), 300))
    try:
        df, err = await asyncio.to_thread(_fetch, pair, "1min", n)
    except Exception as e:
        df, err = None, f"{type(e).__name__}: {e}"
    if df is not None and not df.empty:
        t, src = _panel_secs(df["dt_utc"]), df
    else:
        src = await asyncio.to_thread(_panel_candles_fallback, pair, n)
        if src is None:
            msg = _err_text(err) if err else "Нет свечей"
            print(f"⚠️ API панели: свечи {pair} — {msg}")
            return _ok({"pair": pair, "candles": [], "error": msg})
        t = _panel_secs(pd.Series(src.index))
    c = [[int(a), float(o), float(h), float(l), float(cl)]
         for a, o, h, l, cl in zip(t, src["open"], src["high"], src["low"], src["close"])]
    return _ok({"pair": pair, "candles": c})


_PANEL_STREAMS = globals().get("_PANEL_STREAMS", set())        # открытые потоки цены: при перезапуске ячейки закрываются сразу


async def _h_price_stream(request):
    """29.12: живая цена пары строками JSON, пока открыта сделка (?sec=): по ней полоса на панели зелёная (сделка в плюсе) или красная.
    Одно соединение вместо запроса каждую секунду. Цена — та же (_po_live_price), по которой считается итог сделки."""
    pair = _pair_arg(request)
    try:
        sec = min(max(float(request.query.get("sec", 60)), 1.0), 900.0)
    except ValueError:
        sec = 60.0
    resp = web.StreamResponse(headers={**_CORS, "Content-Type": "application/x-ndjson", "Cache-Control": "no-cache"})
    task = asyncio.current_task()
    _PANEL_STREAMS.add(task)
    try:
        await resp.prepare(request)
        end, sent, last = time.time() + sec, 0.0, None
        while time.time() < end:
            px = _po_live_price(pair)[0]
            if px != last or time.time() - sent >= 2:          # цена изменилась или прошло 2 с: панель знает, что связь жива
                await resp.write((json.dumps({"price": px}) + "\n").encode())
                last, sent = px, time.time()
            await asyncio.sleep(0.25)
        await resp.write_eof()
    except ConnectionError:                                    # панель закрыли или выбрали другую пару
        pass
    finally:
        _PANEL_STREAMS.discard(task)
    return resp


# ---------------------------- запуск ----------------------------------
def _panel_app():
    app = web.Application(middlewares=[_panel_mw])
    app.router.add_route("OPTIONS", "/{tail:.*}", lambda r: web.Response(status=204, headers=_CORS))
    app.router.add_get("/health", _h_health)
    app.router.add_get("/pairs", _h_pairs)
    app.router.add_get("/get_signal", _h_signal)
    app.router.add_get("/fable", _h_fable)
    app.router.add_post("/fable", _h_fable)
    app.router.add_get("/feed", _h_feed)
    app.router.add_get("/stats", _h_stats)
    app.router.add_get("/candles", _h_candles)
    app.router.add_get("/price_stream", _h_price_stream)
    return app


async def _panel_start():
    global _PANEL_RUNNER
    old = globals().get("_PANEL_RUNNER")
    if old is not None:                                        # повторный запуск ячейки: старый сервер закрываем
        for t in list(_PANEL_STREAMS):
            t.cancel()
        try:
            await old.cleanup()
        except Exception:
            pass
    _PANEL_RUNNER = web.AppRunner(_panel_app())
    await _PANEL_RUNNER.setup()
    await web.TCPSite(_PANEL_RUNNER, "0.0.0.0", PANEL_PORT).start()


def _panel_tunnel():
    """Публикует порт через ngrok. Возвращает публичный адрес или None."""
    global API_URL
    token = _secret("NGROK_AUTHTOKEN")
    if not token:
        print("⚠️ Панель: нет секрета NGROK_AUTHTOKEN — панель в Telegram работать не будет.")
        return None
    from pyngrok import ngrok, conf
    conf.get_default().auth_token = token
    for t in ngrok.get_tunnels():                              # старые туннели этого сеанса
        ngrok.disconnect(t.public_url)
    domain = _secret("NGROK_DOMAIN").replace("https://", "").strip("/")
    if not domain and "ngrok" in str(globals().get("API_URL", "")):
        domain = str(API_URL).replace("https://", "").strip("/")
    v3 = getattr(conf.get_default(), "config_version", "2") == "3"   # pyngrok 9+: конфигурация «endpoints»
    kw = ({"url": f"https://{domain}"} if v3 else {"domain": domain}) if domain else {}
    try:
        tun = ngrok.connect(PANEL_PORT, "http", **kw)
    except Exception as e:
        if not kw:
            raise
        print(f"⚠️ Панель: домен {domain} не подключился ({type(e).__name__}: {str(e)[:150]}). "
              "Беру временный адрес ngrok — он меняется при каждом запуске.")
        tun = ngrok.connect(PANEL_PORT, "http")
    API_URL = tun.public_url.replace("http://", "https://")
    return API_URL


if PANEL_ENABLED:
    asyncio.get_event_loop().run_until_complete(_panel_start())
    try:
        url = _panel_tunnel()
        if url:
            print(f"📱 Панель: API {url} (пароль панели есть в ссылке кнопки)")
    except Exception as e:
        print("⚠️ Панель: ngrok не запустился:", type(e).__name__, str(e)[:200])
