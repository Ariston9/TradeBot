# ======================================================================
# API ДЛЯ ПАНЕЛИ (кнопка «📱 Открыть панель» в Telegram → app_v4.html на GitHub Pages)
#
# Бот в Colab открывает маленький веб-сервер и публикует его через ngrok.
# Панель берёт оттуда: список пар, сигнал по паре, ленту сигналов, статистику и свечи M1.
# Только чтение: торговать, менять настройки или видеть SSID через API нельзя.
#
# Секреты Colab (значок ключа слева):
#   NGROK_AUTHTOKEN — токен ngrok (dashboard.ngrok.com → Your Authtoken). Без него панель не работает.
#   NGROK_DOMAIN    — ваш бесплатный постоянный домен ngrok (например xxx.ngrok-free.dev);
#                     если не задан, берётся домен из API_URL, а если и его нет — случайный адрес.
#   PANEL_KEY       — пароль панели (любая строка); если не задан, создаётся сам и хранится на Диске.
# ======================================================================
import os, json, math, time, secrets, asyncio
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from aiohttp import web
from wog import method_intel as _mint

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
    """Ссылка для кнопки «📱 Открыть панель»."""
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
         "Access-Control-Allow-Headers": "ngrok-skip-browser-warning, x-key, content-type",
         "Access-Control-Allow-Methods": "GET, OPTIONS"}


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


_PANEL_CACHE = {}

# ---- Показатели пар (по живой цене: вход S5 → result_live) ----
TRACK_LAST, TRACK_TTL = 300, 180
_TRACK_CACHE = {"t": 0.0, "df": None}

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


def _track_log():
    if _TRACK_CACHE["df"] is None or time.time() - _TRACK_CACHE["t"] > TRACK_TTL:
        d = _read_log_all()
        d["_o"] = _panel_outcome(d).str.upper()
        d = d[d["_o"].isin(["WIN", "LOSE"]) & d["direction"].isin(["BUY", "SELL"])].copy()
        d["_t"] = pd.to_datetime(d["timestamp_utc"], utc=True, errors="coerce")
        d["_otc"] = d["pair"].astype(str).str.endswith(" OTC")
        _TRACK_CACHE.update(t=time.time(), df=d.sort_values("_t"))
    return _TRACK_CACHE["df"]


# 23.12: три показателя по каждой паре (последние TRACK_LAST её сделок), всё в процентах. Это история пары, а не шанс сделки.
# Точность     — % побед.
# Уверенность  — вероятность, что настоящая точность пары выше безубыточности. Сделок у пары мало, и высокий процент легко
#                выходит случайно, поэтому оценка подтягивается к 50%: до сделок считаем, что пары отличаются от 50%
#                примерно на PAIR_SD. Сделки одного часа связаны: погрешность с группировкой по часам (wog/method_intel.py).
# Стабильность — история пары делится по порядку на равные отрезки (не больше PAIR_PARTS, не короче PAIR_PART_N сделок);
#                % отрезков, где точность была выше безубыточности.
PAIR_SD, PAIR_PARTS, PAIR_PART_N, PAIR_MIN_N, PAIR_MIN_PARTS = 0.02, 8, 10, 10, 3


def _pair_stats(g, be):
    """g — оценённые сделки одной пары (_o = WIN/LOSE, _t — время), be — безубыток (доля)."""
    g = g.sort_values("_t").tail(TRACK_LAST)
    hit, n = (g["_o"] == "WIN").to_numpy(float), len(g)
    out = {"n": n, "breakeven": round(be * 100, 1), "accuracy": None, "confidence": None, "stability": None, "parts": 0}
    if n < PAIR_MIN_N:
        return out
    hour = pd.factorize(g["_t"].dt.floor("h"))[0]
    acc, se, _ = _mint.cell_stats(hit, hour, np.zeros(n, np.int64), 1)
    k = PAIR_SD ** 2 / (PAIR_SD ** 2 + se[0] ** 2)             # доля доверия сделкам пары, остальное — 50%
    z = (0.5 + (acc[0] - 0.5) * k - be) / (PAIR_SD * math.sqrt(1 - k))
    out["accuracy"] = round(float(acc[0]) * 100, 1)
    out["confidence"] = round(50 * math.erfc(-z / math.sqrt(2)))
    parts = min(PAIR_PARTS, n // PAIR_PART_N)
    if parts >= PAIR_MIN_PARTS:
        out["stability"] = round(100 * sum(x.mean() > be for x in np.array_split(hit, parts)) / parts)
        out["parts"] = parts
    return out


def pair_track(pair, payout=None):
    """Показатели пары по всем её сделкам без теневых и отсеянных; рядом — точность всего рынка (OTC / реальные)."""
    d = _track_log()
    d = d[~_shadow_or_off(d["setup"])]
    otc = str(pair).endswith(" OTC")
    m = d[d["_otc"] == otc]
    return {"pair": pair, **_pair_stats(m[m["pair"] == pair], _mk.breakeven(otc, payout if (payout or 0) > 0 else None)),
            "market_n": len(m), "market_accuracy": round(float((m["_o"] == "WIN").mean()) * 100, 1) if len(m) else None}


async def _h_track(request):
    pair = _pair_arg(request)
    return _ok(await asyncio.to_thread(pair_track, pair, await asyncio.to_thread(PO.payout, pair)))


async def _h_signal(request):
    pair = _pair_arg(request)
    hit = _PANEL_CACHE.get(pair)
    if hit and time.time() - hit[0] < PANEL_SIGNAL_CACHE_SEC:
        return _ok(hit[1])
    res, err = await analyze_pair_for_user(0, pair)
    if err or not res:
        out = {"pair": pair, "error": err or "Нет данных"}
    else:
        keep = ("pair", "dir", "prob", "expiry", "entry_price", "entry_live", "setup", "grade", "agree",
                "atr_pct", "trend_m1", "trend_m5", "trend_m15", "trend_m30", "bar_close", "age_sec", "reasons")
        out = {k: res.get(k) for k in keep}
        out["reasons_ru"] = [REASON_TRANSLATE_RU.get(r, r) for r in res.get("reasons", [])]
        out["advisory"] = bool(res.get("advisory"))               # 19.12: направление по запросу, фильтры против входа
        if out["advisory"]:
            out["reasons_ru"].insert(0, "Фильтры против входа — направление показано по запросу, для справки")
        out["grade"] = out.get("grade") or (_grade(res["prob"]) if res.get("dir") in ("BUY", "SELL") else None)
        out["payout"] = await asyncio.to_thread(PO.payout, pair)
    out["updated"] = datetime.now(timezone.utc)
    _PANEL_CACHE[pair] = (time.time(), out)
    return _ok(out)


def _panel_reasons(raw):
    """Причины сигнала из CSV (JSON-список кодов) → русский текст, как в Telegram."""
    if not raw:
        return []
    try:
        codes = json.loads(raw) if isinstance(raw, str) else list(raw)
    except Exception:
        codes = [str(raw)]
    tr = globals().get("REASON_TRANSLATE_RU", {})
    return [tr.get(c, c) for c in codes if c]


async def _h_feed(request):
    n = min(int(request.query.get("n", PANEL_FEED_ROWS)), 200)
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


def _pair_rows(d):
    """Вкладка «Статистика»: 20 пар с наибольшим числом сделок за период; к проценту побед добавлены уверенность и стабильность."""
    rows = _stats_rows(d, "pair")[:20]
    d = d[d["_o"].isin(["WIN", "LOSE"])]
    by = dict(tuple(d.groupby("pair")))
    for r in rows:
        if r["name"] in by:
            s = _pair_stats(by[r["name"]], _mk.breakeven(r["name"].endswith(" OTC")))
            r.update({k: s[k] for k in ("confidence", "stability", "parts")})
    return rows


async def _h_stats(request):
    days = int(request.query.get("days", 7))
    df = await asyncio.to_thread(_read_log_all)
    if df.empty:
        return _ok({"days": days, "total": None, "markets": [], "setups": [], "pairs": []})
    df["_o"] = _panel_outcome(df)
    df["_t"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    if days > 0:
        df = df[df["_t"] >= pd.Timestamp.now("UTC") - pd.Timedelta(days=days)]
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
                "pairs": _pair_rows(df)})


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


# ---------------------------- запуск ----------------------------------
def _panel_app():
    app = web.Application(middlewares=[_panel_mw])
    app.router.add_route("OPTIONS", "/{tail:.*}", lambda r: web.Response(status=204, headers=_CORS))
    app.router.add_get("/health", _h_health)
    app.router.add_get("/pairs", _h_pairs)
    app.router.add_get("/get_signal", _h_signal)
    app.router.add_get("/feed", _h_feed)
    app.router.add_get("/stats", _h_stats)
    app.router.add_get("/track", _h_track)
    app.router.add_get("/candles", _h_candles)
    return app


async def _panel_start():
    global _PANEL_RUNNER
    old = globals().get("_PANEL_RUNNER")
    if old is not None:                                        # повторный запуск ячейки: старый сервер закрываем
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
