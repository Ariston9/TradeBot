# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 6) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# PATCH v7.2 — ЗАМЕНЯЕТ ячейку patch_v7_1 (удалите старую v7.1, вставьте эту
# на то же место: после patch_v7, перед «СТАБИЛЬНЫЙ ЗАПУСК ДЛЯ COLAB»).
#
# Что нового относительно v7.1:
#   • в лог пишется сила перевеса (lean) для C-сигналов;
#   • НЕОБЯЗАТЕЛЬНЫЕ фильтры для C (по умолчанию выключены — решаете вы по статистике);
#   • «теневые» экспирации: тот же C-сигнал параллельно меряется на 2 и 3 минутах;
#   • stats_forced_breakdown() — разрез точности C по сессии, тренду, волатильности, силе, парам;
#   • исправлена оценка результатов при нескольких экспирациях у одного сигнала.
# ======================================================================
import asyncio, contextvars, time
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# ---------------------------- НАСТРОЙКИ -------------------------------
SCAN_EVERY_MIN = 3      # автосканер раз в N минут (по закрытию свечи M1); 1 — каждую свечу
SCAN_DIGEST_WAIT_SEC = 8    # сколько ждать все пары, чтобы прислать сигналы одним дайджестом; опоздавшие — отдельно
SIGNAL_MODE = "EVERY_CANDLE"      # "EVERY_CANDLE" или "STRICT"
EVERY_CANDLE_PAIRS = ["EUR/USD", "EUR/CHF", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD",
              "AUD/USD", "AUD/CAD", "AUD/CHF", "EUR/JPY", "GBP/JPY", "GBP/CHF", "GBP/AUD",
              "EUR/GBP", "AUD/JPY", "CAD/JPY", "CAD/CHF", "CHF/JPY"]
FORCED_EXPIRY_MIN  = 2               # основная экспирация C-сигналов
FORCED_SHADOW_EXPIRIES = []       # те же C-сигналы параллельно меряются на этих экспирациях (в чат не шлются)
LOG_FORCED = True

# Фильтры показа C-сигналов. ВСЁ равно логируется (отсеянное идёт в сетап FORCED_OFF),
# поэтому можно честно сравнить «с фильтром» и «без».
FORCED_MIN_LEAN            = 0        # минимальный перевес индикаторов (0 = без ограничения; шкала 1–8)
FORCED_REQUIRE_SESSION     = False    # True = C только в торговую сессию
FORCED_REQUIRE_TREND_ALIGN = True    # True = C только по тренду (M15/M5 не против и хотя бы один «за»)
FORCED_ALIGN_M30 = False             # True = C-сигнал без квант-модели не идёт против тренда M30

_LAST_FORCED = {}


# ------------------------- НАПРАВЛЕНИЕ БЕЗ СЕТАПА ---------------------
def _lean_direction(raw1, raw5, raw15):
    d1, d5, d15 = _prep(raw1), _prep(raw5), _prep(raw15)
    c = d1.iloc[-1]
    t1, s1 = _htf_trend(d1)
    t5, _ = _htf_trend(d5)
    t15, _ = _htf_trend(d15)
    t30, _ = _htf_trend(_prep(_to_m30(raw15)))
    s = 2 * t15 + t5 + t1 + 2 * t30
    s += 1 if c["ema9"] > c["ema21"] else -1
    s += 1 if c["close"] > c["ema21"] else -1
    s += 1 if c["close"] > c["open"] else -1
    s += 1 if c["rsi"] > 50 else -1
    if c["rsi"] >= 75:
        s -= 3
    elif c["rsi"] <= 25:
        s += 3
    if s == 0:
        s = 1 if c["close"] >= c["open"] else -1
    return ("BUY" if s > 0 else "SELL"), abs(int(s))


def _grade(prob):
    return "A" if prob >= 82 else ("B" if prob >= 60 else "C")


# ------------------------- ОЦЕНКА РЕЗУЛЬТАТОВ (фикс ключа) ------------
def _row_key(r):
    return (str(r["timestamp_utc"]), str(r["pair"]), str(r["direction"]),
            str(int(r["expiry_min"])), str(r.get("setup", "")))


def _live_tally_lines():
    """22.12: итоги, завершившиеся с прошлого вывода: сигналы бота и shadow — отдельными строками.
    Итог — из журнала по общему правилу _outcome (вход S5 → живая цена); пока вход S5 не досчитан, запись ждёт."""
    done, wait = globals().get("_LIVE_DONE", []), globals().get("_S5_PENDING", {})
    keys = {k for k in list(done) if k not in wait}
    if not keys:
        return []
    with CSV_LOCK:                                       # журнал читаем после снимка ключей: их итоги уже записаны
        d = _read_log().tail(3000)
    d = d[[_row_key(r) in keys for _, r in d.iterrows()]]
    for k in keys:
        while k in done:
            done.remove(k)
    out, sh = _outcome(d), _shadow_setup(d["setup"])
    lines = []
    for name, o in (("✅ Сигналы", out[~sh]), ("👻 Shadow (не сделки)", out[sh])):
        if len(o):
            n = o.value_counts()
            lines.append(f"{name}, оценено live: {len(o)} (WIN: {n.get('WIN', 0)}, LOSE: {n.get('LOSE', 0)}, "
                         f"ничья: {n.get('DRAW', 0)}" + (f", нет цены: {n['']}" if n.get("", 0) else "") + ")")
    return lines


def evaluate_pending_signals():
    with CSV_LOCK:
        df = _read_log()
    if df.empty:
        return
    now = datetime.now(timezone.utc)
    pending, cache, results = [], {}, {}
    for i, row in df[~df["evaluated"]].iterrows():
        ts = pd.to_datetime(row["timestamp_utc"], utc=True, errors="coerce")
        exp = int(row.get("expiry_min", 0) or 0)
        if pd.isna(ts) or exp <= 0 or ts + pd.Timedelta(minutes=exp, seconds=3) > now:
            continue
        pending.append(i)
    if not pending:
        print("\n".join(_live_tally_lines()) or "ℹ️ Новых завершённых сигналов нет.")
        return
    for i in pending:
        row = df.loc[i]
        if row["pair"] not in cache:
            cache[row["pair"]] = _fetch(row["pair"], "1min", 300)[0]
        res, price_at, _ = evaluate_signal_entry(row, cache[row["pair"]])
        if res in ("WIN", "LOSE", "DRAW", "VOID"):
            results[_row_key(row)] = (res, price_at)
    if not results:
        return
    with CSV_LOCK:
        cur = _read_log()
        if "price_at_expiry" not in cur.columns:
            cur["price_at_expiry"] = np.nan
        w = l = dr = 0
        for j in range(len(cur)):
            key = _row_key(cur.loc[j])
            if key in results and not cur.at[j, "evaluated"]:
                r, pa = results[key]
                cur.at[j, "result"], cur.at[j, "evaluated"] = r, True
                if pa is not None:
                    cur.at[j, "price_at_expiry"] = pa
                w += r == "WIN"; l += r == "LOSE"; dr += r == "DRAW"
        cur.to_csv(LOG_FILE, index=False)
    for line in _live_tally_lines():
        print(line)


# 13.12: свой пул потоков для анализа пар. Общий пул asyncio в Colab — всего 6 потоков на всё
# (CSV, выплаты, панель); пары, ждущие поток Pocket Option, занимали его целиком.
ANALYZE_THREADS = 16
if getattr(globals().get("_ANALYZE_POOL"), "_max_workers", None) != ANALYZE_THREADS:
    from concurrent.futures import ThreadPoolExecutor
    _ANALYZE_POOL = ThreadPoolExecutor(max_workers=ANALYZE_THREADS, thread_name_prefix="wog-analyze")


async def analyze_pair_for_user(user_id: int, pair: str):
    fn = analyze_pair_every_candle if SIGNAL_MODE == "EVERY_CANDLE" else analyze_pair_sync
    t0 = time.monotonic()
    ctx = contextvars.copy_context()                     # 18.12: флаги задачи (автосканер, рынок квант-модели) — в поток анализа
    out = await asyncio.get_running_loop().run_in_executor(_ANALYZE_POOL, ctx.run, fn, pair)
    dt = time.monotonic() - t0
    if dt > FETCH_SLOW_SEC:
        print(f"⏱ анализ {pair}: {dt:.1f} с")
    return out


def stats_forced_breakdown(min_n=30):
    """print(stats_forced_breakdown()) — точность отправленных C-сигналов (FORCED и AI_DIR) в разрезах. Группы с n<50 — шум."""
    df = _with_outcome(_stats_log())
    if df.empty or "result" not in df.columns:
        return "Лог пуст."
    d = df[df["result"].isin(["WIN", "LOSE"]) & df["setup"].isin(["FORCED", "AI_DIR"])
           & df["expiry_min"].isin([FORCED_EXPIRY_MIN, globals().get("STRETCH_EXPIRY", FORCED_EXPIRY_MIN)])].copy()
    if len(d) < min_n:
        return f"Мало данных: оценено {len(d)} C-сигналов (нужно хотя бы {min_n})."
    d["win"] = d["result"] == "WIN"
    ts = pd.to_datetime(d["timestamp_utc"], utc=True)
    sgn = d["direction"].map({"BUY": 1, "SELL": -1})
    d["Сессия"] = np.where((ts.dt.hour >= SESSION_UTC[0]) & (ts.dt.hour < SESSION_UTC[1]), "в сессии", "вне сессии")
    for col, name in (("trend_m15", "M15"), ("trend_m5", "M5")):
        d[name] = np.where(d[col] == sgn, "по тренду", np.where(d[col] == -sgn, "против", "флэт"))
    if d["atr_pct"].notna().sum() >= 30:
        d["Волатильность"] = pd.qcut(d["atr_pct"], 3, labels=["низкая", "средняя", "высокая"], duplicates="drop")
    if "lean" in d.columns and d["lean"].notna().sum() >= 30:
        d["Перевес"] = pd.cut(d["lean"], [-1, 2, 4, 99], labels=["слабый ≤2", "средний 3–4", "сильный ≥5"])
    d["Пара"] = d["pair"]
    d["Рынок"] = np.where(d["pair"].astype(str).str.endswith(" OTC"), "OTC", "реальные")
    w, n = int(d["win"].sum()), len(d)
    lo, hi = _ci(w, n)
    lines = [f"C-сигналов: {n}, винрейт {w / n * 100:.1f}%  (95% ДИ {lo:.1f}–{hi:.1f}%)",
             "Безубыток: реальные пары 54,1% (выплата 85%), OTC 52,1% (92%)."]
    for col in ("Рынок", "Сессия", "M15", "M5", "Волатильность", "Перевес", "Пара"):
        if col not in d.columns:
            continue
        lines.append(f"— {col}:")
        for key, g in d.groupby(col, observed=True):
            gw, gn = int(g["win"].sum()), len(g)
            lines.append(f"   {str(key):<14} n={gn:>4}  {gw / gn * 100:5.1f}%" + ("   (мало данных)" if gn < 50 else ""))
    lines.append("⚠️ Много срезов = много шансов найти «красивое» случайно. Включайте фильтр только если "
                 "эффект держится на n≥150 в группе и повторяется на новых данных.")
    return "\n".join(lines)


def stats_by_setup(min_n=1, log=None):
    """print(stats_by_setup()) — винрейт по сетапам. Теневые экспирации (FORCED_2M/3M) и FORCED_OFF
    показываются отдельно и НЕ входят в итоговые строки (это дубли тех же сигналов). log — готовый журнал (для stats_markets)."""
    df = _with_outcome(_stats_log() if log is None else log)
    if df.empty or "result" not in df.columns:
        return "Лог пуст."
    d = df[df["result"].isin(["WIN", "LOSE"])]
    if d.empty:
        return "Нет оценённых сигналов."
    lines = []
    for name, g in d.groupby("setup"):
        n, w = len(g), int((g["result"] == "WIN").sum())
        if n >= min_n:
            lo, hi = _ci(w, n)
            lines.append(f"{name:<16} сделок: {n:>4}  винрейт: {w / n * 100:5.1f}%  (ДИ {lo:.0f}–{hi:.0f}%)")
    st = d["setup"].astype(str)
    shadow = _shadow_setup(d["setup"])                                  # 18.12: *_OFF и FORCED_2M/3M — не сделки
    c_set = st.isin(["FORCED", "FORCED_FLIP", "RANGE_EDGE", "QUANT", "AI_DIR", "TREND_FORCED", "SLOPE_FORCED", "STRONG_FORCED", "LEAN_FORCED", "HOUR_EDGE", "ADX_FLIP"])   # 18.12: RANGE_EDGE — только в «ИТОГО C»
    for title, mask in (("ИТОГО A/B", ~shadow & ~c_set & (st != "CENTER")),
                        ("ИТОГО C", c_set),
                        ("ИТОГО AI-центр", st == "CENTER")):            # 17.12: сигналы центра решений
        g = d[mask]
        if len(g):
            w = int((g["result"] == "WIN").sum()); lo, hi = _ci(w, len(g))
            lines.append(f"{title:<16} сделок: {len(g):>4}  винрейт: {w / len(g) * 100:5.1f}%  (ДИ {lo:.0f}–{hi:.0f}%)")
    lines.append(f"Ничьих (не входят в винрейт): {int(((df['result'] == 'DRAW') & ~_shadow_setup(df['setup'])).sum())}")
    lines.append("ДИ — 95% доверительный интервал. На малых n он огромный: ориентируйтесь на нижнюю границу.")
    return "\n".join(lines)


# ------------------------- ТЕКСТЫ -------------------------------------
REASON_TRANSLATE_RU.update({
    "HOUR_EDGE_BUY": "Покупка у верха часа", "HOUR_EDGE_SELL": "Продажа у низа часа",
    "TREND_ALONG": "✅ По тренду M5 и M15", "TREND_NOT": "➖ Не по тренду M5 и M15",   # только для старых сигналов в ленте
    "FORCED_LEAN": "Слабый сигнал: направление по перевесу индикаторов, подтверждённого сетапа нет",
    "FORCED_FILTERED": "Слабый сигнал отсеян фильтрами",
})


def panel_text_analysis(pair, direction, prob, expiry, updated_str, price=None, reasons=None, live=None, advisory=False):
    text = f"{panel_text_header()}\n\n*Текущий анализ:* {pair}\n"
    if direction in ("BUY", "SELL") and expiry:
        g = _grade(prob)
        text += ("🔼 Покупать 🟢\n" if direction == "BUY" else "📊 Продавать 🔴\n")
        if advisory:                                            # 19.12: направление по запросу, фильтры против входа
            text += "⚠️ Фильтры против входа — направление показано по запросу, для справки\n"
        if g == "C":
            su = any(str(r).startswith("SETUP_") for r in reasons or [])   # 31.12: сетап найден и совпал со стороной центра
            text += "⚠️ Качество: *C — слабый сигнал*" + ("\n" if su else " (без подтверждённого сетапа)\n")
        else:
            text += f"⭐ Качество сетапа: *{g}* (рейтинг {prob:.0f}/100)\n"
        text += f"⏱ Экспирация: {expiry} мин\n"
        if live is not None:
            text += f"💵 Цена входа: {_fmt_px(live)} (текущая)\n"
        elif price is not None:
            text += f"💵 Цена входа: {_fmt_px(price)} (закрытие сигнальной свечи)\n"
        text += "⚡ Входить сразу — сигнал живёт около минуты\n"
    else:
        text += "Ожидание ⚪\n⏳ Входа сейчас нет\n"
    text += f"📅 Обновлено: {updated_str}"
    ru = [REASON_TRANSLATE_RU.get(r, r) for r in (reasons or []) if r in REASON_TRANSLATE_RU or str(r).startswith("📏")][:7]   # 📏 — готовая строка с границами
    if ru:
        text += "\n\n🧠 *Причины:*\n" + "\n".join(f"• {r}" for r in ru)
    return text



# ------------------------- АВТОСКАНЕР ---------------------------------
def _autoscan_pairs():
    """Пары автосканера. С фидом Pocket Option — те, что выбрал фид (выплата, сессия, лимит потоков), в обоих режимах."""
    allowed = globals().get("_po_allowed")
    if allowed is not None:
        ok = allowed()
        return [p for p in EVERY_CANDLE_PAIRS if p in ok]
    return EVERY_CANDLE_PAIRS if SIGNAL_MODE == "EVERY_CANDLE" else SCAN_PAIRS


async def autoscan_loop():
    print(f"🔁 Авто-сканер v7.2 ({SIGNAL_MODE}): " + ("каждую минуту" if SCAN_EVERY_MIN == 1 else f"раз в {SCAN_EVERY_MIN} мин")
          + " после закрытия M1-свечи. Включение: /autoscan_on")
    while True:
        if not AUTO_SCAN_ENABLED:
            await asyncio.sleep(1)
            continue
        await asyncio.sleep((60 * SCAN_EVERY_MIN - time.time() % (60 * SCAN_EVERY_MIN)) + SCAN_OFFSET_SEC)
        if not AUTO_SCAN_ENABLED:
            continue
        try:
            if SIGNAL_MODE == "EVERY_CANDLE":
                async def _scan_one(pair):                       # пары параллельно
                    res, err = await analyze_pair_for_user(SIGNAL_CHAT_ID, pair)
                    if err:
                        print(f"[{pair}] {err}")
                        return None
                    return res if res and res["dir"] in ("BUY", "SELL") and not res.get("advisory") else None

                # 13.12: один дайджест на свечу (правило проекта). Раньше каждая пара шла отдельным сообщением.
                tasks = [asyncio.create_task(_scan_one(p)) for p in _autoscan_pairs()]
                if tasks:
                    done, pending = await asyncio.wait(tasks, timeout=SCAN_DIGEST_WAIT_SEC)
                    rows = [t.result() for t in done if not t.cancelled() and t.exception() is None and t.result()]
                    if rows:
                        await bot.send_message(SIGNAL_CHAT_ID, _format_digest(rows), parse_mode="Markdown")
                    for t in asyncio.as_completed(pending):      # опоздавшие пары — сразу, как будут готовы
                        try:
                            r = await t
                        except Exception as e:
                            print("❌ AUTOSCAN:", e)
                            continue
                        if r:
                            await bot.send_message(SIGNAL_CHAT_ID, _format_digest([r]), parse_mode="Markdown")
            else:
                async def _scan_one(pair):
                    res, err = await analyze_pair_for_user(SIGNAL_CHAT_ID, pair)
                    if err:
                        print(f"[{pair}] {err}")
                    elif res and res["dir"] in ("BUY", "SELL") and res.get("is_new") and not res.get("advisory"):
                        why = [REASON_TRANSLATE_RU[r] for r in res["reasons"] if r in REASON_TRANSLATE_RU][:2]
                        await bot.send_message(SIGNAL_CHAT_ID, (
                            f"📡 *Авто-сигнал*\nПара: {pair}\nНаправление: *{res['dir']}*\n"
                            f"Экспирация: *{res['expiry']}* мин\nКачество: *{_grade(res['prob'])}* ({res['prob']:.0f}/100)\n"
                            + (f"Цена входа: {_fmt_px(res['entry_live'])} (текущая)\n" if res.get("entry_live") is not None
                               else f"Цена входа: {_fmt_px(res['entry_price'])}\n") +
                            f"⚡ Свеча закрылась {res['age_sec']:.0f} сек назад — входить сразу\n"
                            + "\n".join(f"• {w}" for w in why)), parse_mode="Markdown")
                await asyncio.gather(*(_scan_one(p) for p in _autoscan_pairs()), return_exceptions=True)
        except Exception as e:
            print("❌ AUTOSCAN ERROR:", e)


print(f"✅ PATCH v7.2 загружен. Режим: {SIGNAL_MODE}, пары: {EVERY_CANDLE_PAIRS}")
