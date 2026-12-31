# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 4) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ================== ЯДРО: данные, Telegram-панель, статистика ==================
API_URL = "https://philologic-resentfully-kimberlee.ngrok-free.dev"  # временная заглушка, чтобы избежать NameError

# 18.12: выплаты и безубыток по рынкам — один словарь на весь проект (wog/market.py):
#   BREAKEVEN["REAL"] = 54,1% (выплата 85%), BREAKEVEN["OTC"] = 52,1% (92%); _mk.breakeven(pair, payout_pct) — по текущей выплате
import importlib
import wog.market as _mk
import wog.indicators as _ind                 # 19.12: ATR / RSI / EMA / Уилсон — одна реализация на проект
importlib.reload(_mk)
importlib.reload(_ind)
PAYOUT, BREAKEVEN = _mk.PAYOUT, _mk.BREAKEVEN


def _shadow_setup(setup):
    """18.12: теневые и отсеянные записи журнала (не сделки): *_OFF и теневые экспирации FORCED_2M / FORCED_3M."""
    s = setup.astype(str)
    return s.str.endswith("_OFF") | s.str.match(r"^[A-Z_]+_\dM$")


# -------------------- data & indicators --------------------
INTERVAL_MAP = {
    "1min":  Interval.in_1_minute,
    "5min":  Interval.in_5_minute,
    "15min": Interval.in_15_minute,
}

def get_series(pair: str, interval: str = "5min", n_bars: int = 300):
    if pair not in PAIR_MAP:
        return None, {"error": f"Пара {pair} не найдена в PAIR_MAP"}
    sym, ex = PAIR_MAP[pair]
    try:
        df = PO.get_hist(symbol=sym, exchange=ex, interval=INTERVAL_MAP[interval], n_bars=n_bars)
        if df is None or df.empty:
            return None, {"error": "Пустой ответ от Pocket Option"}
        df = df.reset_index().rename(columns={"datetime": "datetime"})
        for c in ["open", "high", "low", "close"]:
            df[c] = df[c].astype(float)
        df["dt_utc"] = pd.to_datetime(df["datetime"], utc=True)

        last_candle_time = df["dt_utc"].iloc[-1]
        age_sec = (datetime.now(timezone.utc) - last_candle_time).total_seconds()
        if age_sec > 3600:
            last_time_str = last_candle_time.strftime("%Y-%m-%d %H:%M UTC")
            return None, {"error": f"⚠️ Нет свежих котировок ({last_time_str}). Рынок, возможно, закрыт."}

        return df, None
    except Exception as e:
        return None, {"error": str(e)}


# ====================== Swing Levels (Support / Resistance) ======================


# ====================== Unified SMC Level Engine (CHoCH + BOS + Rejection) ======================


# Считаем вероятность


# =========================================================
# ✅ Professional layers: Market Regime, Calibration, Reasons
# =========================================================

import os
from typing import Optional, Dict, Any, List, Tuple

def _outcome(df):
    """Итог сигнала для статистики — только по живой цене: s5_result (вход по точке S5) → result_live.
    13.12: исход по закрытию свечей (result) больше не подставляется — правило проекта «только result_live».
    Раньше так фактически и работало: одноимённая функция из API панели (c16) заменяла эту."""
    out = pd.Series("", index=df.index, dtype=object)
    for col in ("result_live", "s5_result"):                      # s5_result проверяется последним — у него приоритет
        if col in df.columns:
            v = df[col].astype(str).str.strip().str.upper()
            out = v.where(v.isin(["WIN", "LOSE", "DRAW"]), out)
    return out


def _with_outcome(df):
    """Копия лога, где колонка result заменена итогом _outcome (только для подсчёта, файл не меняется)."""
    if df is not None and not df.empty:
        df = df.copy()
        df["result"] = _outcome(df)
    return df

def stats_last_24h():
    df = _stats_log()                                              # 23.12: вместе с архивом журнала, как панель
    if df.empty:
        return {"total":0, "wins":0, "losses":0, "winrate":0.0}

    now = datetime.now(timezone.utc)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")

    # только записи за 24 часа
    last24 = df[df["timestamp_utc"] >= (now - pd.Timedelta(hours=24))].copy()

    # учитываем только те, у кого экспирация прошла и результат зафиксирован
    last24["expiry_min"] = pd.to_numeric(last24["expiry_min"], errors="coerce")
    last24 = last24.dropna(subset=["expiry_min"])
    last24["done"] = last24["timestamp_utc"] + pd.to_timedelta(last24["expiry_min"].astype(int), unit="m")
    mask_done = last24["done"] <= now
    mask_eval = last24.get("evaluated", False).astype(bool) if "evaluated" in last24.columns else True
    mask_real = ~_shadow_setup(last24["setup"]) if "setup" in last24.columns else True   # 18.12: без *_OFF и теней
    subset = _with_outcome(last24[mask_done & mask_eval & mask_real].copy())

    wins = int((subset["result"] == "WIN").sum())
    losses = int((subset["result"] == "LOSE").sum())
    total_eval = wins + losses
    winrate = round((wins / total_eval) * 100, 2) if total_eval > 0 else 0.0

    # total показываем как количество реально оценённых за 24ч
    return {"total": total_eval, "wins": wins, "losses": losses, "winrate": winrate}

def build_pie(wins, losses):
    if wins+losses==0: return None
    fig, ax = plt.subplots(figsize=(4,4))
    ax.pie([wins, losses], labels=["Плюс","Минус"], autopct='%1.0f%%',
           startangle=90, colors=['#4CAF50','#F44336'])
    ax.axis('equal')
    buf = BytesIO(); plt.savefig(buf, format='png', bbox_inches='tight'); buf.seek(0)
    plt.close(fig)
    return buf

# -------------------- keyboards --------------------
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, WebAppInfo


REASON_TRANSLATE_RU = {
    # setup / структура
    "BREAKOUT_BUY": "Пробой уровня (покупка)",
    "BREAKOUT_SELL": "Пробой уровня (продажа)",
    "REBOUND_BUY": "Отбой от уровня (покупка)",
    "REBOUND_SELL": "Отбой от уровня (продажа)",
    "TREND_FALLBACK_BUY": "Откат по тренду (покупка)",
    "TREND_FALLBACK_SELL": "Откат по тренду (продажа)",
    "RETEST_UP_CONFIRMED": "Ретест уровня после пробоя (покупка)",
    "RETEST_DOWN_CONFIRMED": "Ретест уровня после пробоя (продажа)",
    "NO_RETEST_BUY": "Пробой без ретеста (покупка) — осторожно",
    "NO_RETEST_SELL": "Пробой без ретеста (продажа) — осторожно",

    # тренд / структура
    "EMA_TREND_UP": "Восходящий тренд (EMA)",
    "EMA_TREND_DOWN": "Нисходящий тренд (EMA)",

    # momentum
    "RSI_CONFIRMED": "Импульс подтверждён (RSI)",
    "RSI_OVERBOUGHT": "Перекупленность (RSI)",
    "RSI_OVERSOLD": "Перепроданность (RSI)",

    # volatility / regime
    "REGIME_DEAD": "Низкая волатильность (флет)",

    # filters
    "M5_CONFIRMED": "Подтверждено на M5",
    "M15_CONFIRMED": "Подтверждено на M15",
    "NO_TRADE_MIDRANGE": "Цена в середине диапазона (лучше пропустить)",
    "VOLATILITY_EXPANSION": "Рост волатильности (выход из флета)",
}

# -------------------- panel text builders --------------------
def panel_text_header():
    return "📊 *WOG — анализ рынка*\n\nПары, сигналы, график и статистика — по кнопке ниже."


def panel_text_stats():
    s = stats_last_24h()
    return (f"{panel_text_header()}\n\n"
            f"📈 *Статистика за 24 часа*\n"
            f"Всего сигналов: *{s['total']}*\n"
            f"Плюс: *{s['wins']}*\n"
            f"Минус: *{s['losses']}*\n"
            f"Проходимость: *{s['winrate']}%*")


# ============================================================
# 🚀 Асинхронный Авто-Сканер v4.1 (идеальная версия для aiogram 3.x)
# ============================================================
AUTO_SCAN_ENABLED = False


# -------------------- handlers --------------------
@dp.message(Command("autoscan_on"))
async def autoscan_on(message: types.Message):
    global AUTO_SCAN_ENABLED
    AUTO_SCAN_ENABLED = True
    n = globals().get("SCAN_EVERY_MIN", 1)
    await message.answer("🟢 Авто-сканер включён\nБот анализирует пары "
                         + ("каждую минуту" if n == 1 else f"каждые {n} мин") + " — после закрытия свечи M1.")

@dp.message(Command("autoscan_off"))
async def autoscan_off(message: types.Message):
    global AUTO_SCAN_ENABLED
    AUTO_SCAN_ENABLED = False
    await message.answer("🔴 Авто-сканер остановлен.")


@dp.message(Command("start"))
async def on_start(m: types.Message):
    SESS[m.from_user.id] = {"pair": None, "panel_msg_id": None}
    text = panel_text_header()
    msg = await m.answer(text, reply_markup=kb_main(None), parse_mode="Markdown")
    SESS[m.from_user.id]["panel_msg_id"] = msg.message_id

async def _safe_edit(msg, text, **kw):
    """Изменить сообщение панели без падений: «не изменилось» — пропуск,
    ошибка разметки Markdown (например, «_» в тексте причины) — повтор без разметки."""
    try:
        await msg.edit_text(text, **kw)
    except TelegramBadRequest as e:
        s = str(e)
        if "message is not modified" in s:
            return
        if "can't parse entities" in s and kw.get("parse_mode"):
            kw = dict(kw); kw.pop("parse_mode")
            try:
                await msg.edit_text(text, **kw)
            except TelegramBadRequest as e2:
                if "message is not modified" not in str(e2):
                    raise
            return
        raise


@dp.callback_query(lambda c: c.data.startswith("PAIR|"))
async def on_pick_pair(cb: types.CallbackQuery):

    # === PATCH: игнорируем старые callback-и ===
    try:
        await cb.answer()
    except TelegramBadRequest:
        return
    # ==========================================

    user = cb.from_user.id
    pair = cb.data.split("|",1)[1]
    SESS.setdefault(user, {"pair":None,"panel_msg_id":cb.message.message_id})
    SESS[user]["pair"] = pair

    # show “analyzing…”
    upd = datetime.now(timezone.utc).strftime("%H:%M UTC")
    await _safe_edit(cb.message,
        f"{panel_text_header()}\n\n⏳ Идёт анализ {pair}",
        reply_markup=kb_main(pair),
        parse_mode="Markdown"
    )

    res, err = await analyze_pair_for_user(user, pair)
    if err:
        await _safe_edit(cb.message,
            f"{panel_text_header()}\n\n❌ {err}",
            reply_markup=kb_main(pair),
            parse_mode="Markdown"
        )
        return

    if not res:
        await _safe_edit(cb.message,
            f"{panel_text_header()}\n\n⚪ Сигнал не найден или условия не выполнены для {pair}.",
            reply_markup=kb_main(pair),
            parse_mode="Markdown"
        )
        return

    text = panel_text_analysis(
        pair=res["pair"], direction=res["dir"], prob=res["prob"],
        expiry=res["expiry"], updated_str=upd, price=res["entry_price"], reasons=res.get("reasons", []),
        live=res.get("entry_live"), advisory=res.get("advisory", False)
    )

    await _safe_edit(cb.message, text, reply_markup=kb_main(pair), parse_mode="Markdown")


@dp.callback_query(lambda c: c.data=="ACT|REFRESH")
async def on_refresh(cb: types.CallbackQuery):

    # === PATCH: игнорируем старые callback-и ===
    try:
        await cb.answer()
    except TelegramBadRequest:
        return
    # ==========================================

    user = cb.from_user.id
    pair = SESS.get(user,{}).get("pair")
    if not pair:
        await _safe_edit(cb.message, f"{panel_text_header()}\n\nСначала выбери пару.",
                         reply_markup=kb_main(None), parse_mode="Markdown")   # cb.answer уже был вызван выше
        return

    upd = datetime.now(timezone.utc).strftime("%H:%M UTC")
    await _safe_edit(cb.message,
        f"{panel_text_header()}\n\n⏳ Обновляю {pair}...",
        reply_markup=kb_main(pair),
        parse_mode="Markdown"
    )

    res, err = await analyze_pair_for_user(user, pair)
    if err:
        await _safe_edit(cb.message,
            f"{panel_text_header()}\n\n❌ {err}",
            reply_markup=kb_main(pair),
            parse_mode="Markdown"
        )
        return
    if not res:                                           # 13.12: раньше здесь падало с TypeError
        await _safe_edit(cb.message,
            f"{panel_text_header()}\n\n⚪ Сигнал не найден или условия не выполнены для {pair}.",
            reply_markup=kb_main(pair),
            parse_mode="Markdown"
        )
        return

    text = panel_text_analysis(
        pair=res["pair"], direction=res["dir"], prob=res["prob"],
        expiry=res["expiry"], updated_str=upd, price=res["entry_price"], reasons=res.get("reasons", []),
        live=res.get("entry_live"), advisory=res.get("advisory", False)
    )
    await _safe_edit(cb.message, text, reply_markup=kb_main(pair), parse_mode="Markdown")


@dp.callback_query(lambda c: c.data=="ACT|STATS")
async def on_stats(cb: types.CallbackQuery):

    # === PATCH: игнорируем старые callback-и ===
    try:
        await cb.answer()
    except TelegramBadRequest:
        return
    # ==========================================

    pair = SESS.get(cb.from_user.id,{}).get("pair")
    txt = panel_text_stats()
    await _safe_edit(cb.message, txt, reply_markup=kb_main(pair), parse_mode="Markdown")

    # отправим временную круговую диаграмму и удалим через 15 сек
    s = stats_last_24h()
    img = build_pie(s["wins"], s["losses"])

    if img:
        photo = BufferedInputFile(
            img.getvalue(),
            filename="stats_chart.png"
        )
        pic = await bot.send_photo(cb.from_user.id, photo)

        await asyncio.sleep(15)
        try:
            await bot.delete_message(cb.from_user.id, pic.message_id)
        except:
            pass

# ============================================================
