# ================== ▶️ СТАБИЛЬНЫЙ ЗАПУСК ДЛЯ COLAB (в фоне) ==================
# Бот работает в фоне, ячейка сразу завершается. Остановить: stop_bot(). Журнал: show_log() или /log в Telegram.
# Перезапуск из Telegram: кнопка «♻️ Перезапуск» или /restart (только для PO_ADMIN_IDS).
import nest_asyncio, asyncio, threading, time

nest_asyncio.apply()

# ---------- 📜 журнал вывода: всё, что бот печатает в фоне, пишется в файл ----------
import sys, os, collections

_CONSOLE_LOG = os.path.join(_PO_DIR, "bot_console.log")       # TradeBot_logs/PO/bot_console.log
_CONSOLE_MAX = 2_000_000                                       # ~2 МБ, потом старый файл → .old

class _ConsoleTee:
    _wog_tee = True
    def __init__(self, orig):
        self.orig, self.part, self.lock = orig, "", threading.Lock()
    def write(self, s):
        if '42["auth"' in s:                                   # строку SSID никогда не пишем
            s = "[строка SSID скрыта]\n"
        try:
            self.orig.write(s)
        except Exception:
            pass
        with self.lock:
            self.part += s
            while "\n" in self.part:
                line, self.part = self.part.split("\n", 1)
                if line.strip():
                    _console_add(line)
        return len(s)
    def flush(self):
        try:
            self.orig.flush()
        except Exception:
            pass
    def __getattr__(self, k):
        return getattr(self.orig, k)

_CONSOLE_BUF = globals().get("_CONSOLE_BUF") or collections.deque(maxlen=500)
_CONSOLE_FLOCK = globals().get("_CONSOLE_FLOCK") or threading.Lock()

def _console_add(line):
    line = f"{time.strftime('%d.%m %H:%M:%S')} {line.rstrip()}"
    _CONSOLE_BUF.append(line)
    with _CONSOLE_FLOCK:
        try:
            if os.path.exists(_CONSOLE_LOG) and os.path.getsize(_CONSOLE_LOG) > _CONSOLE_MAX:
                os.replace(_CONSOLE_LOG, _CONSOLE_LOG + ".old")
            with open(_CONSOLE_LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

if not getattr(sys.stdout, "_wog_tee", False):
    sys.stdout = _ConsoleTee(sys.stdout)
if not getattr(sys.stderr, "_wog_tee", False):
    sys.stderr = _ConsoleTee(sys.stderr)

def show_log(n=50):
    """Последние n строк журнала: show_log() в любой ячейке."""
    lines = list(_CONSOLE_BUF)[-n:]
    if not lines and os.path.exists(_CONSOLE_LOG):
        with open(_CONSOLE_LOG, encoding="utf-8") as f:
            lines = f.read().splitlines()[-n:]
    sys.stdout.orig.write("\n".join(lines) + "\n" if lines else "Журнал пуст.\n")

async def _bot_log_cmd(message):
    if not _po_is_admin(message):
        return
    parts = (message.text or "").split()
    n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 30
    text = "\n".join(list(_CONSOLE_BUF)[-min(n, 100):]) or "Журнал пуст."
    for i in range(0, len(text), 3800):                        # лимит Telegram ~4096 символов
        await message.answer(text[i:i + 3800])

if not getattr(dp, "_log_registered", False):               # метка на самом dp: повторный запуск ячейки 3 создаёт новый dp
    dp.message(Command("log"))(_bot_log_cmd)
    dp._log_registered = True


#----авто-проверка оценки сигналов в статистике
def background_evaluation():
    while True:
        try:
            evaluate_pending_signals()
        except Exception as e:                           # ошибка не убивает поток молча
            print("⚠️ оценка сигналов:", type(e).__name__, e)
        time.sleep(180)  # каждые 3 минуты

def _start_eval_thread():
    global _EVAL_THREAD
    t = globals().get("_EVAL_THREAD")
    if t is None or not t.is_alive():                    # второй поток не нужен, мёртвый — заменяем
        _EVAL_THREAD = threading.Thread(target=background_evaluation, daemon=True)
        _EVAL_THREAD.start()

_start_eval_thread()

def stop_bot():
    """Остановить бота: stop_bot() в любой ячейке."""
    for name in ("_BOT_TASK", "_AUTOSCAN_TASK"):
        t = globals().get(name)
        if t is not None and not t.done():
            t.cancel()
    print("⏹ Бот остановлен.")

# ---------- ♻️ перезапуск из Telegram (кнопка «♻️ Перезапуск» и /restart) ----------
async def _bot_soft_restart():
    global _AUTOSCAN_TASK
    msgs = []
    t = globals().get("_AUTOSCAN_TASK")
    if t is not None and not t.done():
        t.cancel()
        await asyncio.wait([t], timeout=10)
    _AUTOSCAN_TASK = asyncio.get_event_loop().create_task(autoscan_loop())
    msgs.append("автосканер перезапущен")
    try:
        data = await asyncio.to_thread(PO.reconnect, PO.ssid)
        await asyncio.to_thread(_po_build_pairs)
        _PO_ALERT["at"], _PO_ALLOWED["t"] = 0.0, 0.0
        msgs.append(f"Pocket Option переподключён, активов: {len(data)}")
    except Exception as e:
        msgs.append(f"Pocket Option не переподключён ({type(e).__name__}): старое подключение оставлено; если истёк SSID — /ssid")
    _start_eval_thread()
    msgs.append("оценка сигналов работает")
    return msgs

async def _bot_restart_cb(cb):
    if getattr(cb.from_user, "id", None) not in PO_ADMIN_IDS:
        await cb.answer("Нет доступа", show_alert=True)
        return
    await cb.answer("♻️ Перезапускаю...")
    msgs = await _bot_soft_restart()
    await cb.message.answer("♻️ Перезапуск:\n• " + "\n• ".join(msgs))

async def _bot_restart_cmd(message):
    if not _po_is_admin(message):
        return
    await message.answer("♻️ Перезапускаю...")
    msgs = await _bot_soft_restart()
    await message.answer("♻️ Перезапуск:\n• " + "\n• ".join(msgs))

if not getattr(dp, "_restart_registered", False):
    dp.callback_query(lambda c: c.data == "ACT|RESTART")(_bot_restart_cb)
    dp.message(Command("restart"))(_bot_restart_cmd)
    dp._restart_registered = True

# ---------- запуск ----------
async def _run_polling(old):
    if old is not None:                                  # ждём, пока прошлый запуск отпустит Telegram
        await asyncio.wait([old], timeout=15)
    try:
        await dp.start_polling(bot, handle_signals=False)
    except asyncio.CancelledError:
        pass
    except Exception as e:
        print("❌ Бот упал:", type(e).__name__, e)

_old_bot = globals().get("_BOT_TASK")
for _t in (_old_bot, globals().get("_AUTOSCAN_TASK")):   # повторный запуск ячейки: гасим прошлый
    if _t is not None and not _t.done():
        _t.cancel()

# 18.12: список пар собирается заново — настройки из ячейки 4 (PO_REAL, PO_OTC, PO_OTC_EXCLUDE) применяются
# (c12 собирает его при загрузке, до ячейки 4)
if callable(globals().get("_po_build_pairs")):
    try:
        _po_build_pairs()
        _n_otc = sum(str(p).endswith(" OTC") for p in EVERY_CANDLE_PAIRS)
        print(f"📋 Пары для анализа: реальных {len(EVERY_CANDLE_PAIRS) - _n_otc}, OTC {_n_otc} "
              f"(PO_REAL = {PO_REAL}, PO_OTC = {PO_OTC!r})")
    except Exception as e:
        print("⚠️ Список пар не пересобран, остаётся прежний:", type(e).__name__, e)

_loop = asyncio.get_event_loop()
_AUTOSCAN_TASK = _loop.create_task(autoscan_loop())
_BOT_TASK = _loop.create_task(_run_polling(_old_bot))
print("✅ Бот запущен в фоне. Отправь /start в Telegram. Остановить: stop_bot(), перезапуск: кнопка ♻️ или /restart")
