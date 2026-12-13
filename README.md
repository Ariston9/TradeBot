# WOG Trade Bot (TradeBot)

Telegram-бот сигналов для Pocket Option (реальные пары и OTC) и веб-панель для Telegram.

## Что где лежит

| Путь | Что это |
| --- | --- |
| `wog/cells/` | Код бота: ячейки Colab-ноутбука по порядку (c03 … c17), логика без изменений |
| `wog/loader.py` | Выполняет ячейки по порядку в пространстве имён ноутбука |
| `wog/cells/c16_panel_api.py` | API для панели (aiohttp) и туннель ngrok |
| `wog/cells/c17_launch.py` | Запуск в фоне, `stop_bot()`, журнал (`show_log()`, `/log`), перезапуск (`♻️`, `/restart`) |
| `wog/tools/` | Разовые служебные скрипты |
| `colab/WOG_launcher.ipynb` | Ноутбук для Colab: установка → Drive → код с GitHub → запуск |
| `app_v4.html` | Панель «📱 Открыть панель»: сигнал по паре, график PO, лента сигналов, статистика |
| `archive/old_bot_2025/` | Старая версия бота (декабрь 2025) в архиве, ботом WOG не используется |

## Запуск в Colab

1. Откройте `colab/WOG_launcher.ipynb` в Colab (Файл → Открыть блокнот → GitHub).
2. Добавьте секреты Colab: `BOT_TOKEN`, `PO_SSID`, `NGROK_AUTHTOKEN`, при желании `NGROK_DOMAIN` и `PANEL_KEY`.
3. Ячейка 1 → «Перезапустить сеанс» → ячейки 2–5.

Секреты в репозиторий не попадают: токены берутся из «Секретов» Colab, SSID хранится только на Google Диске.

## Панель

Кнопка «📱 Открыть панель» открывает `https://ariston9.github.io/TradeBot/app_v4.html?api=<адрес ngrok>&key=<пароль>`.
API работает только пока бот запущен в Colab. Только чтение: торговать через панель нельзя.

Эндпоинты: `/health`, `/pairs`, `/get_signal?pair=`, `/feed?n=`, `/stats?days=`, `/candles?pair=&n=` (кроме `/health` нужен `key`).
