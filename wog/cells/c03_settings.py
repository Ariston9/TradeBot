# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 3) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ================== НАСТРОЙКИ БОТА (Trade Assistant, Pocket Option) ==================
import nest_asyncio
nest_asyncio.apply()
import asyncio, time, os, math
from io import BytesIO
from datetime import datetime, timedelta, timezone
import threading, time
import json, math
import pandas as pd
import matplotlib.pyplot as plt
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, BufferedInputFile
from aiogram.exceptions import TelegramBadRequest

class Interval:                     # таймфреймы для запроса свечей у Pocket Option (PO.get_hist)
    in_1_minute, in_5_minute, in_15_minute = "1m", "5m", "15m"

# ---------- КЛЮЧИ: в «Секретах» Colab (значок ключа слева) ----------
from google.colab import userdata
BOT_TOKEN = userdata.get("BOT_TOKEN")       # токен бота Telegram
if not BOT_TOKEN:
    raise RuntimeError("Добавьте секрет BOT_TOKEN в «Секретах» Colab и разрешите ему доступ к блокноту")
SIGNAL_CHAT_ID = 1140274839

LOG_FILE = "/content/drive/MyDrive/Colab Notebooks/TradeBot_logs/PO/signals_v7.csv"   # лог, модель, память, архив — в папке PO
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
# Пары бота → символ актива Pocket Option (второе поле — источник, всегда PO)
PAIR_MAP = {
    "EUR/USD": ("EURUSD","PO"),
    "EUR/GBP": ("EURGBP","PO"),
    "EUR/AUD": ("EURAUD","PO"),
    "EUR/JPY": ("EURJPY","PO"),
    "EUR/CHF": ("EURCHF","PO"),
    "EUR/CAD": ("EURCAD","PO"),

    "GBP/USD": ("GBPUSD","PO"),
    "GBP/CAD": ("GBPCAD","PO"),
    "GBP/AUD": ("GBPAUD","PO"),
    "GBP/CHF": ("GBPCHF","PO"),
    "GBP/JPY": ("GBPJPY","PO"),

    "USD/JPY": ("USDJPY","PO"),
    "USD/CAD": ("USDCAD","PO"),
    "USD/CHF": ("USDCHF","PO"),

    "AUD/USD": ("AUDUSD","PO"),
    "AUD/JPY": ("AUDJPY","PO"),
    "AUD/CAD": ("AUDCAD","PO"),
    "AUD/CHF": ("AUDCHF","PO"),

    "CAD/JPY": ("CADJPY","PO"),
    "CAD/CHF": ("CADCHF","PO"),
    "CHF/JPY": ("CHFJPY","PO"),

}

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

# one-panel state per user
SESS = {}  # user_id: {"pair": str, "panel_msg_id": int}
