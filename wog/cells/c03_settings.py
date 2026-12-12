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

class Interval:                     # таймфреймы (раньше брались из библиотеки TradingView)
    in_1_minute, in_5_minute, in_15_minute = "1m", "5m", "15m"

# ---------- КЛЮЧИ: в «Секретах» Colab (значок ключа слева) ----------
from google.colab import userdata
BOT_TOKEN = userdata.get("BOT_TOKEN")       # токен бота Telegram
if not BOT_TOKEN:
    raise RuntimeError("Добавьте секрет BOT_TOKEN в «Секретах» Colab и разрешите ему доступ к блокноту")
SIGNAL_CHAT_ID = 1140274839

LOG_FILE = "/content/drive/MyDrive/Colab Notebooks/TradeBot_logs/PO/signals_v7.csv"   # лог, модель, память, архив — в папке PO
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
# Пары бота → символ актива Pocket Option (второе поле не используется)
TV_MAP = {
    "EUR/USD": ("EURUSD","OANDA"),
    "EUR/GBP": ("EURGBP","OANDA"),
    "EUR/AUD": ("EURAUD","OANDA"),
    "EUR/JPY": ("EURJPY","OANDA"),
    "EUR/CHF": ("EURCHF","OANDA"),
    "EUR/CAD": ("EURCAD","OANDA"),

    "GBP/USD": ("GBPUSD","OANDA"),
    "GBP/CAD": ("GBPCAD","OANDA"),
    "GBP/AUD": ("GBPAUD","OANDA"),
    "GBP/CHF": ("GBPCHF","OANDA"),
    "GBP/JPY": ("GBPJPY","OANDA"),

    "USD/JPY": ("USDJPY","OANDA"),
    "USD/CAD": ("USDCAD","OANDA"),
    "USD/CHF": ("USDCHF","OANDA"),

    "AUD/USD": ("AUDUSD","OANDA"),
    "AUD/JPY": ("AUDJPY","OANDA"),
    "AUD/CAD": ("AUDCAD","OANDA"),
    "AUD/CHF": ("AUDCHF","OANDA"),

    "CAD/JPY": ("CADJPY","OANDA"),
    "CAD/CHF": ("CADCHF","OANDA"),
    "CHF/JPY": ("CHFJPY","OANDA"),

}

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

# one-panel state per user
SESS = {}  # user_id: {"pair": str, "panel_msg_id": int}
