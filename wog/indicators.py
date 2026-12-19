"""Общие индикаторы и статистика проекта (19.12): EMA, ATR, RSI, интервал Уилсона.

Одна реализация на весь проект — ячейки (через c04: _ind), AI-центр, правила по журналу, Fable.
Формулы те же, что были в коде бота: ATR и RSI — сглаживание Уайлдера (ewm alpha = 1/n),
EMA — ewm(span = n). RSI: нет падений → 100, нет движения → 50.
Пакет wog_ai (Google Диск) пока со своими копиями — он в репозиторий не входит.
"""
import math

import numpy as np
import pandas as pd


def ema(x, n):
    """EMA ряда x с периодом n (ewm span = n, adjust = False)."""
    return x.ewm(span=n, adjust=False).mean()


def true_range(df):
    """True Range: max(high − low, |high − close₋₁|, |low − close₋₁|)."""
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    """ATR по Уайлдеру (ewm alpha = 1/n) — ряд той же длины, что df."""
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def rsi(close, n=14):
    """RSI по Уайлдеру — ряд 0..100; нет падений → 100, нет движения → 50, начало ряда → 50."""
    d = close.diff()
    ru = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    rd = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    r = 100 - 100 / (1 + ru / rd.replace(0, np.nan))
    r = r.where(rd != 0, 100.0)
    return r.where(~((rd == 0) & (ru == 0)), 50.0).fillna(50.0)


def wilson(w, n, z=1.96):
    """Интервал Уилсона (95% при z = 1,96) для доли w из n → (нижняя, верхняя) в долях 0..1; n = 0 → (0, 1)."""
    if n <= 0:
        return 0.0, 1.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def wilson_lo(w, n, z=1.96):
    """Нижняя граница Уилсона в долях 0..1; n = 0 → 0."""
    return wilson(w, n, z)[0] if n > 0 else 0.0
