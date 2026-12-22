# Разовая чистка архива свечей от «ступенек». Ячейка в ноутбуке (14.12: можно и при работающем боте):
#   CLEAN_DRY_RUN = True     # True — только отчёт; False — исправить файлы
#   CLEAN_ONLY_OTC = True    # True — только OTC-пары; False — все пары
#   exec(open('/content/TradeBot/wog/tools/clean_archive_steps.py').read())

# ===== Разовая чистка архива свечей M1 от «ступенек» (сдвигов уровня в данных Pocket Option) =====
import os, glob, shutil, threading
import numpy as np, pandas as pd

DRY_RUN   = globals().get("CLEAN_DRY_RUN", True)    # задаётся в ячейке перед exec(...); по умолчанию — только отчёт
ONLY_OTC  = globals().get("CLEAN_ONLY_OTC", True)   # реальные пары по умолчанию не трогаем (скачок может быть настоящим)
STEP_ATR  = 4       # ступенька = разрыв между закрытием свечи и открытием следующей больше 4 средних диапазонов

CANDLES = os.path.join(_PO_DIR, "candles")
BACKUP = CANDLES + "_backup_" + pd.Timestamp.now().strftime("%Y%m%d_%H%M")
_lock = PO.alock if "PO" in globals() else threading.Lock()   # под этой блокировкой бот дописывает архив

total, report = 0, []
for path in sorted(glob.glob(os.path.join(CANDLES, "*_60.csv"))):
    if ONLY_OTC and not path.endswith("_otc_60.csv"):
        continue
    asset = os.path.basename(path).replace("_60.csv", "")
    with _lock:                                               # пока файл правится, бот его не дописывает
        df = pd.read_csv(path, index_col="datetime", parse_dates=["datetime"], date_format="ISO8601")
        df = df[~df.index.duplicated(keep="last")].sort_index()
        cons = df.index.to_series().diff() == pd.Timedelta(minutes=1)          # соседние минуты без перерыва
        med = (df["high"] - df["low"]).rolling(30, min_periods=5).median()
        gap = df["open"] - df["close"].shift()
        step = cons & (gap.abs() > STEP_ATR * med) & (med > 0)
        n = int(step.sum())
        if not n:
            continue
        # Подтягиваем всё, что ДО ступеньки, к уровню после неё (последние свечи — живые и верные).
        # Через перерывы в записи не переносим: куски до и после перерыва не связаны.
        seg = (~cons).cumsum()
        g = gap.where(step, 0.0)
        shift = g[::-1].groupby(seg[::-1]).cumsum()[::-1] - g                # сумма разрывов ПОСЛЕ свечи в её куске
        old_close = df["close"].copy()
        for col in ("open", "high", "low", "close"):
            df[col] = df[col] + shift
        move = float(((df["close"] - old_close).abs() / old_close).max() * 100)
        bad = bool(df[["open", "high", "low", "close"]].le(0).any().any())
        report.append((asset, n, len(df), move, bad))
        total += n
        if DRY_RUN or bad:
            continue
        os.makedirs(BACKUP, exist_ok=True)
        shutil.copy2(path, os.path.join(BACKUP, os.path.basename(path)))   # оригинал — в резервную папку
        df.to_csv(path, index_label="datetime")
        if "PO" in globals():
            PO.arch.pop(asset, None)                          # бот перечитает исправленный файл с диска
            PO.frows.pop(asset, None)

for name, n, rows, move, bad in report:
    print(f"{name:<14} ступенек: {n:>3}   свечей: {rows:>6}   старые цены сдвинутся максимум на {move:.2f}%"
          + ("   ⚠️ пропущено: цена ≤ 0" if bad else ""))
print(f"\nВсего ступенек: {total} в {len(report)} файлах ({'только OTC' if ONLY_OTC else 'все пары'})."
      + ("  DRY_RUN — файлы не изменены. Для чистки: CLEAN_DRY_RUN = False" if DRY_RUN
         else f"  Исправлено. Оригиналы: {BACKUP}"))
