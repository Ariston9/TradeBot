# Разовая чистка архива свечей от «ступенек» (ячейка из ноутбука). Запускать при ОСТАНОВЛЕННОМ боте:
#   exec(open('/content/TradeBot/wog/tools/clean_archive_steps.py').read())

# ===== Разовая чистка архива свечей от «ступенек» при обучении квант-модели (запускать при ОСТАНОВЛЕННОМ боте) =====
import os, glob, shutil
import numpy as np, pandas as pd

DRY_RUN   = False   # True — только показать, что будет исправлено; False — исправить файлы
STEP_ATR  = 4       # ступенька = разрыв между закрытием свечи и открытием следующей больше 4 средних диапазонов

CANDLES = os.path.join(_PO_DIR, "candles")
if not DRY_RUN:                                             # копия архива перед правкой
    backup = CANDLES + "_backup_" + pd.Timestamp.now().strftime("%Y%m%d_%H%M")
    shutil.copytree(CANDLES, backup)
    print("Копия архива:", backup)

total, report = 0, []
for path in sorted(glob.glob(os.path.join(CANDLES, "*_60.csv"))):
    df = pd.read_csv(path, index_col="datetime", parse_dates=["datetime"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    cons = df.index.to_series().diff() == pd.Timedelta(minutes=1)          # соседние минуты без перерыва
    med = (df["high"] - df["low"]).rolling(30, min_periods=5).median()
    gap = df["open"] - df["close"].shift()
    step = cons & (gap.abs() > STEP_ATR * med) & (med > 0)
    n = int(step.sum())
    if n:
        # Подтягиваем всё, что ДО ступеньки, к уровню после неё (последние свечи — живые и верные).
        # Через перерывы в записи не переносим: куски до и после перерыва не связаны.
        seg = (~cons).cumsum()
        g = gap.where(step, 0.0)
        shift = g[::-1].groupby(seg[::-1]).cumsum()[::-1] - g                # сумма разрывов ПОСЛЕ свечи в её куске
        for col in ("open", "high", "low", "close"):
            df[col] = df[col] + shift
        if not DRY_RUN:
            df.to_csv(path, index_label="datetime")
        report.append((os.path.basename(path).replace("_60.csv", ""), n, len(df)))
        total += n

for name, n, rows in report:
    print(f"{name:<14} ступенек: {n:>3}   свечей в файле: {rows}")
print(f"\nВсего ступенек: {total} в {len(report)} файлах." + ("  (DRY_RUN — файлы не изменены)" if DRY_RUN else "  Исправлено."))
if not DRY_RUN and "PO" in globals():
    PO.arch.clear()                                         # бот перечитает исправленные файлы с диска
