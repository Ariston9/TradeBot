# Заполнение архива свечей РЕАЛЬНЫХ пар внешней историей M1 (Dukascopy, tlap.io и т. п.) (17.12). Ячейка в ноутбуке при работающем боте:
#   exec(open('/content/TradeBot/wog/tools/import_dukascopy.py').read())
#
# Откуда берутся свечи (папка ticks_test рядом с candles, на Google Диске):
#   • ticks_test/prep_<ПАРА>/m1_ГГГГММ.csv.gz — минутные свечи из тиков (их делает tick_prep.py; середина bid/ask);
#   • ticks_test/m1_import/*.csv (или dukascopy_m1/) — минутные свечи M1 в UTC, формат csv; имя файла начинается
#     с инструмента: EURCHF_m1.csv, eurchf-m1-bid-....csv → EURCHF. Если по паре есть prep_<ПАРА> (из тиков) — берётся он.
# Для каждой пары, по которой есть свечи:
#   1. Проверка по старому архиву PO (candles_bad_*) за период ДО 05.12, когда он был верным: сдвиг времени (должен быть 0),
#      совпадение минутных движений и разница уровня цены. Не прошла — пара пропускается.
#   2. Уровень выравнивается на медианную разницу с PO (у bid-свечей Dukascopy она ~0,1–0,3 пункта).
#   3. Свечи вставляются в архив бота раньше первой живой свечи; живые свечи не перезаписываются.
# OTC-пары не трогаются: это собственный поток брокера, у Dukascopy его нет.
import os, glob
import numpy as np
import pandas as pd

IMP_CHECK_TO = pd.Timestamp("2026-12-05")      # старый архив PO верен до этой даты (сверено с Dukascopy и тиками 17.12)
IMP_MIN_CORR = 0.9                             # минимальная корреляция минутных движений с PO
IMP_MAX_LEVEL_PIPS = 3.0                       # максимальная разница уровня с PO, пунктов
IMP_DRY_RUN = globals().get("IMP_DRY_RUN", False)   # True — только отчёт


def _imp_pip(asset):
    return 0.01 if "JPY" in asset else 0.0001


def _imp_load(asset):
    """Минутные свечи Dukascopy по активу PO (EURUSD): из prep_<ПАРА> и/или dukascopy_m1. Индекс — начало минуты, UTC."""
    base = os.path.join(_PO_DIR, "ticks_test")
    parts = []
    for f in sorted(glob.glob(os.path.join(base, f"prep_{asset}", "m1_*.csv.gz"))):
        d = pd.read_csv(f, parse_dates=["datetime"]).set_index("datetime")
        parts.append(d[["open", "high", "low", "close"]])
    files = [] if parts else sorted(glob.glob(os.path.join(base, "m1_import", "*.csv")) + glob.glob(os.path.join(base, "dukascopy_m1", "*.csv")))
    for f in files:
        if not os.path.basename(f).upper().replace("-", "").replace("_", "").startswith(asset):
            continue
        d = pd.read_csv(f)
        tc = next(c for c in d.columns if "time" in c.lower() or "date" in c.lower())
        if pd.api.types.is_numeric_dtype(d[tc]):
            v = d[tc].astype("int64")
            t = pd.to_datetime(v, unit="ms" if v.median() > 1e11 else "s")
        else:
            t = pd.to_datetime(d[tc], utc=True).dt.tz_localize(None)
        parts.append(d.set_index(t)[["open", "high", "low", "close"]].astype(float))
    if not parts:
        return None
    m = pd.concat(parts)
    m = m[~m.index.duplicated(keep="last")].sort_index()
    m.index.name = "datetime"
    return m


def _imp_ref(asset):
    """Старый архив PO по паре (до IMP_CHECK_TO) — для проверки времени и уровня."""
    for d in sorted(glob.glob(os.path.join(_PO_DIR, "candles_bad_*")), reverse=True):
        p = os.path.join(d, f"{asset}_60.csv")
        if os.path.exists(p):
            r = pd.read_csv(p, parse_dates=["datetime"]).drop_duplicates("datetime", keep="last").set_index("datetime").sort_index()
            return r[r.index < IMP_CHECK_TO]
    return None


def _imp_check(duk, ref, asset):
    """Сдвиг времени (мин), корреляция минутных движений и разница уровня (пункты) Dukascopy относительно PO."""
    pip = _imp_pip(asset)
    rd, rp = duk.close.diff(), ref.close.diff()
    best = None
    for sh in range(-180, 181, 1) if len(ref) else []:
        if sh % 60 and abs(sh) > 5:                     # ±5 мин подробно, дальше — целые часы
            continue
        x = pd.concat([rp, rd.shift(sh, freq="min")], axis=1, join="inner").dropna()
        if len(x) < 500:
            continue
        c = x.corr().iloc[0, 1]
        if best is None or c > best[1]:
            best = (sh, c, len(x))
    if best is None:
        return None
    x = pd.concat([ref.close.rename("po"), duk.close.rename("du")], axis=1, join="inner").dropna()
    lvl = float((x.po - x.du).median() / pip)
    return {"shift_min": best[0], "corr": round(best[1], 3), "n": best[2], "level_pips": round(lvl, 2)}


def import_dukascopy():
    real = [PAIR_MAP[p][0] for p in _PO_REAL_PAIRS if p in PAIR_MAP]
    lines = [f"Импорт истории M1 в архив реальных пар{' (ТОЛЬКО ОТЧЁТ)' if IMP_DRY_RUN else ''}:"]
    for asset in real:
        duk = _imp_load(asset)
        if duk is None or duk.empty:
            continue
        ref = _imp_ref(asset)
        chk = _imp_check(duk, ref, asset) if ref is not None and len(ref) else None
        if chk is None:
            lines.append(f"  {asset}: нет старого архива PO для проверки — пропущено")
            continue
        ok = chk["shift_min"] == 0 and chk["corr"] >= IMP_MIN_CORR and abs(chk["level_pips"]) <= IMP_MAX_LEVEL_PIPS
        head = (f"  {asset}: внешние свечи {duk.index.min():%d.%m.%Y} — {duk.index.max():%d.%m.%Y}, {len(duk)} свечей | "
                f"сверка с PO до {IMP_CHECK_TO:%d.%m}: сдвиг {chk['shift_min']:+d} мин, корр. {chk['corr']}, "
                f"уровень PO−внешние {chk['level_pips']:+.2f} п. ({chk['n']} мин)")
        if not ok:
            lines.append(head + " → НЕ прошла проверку, пропущено")
            continue
        d = duk.copy()
        d[["open", "high", "low", "close"]] += chk["level_pips"] * _imp_pip(asset)   # уровень как у PO
        d["volume"] = 0.0
        live = _POG["live"].get(asset)
        arch = PO._arch_get(asset)
        first_live = pd.to_datetime(min(live), unit="s") if live else (arch.index.min() if arch is not None and len(arch) else None)
        if first_live is not None:
            d = d[d.index < first_live]
        d = d.tail(PO_ARCHIVE_ROWS)
        n = 0 if IMP_DRY_RUN else _pog_write(asset, d)
        lines.append(head + f" → вставлено {n} свечей ({d.index.min():%d.%m %H:%M} — {d.index.max():%d.%m %H:%M})")
    if len(lines) == 1:
        lines.append("  нет файлов: положите свечи в ticks_test/m1_import/ или ticks_test/prep_<ПАРА>/")
    print("\n".join(lines))


import_dukascopy()
