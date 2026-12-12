# Перенесено из Colab-ноутбука WOG_v9_2.ipynb (ячейка 13) без изменений логики.
# Выполняется загрузчиком wog/loader.py в общем пространстве имён ноутбука.

# ======================================================================
# ТЕСТ СЕТАПОВ НА ИСТОРИИ (разовая ячейка, в работу бота не вмешивается)
# Куда вставить: отдельной ячейкой СРАЗУ ПОСЛЕ ячейки Pocket Option Feed
# (перед «СТАБИЛЬНЫЙ ЗАПУСК ДЛЯ COLAB»). Запускать — отдельными ячейками ниже:
#
#     bt_real = backtest_setups("REAL")     # реальные пары
#     bt_otc  = backtest_setups("OTC")      # OTC-пары (фильтр сессии и выходных снимается сам)
#
# Каждый сетап проверяется отдельно (даже выключенные) на экспирации 1, 2 и 3 минуты.
# Вход = закрытие сигнальной свечи (как в боте), ничья не считается ни победой, ни проигрышем.
# Данные — архив свечей Pocket Option: тесту нужно ≥15 ч архива у пары, лучше 3 дня и больше.
# ======================================================================
import os, time
import numpy as np
import pandas as pd


def backtest_setups(market="REAL", pairs=None, n_bars=5000, expiries=(1, 2, 3, 5), step=1, apply_filters=True):
    """market: "REAL" — реальные пары, "OTC" — OTC-пары, "ALL" — все вместе (не рекомендуется: смешивает рынки)."""
    market = market.upper()
    if pairs is None:
        allp = list(EVERY_CANDLE_PAIRS)
        pairs = {"REAL": [p for p in allp if not p.endswith(" OTC")],
                 "OTC": [p for p in allp if p.endswith(" OTC")]}.get(market, allp)
    if not pairs:
        print(f"Нет пар для рынка {market}.")
        return pd.DataFrame()
    naive = lambda s: s.dt.tz_convert("UTC").dt.tz_localize(None)
    rows, minutes, active, t0 = [], 0, 0, time.time()
    print(f"Тест {market}: {len(pairs)} пар. Перед расчётом обновляется архив каждой пары (~4 с на пару)...")
    for pair in pairs:
        otc = pair.endswith(" OTC")
        r1, e1 = _fetch_hist(pair, "1min", n_bars)
        r5, e5 = _fetch_hist(pair, "5min", n_bars)
        r15, e15 = _fetch_hist(pair, "15min", n_bars)
        if r1 is None or r5 is None or r15 is None:
            print(f"❌ {pair}: нет данных ({e1 or e5 or e15})")
            continue
        d1 = _prep(_closed_only(r1, 1)); d5 = _prep(_closed_only(r5, 5)); d15 = _prep(_closed_only(r15, 15))
        hours = (d1["dt_utc"].iloc[-1] - d1["dt_utc"].iloc[0]).total_seconds() / 3600
        if len(d15) < 60:
            print(f"⏳ {pair}: в архиве {hours:.1f} ч — мало (нужно ≥15 ч), пропуск")
            continue
        dt1 = naive(d1["dt_utc"]).values
        ct5 = (naive(d5["dt_utc"]) + pd.Timedelta(minutes=5)).values
        ct15 = (naive(d15["dt_utc"]) + pd.Timedelta(minutes=15)).values
        close, last_sig, n0 = d1["close"].values, {}, len(rows)
        for t in range(150, len(d1) - max(expiries), max(1, step)):
            if dt1[t] - dt1[t - 59] != np.timedelta64(59, "m"):            # пропуск данных в последний час
                continue
            T = dt1[t] + np.timedelta64(1, "m")                              # момент закрытия сигнальной свечи
            i5, i15 = int(np.searchsorted(ct5, T, "right")), int(np.searchsorted(ct15, T, "right"))
            w1, w5, w15 = d1.iloc[t - 149:t + 1], d5.iloc[max(0, i5 - 120):i5], d15.iloc[max(0, i15 - 240):i15]
            if len(w5) < 60 or len(w15) < 60:
                continue
            ts = pd.Timestamp(T)
            minutes += max(1, step)                                          # все проверенные минуты истории
            if apply_filters:                                                # те же фильтры, что в боте
                c = w1.iloc[-1]
                if not otc and not (ts.weekday() < 5 and SESSION_UTC[0] <= ts.hour < SESSION_UTC[1]):
                    continue                                                 # OTC работает круглосуточно
                if c["atr"] / c["close"] * 100 < MIN_ATR_PCT:
                    continue
                spike = (c["high"] - c["low"]) > MAX_SPIKE_ATR * float(w1["atr"].iloc[-2])
            else:
                spike = False
            active += max(1, step)                                           # минуты, прошедшие фильтры
            t1, s1 = _htf_trend(w1); t5, _ = _htf_trend(w5); t15, s15 = _htf_trend(w15)
            ctx = {"d1": w1, "d5": w5, "d15": w15, "t1": t1, "s1": s1, "t5": t5, "t15": t15, "s15": s15}
            t30, _ = _htf_trend(_prep(_to_m30(w15)))
            for name, fn in _SETUP_FUNCS.items():
                if spike and name != "IMPULSE_FADE":       # как в боте: на всплеске — только IMPULSE_FADE
                    continue
                try:
                    r = _m30_adjust(fn(ctx), t30)
                except Exception:
                    r = None
                thr = MIN_POINTS_BY_SETUP.get(name, MIN_POINTS)
                if not r or r["points"] < thr - 1:
                    continue
                group = "MAIN" if r["points"] >= thr else "NEAR"                # NEAR = не хватило 1 очка
                key = (name, group)
                if key in last_sig and t - last_sig[key] < COOLDOWN_MIN:     # пауза, как в боте
                    continue
                last_sig[key] = t
                row = {"pair": pair, "setup": name, "group": group, "dir": r["dir"], "points": r["points"],
                       "time": ts, "hour": ts.hour}
                for e in expiries:
                    if dt1[t + e] - dt1[t] != np.timedelta64(e, "m"):
                        row[f"e{e}"] = None
                        continue
                    diff = close[t + e] - close[t]
                    row[f"e{e}"] = "D" if abs(diff) < 1e-9 else ("W" if (diff > 0) == (r["dir"] == "BUY") else "L")
                rows.append(row)
        print(f"{pair}: архив {hours:.1f} ч, сигналов {len(rows) - n0} ({time.time() - t0:.0f} c)")
    if not rows:
        print("Сигналов нет (скорее всего, архив ещё короткий — проверьте print(po_status())).")
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    path = os.path.join(os.path.dirname(LOG_FILE), f"backtest_setups_{market.lower()}.csv")
    df.to_csv(path, index=False)

    days = minutes / 1440
    print(f"\n=== ТЕСТ СЕТАПОВ — {market}: {df['pair'].nunique()} пар, ≈{days / max(1, df['pair'].nunique()):.1f} суток истории на пару, "
          f"фильтры {'ВКЛ' if apply_filters else 'ВЫКЛ'} (прошло фильтры {active / max(minutes, 1) * 100:.0f}% минут) ===")
    print("Винрейт без ничьих; в скобках — 95% доверительный интервал. "
          "Безубыточность = 100/(100+выплата): при 80% — 55,6%, при 92% — 52,1%.")
    head = f"{'Сетап':<16} {'сигн.':>5} {'в сутки/пару':>12} " + " ".join(f"{str(e) + ' мин':>20}" for e in expiries)
    for group, title in (("MAIN", "СИГНАЛЫ БОТА (порог очков выполнен)"), ("NEAR", "НЕ ХВАТИЛО 1 ОЧКА (стоит ли смягчать порог)")):
        g = df[df["group"] == group]
        if g.empty:
            continue
        print(f"\n— {title} —\n{head}")
        for name in _SETUP_FUNCS:
            s = g[g["setup"] == name]
            if s.empty:
                continue
            cells = []
            for e in expiries:
                v = s[f"e{e}"].dropna()
                w, l, d = int((v == "W").sum()), int((v == "L").sum()), int((v == "D").sum())
                if w + l == 0:
                    cells.append(f"{'—':>20}")
                    continue
                lo, hi = _ci(w, w + l)
                cells.append(f"{w / (w + l) * 100:5.1f}% ({lo:2.0f}–{hi:2.0f}) н{d:>2}".rjust(20))
            print(f"{name:<16} {len(s):>5} {len(s) / max(days, 1e-9):>12.1f} " + " ".join(cells))
    print("\nн — число ничьих. Вывод по сетапу делайте, только если в нём ≥100 сигналов:")
    print("  нижняя граница ДИ выше безубыточности → работает; верхняя ниже 50% → вредит; иначе неотличим от монетки.")
    print("⚠️ Пары коррелируют (общий USD), поэтому реальная погрешность больше, чем в скобках.")
    print("⚠️ Не подбирайте экспирацию по одной таблице: проверьте выбор через несколько дней (запустите тест снова).")
    print(f"Все сигналы сохранены: {path}")
    return df


print('✅ Тест сетапов загружен. Запуск: bt_real = backtest_setups("REAL")  |  bt_otc = backtest_setups("OTC")')
