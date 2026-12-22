"""Исправления AI Engine поверх пакета wog_ai (13.12). Пакет на Google Drive не меняется:
ячейка c14 и процесс исследования вызывают apply() после импорта wog_ai.

1. Разрывы в архиве. Признаки считаются по строкам архива, а не по минутам. Если бот был выключен
   и в архиве дыра, окно «60 свечей» захватывает цены многочасовой давности (TWAP, ATR, режим рынка
   получаются ложными). Живой фильтр такие свечи и так не торгует (GAPS_IN_LAST_HOUR), поэтому
   в статистику правил и в исследование они тоже не идут.
2. IF25 — раздельная статистика для OTC и реальных пар (выплаты и поведение рынков разные).
3. Устойчивость правила = доля недель, в которых правило было лучше монетки (0–100).
   Прежний тест «дни не должны отличаться» на десятках тысяч сделок срабатывал всегда.
4. (16.12) Количественный модуль на M5 и M30 (mtf_quant=True). В пакете количественные признаки считаются только
   на M1, технические — на M1/M5/M15/M30. Добавляются q5_* и q30_* (17 признаков × 2 ТФ) по закрытым свечам M5/M30,
   тем же способом, что технические признаки старших ТФ (_attach_htf); они идут и в живой анализ, и в поиск
   гипотез исследования (SIGNED). Проверка 16.12 (исследование по 02.11–16.12, 32 инструмента): допущенных правил
   не прибавилось (0 → 0), но еженедельное исследование будет искать и среди них.
5. (16.12) Центр решений (center=True): новые признаки wog/ai_center.py — структура HH/HL/LH/LL на M1/M5/M15,
   зоны спроса/предложения M5/M15, микропаттерны M1 — добавляются в build_features (живой анализ и исследование).
6. (17.12) Определение боковика (sideways_fix=True). В пакете SIDEWAYS — всё, что не тренд (ADX < 20) и не всплеск,
   поэтому туда попадало и начало резкого движения: ADX запаздывает, а цена уже идёт по прямой.
   Теперь SIDEWAYS — только при |наклоне EMA21| < SIDE_MAX_SLOPE ATR; при большем наклоне — WEAK_TREND с направлением.
"""
import glob
import os

import numpy as np
import pandas as pd

MTF_QUANT_TF = (5, 30)   # старшие таймфреймы для количественного модуля
MTF_QUANT_COLS = ["roc1", "roc3", "roc5", "roc10", "roc20", "accel", "z_close20", "z5", "rz1", "pct_rank60", "up60",
                  "skew60", "tail60", "vol_exp", "vr5_60", "ac1_60", "rng_z"]
SIDE_MAX_SLOPE = 0.3      # боковик — только при |наклоне EMA21| меньше 0,3 ATR
GAP_WINDOW = 60          # как живой фильтр: разрыв в последних 60 свечах M1
MIN_STABILITY = 60       # правило лучше монетки не меньше чем в 60% недель
WEEK_MIN_N = 30          # неделя учитывается, если в ней ≥ 30 сделок правила
# Исследование по всему архиву (2,3 млн свечей) не помещалось в память Colab вместе с ботом (код −9):
# research_days в apply() ограничивает его последними N днями.


def gap_mask(t):
    """True для свечей, у которых в окне из GAP_WINDOW последних строк есть разрыв (или окна ещё нет)."""
    t = pd.Series(pd.to_datetime(np.asarray(t)))
    span = (t - t.shift(GAP_WINDOW - 1)).dt.total_seconds() / 60
    return np.array(span.isna() | (span > GAP_WINDOW - 1), dtype=bool)


def _stability_weeks(self, name, h, min_n=WEEK_MIN_N):
    """0–100: в каком проценте недель правило выигрывало чаще 50%. None — меньше 3 недель с данными."""
    days = getattr(self, "daily", {}).get(name, {}).get(h, {})
    if not days:
        return None
    d = pd.DataFrame(days, index=["w", "n"]).T
    d.index = pd.to_datetime(d.index)
    wk = d.groupby(d.index.to_period("W")).sum()
    wk = wk[wk["n"] >= min_n]
    if len(wk) < 3:
        return None
    return float(100 * (wk["w"] / wk["n"] > 0.5).mean())


def _apply_mtf_quant():
    """Количественные признаки на M5/M30 → build_features (живой анализ и исследование) и в гипотезы исследования.
    Должно вызываться до обёртки исследования (_gapfix), чтобы она обернула уже расширенный build_features."""
    from wog_ai import feature_engineering as fe, research as rs, quantitative_analysis as qa, technical as ta
    if not getattr(fe.build_features, "_mtfq", False):
        base = fe.build_features

        def build_features(m1, m5=None, m15=None, levels=True, level_rows=None, m30=None):
            F = base(m1, m5, m15, levels=levels, level_rows=level_rows, m30=m30)
            m1o = fe._ohlc(m1)
            for tf, given in ((5, m5), (30, m30)):
                if tf not in MTF_QUANT_TF:
                    continue
                df = fe._ohlc(given) if given is not None else fe.resample(m1o, tf)
                hf = qa.quant_features(df, ta.atr(df))[MTF_QUANT_COLS]
                F = F.join(fe._attach_htf(F.index, hf, tf, f"q{tf}_"))     # к минуте — только закрытые свечи M5/M30
            return F

        build_features.__dict__.update(base.__dict__)          # сохранить метки других дополнений (_center)
        build_features._mtfq = True
        fe.build_features = build_features
    if not getattr(rs.build_features, "_gapfix", False):
        rs.build_features = fe.build_features
    for tf in MTF_QUANT_TF:
        for c in MTF_QUANT_COLS:
            if f"q{tf}_{c}" not in rs.SIGNED:
                rs.SIGNED.append(f"q{tf}_{c}")


def _apply_sideways_fix():
    """SIDEWAYS при заметном наклоне EMA21 (рывок, пока ADX не вырос) → WEAK_TREND по направлению наклона."""
    from wog_ai import market_regime as mr
    if getattr(mr.classify_market, "_sidefix", False):
        return
    base = mr.classify_market

    def classify_market(F):
        out = base(F)
        if "sl21" in F:
            sl = F["sl21"].reindex(out.index)
            m = (out["mregime"] == "SIDEWAYS") & (sl.abs() >= SIDE_MAX_SLOPE)
            out.loc[m, "mregime"] = "WEAK_TREND"
            out.loc[m, "mr_dir"] = np.sign(sl[m]).astype(float)
        return out

    classify_market._sidefix = True
    mr.classify_market = classify_market


def apply(split_markets=True, research_days=None, mtf_quant=False, center=False, sideways_fix=False):
    """Подменяет правила, расчёт устойчивости и признаки для исследования. Повторный вызов безопасен."""
    from wog_ai import ensemble_engine as ee, ai_engine as ae, signal_filter as sf, research as rs
    if sideways_fix:
        _apply_sideways_fix()
    if mtf_quant:
        _apply_mtf_quant()
    if center:                                    # до обёртки исследования (_gapfix) — она обернёт уже расширенные признаки
        import wog.ai_center as _center
        _center.patch_features()

    if split_markets and "IF25" in ee.RULES:
        ee.RULES.pop("IF25")
        ee.RULES["IF25_OTC"] = {"fn": lambda F: ee._impulse(F, 2.5, "OTC"), "desc": "Против импульса ≥ 2,5 ATR (OTC)"}
        ee.RULES["IF25_REAL"] = {"fn": lambda F: ee._impulse(F, 2.5, "REAL"), "desc": "Против импульса ≥ 2,5 ATR (реальные пары)"}
    ae.RULE_RU.update({"IF25_OTC": "Против импульсной свечи ≥ 2,5 ATR (OTC)",
                       "IF25_REAL": "Против импульсной свечи ≥ 2,5 ATR (реальная пара)"})

    ee.RuleBook.stability = _stability_weeks
    sf.MIN_STABILITY = MIN_STABILITY

    if not getattr(rs.build_features, "_gapfix", False):
        bf = rs.build_features

        def build_features(c, *args, **kw):
            """Признаки одной пары для исследования: без свечей с разрывом в окне и во float32.
            Фильтр — сразу по каждой паре, а не после склейки всего архива: иначе в памяти две копии данных.
            float32 — вдвое меньше памяти (исследование по всему архиву падало из-за её нехватки, код −9)."""
            F = bf(c, *args, **kw)
            keep = ~gap_mask(F.index)
            if research_days and len(F):                      # только последние N дней архива (память)
                keep &= np.asarray(F.index >= F.index.max() - pd.Timedelta(days=research_days))
            F = F[keep]
            return F.astype({col: "float32" for col in F.select_dtypes("float64").columns}).copy()   # copy — склеить блоки (без PerformanceWarning)

        build_features._gapfix = True
        rs.build_features = build_features


def rulebook_from_archive(candles_dir, discovered=None, min_rows=1500, log=print):
    """Книга правил по всему архиву свечей без свечей с разрывом в окне. Считает и встроенные правила,
    и найденные исследованием (discovered) — их статистика тоже пересчитывается без разрывов."""
    from wog_ai.feature_engineering import build_features, make_labels
    from wog_ai.ensemble_engine import RuleBook, RULES
    from wog_ai.ai_engine import stitch
    from wog_ai.research import build_rules
    rules = build_rules(dict(RULES), discovered or {})
    frames, n_all, n_gap = [], 0, 0
    for f in sorted(glob.glob(os.path.join(candles_dir, "*_60.csv"))):
        c = pd.read_csv(f, parse_dates=["datetime"], date_format="ISO8601").drop_duplicates("datetime", keep="last").set_index("datetime").sort_index()
        c = c[["open", "high", "low", "close"]].astype(float)
        if len(c) < min_rows:
            continue
        c, _ = stitch(c)
        F = build_features(c, levels=False).join(make_labels(c, entry="next_open").add_suffix("_no"))
        F["otc"] = float(os.path.basename(f).endswith("_otc_60.csv"))
        gap = gap_mask(F.index)
        gap[:300] = True                                        # прогрев индикаторов, как раньше (.iloc[300:])
        n_all, n_gap = n_all + len(F) - 300, n_gap + int(gap[300:].sum())
        F = F[~gap]
        out = pd.DataFrame({"t": F.index, "otc": F["otc"].values}, index=F.index)
        for name, r in rules.items():
            out["d_" + name] = np.asarray(r["fn"](F), float)
        for col in F.columns:
            if col.endswith("_no"):
                out[col] = F[col].values
        frames.append(out.reset_index(drop=True))
    D = pd.concat(frames, ignore_index=True)
    log(f"Книга правил: {len(frames)} инструментов, {len(D)} свечей, {D.t.min()} — {D.t.max()}; "
        f"без свечей с разрывом в окне: убрано {n_gap} из {n_all}")
    fixed = {name: {"fn": (lambda F, n=name: F["d_" + n]), "desc": r.get("desc", name)} for name, r in rules.items()}
    return RuleBook(fixed).fit(D)
