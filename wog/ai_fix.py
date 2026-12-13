"""Исправления AI Engine поверх пакета wog_ai (13.12). Пакет на Google Drive не меняется:
ячейка c14 и процесс исследования вызывают apply() после импорта wog_ai.

1. Разрывы в архиве. Признаки считаются по строкам архива, а не по минутам. Если бот был выключен
   и в архиве дыра, окно «60 свечей» захватывает цены многочасовой давности (TWAP, ATR, режим рынка
   получаются ложными). Живой фильтр такие свечи и так не торгует (GAPS_IN_LAST_HOUR), поэтому
   в статистику правил и в исследование они тоже не идут.
2. IF25 — раздельная статистика для OTC и реальных пар (выплаты и поведение рынков разные).
3. Устойчивость правила = доля недель, в которых правило было лучше монетки (0–100).
   Прежний тест «дни не должны отличаться» на десятках тысяч сделок срабатывал всегда.
"""
import glob
import os

import numpy as np
import pandas as pd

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


def apply(split_markets=True, research_days=None):
    """Подменяет правила, расчёт устойчивости и признаки для исследования. Повторный вызов безопасен."""
    from wog_ai import ensemble_engine as ee, ai_engine as ae, signal_filter as sf, research as rs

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
            return F.astype({col: "float32" for col in F.select_dtypes("float64").columns})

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
        c = pd.read_csv(f, parse_dates=["datetime"]).drop_duplicates("datetime", keep="last").set_index("datetime").sort_index()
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
