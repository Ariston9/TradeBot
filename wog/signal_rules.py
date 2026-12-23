"""ПРАВИЛА ПО ЖУРНАЛУ СИГНАЛОВ (18.12) — третья задача центра решений: «брать / не брать» сигналы сетапов бота.

Учится не на «голых» свечах, а на ваших реальных сигналах: итог по живой цене (result_live), настоящая задержка
входа и выплата. К каждому сигналу добавляются признаки рынка на момент сигнала — из архива свечей (те же, что
считает центр) и из самого журнала (перевес, тренды M1–M30, сдвиг цены к входу, задержка, час, режим).

Для каждой группы «сетап × рынок» (например, FORCED · OTC) ищется условие, при котором сигналы сетапа лучше:
одно условие или пара условий через «И» («брать, только если …»; «не брать, если …» — то же самое с обратным
условием). Признаки, у которых есть направление, повёрнуты по сделке: «+» всегда «за сделку».

Экзамен — как у центра: журнал делится по времени на ПОИСК (50%), ПРОВЕРКУ (25%) и СЕЙФ (25%).
  ПОИСК    — условие лучше всех сигналов группы (биномиальный тест), поправка на перебор (Бенджамини — Хохберг);
  ПРОВЕРКА — результат повторился (лучше всех сигналов группы на этом отрезке);
  СЕЙФ     — нижняя граница 95% выше безубытка, обе половины сейфа выше безубытка и лучше всех сигналов группы.
Это первая сдача. 23.12: правило замораживается и сдаёт второй экзамен на сигналах, которых при поиске ещё не было.
Допуск (approved) — только две сдачи подряд; несданный период снимает правило, и ищется новое. Раньше поиск и экзамен
повторялись каждый день почти на тех же сигналах, и правило могло пройти случайно.
"""
import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import binomtest

RULES_FILE = "signal_rules.json"
MIN_DATE = "2026-12-17 18:00"      # раньше — индикаторы бота считались по сдвинутой на 2 ч истории (испорчено)
SPLIT = (0.50, 0.75)
MIN_GROUP = 300                    # меньше сигналов с итогом в группе — не искать
MIN_N_SEARCH, MIN_N_VALID, MIN_N_VAULT = 60, 30, 30
BLOCK_N = 60                       # сигналов по правилу в каждом следующем экзамене
FDR_Q = 0.10
TOP_SINGLE = 30                    # лучшие одиночные условия, из которых строятся пары
QS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
try:                                        # 18.12: выплаты и безубыток — один словарь на проект (wog/market.py)
    from wog import market as _mk
    from wog.center_exam import twice as _twice
except ImportError:
    import market as _mk
    from center_exam import twice as _twice
BREAKEVEN = {0: _mk.BREAKEVEN["REAL"], 1: _mk.BREAKEVEN["OTC"]}   # реальные 85% / OTC 92% — если в журнале нет выплаты
OUT_SUFFIX = ("_OFF", "_2M", "_3M", "_RND")

# признаки архива (центр): со знаком — поворачиваются по сделке; без знака — как есть
ARCH_SIGNED = ["pct_rank60", "bb_pos", "rsi14", "stoch_k", "z_close20", "impulse_size", "body", "roc3", "q5_roc3",
               "q30_roc3", "accel", "macd_hist", "sl21", "sl_ema20", "m5_sl_ema20", "m15_sl_ema20", "m30_sl_ema20",
               "di_diff", "m30_lv_side", "m1_lv_side", "sd5_side", "sd15_side", "forced_lean"]
ARCH_PLAIN = ["adx", "vol_exp", "ac1_60", "rz1"]
# 19.12: методы центра, которых нет среди чисел выше: структура, BOS/CHoCH, ликвидность, свечные модели, микроцена.
# Голос −1 / 0 / +1, повёрнутый по сделке: +1 — метод за направление сигнала. (столбец «вверх», столбец «вниз» или None)
ARCH_VOTES = {"v_struct1": ("ms1_struct", None), "v_struct5": ("ms5_struct", None), "v_struct15": ("ms15_struct", None),
              "v_struct30": ("m30_struct", None), "v_bos15": ("ms15_bos", None), "v_bos30": ("m30_bos", None),
              "v_choch1": ("ms1_choch", None), "v_choch15": ("ms15_choch", None), "v_choch30": ("m30_choch", None),
              "v_sweep": ("sweep_l", "sweep_h"), "v_falsebo": ("false_bo_dn", "false_bo_up"), "v_fvg": ("fvg_up5", "fvg_dn5"),
              "v_pin": ("pin_bull", "pin_bear"), "v_engulf": ("engulf", None), "v_microbos": ("bos_up5", "bos_dn5"),
              "v_pullback": ("mc_pullback", None), "v_breakout": ("mc_breakout", None), "v_momshift": ("mc_mom_shift", None),
              "v_exhaust": ("mc_exhaust", None), "v_regime": ("mr_dir", None)}
VOTES_RU = {"v_struct1": "структура M1 (HH/HL)", "v_struct5": "структура M5", "v_struct15": "структура M15",
            "v_struct30": "структура M30", "v_bos15": "BOS M15", "v_bos30": "BOS M30", "v_choch1": "CHoCH M1",
            "v_choch15": "CHoCH M15", "v_choch30": "CHoCH M30", "v_sweep": "снятие ликвидности", "v_falsebo": "ложный пробой",
            "v_fvg": "FVG", "v_pin": "пин-бар", "v_engulf": "поглощение", "v_microbos": "Micro BOS", "v_pullback": "Micro Pullback",
            "v_breakout": "Micro Breakout", "v_momshift": "Momentum Shift", "v_exhaust": "затухание", "v_regime": "направление режима"}
ARCH_SWINGS = [1, 5, 15]           # ms{tf}_to_sw_h / _l → «до свинга по ходу» и «от свинга сзади»
NAMES_RU = {"lean": "перевес FORCED", "t1": "тренд M1 по ходу", "t5": "тренд M5 по ходу", "t15": "тренд M15 по ходу",
            "t30": "тренд M30 по ходу", "agree_n": "трендов за сделку", "against_n": "трендов против",
            "drift": "сдвиг цены к входу по ходу (ATR)", "delay": "задержка входа (с)", "atr_pct": "ATR, %",
            "er60": "ER60", "sl21j": "наклон EMA21 по ходу", "hour4": "часы UTC (блок 4 ч)", "mregime": "режим рынка",
            "dir": "направление"}


def market_of(pair):
    return 1 if str(pair).endswith(" OTC") else 0


def family(setup):
    s = str(setup or "")
    for suf in OUT_SUFFIX:
        if s.endswith(suf):
            return None                                   # отсеянные и теневые — не учебные (их отбирали другие фильтры)
    return s or None


try:                                        # 19.12: общие индикаторы и Уилсон (wog/indicators.py)
    from wog import indicators as _ind
except ImportError:
    import indicators as _ind
_wilson = _ind.wilson_lo


# ----------------------------- признаки сигнала --------------------------------------------------
def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if math.isfinite(f) else np.nan


def journal_features(row, d):
    """Признаки из строки журнала (или из того же набора значений в момент живого сигнала). d = +1 BUY, −1 SELL."""
    t = {k: _num(row.get(f"trend_{k}")) for k in ("m1", "m5", "m15", "m30")}
    tw = {k: (v * d if v == v else np.nan) for k, v in t.items()}
    vals = [v for v in tw.values() if v == v]
    ts = pd.Timestamp(row.get("timestamp_utc"))
    el = row.get("entry_live_utc")
    delay = (pd.Timestamp(el) - ts).total_seconds() if isinstance(el, str) and el else _num(row.get("delay_sec"))
    return {"lean": _num(row.get("lean")), "t1": tw["m1"], "t5": tw["m5"], "t15": tw["m15"], "t30": tw["m30"],
            "agree_n": float(sum(v > 0 for v in vals)) if vals else np.nan,
            "against_n": float(sum(v < 0 for v in vals)) if vals else np.nan,
            "drift": _num(row.get("entry_drift_atr")), "delay": delay, "atr_pct": _num(row.get("atr_pct")),
            "er60": _num(row.get("ai_er60")), "sl21j": _num(row.get("ai_sl21")) * d,
            "hour4": f"{(ts.hour // 4) * 4:02d}–{(ts.hour // 4) * 4 + 4:02d}",
            "mregime": row.get("ai_mregime") if isinstance(row.get("ai_mregime"), str) else None,
            "dir": "BUY" if d > 0 else "SELL"}


def archive_features(x, d):
    """Признаки центра на последней закрытой свече (Series или dict), повёрнутые по сделке."""
    g = (lambda k: _num(x.get(k))) if hasattr(x, "get") else (lambda k: np.nan)
    out = {f"a_{k}": g(k) * d for k in ARCH_SIGNED}
    out.update({f"a_{k}": g(k) for k in ARCH_PLAIN})
    for k, (up, dn) in ARCH_VOTES.items():                # 19.12: голоса методов центра по ходу сделки
        a = g(up)
        b = 0.0 if dn is None else g(dn)
        out[k] = float(np.sign((0.0 if a != a else a) - (0.0 if b != b else b))) * d if (a == a or b == b) else np.nan
    for tf in ARCH_SWINGS:
        h, l = g(f"ms{tf}_to_sw_h"), g(f"ms{tf}_to_sw_l")
        out[f"a_room{tf}"] = h if d > 0 else l            # до свинга по ходу сделки
        out[f"a_back{tf}"] = l if d > 0 else h            # до свинга позади
    return out


def _ru(name):
    if name.startswith("a_room"):
        return f"до свинга M{name[6:]} по ходу (ATR)"
    if name.startswith("a_back"):
        return f"до свинга M{name[6:]} позади (ATR)"
    if name.startswith("v_"):
        return VOTES_RU.get(name, name) + " за сделку"
    if name.startswith("a_"):
        return name[2:] + (" по ходу" if name[2:] in ARCH_SIGNED else "")
    return NAMES_RU.get(name, name)


# ----------------------------- набор данных -------------------------------------------------------
def build_dataset(log, candles_dir, asset_of, min_date=MIN_DATE, log_fn=print):
    """Журнал → таблица: сигналы сетапов с итогом по живой цене + признаки журнала и архива на момент сигнала."""
    from wog_ai import research as rs
    d = log.copy()
    d["t"] = pd.to_datetime(d["timestamp_utc"], utc=True, errors="coerce")
    d = d[d.t.notna() & (d.t >= pd.Timestamp(min_date, tz="UTC"))]
    d["fam"] = d["setup"].map(family)
    d = d[d.fam.notna() & d["result_live"].isin(["WIN", "LOSE"]) & d["direction"].isin(["BUY", "SELL"])]
    if d.empty:
        return pd.DataFrame()
    d["dsgn"] = np.where(d.direction == "BUY", 1.0, -1.0)
    d["win"] = (d.result_live == "WIN").astype(int)
    d["otc"] = d.pair.map(market_of)
    rows = []
    for pair, g in d.groupby("pair"):
        x_by_t = {}
        path = os.path.join(candles_dir, f"{asset_of(pair)}_60.csv")
        if os.path.exists(path):
            try:
                a = pd.read_csv(path, parse_dates=["datetime"], date_format="ISO8601").drop_duplicates("datetime").set_index("datetime").sort_index()
                a.index = pd.DatetimeIndex(a.index).tz_localize(None) if a.index.tz is None else a.index.tz_convert(None)
                lo, hi = g.t.min().tz_convert(None) - pd.Timedelta(days=3), g.t.max().tz_convert(None)
                a = a[(a.index >= lo) & (a.index <= hi)][["open", "high", "low", "close"]].astype(float)
                if len(a) >= 1200:
                    F = rs.build_features(a, levels=False)
                    x_by_t = F
            except Exception as e:
                log_fn(f"⚠️ правила по журналу: архив {pair}: {type(e).__name__}: {e}")
        for _, r in g.iterrows():
            dd = r.dsgn
            feat = journal_features(r, dd)
            lab = r.t.tz_convert(None) - pd.Timedelta(minutes=1)          # последняя закрытая свеча перед сигналом
            if isinstance(x_by_t, pd.DataFrame) and lab in x_by_t.index:
                feat.update(archive_features(x_by_t.loc[lab], dd))
            else:
                feat.update(archive_features({}, dd))
            feat.update(t=r.t, pair=pair, fam=r.fam, otc=int(r.otc), win=int(r.win), be=BREAKEVEN[int(r.otc)])
            rows.append(feat)
    return pd.DataFrame(rows)


# ----------------------------- поиск и экзамен -----------------------------------------------------
def _conditions(S):
    """Кандидаты-условия по ПОИСКУ: числовые — пороги по квантилям (≤ / ≥), категориальные — = / ≠."""
    conds = []
    for c in S.columns:
        if c in ("t", "pair", "fam", "otc", "win", "be", "seg"):
            continue
        v = S[c]
        if not pd.api.types.is_numeric_dtype(v):
            for val, n in v.value_counts().items():
                if n >= MIN_N_SEARCH and val is not None:
                    conds += [(c, "==", val), (c, "!=", val)]
        else:
            vv = v.dropna()
            if len(vv) < MIN_N_SEARCH * 2 or vv.nunique() < 2:
                continue
            for q in sorted(set(np.round(vv.quantile(list(QS)).to_numpy(), 6))):
                conds += [(c, "<=", float(q)), (c, ">=", float(q))]
    return conds


def _mask(D, cond):
    c, op, v = cond
    x = D[c]
    if op == "==":
        return (x == v).to_numpy()
    if op == "!=":
        return (x.notna() & (x != v)).to_numpy()
    x = x.to_numpy(dtype=float)
    return np.nan_to_num(x <= v, nan=0).astype(bool) if op == "<=" else np.nan_to_num(x >= v, nan=0).astype(bool)


def mask_of(D, conds):
    m = np.ones(len(D), bool)
    for cond in conds:
        m &= _mask(D, cond)
    return m


def describe(conds):
    def one(c):
        name, op, v = c
        if op in ("==", "!="):
            return f"{_ru(name)} {'=' if op == '==' else '≠'} {v}"
        return f"{_ru(name)} {'≤' if op == '<=' else '≥'} {v:.3g}"
    return " И ".join(one(c) for c in conds)


def _bh(p, q=FDR_Q):
    p = np.asarray(p, float)
    if not len(p):
        return np.zeros(0, bool)
    o = np.argsort(p)
    thr = q * (np.arange(1, len(p) + 1) / len(p))
    ok = p[o] <= thr
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    out = np.zeros(len(p), bool)
    out[o[:k]] = True
    return out


def search_group(G, log_fn=print):
    """Одна группа «сетап × рынок» → лучшее правило с экзаменом (или None) и базовая статистика."""
    G = G.sort_values("t").reset_index(drop=True)
    n = len(G)
    i1, i2 = int(n * SPLIT[0]), int(n * SPLIT[1])
    seg = np.zeros(n, int)
    seg[i1:i2], seg[i2:] = 1, 2
    G["seg"] = seg
    win = G.win.to_numpy()
    be = float(G.be.median())
    base = {s: (float(win[seg == s].mean()), int((seg == s).sum())) for s in (0, 1, 2)}
    S = G[seg == 0]
    cands = []
    for cond in _conditions(S):
        m = _mask(G, cond)
        ms = m & (seg == 0)
        k = int(ms.sum())
        if k < MIN_N_SEARCH or k > 0.9 * base[0][1]:
            continue
        w = int(win[ms].sum())
        cands.append(([cond], k, w, binomtest(w, k, base[0][0], alternative="greater").pvalue))
    cands.sort(key=lambda c: c[3])
    singles = [c[0][0] for c in cands[:TOP_SINGLE]]
    for a in range(len(singles)):
        for b in range(a + 1, len(singles)):
            if singles[a][0] == singles[b][0]:
                continue
            m = _mask(G, singles[a]) & _mask(G, singles[b])
            ms = m & (seg == 0)
            k = int(ms.sum())
            if k < MIN_N_SEARCH:
                continue
            w = int(win[ms].sum())
            cands.append(([singles[a], singles[b]], k, w, binomtest(w, k, base[0][0], alternative="greater").pvalue))
    if not cands:
        return None, base, be, 0, 0
    keep = _bh([c[3] for c in cands])
    surv = [c for c, ok in zip(cands, keep) if ok]
    best = None
    for conds, k, w, p in surv:                                   # ПРОВЕРКА: результат повторился
        m = mask_of(G, conds)
        mv = m & (seg == 1)
        kv = int(mv.sum())
        if kv < MIN_N_VALID:
            continue
        av = float(win[mv].mean())
        if av <= base[1][0]:
            continue
        lo = _wilson(int(win[mv].sum()), kv)
        if best is None or lo > best["valid"][2]:
            best = {"conds": conds, "search": (w / k, k, p), "valid": (av, kv, lo)}
    if best is None:
        return None, base, be, len(cands), len(surv)
    m = mask_of(G, best["conds"]) & (seg == 2)                    # СЕЙФ — один раз
    idx = np.nonzero(m)[0]
    kt = len(idx)
    at = float(win[idx].mean()) if kt else float("nan")
    lo = _wilson(int(win[idx].sum()), kt)
    halves = [float(win[h].mean()) if len(h) else float("nan") for h in (idx[: kt // 2], idx[kt // 2:])]
    ok = kt >= MIN_N_VAULT and lo > be and all(h > be for h in halves) and at > base[2][0]
    best.update(vault=(at, kt, lo), halves=halves, approved=bool(ok), share=float(mask_of(G, best["conds"]).mean()))
    return best, base, be, len(cands), len(surv)


def recheck(prev, G):
    """Замороженное правило прошлого обучения на новых сигналах группы G → группа с добавленными периодами
    или None (правила нет, первый экзамен не сдан или очередной провален: искать заново)."""
    if not prev or not prev.get("rule") or not prev.get("periods") or not prev["periods"][-1]["ok"]:
        return None
    G = G.sort_values("t").reset_index(drop=True)
    t = pd.to_datetime(G.t, utc=True)
    win = G.win.to_numpy(float)
    take = mask_of(G, [tuple(c) for c in prev["rule"]["conds"]])
    hist = list(prev["periods"])
    while True:
        new = (t > pd.Timestamp(hist[-1]["to"])).to_numpy()
        idx = np.nonzero(new & take)[0]
        if len(idx) < BLOCK_N:
            break
        end = t[idx[BLOCK_N - 1]]
        idx = idx[(t[idx] <= end).to_numpy()]
        k, n = int(win[idx].sum()), len(idx)
        lo = _wilson(k, n)
        rest = win[new & ~take & (t <= end).to_numpy()]              # после допуска отсеянные уходят в тень и сюда не попадают
        ok = lo > float(G.be.median()) and (len(rest) < 10 or k / n > float(rest.mean()))
        hist.append({"to": end.isoformat(), "n": n, "acc": k / n, "lo": lo, "ok": bool(ok)})
        if not hist[-1]["ok"]:
            return None
    return dict(prev, periods=hist, approved=_twice(hist))


def train(log, candles_dir, asset_of, out_dir, min_date=MIN_DATE, log_fn=print):
    """Обучение по журналу → signal_rules.json и текстовый отчёт."""
    t0 = datetime.now(timezone.utc)
    D = build_dataset(log, candles_dir, asset_of, min_date, log_fn)
    model = {"trained_at": t0.isoformat(), "min_date": min_date, "groups": {}}
    old = (load(out_dir) or {}).get("groups") or {}
    rep = [f"📒 Правила по журналу сигналов: {t0:%d.%m %H:%M} UTC; сигналы с {min_date} UTC, итог — по живой цене."]
    if D.empty:
        rep.append("Нет сигналов с итогом после этой даты.")
    else:
        rep.append(f"Сигналов с итогом: {len(D)} ({D.t.min():%d.%m %H:%M} — {D.t.max():%d.%m %H:%M}); "
                   f"признаки архива есть у {int(D['a_rsi14'].notna().sum())}.")
        for (fam, otc), G in D.groupby(["fam", "otc"]):
            key = f"{fam}|{'OTC' if otc else 'REAL'}"
            name = f"{fam} · {'OTC' if otc else 'реальные'}"
            if len(G) < MIN_GROUP:
                rep.append(f"\n{name}: {len(G)} сигналов, {G.win.mean() * 100:.1f}% — мало для поиска (нужно {MIN_GROUP}).")
                continue
            kept = recheck(old.get(key), G)
            if kept:                                                 # правило ждёт следующего экзамена или уже допущено
                rep.append(f"\n{name}: {len(G)} сигналов. Правило прежнее: {kept['rule']['desc']}\n  экзамены: "
                           + " → ".join(f"{p['acc'] * 100:.1f}% (n {p['n']}, нижн. {p['lo'] * 100:.1f}%) ✅" for p in kept["periods"])
                           + (" — ДОПУЩЕНО (две сдачи подряд)" if kept["approved"] else
                              f" — ждёт второго экзамена на новых сигналах (нужно {BLOCK_N} по правилу)"))
                model["groups"][key] = dict(kept, n=int(len(G)))
                continue
            best, base, be, nc, ns = search_group(G.copy(), log_fn)
            rep.append(f"\n{name}: {len(G)} сигналов; все сигналы — поиск {base[0][0] * 100:.1f}%, проверка "
                       f"{base[1][0] * 100:.1f}%, сейф {base[2][0] * 100:.1f}% (n {base[2][1]}); безубыток {be * 100:.1f}%. "
                       f"Условий проверено {nc}, прошли поиск {ns}.")
            g = {"n": int(len(G)), "base": base, "be": be, "rule": None, "approved": False}
            if best is None:
                rep.append("  правило не найдено (" + ("ни одно условие не прошло поиск с поправкой на перебор" if not ns
                           else "ничего не повторилось на ПРОВЕРКЕ") + ") — сетап идёт как есть.")
            else:
                s, v, t = best["search"], best["valid"], best["vault"]
                rep.append(f"  БРАТЬ, ТОЛЬКО ЕСЛИ: {describe(best['conds'])} (≈{best['share'] * 100:.0f}% сигналов)")
                rep.append(f"  поиск {s[0] * 100:.1f}% (n {s[1]}) → проверка {v[0] * 100:.1f}% (n {v[1]}) → СЕЙФ "
                           f"{t[0] * 100:.1f}% (n {t[1]}, нижн. {t[2] * 100:.1f}%; половины {best['halves'][0] * 100:.1f} / "
                           f"{best['halves'][1] * 100:.1f}%) → " + ("✅ первая сдача, нужна вторая на новых сигналах" if best["approved"] else "❌ не подтвердилось"))
                g.update(rule={"conds": [list(c) for c in best["conds"]], "desc": describe(best["conds"]),
                               "search": best["search"], "valid": best["valid"], "vault": best["vault"],
                               "halves": best["halves"], "share": best["share"]},
                         periods=[{"to": pd.to_datetime(G.t, utc=True).max().isoformat(), "n": int(t[1]), "acc": float(t[0]),
                                   "lo": float(t[2]), "ok": bool(best["approved"])}])
            model["groups"][key] = g
    txt = "\n".join(rep)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, RULES_FILE)
    if os.path.exists(path):
        os.replace(path, path + ".prev")
    json.dump(model, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    open(os.path.join(out_dir, f"signal_rules_report_{t0:%Y%m%d_%H%M}.md"), "w", encoding="utf-8").write(txt)
    return model, txt


def load(out_dir):
    try:
        return json.load(open(os.path.join(out_dir, RULES_FILE), encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def verdict(model, fam, otc, feats):
    """Живой сигнал сетапа → TAKE / SKIP (правило допущено), SHADOW_TAKE / SHADOW_SKIP (не допущено), NO_RULE."""
    g = ((model or {}).get("groups") or {}).get(f"{fam}|{'OTC' if otc else 'REAL'}")
    if not g or not g.get("rule"):
        return "NO_RULE"
    D = pd.DataFrame([feats])
    for c, _, _ in g["rule"]["conds"]:
        if c not in D:
            D[c] = np.nan
    take = bool(mask_of(D, [tuple(c) for c in g["rule"]["conds"]])[0])
    return ("TAKE" if take else "SKIP") if g.get("approved") else ("SHADOW_TAKE" if take else "SHADOW_SKIP")
