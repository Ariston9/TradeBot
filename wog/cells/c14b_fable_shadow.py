# ======================================================================
# FABLE — ВТОРОЕ МНЕНИЕ ЦЕНТРА РЕШЕНИЙ (17.12, режим SHADOW; код — wog/fable_center.py).
# Выполняется ПОСЛЕ c14_ai_engine.py. На свече анализируемой пары центр решений считает признаки, голоса методов
# и решение; эта ячейка отдаёт ту же сводку + последние свечи модели Claude Fable 5.2 и пишет её решение
# (BUY / SELL / NO TRADE и P(BUY) на экспирацию пользователя — FABLE_EXPIRY_MIN / FORCED_EXPIRY_MIN, причина) в fable_votes.sqlite3 с живым исходом.
# В Telegram и на кнопку пары НИЧЕГО не уходит. Сетапы бота работают как раньше.
#
# Ключ: Colab → слева «🔑 Секреты» → ANTHROPIC_API_KEY (доступ для ноутбука — включить). Без ключа ячейка просто выключена.
#   fable_ping()                # проверить ключ одним коротким запросом (~$0.001)
#   print(fable_status())       # сколько запросов, пропусков, ошибок, расход сегодня
#   print(fable_report())       # итоги: выигрыш сделок Fable против безубытка, сравнение с центром, калибровка
#   print(fable_last(5))        # последние решения с причинами
# ======================================================================
import os, threading, importlib, time, json
import pandas as pd

FABLE_MODE = "SHADOW"              # "SHADOW" — только журнал; "OFF" — выключить
FABLE_MODEL = "claude-fable-5-2"
FABLE_DAILY_USD = 5.0              # лимит расхода в сутки (UTC); при ~$0.03 за запрос ≈ 160 решений в день
FABLE_PAIR_EVERY_MIN = 3           # не чаще одного запроса по паре раз в N минут
FABLE_PAIRS = None                 # None — все анализируемые пары; или список, например ["EUR/USD OTC", "AUD/CAD OTC"]
FABLE_MAX_PARALLEL = 2             # одновременных запросов; если заняты — свеча пропускается
FABLE_MAX_DELAY_SEC = 30           # свеча закрылась больше N секунд назад — не спрашивать (вход был бы поздним)
FABLE_TIMEOUT_SEC = 25
FABLE_HOLD_STREAM_MIN = 1          # удерживать поток пары до исхода на 1 мин (2/3 мин — если поток ещё открыт)
FABLE_EXPIRY_MIN = None            # 18.12: экспирация прогноза; None — как у сигналов бота (FORCED_EXPIRY_MIN)
FABLE_VOTES = os.path.join(os.path.dirname(LOG_FILE), "fable_votes.sqlite3")

import wog.fable_center as _fb
importlib.reload(_fb)
_fb.MODEL = FABLE_MODEL
FABLE_J = _fb.FableJournal(FABLE_VOTES)
_FB_TLS = threading.local()
_FB_SEM = threading.Semaphore(FABLE_MAX_PARALLEL)
_FB_LAST = {}
_FB_CNT = {"asked": 0, "ok": 0, "errors": 0, "skip_budget": 0, "skip_rate": 0, "skip_busy": 0, "skip_late": 0,
           "skip_nodata": 0, "last_err": "", "lat": [], "since": pd.Timestamp.now(tz="UTC")}
_FB_CLIENT = {"c": None, "err": ""}


def _fable_client():
    if _FB_CLIENT["c"] is None and not _FB_CLIENT["err"]:
        try:
            try:
                import anthropic
            except ImportError:
                import subprocess, sys
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "anthropic"], check=True)
                import anthropic
            key = ""
            try:
                from google.colab import userdata
                key = userdata.get("ANTHROPIC_API_KEY") or ""
            except Exception:
                key = os.environ.get("ANTHROPIC_API_KEY", "")
            if not key:
                _FB_CLIENT["err"] = "нет секрета ANTHROPIC_API_KEY в Colab"
            else:
                _FB_CLIENT["c"] = anthropic.Anthropic(api_key=key, timeout=FABLE_TIMEOUT_SEC, max_retries=0)
        except Exception as e:
            _FB_CLIENT["err"] = f"{type(e).__name__}: {e}"
    return _FB_CLIENT["c"]


def _fable_patch_decide():
    """Запоминать (признаки, голоса, решение) центра в текущем потоке — ячейка 14 вызывает _aic.decide()."""
    if getattr(_aic.decide, "_fable", False):
        return
    base = _aic.decide

    def decide(model, x, pair, payout_pct=None, votes=None):
        dec = base(model, x, pair, payout_pct, votes)
        _FB_TLS.last = (pair, x, votes, dec)
        return dec

    decide._fable = True
    _aic.decide = decide


def _fable_expiry():
    """Экспирация, которую задал пользователь: FABLE_EXPIRY_MIN, иначе FORCED_EXPIRY_MIN, иначе 1 мин."""
    try:
        h = int(FABLE_EXPIRY_MIN or globals().get("FORCED_EXPIRY_MIN") or 1)
    except (TypeError, ValueError):
        h = 1
    return h if h in (1, 2, 3) else 1


def _fable_ask(pair, m1, x, votes, dec, bar_close, pay):
    try:
        cl = _fable_client()
        if cl is None:
            return
        px0, ts0 = _po_live_price(pair)
        if px0 is None:
            _FB_CNT["skip_nodata"] += 1
            return
        delay = (pd.Timestamp(ts0) - bar_close).total_seconds()
        st = PO.store.get(PAIR_MAP[pair][0]) if pair in PAIR_MAP else None       # открытие формирующейся свечи (живой поток)
        live_open = st[2].get("open") if st and isinstance(st[2], dict) else None
        payload = _fb.build_payload(pair, x, votes, dec, m1, px0, delay, pay, live_open=live_open, expiry_min=_fable_expiry())
        _FB_CNT["asked"] += 1
        d, u, lat = _fb.ask(cl, payload, model=FABLE_MODEL)
        px, ts = _po_live_price(pair)                        # вход — по цене в момент ответа Fable
        if px is None:
            _FB_CNT["skip_nodata"] += 1
            return
        direction = d["decision"] if d["decision"] != "NO_TRADE" else ("BUY" if d["p_buy"] >= 0.5 else "SELL")
        otc = int(pair.endswith(" OTC"))
        row = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "pair": pair, "otc": otc, "bar_close": str(bar_close),
               "model": FABLE_MODEL, "decision": d["decision"], "expiry": d["expiry"],   # 18.12: экспирация пользователя
               "direction": direction, "p1": d["p_buy_1"], "p2": d["p_buy_2"], "p3": d["p_buy_3"], "reason": d["reason"],
               "entry_price": px, "entry_ts": pd.Timestamp(ts).isoformat(), "latency_sec": round(lat, 2),
               "delay_sec": round(delay, 1), "payout": pay,
               "c_decision": dec.get("decision"), "c_expiry": dec.get("expiry"),
               "c_p1": dec["p"].get(1), "c_p2": dec["p"].get(2), "c_p3": dec["p"].get(3),
               "in_tok": getattr(u, "input_tokens", 0), "out_tok": getattr(u, "output_tokens", 0),
               "cache_r": getattr(u, "cache_read_input_tokens", 0) or 0,
               "cache_w": getattr(u, "cache_creation_input_tokens", 0) or 0,
               "cost_usd": round(_fb.cost_usd(u), 5), "payload": json.dumps(payload, ensure_ascii=False)}
        rowid = FABLE_J.log(row)
        _FB_CNT["ok"] += 1
        _FB_CNT["lat"] = (_FB_CNT["lat"] + [lat])[-200:]
        if rowid:
            if pair in PAIR_MAP:
                hold = (pd.Timestamp(ts) + pd.Timedelta(minutes=max(FABLE_HOLD_STREAM_MIN, d["expiry"]), seconds=10)).timestamp()
                PO.last_use[PAIR_MAP[pair][0]] = max(PO.last_use.get(PAIR_MAP[pair][0], 0), hold)
            _mm.track(FABLE_J, rowid, {"pair": pair, "entry_price": px, "direction": direction}, _po_live_price, pd.Timestamp(ts))
        if d["decision"] != "NO_TRADE":
            print(f"🧠 FABLE [{pair}] {d['decision']} {d['expiry']} мин P(BUY) {d['p_buy'] * 100:.0f}% · "
                  f"центр {dec.get('decision')} · {d['reason'][:80]}")
    except Exception as e:
        _FB_CNT["errors"] += 1
        _FB_CNT["last_err"] = f"{pair}: {type(e).__name__}: {e}"[:300]
    finally:
        _FB_SEM.release()


def _fable_after_center(pair, m1, res, px, ts):
    if FABLE_MODE != "SHADOW" or _FB_CLIENT["err"]:
        return
    last = getattr(_FB_TLS, "last", None)
    if not last or last[0] != pair or (FABLE_PAIRS and pair not in FABLE_PAIRS):
        return
    _, x, votes, dec = last
    bc = pd.Timestamp(res["bar_close"])
    bc = bc.tz_localize("UTC") if bc.tzinfo is None else bc
    now = pd.Timestamp.now(tz="UTC")
    if (now - bc).total_seconds() > FABLE_MAX_DELAY_SEC:
        _FB_CNT["skip_late"] += 1
        return
    prev = _FB_LAST.get(pair)
    if prev is not None and (now - prev).total_seconds() < FABLE_PAIR_EVERY_MIN * 60 - 5:
        _FB_CNT["skip_rate"] += 1
        return
    if FABLE_J.spent_today() >= FABLE_DAILY_USD:
        _FB_CNT["skip_budget"] += 1
        return
    if not _FB_SEM.acquire(blocking=False):
        _FB_CNT["skip_busy"] += 1
        return
    _FB_LAST[pair] = now
    threading.Thread(target=_fable_ask, args=(pair, m1, x, votes, dec, bc, PO.payout(pair)), daemon=True).start()


if not getattr(_ai_center_step, "_fable_wrapped", False):
    _ai_center_step_before_fable = _ai_center_step

    def _ai_center_step(pair, m1, res, px, ts, pay):
        _fable_patch_decide()                               # после перезапуска ячейки 14 — заново
        _FB_TLS.last = None
        _ai_center_step_before_fable(pair, m1, res, px, ts, pay)
        try:
            _fable_after_center(pair, m1, res, px, ts)
        except Exception as e:
            _FB_CNT["errors"] += 1
            _FB_CNT["last_err"] = f"{pair}: {type(e).__name__}: {e}"[:300]

    _ai_center_step._fable_wrapped = True
_fable_patch_decide()


def fable_ping():
    """Проверить ключ и доступ к модели одним коротким запросом."""
    cl = _fable_client()
    if cl is None:
        print("❌ FABLE:", _FB_CLIENT["err"])
        return
    try:
        m = cl.messages.create(model=FABLE_MODEL, max_tokens=5, messages=[{"role": "user", "content": "Ответь: ок"}])
        print(f"✅ FABLE: ключ работает, модель {FABLE_MODEL} отвечает ({_fb.cost_usd(m.usage):.5f} $)")
    except Exception as e:
        print(f"❌ FABLE: {type(e).__name__}: {e}")


def fable_status():
    c = _FB_CNT
    mins = max(1, int((pd.Timestamp.now(tz="UTC") - c["since"]).total_seconds() // 60))
    lat = f"{sum(c['lat']) / len(c['lat']):.1f} с" if c["lat"] else "—"
    lines = [f"FABLE {FABLE_MODEL}, режим {FABLE_MODE}, работает {mins} мин"
             + (f" — ВЫКЛЮЧЕН: {_FB_CLIENT['err']}" if _FB_CLIENT["err"] else ""),
             f"Запросов: {c['asked']} | записано: {c['ok']} | ошибок: {c['errors']} | ответ в среднем {lat}",
             f"Пропущено: лимит пары {c['skip_rate']} · лимит ${FABLE_DAILY_USD:.0f}/сутки {c['skip_budget']} · "
             f"заняты {c['skip_busy']} · поздно {c['skip_late']} · нет живой цены {c['skip_nodata']}",
             f"Расход сегодня: ${FABLE_J.spent_today():.2f} из ${FABLE_DAILY_USD:.2f}"]
    if c["last_err"]:
        lines.append("  последняя ошибка: " + c["last_err"])
    return "\n".join(lines)


def fable_report(days=None):
    df = FABLE_J.frame()
    if days and len(df):
        df = df[pd.to_datetime(df.ts, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    try:
        cdf = AI_VJ.frame()
    except Exception:
        cdf = None
    return _fb.report(df, cdf)


def _fb_h(r):
    return int(r.expiry) if not pd.isna(r.expiry) and int(r.expiry) in (1, 2, 3) else 1


_fb_p = lambda r: float(getattr(r, f"p{_fb_h(r)}") if not pd.isna(getattr(r, f"p{_fb_h(r)}")) else r.p1)
_fb_r = lambda r: getattr(r, f"r{_fb_h(r)}", None)


def fable_last(n=5):
    df = FABLE_J.frame().tail(n)
    return "\n".join(f"{r.ts[:16]} {r.pair} {r.decision} {'' if pd.isna(r.expiry) else f'{int(r.expiry)} мин '}"
                     f"P(BUY) {_fb_p(r) * 100:.0f}% | центр {r.c_decision} | {_fb_r(r) or '…'} | {r.reason}"
                     for r in df.itertuples()) or "записей нет"


print(f"🧠 FABLE: режим {FABLE_MODE}, модель {FABLE_MODEL}, лимит ${FABLE_DAILY_USD}/сутки, пара — не чаще раза в "
      f"{FABLE_PAIR_EVERY_MIN} мин. Ключ: {'есть' if _fable_client() else _FB_CLIENT['err']}")
