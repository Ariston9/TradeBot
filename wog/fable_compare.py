"""Сравнение вариантов инструкции Fable на уже записанных моментах (29.12).

Снимки рынка и исходы лежат в журнале fable_runtime.sqlite3. Каждый вариант отвечает на одни и те же снимки, поэтому разница между
вариантами не зависит от дня и пары. Запросы идут пакетом (Batch API, половина цены). Запуск платный, поэтому только вручную из c14b:
fable_compare() — показать цену, fable_compare(run=True) — запустить, print(fable_compare_report()) — итоги.
"""
import json
import os

import numpy as np
import pandas as pd

try:
    from wog import fable_center as fb
except ImportError:
    import fable_center as fb

COST = 0.022                                    # $ за ответ в пакете: в журнале ~$0.042, пакет вдвое дешевле


def _with_rules(rules):
    """Инструкция с другими правилами выбора стороны; описание снимка и формат ответа общие."""
    a = fb.SYSTEM.index("- Смотри на картину целиком")
    return fb.SYSTEM[:a] + rules.strip() + "\nОтвет — только JSON по схеме."


METHOD = """
- Разбери рынок по порядку, затем выбери сторону:
  1) Что за рынок: направленный ход (er60 от 0.25, тренды M5 и M15 в одну сторону), боковик (er60 до 0.15) или рывок (свеча или минута больше 1.5 ATR).
  2) Кто ведёт цену сейчас: по ticks.path — ускоряется движение, держится или уже остановилось и разворачивается.
  3) Куда есть место: расстояние до ближайшего максимума и минимума (swings), место в диапазоне часа (pos60).
- Направленный ход: сторона хода, если последняя минута идёт по нему или откат уже остановился.
- Боковик: у края диапазона — к середине, когда движение к краю остановилось; в середине — по движению последней минуты, если до уровня есть место.
- Рывок: пока цена идёт дальше — по нему; остановилась и вернула треть рывка — против него.
- Выбери сторону, за которую говорят место и движение вместе. Если они спорят, решает движение последних 15–30 секунд.
- Признаки одного движения (тренд, RSI, серия свечей) — один довод. p_up = 0.56 должно сбываться в 56% случаев.
"""


def variants():
    """Название → текст инструкции."""
    return {"main": fb.SYSTEM, "method": _with_rules(METHOD)}


def moments(df):
    """Строки журнала с исходом и снимком нынешнего вида → столбец up: 1 — цена выросла за срок сделки, 0 — упала."""
    df = df[df["result"].isin(["WIN", "LOSE"]) & df["payload"].notna()].copy()
    df["pl"] = df["payload"].map(json.loads)
    df = df[~df["pl"].map(lambda p: bool({"similar", "currency", "levels"} & set(p)))]
    df["up"] = ((df["side"] == "BUY") == (df["result"] == "WIN")).astype(int)
    return df


def start(client, df, path, model, effort):
    """Отправить пакет. Номер пакета и тексты пишутся в path: итоги можно забрать и после перезапуска Colab."""
    m, var = moments(df), variants()
    req = [{"custom_id": f"{name}-{r.id}", "params": fb.request(r.pl, model, effort, system=text)} for name, text in var.items() for r in m.itertuples()]
    for q in req:                               # в пакете нет extra_body: поля запроса лежат рядом
        q["params"].update(q["params"].pop("extra_body"))
    b = client.messages.batches.create(requests=req)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"batch": b.id, "n": len(m), "variants": var}, f, ensure_ascii=False)
    return b.id, len(req)


def _score(win):
    n, w = len(win), int(np.sum(win))
    return f"{w} WIN / {n - w} LOSE ({100 * w / n:.0f}%)" if n else "нет ответов"


def report(client, df, path):
    """Итоги пакета: счёт каждого варианта на одних и тех же моментах."""
    if not os.path.exists(path):
        return "Сравнение ещё не запускалось: fable_compare(run=True)"
    with open(path, encoding="utf-8") as f:
        job = json.load(f)
    b = client.messages.batches.retrieve(job["batch"])
    if b.processing_status != "ended":
        c = b.request_counts
        return f"Пакет ещё считается: готово {c.succeeded + c.errored}, осталось {c.processing}. Обычно до часа, повторите позже"
    m = moments(df).set_index("id")
    ans, bad, usd, why = {k: {} for k in job["variants"]}, 0, 0.0, ""
    for r in client.messages.batches.results(job["batch"]):
        name, i = r.custom_id.rsplit("-", 1)
        if r.result.type != "succeeded":
            bad, why = bad + 1, f"{r.result.type} {getattr(r.result, 'error', '')}"[:200]
            continue
        msg = r.result.message
        usd += fb.cost_usd(msg.usage) / 2
        try:
            if msg.stop_reason != "end_turn":
                raise ValueError(f"stop_reason={msg.stop_reason}")
            ans[name][int(i)] = fb.parse("".join(x.text for x in msg.content if x.type == "text"))["side"]
        except (ValueError, KeyError, TypeError) as e:
            bad, why = bad + 1, str(e)[:200]
    both = [i for i in m.index if all(i in a for a in ans.values())]
    if not both:
        return f"Ни одного момента с ответами всех вариантов. Ошибок {bad}: {why}"
    m = m.loc[both]
    w = pd.DataFrame({k: [(ans[k][i] == "BUY") == bool(u) for i, u in m["up"].items()] for k in ans}, index=both)
    w["как было в боте"] = (m["result"] == "WIN").values
    otc, half = m["pair"].str.endswith(" OTC"), np.arange(len(m)) < len(m) // 2
    L = [f"🧪 СРАВНЕНИЕ ИНСТРУКЦИЙ FABLE: {len(m)} одних и тех же моментов, расход ${usd:.2f}, ошибок {bad}" + (f" ({why})" if bad else "")]
    for k in w:
        L += [f"\n{k}: {_score(w[k])}", f"  OTC {_score(w[k][otc])}; реальный рынок {_score(w[k][~otc])}",
              f"  первая половина {_score(w[k][half])}; вторая {_score(w[k][~half])}"]
    a, b_ = list(ans)[:2]
    x, y = int((w[a] & ~w[b_]).sum()), int((w[b_] & ~w[a]).sum())
    z = abs(x - y) / max((x + y) ** 0.5, 1)
    L.append(f"\nРасходятся в {x + y} моментах: прав {a} — {x}, прав {b_} — {y}. " + ("Разница больше обычного разброса" if z >= 1.96 else "Разница в пределах обычного разброса"))
    return "\n".join(L)
