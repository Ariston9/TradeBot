"""31.12: отставание цены Pocket Option от живой цены другого источника. Чистый расчёт без сети: цены подаются снаружи, время — секунды.

Раз в секунду берётся разница «Pocket Option минус источник». Постоянная часть (котировки разных компаний) — медиана за прошедший час.
Остаток делится на обычный минутный ход пары. Остаток от LEVEL: Pocket Option отстала, расчёт — вход в сторону источника.
По каждому случаю запоминаются цены Pocket Option через 0; 0,3; 0,5; 1; 2; 3 с и через минуту после каждой: видно, какая задержка
входа ещё годится. Будущих цен в решении нет."""
import math
from collections import deque

import numpy as np

DELAYS = (0.0, 0.3, 0.5, 1.0, 2.0, 3.0)
HOUR, WARM = 3600, 900          # окно медианы и обычного хода, секунд; меньше WARM — молчим


class Lead:
    def __init__(self, level=0.5, hold=60, gap=60, max_age_po=2.0, max_age_ref=2.0):
        self.level, self.hold, self.gap, self.age_po, self.age_ref = level, hold, gap, max_age_po, max_age_ref
        self.po = self.ref = None                       # (время, цена)
        self.sec, self.diff, self.px = None, deque(maxlen=HOUR), deque(maxlen=HOUR)
        self.base = self.move = None
        self.last, self.live, self.done, self.dev = -1e18, [], [], None

    def on_po(self, t, px):
        self._fill(t)                                   # до t действовала прежняя цена
        self.po = (t, float(px))

    def on_ref(self, t, px):
        self.ref = (t, float(px))

    def _fresh(self, t):
        return self.po and self.ref and t - self.po[0] <= self.age_po and t - self.ref[0] <= self.age_ref

    def _second(self, t):
        s = int(t)
        if s == self.sec:
            return
        if self.sec is not None and s - self.sec > 120:  # разрыв: старые секунды не про сейчас
            self.px.clear()
        self.sec = s
        ok = self._fresh(t)
        self.px.append((s, math.log(self.po[1])) if self.po and t - self.po[0] <= 5 else (s, np.nan))
        self.diff.append(math.log(self.po[1] / self.ref[1]) if ok else np.nan)
        if s % 5 == 0 or self.base is None:
            self._stats()

    def _stats(self):
        d = np.array(self.diff, float)
        d = d[np.isfinite(d)]
        self.base = float(np.median(d)) if len(d) >= WARM else None
        a = np.array(self.px, float).reshape(-1, 2)
        self.move = None
        if len(a) >= WARM:
            i = np.searchsorted(a[:, 0], a[:, 0] - 60)
            ok = a[np.minimum(i, len(a) - 1), 0] == a[:, 0] - 60
            m = np.abs(a[ok, 1] - a[i[ok], 1])
            m = m[np.isfinite(m)]
            self.move = float(m.mean()) if len(m) >= WARM // 2 and m.mean() > 0 else None

    def _fill(self, t):
        """Записать цены входа и выхода, время которых наступило к моменту t (по цене, действующей сейчас)."""
        for c in list(self.live):
            for k, dl in enumerate(DELAYS):
                for part, at in (("in", c["at"] + dl), ("out", c["at"] + dl + self.hold)):
                    if c[part][k] is None and t >= at:   # цена должна быть живой в нужный момент
                        c[part][k] = self.po[1] if at - self.po[0] <= 5 and t - at <= 2 + self.age_po else math.nan
            if None not in c["out"]:
                self.live.remove(c)
                self.done.append(c)

    def step(self, t):
        """Вызывать часто (10–20 раз в секунду). Возвращает новый случай {at, side, dev, ...} или None."""
        if self.po is None:
            return None
        self._fill(t)
        base, move = self.base, self.move                # посчитаны до этой секунды
        new = None
        self.dev = None
        if self._fresh(t) and base is not None and move:
            self.dev = (math.log(self.po[1] / self.ref[1]) - base) / move
            if abs(self.dev) >= self.level and t - self.last >= self.gap:
                self.last = t
                new = dict(at=t, side="SELL" if self.dev > 0 else "BUY", dev=self.dev, age_po=t - self.po[0], age_ref=t - self.ref[0],
                           **{"in": [None] * len(DELAYS), "out": [None] * len(DELAYS)})
                self.live.append(new)
                self._fill(t)
        self._second(t)
        return new

    def take(self):
        out, self.done = self.done, []
        return out


def results(case):
    """Итоги случая по задержкам входа: WIN / LOSE / DRAW / None (цены не было)."""
    out = []
    for a, b in zip(case["in"], case["out"]):
        if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
            out.append(None)
        else:
            m = b - a
            out.append("DRAW" if abs(m) < 1e-12 else "WIN" if (m > 0) == (case["side"] == "BUY") else "LOSE")
    return out
