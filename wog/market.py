"""Выплаты и безубыток по рынкам — один словарь на весь проект (18.12).

Безубыток = доля выигрышей, при которой торговля в ноль: 1 / (1 + выплата).
Реальные пары Pocket Option — выплата 85% (безубыток 54,1%), OTC — 92% (52,1%).
Если известна текущая выплата пары — считайте безубыток по ней: breakeven(otc, payout_pct).
"""

PAYOUT = {"REAL": 0.85, "OTC": 0.92}
BREAKEVEN = {k: 1.0 / (1.0 + v) for k, v in PAYOUT.items()}


def market(pair_or_otc):
    """"OTC" / "REAL" по названию пары ("EUR/USD OTC") или по признаку otc (1/0, True/False)."""
    if isinstance(pair_or_otc, str):
        return "OTC" if pair_or_otc.endswith(" OTC") else "REAL"
    return "OTC" if pair_or_otc else "REAL"


def payout(pair_or_otc, payout_pct=None):
    """Выплата 0..1: текущая (payout_pct, %), иначе типовая для рынка."""
    return payout_pct / 100.0 if payout_pct else PAYOUT[market(pair_or_otc)]


def breakeven(pair_or_otc, payout_pct=None):
    """Безубыток 0..1 для пары или рынка; с текущей выплатой — по ней."""
    return 1.0 / (1.0 + payout(pair_or_otc, payout_pct))
