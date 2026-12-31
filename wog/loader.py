"""Запуск бота из Colab: ячейки выполняются по порядку в пространстве имён ноутбука,
как если бы они были вставлены в ноутбук. Поэтому все команды (print(po_status()) и т.д.)
работают в обычных ячейках как раньше.

    from wog import loader
    loader.run(globals())       # всё, кроме запуска
    # ... здесь можно поменять настройки ...
    loader.launch(globals())    # запуск бота в фоне
"""
import os

CELLS_DIR = os.path.join(os.path.dirname(__file__), "cells")
CELLS = [
    "c03_settings.py", "c04_bot_core.py", "c05_patch_v7.py", "c06_autoscan_v7_2.py",
    "c07_quant_v8.py", "c08_quant_guard.py", "c09_learning_engine.py", "c10_ai_brain_v10.py",
    "c11_meta_model.py", "c12_po_feed.py", "c12b_po_ticks.py", "c12c_time_guard.py", "c13_backtest.py", "c14_ai_engine.py", "c14b_fable_shadow.py", "c14c_jump_shadow.py", "c14d_quant_shadow.py", "c14e_lead_shadow.py", "c15_lab.py",
    "c16_panel_api.py",
]
LAUNCH = "c17_launch.py"


def _exec(name, ns):
    path = os.path.join(CELLS_DIR, name)
    with open(path, encoding="utf-8") as f:
        code = compile(f.read(), path, "exec")
    exec(code, ns)


def run(ns, skip=()):
    """Выполнить ячейки бота (без запуска). skip — имена файлов, которые пропустить."""
    for name in CELLS:
        if name in skip:
            print("⏭", name)
            continue
        print("▶", name)
        _exec(name, ns)
    print("✅ Код бота загружен. Дальше — loader.launch(globals())")


def launch(ns):
    """Запустить бота в фоне (ячейка «СТАБИЛЬНЫЙ ЗАПУСК»)."""
    _exec(LAUNCH, ns)
