# -*- coding: utf-8 -*-
"""Статья 1, редакция 2: запуск 33_d_erp.py и 39_d_csd.py на двух группах.

Скрипты не правятся: перед запуском в 33_d_erp подменяется DIAGNOSIS
(БП против здоровых, без ХИМ). 39-й берёт группы из 33-го через импорт,
поэтому подмена действует и на него.

ВНИМАНИЕ: 33-й и 39-й пишут в erp_stats.csv под прежними именами разделов
и затрут трёхгрупповые строки. Перед запуском сделайте копию таблицы
(см. инструкцию, шаг 0).

    python run_v2.py erp --only diag
    python run_v2.py erp --only sens
    python run_v2.py csd
    python run_v2.py erp --only diag --with-pd-notms    # устойчивость
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if len(sys.argv) < 2 or sys.argv[1] not in ("erp", "csd"):
    raise SystemExit(__doc__)
which = sys.argv.pop(1)
with_notms = "--with-pd-notms" in sys.argv
if with_notms:
    sys.argv.remove("--with-pd-notms")

E = importlib.import_module("33_d_erp")
E.DIAGNOSIS = {
    "здоровые": ["CG_HC_notms", "CG_HC_tms"],
    "болезнь Паркинсона": ["CG_PD_tms", "EG_PD_course"]
    + (["CG_PD_notms"] if with_notms else []),
}
print("=== редакция 2, группы:", E.DIAGNOSIS)

if which == "erp":
    E.main()
else:
    importlib.import_module("39_d_csd").main()
