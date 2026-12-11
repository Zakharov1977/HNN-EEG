# -*- coding: utf-8 -*-
"""Статья 1, редакция 2: GFP / TANOVA / TCT для двух групп и любого условия.

Обёртка над 42_d_gfp_tanova.py: сам скрипт не правится, нужные места
подменяются при запуске. Так старый и новый счёт можно сравнить строка в
строку, а 42-й остаётся тем, что уже описан в черновике.

Что подменяется:
  * состав групп — БП = CG_PD_tms + EG_PD_course, здоровые = обе ветви,
    без ХИМ; ветвь CG_PD_notms подключается ключом --with-pd-notms;
  * условие — target или nontarget (на нецелевых не было нажатия, то есть
    в ответе нет подготовки движения);
  * имена разделов в erp_stats.csv получают суффикс условия и состава,
    чтобы прогоны не затирали друг друга и прежние трёхгрупповые строки;
  * ряд топограмм строится по числу групп, а не на три панели;
  * рисунок сохраняется как e_06_reffree_v2_<условие>.png.

Запуск (из папки со скриптами, в C:\\hnn\\.venv):
    python 42b_d_tanova_v2.py --cond target
    python 42b_d_tanova_v2.py --cond nontarget
    python 42b_d_tanova_v2.py --cond target --with-pd-notms   # устойчивость
Остальные ключи (--perm, --lang, --dpi) передаются в 42-й без изменений.
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pop_flag(name, has_value):
    if name not in sys.argv:
        return None
    i = sys.argv.index(name)
    if has_value:
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    del sys.argv[i]
    return True


COND = pop_flag("--cond", True) or "target"
WITH_NOTMS = bool(pop_flag("--with-pd-notms", False))
if COND not in ("target", "nontarget"):
    raise SystemExit("--cond: target или nontarget")

PD = ["CG_PD_tms", "EG_PD_course"] + (["CG_PD_notms"] if WITH_NOTMS else [])
DIAGNOSIS = {"здоровые": ["CG_HC_notms", "CG_HC_tms"],
             "болезнь Паркинсона": PD}
TAG = f"v2 {COND}" + (" +PD_notms" if WITH_NOTMS else "")

E = importlib.import_module("33_d_erp")
E.DIAGNOSIS = DIAGNOSIS                       # 42-й читает E.DIAGNOSIS

_bd = E.between_diagnoses


def between_diagnoses(*a, **k):
    k["conds"] = (COND,)
    return _bd(*a, **k)


E.between_diagnoses = between_diagnoses

T = importlib.import_module("42_d_gfp_tanova")
T.ANALYSIS = f"{T.ANALYSIS} [{TAG}]"
T.ANALYSIS_SENS = f"{T.ANALYSIS_SENS} [{TAG}]"
T.ANALYSIS_NORM = f"{T.ANALYSIS_NORM} [{TAG}]"

_collect = T.collect


def collect(E_, meta, arrays, cond=None):
    return _collect(E_, meta, arrays, cond=COND)


T.collect = collect

_run_pair = T.run_pair


def run_pair(*a, **k):
    out = _run_pair(*a, **k)
    rows = a[7] if len(a) > 7 else k.get("rows")
    if rows:
        rows[-1]["contrast"] = COND           # в 42-м записано «target» жёстко
    return out


T.run_pair = run_pair


def topo_row(fig, gs, row, maps, labels, I, info, sphere, title, unit):
    """Как в 42-м, но панелей столько, сколько групп."""
    import mne
    v = max(abs(m).max() for m in maps)
    axes = [fig.add_subplot(gs[row, i]) for i in range(len(maps))]
    for ax, m, name in zip(axes, maps, labels):
        im, _ = mne.viz.plot_topomap(
            m, info, axes=ax, show=False, sphere=sphere, cmap="RdBu_r",
            vlim=(-v, v), contours=4)
        ax.set_title(I.t(name), fontsize=8.5)
    pos = axes[0].get_position()
    fig.text(0.5, pos.y1 + 0.028, title, ha="center", va="bottom",
             fontsize=10)
    cax = fig.add_axes([0.92, pos.y0, 0.013, pos.height * 0.8])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7)
    cb.set_label(I.t(unit), fontsize=7.5)
    return axes


T.topo_row = topo_row

if __name__ == "__main__":
    print(f"=== редакция 2: условие {COND}, БП = {PD}")
    T.main()
    src = T.FIG / "e_06_reffree.png"
    dst = T.FIG / f"e_06_reffree_v2_{COND}{'_notms' if WITH_NOTMS else ''}.png"
    if src.exists():
        src.replace(dst)
        print("  рисунок:", dst)
