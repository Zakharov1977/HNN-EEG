# -*- coding: utf-8 -*-
"""Статья 1, ред. 2 (v3), пункт 2.6: разведочная eLORETA на шаблонной голове.

Статус в статье: РАЗВЕДОЧНЫЙ. Индивидуальных МРТ и оцифровки электродов нет,
поэтому используется шаблон fsaverage (трёхслойная BEM, кора ico-5, 20 484
источника) и шаблонные позиции standard_1005 для тех же названий
отведений. Ошибка такой модели — сантиметры, то есть разрешение на уровне
долей и крупных областей, не борозд. Отсюда и вопрос анализа: согласуется
ли топографическая картина (ослабленное раннее затылочное поле P1 у БП,
усиленное позднее лобное P2) с распределением источников. Новых
утверждений о локализации из него не делается.

Что считается:
  1. Прямая модель fsaverage, обратный оператор eLORETA (свободная
     ориентация с ограничением loose = 0,2, depth = 0,8, λ² = 1/9).
     Ковариация шума одна и та же диагональная для всех (make_ad_hoc_cov):
     обратный оператор у всех участников одинаков, и различие групп в
     источниках — это линейное преобразование различия на скальпе, без
     вклада индивидуальной оценки шума.
  2. Для каждого участника, условия (целевые, нецелевые) и окна (P1 90–130,
     P2 220–300 мс): средняя по окну величина тока в каждом источнике.
     Две меры: «сила» — сама величина (log); «конфигурация» — величина,
     делённая на среднее по всей коре (аналог нормировки на GFP).
  3. Проверка модели: у здоровых в окне P1 максимум должен приходиться на
     затылочные области. Если нет — в выход пишется предупреждение, и
     результат в текст не идёт.
  4. Статистика:
     - 68 областей атласа Desikan–Killiany: Манн–Уитни, поправка
       Бенджамини–Хохберга внутри «условие × окно × мера»;
     - кластерный перестановочный тест по коре (F, порог p = 0,01,
       1000 перестановок, соседство источников).
  5. Выход: tab/eloreta_v3.csv, строки «[v3] 2.6 eLORETA» в erp_stats.csv,
     групповые средние в deriv/eloreta/*.stc (смотреть в MNE),
     рисунок fig_v2/S_eloreta_v3.png (проекции коры, без 3D-зависимостей).

Запуск:
  python 50_d_eloreta.py                    # fsaverage; при первом запуске
                                            # MNE скачает шаблон (~200 МБ)
  python 50_d_eloreta.py --perm 1000 --lang en
  python 50_d_eloreta.py --sphere           # только обкатка кода: сфера
"""
import argparse
import csv
import importlib
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mne  # noqa: E402
from mne.minimum_norm import (make_inverse_operator, apply_inverse,  # noqa
                              prepare_inverse_operator)

mne.set_log_level("ERROR")
E = importlib.import_module("33_d_erp")
HC_NAME, PD_NAME = "здоровые", "болезнь Паркинсона"
GROUPS = {HC_NAME: ["CG_HC_notms", "CG_HC_tms"],
          PD_NAME: ["CG_PD_tms", "EG_PD_course"]}
E.DIAGNOSIS = GROUPS
WIN = {"P1": (0.09, 0.13), "P2": (0.22, 0.30)}
LAMBDA2 = 1 / 9
PFX = "[v3] 2.6 eLORETA"
OCC = {"lateraloccipital", "cuneus", "pericalcarine", "lingual", "fusiform"}


# ------------------------------------------------------------- модель
def eeg_info(ch_names):
    ev = mne.read_evokeds(E.DERIV / "template-ave.fif", verbose=False)[0]
    assert ev.ch_names == ch_names, "каналы кэша и шаблона расходятся"
    info = ev.info.copy()
    mont = mne.channels.make_standard_montage("standard_1005")
    low = {c.lower(): c for c in mont.ch_names}
    miss = [c for c in ch_names if c.lower() not in low]
    if miss:
        raise SystemExit(f"нет в standard_1005: {miss}")
    info.set_montage(mont, match_case=False, on_missing="raise")
    return info


def forward_fsaverage(info, out):
    from mne.datasets import fetch_fsaverage
    fs_dir = Path(fetch_fsaverage(verbose=True))
    subjects_dir = fs_dir.parent
    src = mne.read_source_spaces(fs_dir / "bem" / "fsaverage-ico-5-src.fif")
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    f = out / "fsaverage-eeg-fwd.fif"
    if f.exists():
        fwd = mne.read_forward_solution(f)
    else:
        fwd = mne.make_forward_solution(info, trans="fsaverage", src=src,
                                        bem=bem, eeg=True, meg=False,
                                        mindist=5.0, n_jobs=1)
        mne.write_forward_solution(f, fwd, overwrite=True)
    labels = [lb for lb in mne.read_labels_from_annot(
        "fsaverage", "aparc", subjects_dir=subjects_dir)
        if "unknown" not in lb.name]
    return fwd, labels, subjects_dir


def forward_sphere(info):
    """Только для обкатки кода: сфера и объёмная сетка."""
    sph = mne.make_sphere_model("auto", "auto", info)
    src = mne.setup_volume_source_space(sphere=sph, pos=12.0)
    fwd = mne.make_forward_solution(info, trans=None, src=src, bem=sph,
                                    eeg=True, meg=False)
    rr = fwd["src"][0]["rr"][fwd["src"][0]["vertno"]]
    # псевдообласти: 12 секторов по углу и высоте
    ang = np.digitize(np.arctan2(rr[:, 1], rr[:, 0]), np.linspace(-np.pi,
                                                                  np.pi, 7))
    up = (rr[:, 2] > np.median(rr[:, 2])).astype(int)
    lab = ang * 2 + up
    labels = [("sector%02d" % k, np.flatnonzero(lab == k))
              for k in np.unique(lab)]
    return fwd, labels, None


# ---------------------------------------------------------- источники
def source_values(E_, meta, arrays, idx, info, inv, times, cond):
    """-> {окно: массив (участник, источник)} средней величины тока."""
    out = {w: [] for w in WIN}
    lo = min(w[0] for w in WIN.values()) - 0.01
    hi = max(w[1] for w in WIN.values()) + 0.01
    for i in idx:
        ev = mne.EvokedArray(arrays[cond][i].astype(float), info,
                             tmin=float(times[0]), nave=30, verbose=False)
        ev.crop(lo, hi)
        stc = apply_inverse(ev, inv, LAMBDA2, method="eLORETA",
                            pick_ori=None, prepared=True, verbose=False)
        for wn, w in WIN.items():
            out[wn].append(stc.copy().crop(*w).data.mean(axis=1))
    return {w: np.array(v) for w, v in out.items()}


def label_matrix(labels, src, n_src, sphere):
    """Список (имя, индексы источников в порядке stc)."""
    if sphere:
        return labels
    off = [0, len(src[0]["vertno"])]
    out = []
    for lb in labels:
        h = 0 if lb.hemi == "lh" else 1
        ok = np.isin(src[h]["vertno"], lb.vertices)
        out.append((lb.name, np.flatnonzero(ok) + off[h]))
    return out


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def cles(x, y):
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x > y) + 0.5 * (x == y)).mean())


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--sphere", action="store_true")
    ap.add_argument("--lang", default="ru", choices=["ru", "en"])
    a = ap.parse_args()
    ru = a.lang == "ru"
    T = (lambda r, e: r if ru else e)

    out = E.DERIV / "eloreta"
    out.mkdir(parents=True, exist_ok=True)
    meta, arrays, times, ch_names = E.load_cache()
    info = eeg_info(ch_names)
    tmp = mne.EvokedArray(np.zeros((len(ch_names), 2)), info)
    tmp.set_eeg_reference(projection=True, verbose=False)
    info = tmp.info

    if a.sphere:
        fwd, labels, subjects_dir = forward_sphere(info)
    else:
        fwd, labels, subjects_dir = forward_fsaverage(info, out)
    src = fwd["src"]
    n_src = sum(len(s["vertno"]) for s in src)
    print(f"источников: {n_src}, отведений: {len(ch_names)}")

    cov = mne.make_ad_hoc_cov(info, verbose=False)
    inv = make_inverse_operator(info, fwd, cov, loose=0.2 if not a.sphere
                                else 1.0, depth=0.8, verbose=False)
    inv = prepare_inverse_operator(inv, nave=30, lambda2=LAMBDA2,
                                   method="eLORETA", verbose=False)

    lab = label_matrix(labels, src, n_src, a.sphere)
    rows, table = [], []
    if a.sphere:   # объёмная сетка: соседи — ближе 1,1 шага сетки
        from scipy.sparse import csr_matrix
        from scipy.spatial.distance import cdist
        rr0 = src[0]["rr"][src[0]["vertno"]]
        dd = cdist(rr0, rr0)
        adj = csr_matrix((dd > 0) & (dd < 0.0133))
    else:
        adj = mne.spatial_src_adjacency(src, verbose=False)
    gmeans = {}

    for cond in ("target", "nontarget"):
        idx = {}
        for n, gcs in GROUPS.items():
            ii = []
            for g in gcs:
                ii += E.pick_cells(meta, arrays, cond, group_code=g,
                                   load="2", moment="1", visit=1)
            idx[n] = sorted(ii)
        print(f"\n=== {cond}: n = {[len(v) for v in idx.values()]}")
        val = {n: source_values(E, meta, arrays, idx[n], info, inv, times,
                                cond) for n in GROUPS}
        for wn in WIN:
            raw = {n: val[n][wn] for n in GROUPS}
            measures = {
                "сила (log)": {n: np.log(raw[n]) for n in GROUPS},
                "конфигурация": {n: raw[n] / raw[n].mean(axis=1,
                                                         keepdims=True)
                                 for n in GROUPS},
            }
            gmeans[(cond, wn)] = {n: raw[n].mean(axis=0) for n in GROUPS}
            # проверка модели: где максимум у здоровых
            g = raw[HC_NAME].mean(axis=0)
            lm = sorted(((g[v].mean(), nm) for nm, v in lab if len(v)),
                        reverse=True)[:5]
            top = [nm for _, nm in lm]
            print(f"   {wn}: максимум у здоровых — {', '.join(top)}")
            if wn == "P1" and not a.sphere:
                occ = any(t.split("-")[0] in OCC for t in top[:3])
                rows.append(dict(analysis=PFX, contrast=cond,
                                 comparison="проверка модели",
                                 test="области максимума P1 у здоровых",
                                 n=len(idx[HC_NAME]), window_ms="90–130",
                                 n_ch="", p=1.0,
                                 detail=("затылочная: да" if occ else
                                         "ЗАТЫЛОЧНОЙ НЕТ — модель "
                                         "ненадёжна, в текст не брать")
                                 + "; " + ", ".join(top)))
                if not occ:
                    print("   !!! максимум P1 не затылочный: результат "
                          "eLORETA в текст не идёт")

            for mname, m in measures.items():
                h, d = m[HC_NAME], m[PD_NAME]
                ps, recs = [], []
                for nm, v in lab:
                    if not len(v):
                        continue
                    x, y = h[:, v].mean(axis=1), d[:, v].mean(axis=1)
                    p = stats.mannwhitneyu(x, y).pvalue
                    ps.append(p)
                    recs.append((nm, np.median(x), np.median(y), p,
                                 cles(x, y)))
                q = bh(ps)
                for (nm, mx, my, p, c), qq in zip(recs, q):
                    table.append(dict(cond=cond, window=wn, measure=mname,
                                      label=nm, hc=round(float(mx), 4),
                                      pd=round(float(my), 4),
                                      p=round(float(p), 5),
                                      q_fdr=round(float(qq), 5),
                                      CLES=round(c, 3)))
                n_sig = int((q < 0.05).sum())
                best = sorted(zip(q, ps, recs), key=lambda z: z[1])[:5]
                print(f"   {wn} {mname:<13} областей с q<0,05: {n_sig}; "
                      "сильнее всего: " + "; ".join(
                          f"{r[0]} p={p:.3g} CLES={r[4]:.2f}"
                          for _, p, r in best))
                rows.append(dict(
                    analysis=PFX, contrast=cond,
                    comparison=f"{HC_NAME} vs {PD_NAME}",
                    test=f"области Desikan–Killiany, {mname}, окно {wn}",
                    n=len(h) + len(d),
                    window_ms=f"{WIN[wn][0]*1000:.0f}–{WIN[wn][1]*1000:.0f}",
                    n_ch=len(recs), p=float(min(ps)),
                    detail=f"q<0,05 в {n_sig} обл.; минимум: "
                           + "; ".join(f"{r[0]} (p={p:.3g}, q={qq:.3g}, "
                                       f"CLES {r[4]:.2f})"
                                       for qq, p, r in best[:3])))
                # кластерный тест по коре
                thr = stats.f.ppf(1 - 0.01, 1, len(h) + len(d) - 2)
                F, cl, pc, _ = mne.stats.permutation_cluster_test(
                    [h, d], adjacency=adj, threshold=thr,
                    n_permutations=a.perm, seed=5, out_type="indices",
                    verbose=False)
                sig = [(c, p) for c, p in zip(cl, pc) if p < 0.05]
                for c, p in sig:
                    vv = np.asarray(c[0] if isinstance(c, tuple) else c)
                    names = [nm for nm, v in lab if np.isin(v, vv).any()]
                    rows.append(dict(
                        analysis=PFX, contrast=cond,
                        comparison=f"{HC_NAME} vs {PD_NAME}",
                        test=f"кластер по коре, {mname}, окно {wn}",
                        n=len(h) + len(d),
                        window_ms=f"{WIN[wn][0]*1000:.0f}–"
                                  f"{WIN[wn][1]*1000:.0f}",
                        n_ch=len(vv), p=float(p),
                        detail="области: " + ", ".join(names[:10])))
                print(f"      кластеров p<0,05: {len(sig)}"
                      + (" (" + ", ".join(f"p={p:.3f}, {len(np.asarray(c[0] if isinstance(c, tuple) else c))} ист."
                                          for c, p in sig) + ")"
                         if sig else ""))

            # групповые средние на диск
            if not a.sphere:
                for n, tag in ((HC_NAME, "HC"), (PD_NAME, "PD")):
                    v = gmeans[(cond, wn)][n]
                    stc = mne.SourceEstimate(
                        v[:, None], [s["vertno"] for s in src], tmin=0,
                        tstep=1, subject="fsaverage")
                    stc.save(out / f"{cond}_{wn}_{tag}", overwrite=True)

    E.save_stats(rows, "v3 eLORETA")
    path = E.TAB / "eloreta_v3.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), delimiter=";")
        w.writeheader()
        w.writerows(table)
    print("  ", path)

    # ------------------------------------------------------- рисунок
    rr = np.concatenate([s["rr"][s["vertno"]] for s in src]) * 1000
    fig, axs = plt.subplots(4, 4, figsize=(12, 11.5))
    # вид: (подпись, ось X, ось Y, маска, знак X, глубина — что ближе к зрителю)
    views = [(T("сверху", "top"), 0, 1, None, 1, rr[:, 2]),
             (T("левое полушарие", "left"), 1, 2, rr[:, 0] < 0, -1,
              -rr[:, 0]),
             (T("правое полушарие", "right"), 1, 2, rr[:, 0] >= 0, 1,
              rr[:, 0]),
             (T("сзади", "back"), 0, 2, None, 1, -rr[:, 1])]
    r = 0
    for cond in ("target", "nontarget"):
        for wn in WIN:
            gm = gmeans[(cond, wn)]
            h = gm[HC_NAME] / gm[HC_NAME].mean()
            d = gm[PD_NAME] / gm[PD_NAME].mean()
            diff = np.log(d / h)                    # БП относительно здоровых
            vmax = np.percentile(np.abs(diff), 99)
            for k, (vn, i, j, msk, sgn, depth) in enumerate(views):
                ax = axs[r, k]
                m = np.ones(len(rr), bool) if msk is None else msk
                x = rr[m, i] * sgn
                order = np.argsort(depth[m])        # ближние рисуются последними
                sc = ax.scatter(x[order], rr[m, j][order], c=diff[m][order],
                                cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=2,
                                lw=0)
                ax.set_aspect("equal")
                ax.axis("off")
                if r == 0:
                    ax.set_title(vn, fontsize=10)
            cond_t = {"target": T("целевые", "targets"),
                      "nontarget": T("нецелевые", "non-targets")}[cond]
            axs[r, 0].text(-0.08, .5, f"{cond_t}\n{wn}",
                           transform=axs[r, 0].transAxes, ha="right",
                           va="center", fontsize=10)
            cb = fig.colorbar(sc, ax=axs[r, :], fraction=.015, pad=.01)
            cb.set_label(T("log(БП / здоровые)", "log(PD / HC)"), fontsize=8)
            r += 1
    fig.suptitle(T("Разведочная eLORETA (шаблон fsaverage): распределение "
                   "источников, нормированное на среднее по коре; красное — "
                   "у БП относительно больше",
                   "Exploratory eLORETA (fsaverage template): source "
                   "distribution normalised to cortical mean; red = "
                   "relatively larger in PD"), fontsize=11)
    fp = E.OUT / "fig_v2" / ("S_eloreta_v3.png" if ru
                             else "S_eloreta_v3_en.png")
    fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fp, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  ", fp)


if __name__ == "__main__":
    main()
