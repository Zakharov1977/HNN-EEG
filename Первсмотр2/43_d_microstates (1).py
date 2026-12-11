# -*- coding: utf-8 -*-
"""Статья 1, ред. 2 (v3), пункт 2.5: микросостояния ВП (разведочный анализ).

Вопрос, на который отвечает анализ: различие топографии в окне P1 — это
та же карта, только слабее/короче у БП, или у БП в этом окне стоит ДРУГАЯ
карта? TANOVA говорит «карты различаются», но не говорит, как именно.
Сегментация отвечает на это в терминах длительности и начала устойчивых
конфигураций поля (Murray et al. 2008; Michel & Koenig 2018).

Порядок (стандартный для ВП):
  1. Групповые средние нормированных карт здоровых и БП, 0…600 мс,
     склеиваются по времени и кластеризуются модифицированным k-means,
     НЕ чувствительным к полярности (карта и её инверсия — одно состояние).
  2. Число карт k выбирается по критерию перекрёстной проверки
     (Pascual-Marqui et al. 1995) в диапазоне 3…10; печатается и GEV.
  3. Шаблоны подгоняются к ВП каждого участника: каждому отсчёту 40…400 мс
     приписывается карта с наибольшей |пространственной корреляцией|;
     сегменты короче 12 мс поглощаются соседними.
  4. Для «карты P1» и «карты P2» (доминирующих в окнах 90–130 и
     220–300 мс в общей сегментации) берётся сегмент этой карты, сильнее
     всего перекрывающий окно компонента: его длительность, начало, GEV,
     средний GFP; отсутствие сегмента — длительность 0. Группы — Манн–Уитни с поправкой Холма по
     всем показателям одного условия.

Статус в статье: РАЗВЕДОЧНЫЙ. Выбор k и окна подгонки описаны заранее здесь.

Запуск:  python 43_d_microstates.py [--cond target nontarget] [--kmax 10]
                                     [--restarts 50] [--lang en]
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

E = importlib.import_module("33_d_erp")
HC_NAME, PD_NAME = "здоровые", "болезнь Паркинсона"
GROUPS = {HC_NAME: ["CG_HC_notms", "CG_HC_tms"],
          PD_NAME: ["CG_PD_tms", "EG_PD_course"]}
E.DIAGNOSIS = GROUPS
C_HC, C_PD = "#2a78d6", "#eb6834"
SEG_WIN = (0.0, 0.60)
FIT_WIN = (0.04, 0.40)
MIN_SEG_MS = 12
KEY = {"P1": (0.09, 0.13), "P2": (0.22, 0.30)}
PFX = "[v3] 2.5 микросостояния"
PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
           "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd"]


def avg_ref(x):
    return x - x.mean(axis=0, keepdims=True)


def norm_cols(x):
    """Карты (канал, время) -> средний референс и единичная норма."""
    z = avg_ref(x)
    n = np.linalg.norm(z, axis=0, keepdims=True)
    return np.divide(z, n, out=np.zeros_like(z), where=n > 0)


def kmeans_mod(X, k, restarts, rng, n_iter=300):
    """Модифицированный k-means, без учёта полярности.

    X: (канал, отсчёт), исходные карты со средним референсом. Возвращает
    шаблоны (k, канал) с единичной нормой, метки и GEV.
    """
    Xn = norm_cols(X)
    gfp2 = (avg_ref(X) ** 2).sum(axis=0)
    best = None
    for _ in range(restarts):
        T = Xn[:, rng.choice(X.shape[1], k, replace=False)].T.copy()
        lab_old = None
        for _ in range(n_iter):
            corr = T @ Xn                                # (k, отсчёт)
            lab = np.abs(corr).argmax(axis=0)
            if lab_old is not None and np.array_equal(lab, lab_old):
                break
            lab_old = lab
            for j in range(k):
                Z = avg_ref(X)[:, lab == j]
                if Z.shape[1] == 0:
                    T[j] = Xn[:, rng.integers(X.shape[1])]
                    continue
                # первая главная компонента — шаблон без знака
                u, _, _ = np.linalg.svd(Z, full_matrices=False)
                T[j] = u[:, 0]
        corr = T @ Xn
        lab = np.abs(corr).argmax(axis=0)
        c = np.abs(corr[lab, np.arange(len(lab))])
        gev = float((gfp2 * c ** 2).sum() / gfp2.sum())
        if best is None or gev > best[2]:
            best = (T.copy(), lab, gev)
    return best


def cv_criterion(X, T, lab):
    """Критерий перекрёстной проверки Pascual-Marqui et al. (1995)."""
    Z = avg_ref(X)
    C, N = Z.shape
    k = T.shape[0]
    resid = (Z ** 2).sum() - ((T[lab] * Z.T).sum(axis=1) ** 2).sum()
    s2 = resid / (N * (C - 1))
    return s2 * ((C - 1) / (C - 1 - k)) ** 2


def smooth_labels(lab, min_len):
    """Сегменты короче min_len отсчётов поглощаются соседом."""
    lab = lab.copy()
    changed = True
    while changed:
        changed = False
        b = np.flatnonzero(np.diff(lab)) + 1
        starts = np.r_[0, b]
        ends = np.r_[b, len(lab)]
        for s, e in zip(starts, ends):
            if e - s < min_len and len(starts) > 1:
                left = lab[s - 1] if s > 0 else None
                right = lab[e] if e < len(lab) else None
                lab[s:e] = left if left is not None else right
                changed = True
                break
    return lab


def fit(x, T, min_len):
    """Подгонка шаблонов к одной ВП (канал, время)."""
    xn = norm_cols(x)
    corr = T @ xn
    lab = smooth_labels(np.abs(corr).argmax(axis=0), min_len)
    c = np.abs(corr[lab, np.arange(len(lab))])
    g2 = (avg_ref(x) ** 2).sum(axis=0)
    return lab, c, g2


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1, run)
    return adj


def cles(x, y):
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x > y) + 0.5 * (x == y)).mean())


def run_cond(cond, meta, arrays, times, info, sphere, a, rows, summary, lang):
    ru = lang == "ru"
    T_ = (lambda r, e: r if ru else e)
    idx = {}
    for n, gcs in GROUPS.items():
        ii = []
        for g in gcs:
            ii += E.pick_cells(meta, arrays, cond, group_code=g, load="2",
                               moment="1", visit=1)
        idx[n] = sorted(ii)
    data = {n: arrays[cond][idx[n]].astype(float) for n in GROUPS}
    print(f"\n=== {cond}: n = {[len(v) for v in data.values()]}")

    seg = (times >= SEG_WIN[0]) & (times <= SEG_WIN[1])
    gavg = {n: v.mean(axis=0) for n, v in data.items()}
    X = np.concatenate([gavg[n][:, seg] for n in GROUPS], axis=1)

    rng = np.random.default_rng(7)
    res = {}
    for k in range(3, a.kmax + 1):
        Tk, lab, gev = kmeans_mod(X, k, a.restarts, rng)
        cv = cv_criterion(X, Tk, lab)
        res[k] = (Tk, lab, gev, cv)
        print(f"   k={k:<2} GEV={gev:.3f}  CV={cv:.4e}")
    k_best = a.k if a.k else min(res, key=lambda k: res[k][3])
    Tm, _, gev, _ = res[k_best]
    print(f"   выбрано k={k_best} "
          f"({'задано вручную' if a.k else 'минимум CV'}), GEV={gev:.3f}")
    rows.append(dict(analysis=PFX, contrast=cond, comparison="обе группы",
                     test="выбор числа карт", n=sum(len(v) for v in data.values()),
                     window_ms=f"{SEG_WIN[0]*1000:.0f}–{SEG_WIN[1]*1000:.0f}",
                     n_ch="", p=1.0,
                     detail=f"k={k_best} ({'вручную' if a.k else 'минимум CV'}); GEV {gev:.3f}; "
                            "CV по k: " + ", ".join(
                                f"{k}:{res[k][3]:.3g}" for k in res)))

    sf = 1 / np.median(np.diff(times))
    min_len = max(1, int(round(MIN_SEG_MS / 1000 * sf)))
    # сегментация групповых средних на полном окне — для рисунка и для
    # определения «карты P1» / «карты P2»
    glab = {n: fit(gavg[n][:, seg], Tm, min_len)[0] for n in GROUPS}
    tseg = times[seg]
    key_map = {}
    for kn, w in KEY.items():
        sel = (tseg >= w[0]) & (tseg <= w[1])
        both = np.concatenate([glab[n][sel] for n in GROUPS])
        key_map[kn] = int(np.bincount(both, minlength=k_best).argmax())
        print(f"   карта {kn}: шаблон {key_map[kn] + 1}; в окне у "
              + ", ".join(f"{n}: " + "/".join(
                  str(int(x) + 1) for x in np.unique(glab[n][sel]))
                  for n in GROUPS))

    # подгонка к участникам
    fw = (times >= FIT_WIN[0]) & (times <= FIT_WIN[1])
    tf = times[fw]
    dt = 1000 / sf
    metr = {n: {} for n in GROUPS}
    for n in GROUPS:
        for kn, j in key_map.items():
            dur, on, gv, gf, pres = [], [], [], [], []
            kw = (tf >= KEY[kn][0]) & (tf <= KEY[kn][1])
            for x in data[n]:
                lab, c, g2 = fit(x[:, fw], Tm, min_len)
                # сегмент карты j, сильнее всего перекрывающий окно компонента:
                # его начало и длина. Ранние случайные появления той же карты
                # (шум до P1) так не засчитываются.
                m = lab == j
                b = np.flatnonzero(np.diff(m.astype(int))) + 1
                st, en = np.r_[0, b], np.r_[b, len(m)]
                segs = [(s_, e_) for s_, e_ in zip(st, en) if m[s_]]
                ov = [kw[s_:e_].sum() for s_, e_ in segs]
                if segs and max(ov) > 0:
                    s_, e_ = segs[int(np.argmax(ov))]
                    pres.append(1.0)
                    dur.append((e_ - s_) * dt)
                    on.append(tf[s_] * 1000)
                    mm = np.zeros_like(m)
                    mm[s_:e_] = True
                    gv.append(float((g2[mm] * c[mm] ** 2).sum() / g2.sum()))
                    gf.append(float(np.sqrt(g2[mm] / x.shape[0]).mean() * 1e6))
                else:
                    pres.append(0.0)
                    dur.append(0.0)
                    on.append(np.nan)
                    gv.append(0.0)
                    gf.append(np.nan)
            metr[n][kn] = dict(duration=np.array(dur), onset=np.array(on),
                               GEV=np.array(gv), GFP=np.array(gf),
                               present=np.array(pres))

    lab_ru = {"duration": "длительность, мс", "onset": "начало сегмента, мс",
              "GEV": "доля объяснённой дисперсии (сегмент)", "GFP": "средний GFP, мкВ",
              "present": "доля участников с картой"}
    tests = []
    for kn in KEY:
        for mn in ("duration", "onset", "GEV", "GFP"):
            h = metr[HC_NAME][kn][mn]
            d = metr[PD_NAME][kn][mn]
            h, d = h[np.isfinite(h)], d[np.isfinite(d)]
            p = stats.mannwhitneyu(h, d).pvalue if len(h) > 2 and len(d) > 2 \
                else np.nan
            tests.append((kn, mn, h, d, p))
    padj = holm([t[4] if np.isfinite(t[4]) else 1 for t in tests])
    for (kn, mn, h, d, p), q in zip(tests, padj):
        summary.append(dict(cond=cond, map=kn, template=key_map[kn] + 1,
                            measure=lab_ru[mn],
                            hc=f"{np.median(h):.3g} [{np.percentile(h, 25):.3g}"
                               f"–{np.percentile(h, 75):.3g}]",
                            pd=f"{np.median(d):.3g} [{np.percentile(d, 25):.3g}"
                               f"–{np.percentile(d, 75):.3g}]",
                            p=round(float(p), 4), p_holm=round(float(q), 4),
                            CLES=round(cles(h, d), 3)))
        rows.append(dict(analysis=PFX, contrast=cond,
                         comparison=f"{HC_NAME} vs {PD_NAME}",
                         test=f"карта {kn} (шаблон {key_map[kn] + 1}): "
                              f"{lab_ru[mn]}",
                         n=len(h) + len(d),
                         window_ms=f"{FIT_WIN[0]*1000:.0f}–"
                                   f"{FIT_WIN[1]*1000:.0f}",
                         n_ch="", p=float(p),
                         detail=f"Холм {q:.4g}; Me здор. {np.median(h):.3g}, "
                                f"БП {np.median(d):.3g}; CLES {cles(h, d):.2f}"))
        print(f"   {kn} {lab_ru[mn]:<28} здор. {np.median(h):8.3g}  "
              f"БП {np.median(d):8.3g}  p={p:.4f}  Холм={q:.4f}")
    for kn in KEY:
        print(f"   карта {kn} есть у: здор. "
              f"{metr[HC_NAME][kn]['present'].mean():.0%}, "
              f"БП {metr[PD_NAME][kn]['present'].mean():.0%}")

    # ------------------------------------------------------------ рисунок
    import mne
    fig = plt.figure(figsize=(11, 8.2))
    gs = fig.add_gridspec(3, max(k_best, 4), height_ratios=[1, 1.25, 1.25],
                          hspace=.6, wspace=.35, left=.11, right=.97,
                          top=.9, bottom=.07)
    for j in range(k_best):
        ax = fig.add_subplot(gs[0, j])
        mne.viz.plot_topomap(Tm[j], info, axes=ax, show=False, sphere=sphere,
                             cmap="RdBu_r", contours=0)
        tag = [kn for kn, v in key_map.items() if v == j]
        ax.set_title(f"{j + 1}" + (f" ({', '.join(tag)})" if tag else ""),
                     fontsize=9, color=PALETTE[j % 10], fontweight="bold")
    fig.text(.07, .935, T_(f"а. Шаблонные карты (k={k_best}, GEV {gev:.2f}); "
                           "полярность не учитывается",
                           f"a. Template maps (k={k_best}, GEV {gev:.2f}); "
                           "polarity ignored"), fontsize=10)

    ax = fig.add_subplot(gs[1, :])
    for r, n in enumerate(GROUPS):
        g = np.sqrt((avg_ref(gavg[n][:, seg]) ** 2).mean(axis=0)) * 1e6
        gn = g / g.max() * .8
        for t in range(len(tseg) - 1):
            ax.fill_between(tseg[t:t + 2] * 1000, r, r + gn[t:t + 2],
                            color=PALETTE[glab[n][t] % 10], lw=0)
        ax.plot(tseg * 1000, r + gn, color="#0b0b0b", lw=.8)
        ax.text(-8, r + .4, T_("здоровые", "HC") if n == HC_NAME
                else T_("БП", "PD"), ha="right", va="center", fontsize=9,
                color=C_HC if n == HC_NAME else C_PD, fontweight="bold")
    for kn, w in KEY.items():
        ax.axvspan(w[0] * 1000, w[1] * 1000, color="#999", alpha=.12)
        ax.text(np.mean(w) * 1000, 1.93, kn, ha="center", fontsize=8.5)
    ax.set_xlim(SEG_WIN[0] * 1000, SEG_WIN[1] * 1000)
    ax.set_ylim(-.05, 2.05)
    ax.set_yticks([])
    ax.set_xlabel(T_("время от стимула, мс", "time from stimulus, ms"))
    ax.set_title(T_("б. Сегментация групповых средних (высота — GFP, цвет — "
                    "карта)", "b. Segmentation of group averages (height = "
                    "GFP, colour = map)"), fontsize=10, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)

    pan = [("P1", "duration"), ("P1", "onset"), ("P2", "duration"),
           ("P2", "onset")]
    names = {"duration": T_("длительность, мс", "duration, ms"),
             "onset": T_("начало, мс", "onset, ms")}
    sub = gs[2, :].subgridspec(1, 4, wspace=.45)
    for k, (kn, mn) in enumerate(pan):
        ax = fig.add_subplot(sub[0, k])
        for g, (n, col) in enumerate(((HC_NAME, C_HC), (PD_NAME, C_PD))):
            v = metr[n][kn][mn]
            v = v[np.isfinite(v)]
            x = g + np.random.default_rng(g).uniform(-.13, .13, len(v))
            ax.scatter(x, v, s=9, color=col, alpha=.55, lw=0)
            ax.hlines(np.median(v), g - .26, g + .26, color="#0b0b0b", lw=2)
        q = [s for s in summary if s["cond"] == cond and s["map"] == kn
             and s["measure"] == lab_ru[mn]][0]
        ax.set_xticks([0, 1], [T_("здор.", "HC"), T_("БП", "PD")])
        ax.set_title(f"{'вгде'[k] if ru else 'cdef'[k]}. {kn}: {names[mn]}\n"
                     f"p = {q['p']:.3f}, Holm {q['p_holm']:.3f}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    title = {"target": T_("целевые", "targets"),
             "nontarget": T_("нецелевые", "non-targets")}[cond]
    fig.suptitle(T_(f"Микросостояния ВП, 2-back, {title} (разведочный анализ)",
                    f"ERP microstates, 2-back, {title} (exploratory)"),
                 fontsize=12)
    out = E.OUT / "fig_v2" / (f"S_microstates_{cond}"
                              + ("" if ru else "_en") + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("  ", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", nargs="+", default=["target", "nontarget"])
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--restarts", type=int, default=50)
    ap.add_argument("--k", type=int, default=0,
                    help="число карт вручную (0 — по критерию CV)")
    ap.add_argument("--lang", default="ru", choices=["ru", "en"])
    a = ap.parse_args()
    meta, arrays, times, ch_names = E.load_cache()
    _, info = E.adjacency(ch_names)
    sphere = E.head_sphere(info)
    rows, summary = [], []
    for c in a.cond:
        run_cond(c, meta, arrays, times, info, sphere, a, rows, summary,
                 a.lang)
    E.save_stats(rows, "v3 микросостояния")
    path = E.TAB / "microstates_v3.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]), delimiter=";")
        w.writeheader()
        w.writerows(summary)
    print("  ", path)


if __name__ == "__main__":
    main()
