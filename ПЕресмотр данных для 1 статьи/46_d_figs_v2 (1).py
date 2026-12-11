# -*- coding: utf-8 -*-
"""Статья 1, редакция 2: рисунки вызванных потенциалов (рис. 3–6).

Рисунки строятся из того же кэша и теми же функциями, что и статистика
(33_d_erp, 39_d_csd, 42_d_gfp_tanova): иначе рисунок иллюстрировал бы не
то, что посчитано. Все p-значения в подписях панелей берутся из
erp_stats.csv, а не пересчитываются, за одним исключением, оговорённым
ниже (рис. 6 — разведочный анализ, его в таблице ещё нет).

Рис. 3  Топографическая последовательность и формы ответа (целевые):
        ряды «здоровые / БП / БП − здоровые» в четырёх заранее заданных
        окнах; на карте разности отмечены каналы значимого кластера;
        внизу — формы ответа в четырёх областях со стандартной ошибкой и
        окнами, пережившими поправку Холма.
Рис. 4  Сила против конфигурации, целевые и нецелевые рядом:
        GFP с 95 % бутстреп-ДИ; TANOVA — наблюдаемое различие карт против
        95-го процентиля перестановочного распределения (поточечно и по
        максимуму); согласованность топографии (TCT) по группам.
Рис. 5  Ранний эффект 90–130 мс в трёх мерах: амплитуда (целевые),
        лапласиан (целевые), нормированная карта (нецелевые). Карты
        групп, их разность и индивидуальные значения по левой центральной
        и затылочной областям.
Рис. 6  Мозг — поведение (разведочный): насколько индивидуальная
        нормированная карта отличается от карты здоровых (GMD,
        с исключением самого участника для здоровых) в окнах P1 и P2,
        против d′ и против сдвига времени ответа при нагрузке.

Запуск (C:\\hnn\\.venv, из папки со скриптами):
    python 46_d_figs_v2.py                  # все четыре рисунка
    python 46_d_figs_v2.py --only 3 5       # выборочно
    python 46_d_figs_v2.py --lang en --dpi 600
Ключ --perm задаёт число перестановок для кластера и нулевой полосы
TANOVA на рисунках (по умолчанию 1000; сами p берутся из таблицы).
"""
import argparse
import csv
import importlib
import sys
import traceback
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
from mne.stats import spatio_temporal_cluster_test  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
mne.set_log_level("ERROR")

HC_CODES = ["CG_HC_notms", "CG_HC_tms"]
PD_CODES = ["CG_PD_tms", "EG_PD_course"]
C_HC, C_PD = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SIG = "#1b1b1b", "#5c5b57", "#e6e5e1", "#9fd6a8"
P1 = (0.09, 0.13)
P2 = (0.22, 0.30)
WIN_ORDER = ["P1", "N1", "P2", "поздняя"]

TXT = {
    "ru": dict(hc="здоровые", pd="БП", diff="БП − здоровые",
               t="время от стимула, мс", uv="мкВ", csd="мкВ/м²",
               norm="усл. ед.", gfp="GFP, мкВ", gmd="различие карт (GMD)",
               target="целевые", nontarget="нецелевые",
               late="поздняя", null95="95-й процентиль нуля, поточечно",
               nullmax="порог по максимуму", tct="топография согласована",
               amp="амплитуда", lap="лапласиан", nrm="нормированная карта",
               lc="левая центральная", occ="затылочная",
               lpfc_l="ЛПФК слева", lpfc_r="ЛПФК справа",
               clus="● каналы значимого кластера", holm="Холм",
               dprime="d′", drt="Δ время ответа, с (3 − 2)",
               gmd_hc="GMD до карты здоровых",
               explo="разведочный анализ, без поправки на множественность"),
    "en": dict(hc="controls", pd="PD", diff="PD − controls",
               t="time from stimulus, ms", uv="µV", csd="µV/m²",
               norm="a.u.", gfp="GFP, µV", gmd="map dissimilarity (GMD)",
               target="targets", nontarget="non-targets", late="late",
               null95="95th percentile of null, pointwise",
               nullmax="max-statistic threshold",
               tct="consistent topography", amp="amplitude",
               lap="surface Laplacian", nrm="GFP-normalised map",
               lc="left central", occ="occipital", lpfc_l="left LPFC",
               lpfc_r="right LPFC", clus="● channels in significant cluster",
               holm="Holm", dprime="d′",
               drt="Δ response time, s (3 − 2)",
               gmd_hc="GMD to control template",
               explo="exploratory, uncorrected"),
}
ROI_LABEL = {"ЛПФК слева": "lpfc_l", "ЛПФК справа": "lpfc_r",
             "затылочная": "occ", "левая центральная": "lc"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.linewidth": .8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 8.8, "axes.titleweight": "bold",
    "axes.titlelocation": "left"})


# ---------------------------------------------------------------------------
# общее
# ---------------------------------------------------------------------------
def letter(ax, s, x=-0.14, y=1.08):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11.5,
            fontweight="bold", va="bottom", color=INK)


def fp(p, lang):
    s = "p < 0.001" if p < .001 else f"p = {p:.3f}"
    return s.replace(".", ",") if lang == "ru" else s


def read_stats(E):
    with open(E.TAB / "erp_stats.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def holm_from_detail(row):
    d = row.get("detail", "")
    if d.startswith("Холм "):
        try:
            return float(d.split(",")[0].split()[1])
        except (IndexError, ValueError):
            return np.nan
    return np.nan


def find(rows, analysis, contrast=None, test=None, startswith=False):
    out = []
    for r in rows:
        if (r["analysis"] == analysis and (contrast is None
                                           or r["contrast"] == contrast)):
            if test is None or (r["test"].startswith(test) if startswith
                                else r["test"] == test):
                out.append(r)
    return out


def groups(E, meta, arrays, cond):
    """Ячейки 2-back, блок «до», визит 1: здоровые и БП (порядок фиксирован)."""
    out = []
    for codes in (HC_CODES, PD_CODES):
        idx = []
        for g in codes:
            idx += E.pick_cells(meta, arrays, cond, group_code=g, load="2",
                                moment="1", visit=1)
        idx = sorted(idx)
        out.append((idx, E.cond_array(arrays, idx, cond)))
    return out


def win_mean(a, times, win):
    sel = (times >= win[0]) & (times <= win[1])
    return a[..., sel].mean(axis=-1)


def topo(ax, data, info, sphere, vlim, cmap="RdBu_r", mask=None):
    kw = {}
    if mask is not None and mask.any():
        kw = dict(mask=mask, mask_params=dict(marker="o", markersize=2.6,
                                              markerfacecolor="k",
                                              markeredgecolor="k"))
    im, _ = mne.viz.plot_topomap(data, info, axes=ax, show=False,
                                 sphere=sphere, cmap=cmap, vlim=vlim,
                                 contours=4, sensors=False, **kw)
    return im


def cbar(fig, im, ax_ref, label, fs=7):
    pos = ax_ref.get_position()
    cax = fig.add_axes([pos.x1 + .008, pos.y0 + pos.height * .1, .008,
                        pos.height * .8])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label(label, fontsize=fs)
    return cb


def boot_ci(x, n=2000, seed=3):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, len(x), (n, len(x)))
    m = x[b].mean(axis=1)
    return np.percentile(m, [2.5, 97.5], axis=0)


def dots(ax, vals, x, col, rng):
    j = rng.uniform(-.12, .12, len(vals))
    ax.scatter(x + j, vals, s=9, color=col, alpha=.6, lw=0, zorder=2)
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    ax.plot([x + .25, x + .25], [q1, q3], color=INK, lw=2,
            solid_capstyle="round", zorder=3)
    ax.plot(x + .25, med, "o", ms=5, color="white", mec=INK, mew=1.4,
            zorder=4)


# ---------------------------------------------------------------------------
# Рис. 3 — топографическая последовательность и формы ответа
# ---------------------------------------------------------------------------
def fig3(E, C, T, ctx, cond, L, lang, out, dpi, n_perm):
    meta, arrays, times, ch, adj, info, sphere, rows = ctx
    (ih, a_h), (ip, a_p) = groups(E, meta, arrays, cond)
    a_h, a_p = a_h * 1e6, a_p * 1e6

    print(f"  рис. 3 ({cond}): кластерный тест, {n_perm} перестановок…")
    _, clusters, pc, _ = spatio_temporal_cluster_test(
        [np.transpose(a_h, (0, 2, 1)), np.transpose(a_p, (0, 2, 1))],
        adjacency=adj, n_permutations=n_perm, n_jobs=1, seed=11,
        out_type="mask", verbose=False)
    sig = np.zeros((len(times), len(ch)), bool)
    for c, q in zip(clusters, pc):
        if q < .05:
            sig |= np.asarray(c)

    fig = plt.figure(figsize=(7.2, 8.4))
    gs = fig.add_gridspec(5, 4, height_ratios=[1, 1, 1, .12, 1.25],
                          hspace=.45, wspace=.25, left=.08, right=.92,
                          top=.89, bottom=.06)
    rows_lab = [L["hc"], L["pd"], L["diff"]]
    m_h = a_h.mean(0)
    m_p = a_p.mean(0)
    v_grp = np.percentile(np.abs(np.concatenate([m_h, m_p])), 99)
    v_dif = np.percentile(np.abs(m_p - m_h), 99)
    ims = [None, None, None]
    for j, wname in enumerate(WIN_ORDER):
        win = E.WINDOWS[wname]
        sel = (times >= win[0]) & (times <= win[1])
        maps = [win_mean(m_h, times, win), win_mean(m_p, times, win)]
        maps.append(maps[1] - maps[0])
        mask = sig[sel].any(axis=0)
        for i in range(3):
            ax = fig.add_subplot(gs[i, j])
            vl = (-v_dif, v_dif) if i == 2 else (-v_grp, v_grp)
            ims[i] = topo(ax, maps[i], info, sphere, vl,
                          mask=mask if i == 2 else None)
            if i == 0:
                nm = L["late"] if wname == "поздняя" else wname
                ax.set_title(f"{nm}\n{win[0]*1000:.0f}–{win[1]*1000:.0f} "
                             f"{'мс' if lang == 'ru' else 'ms'}",
                             loc="center", fontsize=8.5)
            if j == 0:
                ax.text(-.32, .5, rows_lab[i], transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=8.5,
                        fontweight="bold",
                        color=[C_HC, C_PD, INK][i])
            if j == 3:
                cbar(fig, ims[i], ax, L["uv"])
            if i == 0 and j == 0:
                letter(ax, "а" if lang == "ru" else "a", x=-.45)
    fig.text(.5, .395, L["clus"] + (f"  (p = {min(pc):.3f})".replace(
        ".", ",") if lang == "ru" else f"  (p = {min(pc):.3f})")
             if len(pc) and min(pc) < .05 else "", ha="center",
             fontsize=7.5, color=MUTED)

    # формы ответа по областям
    stat_rows = [r for r in rows if r["analysis"].startswith(
        "1: диагнозы на 2-back [v2") and "+PD_notms" not in r["analysis"]
        and r["contrast"] == cond]
    sub = gs[4, :].subgridspec(1, 4, wspace=.38)
    t_ms = times * 1000
    for k, (rname, roi) in enumerate(E.ROIS.items()):
        ax = fig.add_subplot(sub[k])
        picks = [ch.index(c) for c in roi if c in ch]
        for a, col, lab in ((a_h, C_HC, L["hc"]), (a_p, C_PD, L["pd"])):
            x = a[:, picks, :].mean(axis=1)
            m = x.mean(0)
            se = x.std(0, ddof=1) / np.sqrt(len(x))
            ax.fill_between(t_ms, m - se, m + se, color=col, alpha=.2, lw=0)
            ax.plot(t_ms, m, color=col, lw=1.4, label=f"{lab} (n={len(x)})")
        for r in stat_rows:
            if r["test"].startswith(f"область {rname}, окно"):
                q = holm_from_detail(r)
                if q < .05:
                    w0, w1 = [float(v) for v in
                              r["window_ms"].replace("–", "-").split("-")]
                    ax.axvspan(w0, w1, color=SIG, alpha=.5, lw=0, zorder=0)
                    ax.text((w0 + w1) / 2, .98, f"{L['holm']} "
                            f"{q:.3f}".replace(".", "," if lang == "ru"
                                               else "."),
                            transform=ax.get_xaxis_transform(),
                            ha="center", va="top", fontsize=6.3)
        ax.axhline(0, color=MUTED, lw=.5)
        ax.axvline(0, color=MUTED, lw=.5)
        ax.set_xlim(-100, 800)
        ax.set_title(L[ROI_LABEL[rname]], fontsize=8)
        ax.set_xlabel(L["t"], fontsize=7)
        if k == 0:
            ax.set_ylabel(L["uv"])
            letter(ax, "б" if lang == "ru" else "b", x=-.4, y=1.12)
        ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower right",
              bbox_to_anchor=(1.0, 1.22))
    fig.suptitle({"ru": f"Вызванный ответ, 2-back, {L[cond]} стимулы",
                  "en": f"Evoked response, 2-back, {L[cond]}"}[lang],
                 fontsize=10.5, x=.02, y=.985, ha="left", fontweight="bold")
    p = out / f"fig3_erp_topo_sequence_{cond}.png"
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    print("   ", p.name)


# ---------------------------------------------------------------------------
# Рис. 4 — сила против конфигурации
# ---------------------------------------------------------------------------
def tanova_null(T, u_h, u_p, n_perm, seed=5):
    vals = np.concatenate([u_h, u_p])
    n1 = len(u_h)
    obs = T.stat_topo([u_h, u_p])
    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, len(obs)))
    for i in range(n_perm):
        pp = rng.permutation(len(vals))
        null[i] = T.stat_topo([vals[pp[:n1]], vals[pp[n1:]]])
    return obs, np.percentile(null, 95, axis=0), np.percentile(
        null.max(axis=1), 95)


def fig4(E, C, T, ctx, L, lang, out, dpi, n_perm):
    meta, arrays, times, ch, adj, info, sphere, rows = ctx
    t_ms = times * 1000
    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.1, .45], hspace=.55,
                          wspace=.22, left=.09, right=.98, top=.92,
                          bottom=.08)
    for j, cond in enumerate(("target", "nontarget")):
        (_, a_h), (_, a_p) = groups(E, meta, arrays, cond)
        g_h, g_p = T.gfp(a_h) * 1e6, T.gfp(a_p) * 1e6
        tag = f"1: GFP и TANOVA [v2 {cond}]"
        r_g = find(rows, tag, test="GFP, две группы")
        r_t = find(rows, tag, test="TANOVA, две группы")
        r_c = find(rows, tag, test="TCT, согласованность карты")

        # а — GFP
        ax = fig.add_subplot(gs[0, j])
        for g, col, lab in ((g_h, C_HC, L["hc"]), (g_p, C_PD, L["pd"])):
            lo, hi = boot_ci(g)
            ax.fill_between(t_ms, lo, hi, color=col, alpha=.22, lw=0)
            ax.plot(t_ms, g.mean(0), color=col, lw=1.5,
                    label=f"{lab} (n={len(g)})")
        ax.axvline(0, color=MUTED, lw=.5)
        ax.set_xlim(-200, 800)
        ax.set_ylabel(L["gfp"] if j == 0 else "")
        pg = float(r_g[0]["p"]) if r_g else np.nan
        ax.set_title(f"{L[cond].capitalize()}: "
                     f"{'сила (GFP)' if lang == 'ru' else 'strength (GFP)'}, "
                     f"{fp(pg, lang)}")
        ax.grid(color=GRID, lw=.5)
        ax.set_axisbelow(True)
        if j == 0:
            ax.legend(frameon=False, fontsize=7, loc="upper right")
            letter(ax, "а" if lang == "ru" else "a")

        # б — TANOVA
        print(f"  рис. 4 ({cond}): нулевая полоса TANOVA, {n_perm} перестановок…")
        u_h, u_p = T.unit_maps(a_h), T.unit_maps(a_p)
        obs, n95, nmax = tanova_null(T, u_h, u_p, n_perm)
        ax = fig.add_subplot(gs[1, j])
        ax.fill_between(t_ms, 0, n95, color=GRID, lw=0, label=L["null95"])
        ax.axhline(nmax, color=MUTED, lw=.8, ls="--", label=L["nullmax"])
        ax.plot(t_ms, obs, color="#2f6f4f", lw=1.6)
        above = obs > n95
        ax.fill_between(t_ms, n95, obs, where=above, color="#2f6f4f",
                        alpha=.35, lw=0)
        ax.axvline(0, color=MUTED, lw=.5)
        ax.set_xlim(-200, 800)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(L["gmd"] if j == 0 else "")
        ax.set_xlabel(L["t"])
        pt = float(r_t[0]["p"]) if r_t else np.nan
        ax.set_title(f"{'конфигурация (TANOVA)' if lang == 'ru' else 'configuration (TANOVA)'}, "
                     f"{fp(pt, lang)}")
        if j == 0:
            ax.legend(fontsize=6.3, loc="upper right", framealpha=.9,
                      edgecolor="none")
            letter(ax, "б" if lang == "ru" else "b")

        # в — TCT
        print(f"  рис. 4 ({cond}): согласованность топографии…")
        ax = fig.add_subplot(gs[2, j])
        for k, (a, col, lab) in enumerate(((a_h, C_HC, L["hc"]),
                                           (a_p, C_PD, L["pd"]))):
            _, p = T.tct(a, 1000, 31)
            ok = p < .05
            ax.fill_between(t_ms, k + .1, k + .9, where=ok, color=col,
                            alpha=.7, lw=0, step="mid")
        ax.set_yticks([.5, 1.5], [L["hc"], L["pd"]])
        ax.set_xlim(-200, 800)
        ax.set_ylim(0, 2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(L["t"])
        n_c = ", ".join(r["detail"].split()[2] for r in r_c) if r_c else ""
        ax.set_title(f"{L['tct']} (p < 0,05)" + (f"; {n_c} / 251" if n_c
                                                  else ""), fontsize=8)
        if j == 0:
            letter(ax, "в" if lang == "ru" else "c", y=1.15)
    fig.suptitle({"ru": "Сила ответа и его конфигурация: обе меры не зависят "
                        "от референса",
                  "en": "Response strength and configuration: both "
                        "reference-free"}[lang],
                 fontsize=10.5, x=.02, ha="left", fontweight="bold")
    p = out / "fig4_strength_vs_configuration.png"
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    print("   ", p.name)


# ---------------------------------------------------------------------------
# Рис. 5 — ранний эффект в трёх мерах
# ---------------------------------------------------------------------------
def fig5(E, C, T, ctx, L, lang, out, dpi):
    meta, arrays, times, ch, adj, info, sphere, rows = ctx
    M, sph_c = C.csd_matrix(E, info)
    info_c = C.csd_info(E, info)
    rng = np.random.default_rng(9)

    measures = []
    (_, th), (_, tp) = groups(E, meta, arrays, "target")
    (_, nh), (_, np_) = groups(E, meta, arrays, "nontarget")
    measures.append((L["amp"] + f", {L['target']}", th * 1e6, tp * 1e6,
                     info, sphere, L["uv"],
                     ("1: диагнозы на 2-back [v2]", "target")))
    lap = lambda a: np.einsum("ij,njt->nit", M, a) * 1e6  # noqa: E731
    measures.append((L["lap"] + f", {L['target']}", lap(th), lap(tp),
                     info_c, sph_c, L["csd"],
                     ("1: CSD-проверка [v2]", "target")))
    measures.append((L["nrm"] + f", {L['nontarget']}", T.unit_maps(nh),
                     T.unit_maps(np_), info, sphere, L["norm"],
                     ("1: области после нормировки на GFP [v2 nontarget]",
                      "nontarget")))

    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(3, 8, width_ratios=[1, 1, .42, 1, .3, .2, .85, .85],
                          hspace=.75, wspace=.12, left=.05, right=.99,
                          top=.86, bottom=.06)
    col_of = {0: 0, 1: 1, 2: 3}
    for i, (title, h, p, inf, sph, unit, (an, cn)) in enumerate(measures):
        mh, mp = win_mean(h.mean(0), times, P1), win_mean(p.mean(0), times, P1)
        v = np.percentile(np.abs(np.concatenate([mh, mp])), 99)
        vd = np.percentile(np.abs(mp - mh), 99)
        for j, (m, vl, lab) in enumerate(((mh, (-v, v), L["hc"]),
                                          (mp, (-v, v), L["pd"]),
                                          (mp - mh, (-vd, vd), L["diff"]))):
            ax = fig.add_subplot(gs[i, col_of[j]])
            im = topo(ax, m, inf, sph, vl)
            if i == 0:
                ax.set_title(lab, loc="center", fontsize=8.5,
                             color=[C_HC, C_PD, INK][j])
            if j == 0:
                ax.text(-.05, 1.36, title, transform=ax.transAxes,
                        fontsize=9, fontweight="bold", ha="left")
                letter(ax, "абв"[i] if lang == "ru" else "abc"[i],
                       x=-.28, y=1.3)
            if j == 1:
                cbar(fig, im, ax, unit, fs=6.5)
            if j == 2:
                cbar(fig, im, ax, unit, fs=6.5)
        for k, rname in enumerate(("левая центральная", "затылочная")):
            ax = fig.add_subplot(gs[i, 6 + k])
            roi = E.ROIS[rname]
            picks = [ch.index(c) for c in roi if c in ch]
            vh = win_mean(h[:, picks, :].mean(1), times, P1)
            vp = win_mean(p[:, picks, :].mean(1), times, P1)
            dots(ax, vh, 0, C_HC, rng)
            dots(ax, vp, 1, C_PD, rng)
            ax.axhline(0, color=MUTED, lw=.5)
            ax.set_xticks([0, 1], [L["hc"], L["pd"]], fontsize=6.8)
            ax.set_xlim(-.5, 1.6)
            ax.tick_params(axis="y", labelsize=6.5)
            r = find(rows, an, contrast=cn,
                     test=f"область {rname}, окно P1")
            q = holm_from_detail(r[0]) if r else np.nan
            ax.set_title(f"{L[ROI_LABEL[rname]]}\n{L['holm']} "
                         f"{q:.3f}".replace(".", "," if lang == "ru" else ".")
                         if np.isfinite(q) else L[ROI_LABEL[rname]],
                         fontsize=7.2, loc="center", pad=10,
                         color=INK if q < .05 else MUTED,
                         fontweight="bold" if q < .05 else "normal")
            ax.text(0, 1.0, unit, transform=ax.transAxes, fontsize=6.3,
                    color=MUTED, ha="left", va="bottom")
    fig.suptitle({"ru": "Раннее различие, 90–130 мс, в трёх мерах",
                  "en": "Early difference, 90–130 ms, in three measures"}[lang],
                 fontsize=10.5, x=.02, ha="left", fontweight="bold")
    p_ = out / "fig5_early_effect_three_measures.png"
    fig.savefig(p_, dpi=dpi)
    plt.close(fig)
    print("   ", p_.name)


# ---------------------------------------------------------------------------
# Рис. 6 — мозг и поведение (разведочный)
# ---------------------------------------------------------------------------
def read_behavior(E):
    out = {}
    with open(E.TAB / "behavior_participant.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["visit"] == "1" and r["moment"] == "1":
                out[(r["participant"], r["load"])] = r
    return out


def fig6(E, C, T, ctx, L, lang, out, dpi):
    meta, arrays, times, ch, adj, info, sphere, rows = ctx
    beh = read_behavior(E)
    (ih, nh), (ip, np_) = groups(E, meta, arrays, "nontarget")
    uh, up = T.unit_maps(nh), T.unit_maps(np_)
    who_h = [meta[i]["participant"] for i in ih]
    who_p = [meta[i]["participant"] for i in ip]

    def gmd_to_hc(win):
        sel = (times >= win[0]) & (times <= win[1])
        mh = uh[:, :, sel].mean(2)
        mp = up[:, :, sel].mean(2)
        tmpl = mh.mean(0)
        # здоровые — с исключением самого участника из шаблона
        loo = (tmpl * len(mh) - mh) / (len(mh) - 1)
        g_h = np.sqrt(((mh - loo) ** 2).mean(1))
        g_p = np.sqrt(((mp - tmpl) ** 2).mean(1))
        return g_h, g_p

    def bvals(who, key):
        v = []
        for w in who:
            if key == "dprime":
                r = beh.get((w, "2"))
                v.append(float(r["dprime"]) if r else np.nan)
            else:
                a, b = beh.get((w, "2")), beh.get((w, "3"))
                v.append(float(b["rt_median"]) - float(a["rt_median"])
                         if a and b else np.nan)
        return np.array(v)

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
    for i, (wname, win) in enumerate((("P1", P1), ("P2", P2))):
        g_h, g_p = gmd_to_hc(win)
        for j, key in enumerate(("dprime", "drt")):
            ax = axs[i, j]
            x_h, x_p = bvals(who_h, key), bvals(who_p, key)
            lines = []
            for g, x, col, lab in ((g_h, x_h, C_HC, L["hc"]),
                                   (g_p, x_p, C_PD, L["pd"])):
                ok = np.isfinite(x)
                ax.scatter(g[ok], x[ok], s=14, color=col, alpha=.7, lw=0)
                if ok.sum() > 5:
                    rho, p = stats.spearmanr(g[ok], x[ok])
                    lines.append(f"{lab}: ρ = {rho:+.2f}, "
                                 f"{fp(p, lang)} (n={ok.sum()})")
                    b1, b0 = np.polyfit(g[ok], x[ok], 1)
                    xs = np.linspace(g[ok].min(), g[ok].max(), 10)
                    ax.plot(xs, b0 + b1 * xs, color=col, lw=1.2)
            ax.text(.02, .98, "\n".join(lines).replace(".", ",")
                    if lang == "ru" else "\n".join(lines),
                    transform=ax.transAxes, va="top", fontsize=6.8)
            ax.set_xlabel(f"{L['gmd_hc']}, {wname} "
                          f"({win[0]*1000:.0f}–{win[1]*1000:.0f} "
                          f"{'мс' if lang == 'ru' else 'ms'})")
            ax.set_ylabel(L["dprime"] if key == "dprime" else L["drt"])
            ax.grid(color=GRID, lw=.5)
            ax.set_axisbelow(True)
            letter(ax, "абвг"[2 * i + j] if lang == "ru" else "abcd"[2 * i + j])
    fig.suptitle({"ru": "Отличие карты от карты здоровых и поведение\n"
                        "(нецелевые стимулы)",
                  "en": "Map deviation from controls and behaviour\n"
                        "(non-targets)"}[lang],
                 fontsize=10, x=.02, ha="left", fontweight="bold")
    fig.text(.02, .005, L["explo"], fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, .02, 1, .95))
    p_ = out / "fig6_brain_behaviour.png"
    fig.savefig(p_, dpi=dpi)
    plt.close(fig)
    print("   ", p_.name)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["3", "4", "5", "6"])
    ap.add_argument("--lang", default="ru", choices=["ru", "en"])
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--perm", type=int, default=1000)
    a = ap.parse_args()

    E = importlib.import_module("33_d_erp")
    E.DIAGNOSIS = {"здоровые": HC_CODES, "болезнь Паркинсона": PD_CODES}
    C = importlib.import_module("39_d_csd")
    T = importlib.import_module("42_d_gfp_tanova")
    L = TXT[a.lang]
    out = E.OUT / ("fig_v2" if a.lang == "ru" else "fig_v2_en")
    out.mkdir(parents=True, exist_ok=True)

    meta, arrays, times, ch = E.load_cache()
    adj, info = E.adjacency(ch)
    sphere = E.head_sphere(info)
    rows = read_stats(E)
    ctx = (meta, arrays, times, ch, adj, info, sphere, rows)
    print(f"ячеек {len(meta)}; рисунки в {out}")

    jobs = {"3": lambda: [fig3(E, C, T, ctx, c, L, a.lang, out, a.dpi,
                               a.perm) for c in ("target", "nontarget")],
            "4": lambda: fig4(E, C, T, ctx, L, a.lang, out, a.dpi, a.perm),
            "5": lambda: fig5(E, C, T, ctx, L, a.lang, out, a.dpi),
            "6": lambda: fig6(E, C, T, ctx, L, a.lang, out, a.dpi)}
    for k in a.only:
        print(f"\n=== рис. {k}")
        try:
            jobs[k]()
        except Exception:                                   # noqa: BLE001
            # один упавший рисунок не должен останавливать остальные
            traceback.print_exc()
            print(f"  рис. {k} не построен — пришлите эту ошибку")


if __name__ == "__main__":
    main()
