# -*- coding: utf-8 -*-
"""Статья 1, ред. 2 (v3): проверки, которых ждёт рецензент. Один запуск.

Группы — как в редакции 2: здоровые = CG_HC_notms + CG_HC_tms,
БП = CG_PD_tms + EG_PD_course. 2-back, визит 1, блок «до».

Пункты плана доработки v3:
  2.1  шум, а не сигнал?
       а) GFP предстимульного интервала по группам;
       б) остаточный шум по «±-среднему» (знак пробы чередуется, сигнал гасится);
       в) отрицательный контроль: GFP/TANOVA на интервале −200…0 мс;
       г) TANOVA/GFP при РАВНОМ числе проб у всех (случайный отбор N проб,
          R повторов) — снимает довод «у части БП мало проб»;
       д) TANOVA/GFP без участников с < 20 целевыми пробами.
  2.2  нецелевые только с верным пропуском (без нажатия в 0,15–1,5 с) —
       ложные тревоги из нецелевых убраны.
  2.3  целевые только с попаданием (hit), из кэша.
  2.4  кластерный пространственно-временной тест для нецелевых (в таблицу).
  2.7  JZS-фактор Байеса для GFP в окнах P1 и P2 (Rouder et al. 2009, r=0,707):
       «силы не различаются» — это доказанное отсутствие или недоказанное
       наличие.
  2.8  нагрузка: различаются ли группы в ИЗМЕНЕНИИ 2->3-back — по GFP и по
       нормированным картам (TANOVA разностей).
  2.9  качество записи по группам: плохие каналы, ICA, отбраковка, число проб.

Правило: ни одна проверка не меняет основной анализ. Результаты пишутся в
erp_stats.csv с префиксом «[v3]» и в tab/checks_v3.csv; рисунок — в
fig_v2/S_checks_v3.png.

Запуск (из папки со скриптами конвейера):
  python 49_d_checks_v3.py --perm 2000 --reps 20
  python 49_d_checks_v3.py --no-epochs      # только то, что считается по кэшу
"""
import argparse
import csv
import importlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import integrate, stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

E = importlib.import_module("33_d_erp")
G = importlib.import_module("42_d_gfp_tanova")

HC_NAME, PD_NAME = "здоровые", "болезнь Паркинсона"
GROUPS = {HC_NAME: ["CG_HC_notms", "CG_HC_tms"],
          PD_NAME: ["CG_PD_tms", "EG_PD_course"]}
E.DIAGNOSIS = GROUPS
C_HC, C_PD = "#2a78d6", "#eb6834"
WIN = {"P1": (0.09, 0.13), "P2": (0.22, 0.30)}
BASE = (-0.2, 0.0)
RT_LO, RT_HI = 0.15, 1.5        # то же окно, что в 31_d_prep
PFX = "[v3]"


# ======================================================================
# общие куски
# ======================================================================
def cells(meta, arrays, cond, keep=None):
    """Индексы ячеек по группам: 2-back, визит 1, блок «до»."""
    out = {}
    for name, gcs in GROUPS.items():
        idx = []
        for g in gcs:
            idx += E.pick_cells(meta, arrays, cond, group_code=g, load="2",
                                moment="1", visit=1)
        if keep is not None:
            idx = [i for i in idx if keep(meta[i])]
        out[name] = sorted(idx)
    return out


def cles(x, y):
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x > y) + 0.5 * (x == y)).mean())


def mw_row(x, y):
    p = stats.mannwhitneyu(x, y).pvalue
    return p, cles(x, y)


def win_mask(times, w):
    return (times >= w[0]) & (times <= w[1])


def test_block(vals, times, n_perm, seed, name, cond, rows, store,
               windows=True, whole=True):
    """GFP и TANOVA: по всей эпохе (общая p по счёту отсчётов) и по окнам.

    vals — [массив здоровых, массив БП], каждый (участник, канал, время).
    Окно усредняется ДО нормировки, затем карта нормируется на свой GFP:
    это ровно тот вопрос, который задан в тексте — «различается ли
    конфигурация поля в окне P1».
    """
    sizes = [len(v) for v in vals]
    allv = np.concatenate(vals)
    res = {"n": sizes}
    if whole:
        for meas, data, fun in (("GFP", G.gfp(allv), G.stat_gfp),
                                ("TANOVA", G.unit_maps(allv), G.stat_topo)):
            obs, pp, pmax, pc, cnt = G.randomise(data, sizes, fun, n_perm, seed)
            sig = times[pmax < 0.05]
            w = (f"{sig.min() * 1000:.0f}–{sig.max() * 1000:.0f}"
                 if sig.size else "—")
            res[f"{meas}_all"] = pc
            res[f"{meas}_curve"] = (obs, pmax)
            rows.append(dict(analysis=f"{PFX} {name}", contrast=cond,
                             comparison=f"{HC_NAME} vs {PD_NAME}",
                             test=f"{meas}, вся эпоха", n=sum(sizes),
                             window_ms=w, n_ch="", p=float(pc),
                             detail=f"значимых отсчётов {cnt} из {len(times)}"
                                    f"; после поправки "
                                    f"{int((pmax < 0.05).sum())}"))
    if windows:
        for wn, w in WIN.items():
            sel = win_mask(times, w)
            a = allv[:, :, sel].mean(axis=-1, keepdims=True)
            for meas, data, fun in (("GFP", G.gfp(a), G.stat_gfp),
                                    ("TANOVA", G.unit_maps(a), G.stat_topo)):
                obs, pp, *_ = G.randomise(data, sizes, fun, n_perm, seed + 1)
                p = float(pp[0])
                res[f"{meas}_{wn}"] = p
                extra = ""
                if meas == "GFP":
                    g = G.gfp(a)[:, 0] * 1e6
                    h, d = g[:sizes[0]], g[sizes[0]:]
                    extra = (f"; GFP, мкВ: здор. {np.median(h):.2f}, "
                             f"БП {np.median(d):.2f}; CLES {cles(h, d):.2f}")
                rows.append(dict(analysis=f"{PFX} {name}", contrast=cond,
                                 comparison=f"{HC_NAME} vs {PD_NAME}",
                                 test=f"{meas}, окно {wn}", n=sum(sizes),
                                 window_ms=f"{w[0]*1000:.0f}–{w[1]*1000:.0f}",
                                 n_ch="", p=p,
                                 detail=f"статистика {float(obs[0]):.4g}"
                                        + extra))
    store[(name, cond)] = res
    msg = "  ".join(f"{k}={v:.4f}" for k, v in res.items()
                    if isinstance(v, float))
    print(f"   {name:<38} {cond:<10} n={sizes}  {msg}")
    return res


# ======================================================================
# 2.7 фактор Байеса
# ======================================================================
def jzs_bf10(t, n1, n2, r=0.707):
    """Двухвыборочный JZS-фактор Байеса (Rouder et al. 2009).

    Априорное на величину эффекта — Коши с масштабом r; интеграл по g
    берётся численно.
    """
    nu = n1 + n2 - 2
    neff = n1 * n2 / (n1 + n2)

    def f(g):
        return ((1 + neff * g) ** -0.5
                * (1 + t ** 2 / ((1 + neff * g) * nu)) ** (-(nu + 1) / 2)
                * r / np.sqrt(2 * np.pi) * g ** -1.5
                * np.exp(-r ** 2 / (2 * g)))
    num, _ = integrate.quad(f, 0, np.inf, limit=200)
    den = (1 + t ** 2 / nu) ** (-(nu + 1) / 2)
    return num / den


def bayes_gfp(vals, times, cond, rows, out):
    for wn, w in WIN.items():
        sel = win_mask(times, w)
        g = [G.gfp(v[:, :, sel].mean(axis=-1, keepdims=True))[:, 0] * 1e6
             for v in vals]
        for tag, tr in (("GFP", lambda x: x), ("log GFP", np.log)):
            x, y = tr(g[0]), tr(g[1])
            t, p = stats.ttest_ind(x, y)
            bf = jzs_bf10(t, len(x), len(y))
            out.append(dict(check="2.7", cond=cond, window=wn, measure=tag,
                            t=round(t, 3), p=round(p, 4), BF10=float(f"{bf:.3g}"),
                            BF01=float(f"{1 / bf:.3g}")))
            rows.append(dict(analysis=f"{PFX} 2.7 фактор Байеса",
                             contrast=cond, comparison=f"{HC_NAME} vs {PD_NAME}",
                             test=f"JZS BF10, {tag}, окно {wn}",
                             n=len(x) + len(y),
                             window_ms=f"{w[0]*1000:.0f}–{w[1]*1000:.0f}",
                             n_ch="", p=float(p),
                             detail=f"t={t:.2f}; BF10={bf:.3g}; "
                                    f"BF01={1 / bf:.3g}; r=0,707"))
            print(f"   {cond:<10} {wn} {tag:<8} t={t:+.2f} p={p:.3f} "
                  f"BF10={bf:.3g} (BF01={1 / bf:.3g})")


# ======================================================================
# 2.1 шум
# ======================================================================
def noise_baseline(vals, times, cond, rows, out):
    sel = win_mask(times, BASE)
    g = [G.gfp(v[:, :, sel]).mean(axis=-1) * 1e6 for v in vals]
    p, c = mw_row(g[0], g[1])
    out.append(dict(check="2.1а", cond=cond, measure="GFP −200…0 мс, мкВ",
                    hc=round(float(np.median(g[0])), 3),
                    pd=round(float(np.median(g[1])), 3), p=round(p, 4),
                    CLES=round(c, 3)))
    rows.append(dict(analysis=f"{PFX} 2.1 шум", contrast=cond,
                     comparison=f"{HC_NAME} vs {PD_NAME}",
                     test="GFP предстимульного интервала, Манн–Уитни",
                     n=len(g[0]) + len(g[1]), window_ms="-200–0", n_ch="",
                     p=float(p), detail=f"медианы, мкВ: здор. "
                     f"{np.median(g[0]):.3f}, БП {np.median(g[1]):.3f}; "
                     f"CLES {c:.2f}"))
    print(f"   {cond:<10} GFP до стимула: здор. {np.median(g[0]):.3f}, "
          f"БП {np.median(g[1]):.3f} мкВ, p={p:.4f}, CLES={c:.2f}")
    return g


# ======================================================================
# эпохи: равное число проб, верные пропуски, ±-шум
# ======================================================================
def sessions_by_cell():
    by = defaultdict(list)
    for r in E.read_sessions():
        by[(r["group_code"], r["participant"], int(r["visit"]), r["load"],
            r["moment"])].append(r)
    return by


def read_run(r, kind):
    import mne
    pat = (f"*__v{r['visit']}__L{r['load']}__M{r['moment']}"
           f"__r{r['run']}__{r['session_key']}-{kind}-epo.fif")
    hits = sorted((E.DERIV / r["group_code"]).glob(pat),
                  key=lambda p: p.stat().st_mtime)
    return mne.read_epochs(hits[-1], preload=True, verbose=False) \
        if hits else None


def cr_mask(r, ep_nt, P):
    """Для нецелевых эпох прогона: True = верный пропуск (нажатия нет)."""
    import mne
    pat = (f"*__v{r['visit']}__L{r['load']}__M{r['moment']}"
           f"__r{r['run']}__{r['session_key']}-clean-raw.fif")
    hits = sorted((E.DERIV / r["group_code"]).glob(pat))
    if not hits:
        return None
    raw = mne.io.read_raw_fif(hits[-1], preload=False, verbose=False)
    ev, _ = mne.events_from_annotations(raw, event_id=P.EVENT_ID,
                                        verbose=False)
    sf = raw.info["sfreq"]
    s1 = ev[ev[:, 2] == 1, 0]
    resp = ev[np.isin(ev[:, 2], (3, 4)), 0]
    fa = []
    for s in s1:
        d = (resp - s) / sf
        if np.any((d >= RT_LO) & (d <= RT_HI)):
            fa.append(s)
    fa = np.asarray(fa)
    smp = ep_nt.events[:, 0]
    if fa.size == 0:
        return np.ones(len(smp), bool)
    dist = np.abs(smp[:, None] - fa[None, :]).min(axis=1)
    return dist > 1                      # совпадение с точностью до отсчёта


def pm_noise(x, rng):
    """«±-среднее»: половина проб со знаком минус. Сигнал гасится, шум нет."""
    s = np.ones(len(x))
    s[rng.permutation(len(x))[:len(x) // 2]] = -1
    return (x * s[:, None, None]).mean(axis=0)


def epoch_pass(meta, idx_by_group, times, n_t, n_nt, reps, seed):
    """Один проход по эпохам выбранных ячеек; хранятся только средние."""
    P = importlib.import_module("02_source_erp")
    by = sessions_by_cell()
    rng = np.random.default_rng(seed)
    res = {}
    for gname, idx in idx_by_group.items():
        for k, i in enumerate(idx, 1):
            m = meta[i]
            rs = by.get((m["group_code"], m["participant"], int(m["visit"]),
                         m["load"], m["moment"]), [])
            tg, nt, cr = [], [], []
            for r in rs:
                ep = read_run(r, "stim")
                if ep is None:
                    continue
                if "target" in ep.event_id and len(ep["target"]):
                    tg.append(ep["target"].get_data())
                if "nontarget" in ep.event_id and len(ep["nontarget"]):
                    e_nt = ep["nontarget"]
                    nt.append(e_nt.get_data())
                    msk = cr_mask(r, e_nt, P)
                    cr.append(msk if msk is not None
                              else np.ones(len(e_nt), bool))
            if not tg or not nt:
                continue
            tg, nt, cr = (np.concatenate(tg), np.concatenate(nt),
                          np.concatenate(cr))
            d = dict(n_t=len(tg), n_nt=len(nt), n_cr=int(cr.sum()),
                     noise_t=pm_noise(tg, rng), noise_nt=pm_noise(nt, rng))
            if cr.sum() >= E.MIN_EPOCHS:
                d["cr"] = nt[cr].mean(axis=0)
            if len(tg) >= n_t:
                d["t_sub"] = np.stack([tg[rng.choice(len(tg), n_t, False)]
                                       .mean(axis=0) for _ in range(reps)])
            if len(nt) >= n_nt:
                d["nt_sub"] = np.stack([nt[rng.choice(len(nt), n_nt, False)]
                                        .mean(axis=0) for _ in range(reps)])
            res[i] = d
            if k % 10 == 0:
                print(f"     {gname}: {k}/{len(idx)}", flush=True)
    return res


# ======================================================================
# 2.8 нагрузка
# ======================================================================
def load_pairs(meta, arrays):
    out = {}
    for name, gcs in GROUPS.items():
        per = defaultdict(dict)
        for i, m in enumerate(meta):
            if (m["group_code"] in gcs and m["moment"] == "1"
                    and int(m["visit"]) == 1
                    and np.isfinite(arrays["target"][i]).all()):
                per[m["participant"]][m["load"]] = i
        both = sorted(p for p, d in per.items() if "2" in d and "3" in d)
        out[name] = ([per[p]["2"] for p in both], [per[p]["3"] for p in both])
    return out


def load_interaction(meta, arrays, times, n_perm, rows, store):
    lp = load_pairs(meta, arrays)
    print(f"   участников с обеими нагрузками: "
          f"{[len(v[0]) for v in lp.values()]}")
    a2 = [arrays["target"][lp[n][0]] for n in GROUPS]
    a3 = [arrays["target"][lp[n][1]] for n in GROUPS]
    sizes = [len(x) for x in a2]
    res = {"n": sizes}
    for scope, sel in [("вся эпоха", np.ones(len(times), bool))] + \
            [(f"окно {k}", win_mask(times, w)) for k, w in WIN.items()]:
        if scope == "вся эпоха":
            x2, x3 = np.concatenate(a2), np.concatenate(a3)
        else:
            x2 = np.concatenate(a2)[:, :, sel].mean(-1, keepdims=True)
            x3 = np.concatenate(a3)[:, :, sel].mean(-1, keepdims=True)
        for meas, data, fun in (
                ("ΔGFP", G.gfp(x3) - G.gfp(x2), G.stat_gfp),
                ("TANOVA Δкарт", G.unit_maps(x3) - G.unit_maps(x2),
                 G.stat_topo)):
            obs, pp, pmax, pc, cnt = G.randomise(data, sizes, fun, n_perm, 81)
            p = float(pc if scope == "вся эпоха" else pp[0])
            res[f"{meas}, {scope}"] = p
            rows.append(dict(analysis=f"{PFX} 2.8 нагрузка × группа",
                             contrast="target 3-back − 2-back",
                             comparison=f"{HC_NAME} vs {PD_NAME}",
                             test=f"{meas}, {scope}", n=sum(sizes),
                             window_ms=scope, n_ch="", p=p,
                             detail=(f"значимых отсчётов {cnt}"
                                     if scope == "вся эпоха" else "")))
            print(f"   {meas:<14} {scope:<10} p={p:.4f}")
    store[("2.8", "load")] = res


# ======================================================================
# 2.9 качество записи
# ======================================================================
def qc_by_group(meta, idx_by_group, rows, out):
    path = E.TAB / "qc_prep.csv"
    qc = []
    if path.exists():
        with open(path, encoding="utf-8-sig") as f:
            qc = [r for r in csv.DictReader(f, delimiter=";")
                  if r.get("status") in ("готово", "уже есть", "")]
    want = {name: {(meta[i]["participant"]) for i in idx}
            for name, idx in idx_by_group.items()}
    per = defaultdict(lambda: defaultdict(list))
    for r in qc:
        if r["visit"] != "1" or r["load"] != "2" or r["moment"] != "1":
            continue
        for k in ("n_bad", "n_ica", "reject_pct"):
            try:
                per[r["participant"]][k].append(float(r[k]))
            except (ValueError, KeyError):
                pass
    meas = [("n_bad", "интерполированных каналов"),
            ("n_ica", "удалённых компонент ICA"),
            ("reject_pct", "отбраковано эпох, %")]
    vals = {}
    for k, lab in meas:
        vals[lab] = [np.array([np.mean(per[p][k]) for p in want[n]
                               if per[p][k]]) for n in GROUPS]
    for c in ("n_target", "n_nontarget", "n_hit"):
        vals[f"проб в среднем: {c[2:]}"] = [
            np.array([float(meta[i].get(c, np.nan) or np.nan)
                      for i in idx_by_group[n]]) for n in GROUPS]
    vals["доля участников < 20 целевых"] = None
    hi = E.high_interp_cells()
    for lab, v in vals.items():
        if v is None:
            continue
        h, d = v[0][np.isfinite(v[0])], v[1][np.isfinite(v[1])]
        if len(h) < 3 or len(d) < 3:
            print(f"   {lab}: данных нет")
            continue
        p, c = mw_row(h, d)
        out.append(dict(check="2.9", measure=lab, n_hc=len(h), n_pd=len(d),
                        hc=f"{np.median(h):.1f} [{np.percentile(h, 25):.1f}–"
                           f"{np.percentile(h, 75):.1f}]",
                        pd=f"{np.median(d):.1f} [{np.percentile(d, 25):.1f}–"
                           f"{np.percentile(d, 75):.1f}]",
                        p=round(p, 4), CLES=round(c, 3)))
        rows.append(dict(analysis=f"{PFX} 2.9 качество записи",
                         contrast="—", comparison=f"{HC_NAME} vs {PD_NAME}",
                         test=lab, n=len(h) + len(d), window_ms="", n_ch="",
                         p=float(p), detail=f"Me здор. {np.median(h):.1f}, "
                         f"БП {np.median(d):.1f}; CLES {c:.2f}"))
        print(f"   {lab:<34} здор. {np.median(h):6.1f}  БП {np.median(d):6.1f}"
              f"  p={p:.4f}  CLES={c:.2f}")
    for n in GROUPS:
        few = sum(float(meta[i].get("n_target") or 0) < 20
                  for i in idx_by_group[n])
        hi_n = sum((meta[i]["participant"], "1", "2", "1") in hi
                   for i in idx_by_group[n])
        out.append(dict(check="2.9", measure=f"{n}: <20 целевых / >20 интерп.",
                        hc=few, pd=hi_n))
        print(f"   {n}: участников с <20 целевыми {few}, "
              f"с >20 интерполированными каналами {hi_n}")


# ======================================================================
# рисунок
# ======================================================================
def figure(store, base_noise, pm, sub_p, out_png, lang="ru"):
    ru = lang == "ru"
    T = (lambda r, e: r if ru else e)
    fig = plt.figure(figsize=(11, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35], hspace=.42,
                          wspace=.38, left=.07, right=.98, top=.91, bottom=.07)

    def dots(ax, data, title, ylab):
        for k, (v, col) in enumerate(zip(data, (C_HC, C_PD))):
            x = k + np.random.default_rng(k).uniform(-.12, .12, len(v))
            ax.scatter(x, v, s=10, color=col, alpha=.55, lw=0)
            ax.hlines(np.median(v), k - .25, k + .25, color="#0b0b0b", lw=2)
        p = stats.mannwhitneyu(data[0], data[1]).pvalue
        ax.set_xticks([0, 1], [T("здоровые", "HC"), T("БП", "PD")])
        ps = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        ax.set_title(f"{title}\n{ps}", fontsize=9.5)
        ax.set_ylabel(ylab, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    dots(fig.add_subplot(gs[0, 0]), base_noise,
         T("а. GFP до стимула", "a. Prestimulus GFP"), T("мкВ", "µV"))
    if pm is not None:
        dots(fig.add_subplot(gs[0, 1]), pm,
             T("б. Остаточный шум (±-среднее)", "b. Residual noise (±-average)"),
             T("GFP, мкВ", "GFP, µV"))

    # в. сводка устойчивости: −log10 p TANOVA в окнах P1 и P2
    ax = fig.add_axes([0.38, 0.07, 0.60, 0.46])
    order = [("основной анализ", "main analysis"),
             ("без участников < 20 целевых", "without < 20 target trials"),
             ("равное число проб (медиана повторов)",
              "trial-matched (median of reps)"),
             ("целевые: только попадания", "targets: hits only"),
             ("нецелевые: только верные пропуски",
              "non-targets: correct rejections only"),
             ("контроль: −200…0 мс", "control: −200…0 ms")]
    ylab, P1, P2, col = [], [], [], []
    for (rn, en) in order:
        for cond in ("target", "nontarget"):
            key = (rn, cond)
            if key not in store:
                continue
            r = store[key]
            p1, p2 = r.get("TANOVA_P1"), r.get("TANOVA_P2")
            if p1 is None:
                p1 = p2 = r.get("TANOVA_all")
            ylab.append(f"{T(rn, en)} — {T('целевые', 'target') if cond == 'target' else T('нецелевые', 'non-target')}")
            P1.append(-np.log10(p1))
            P2.append(-np.log10(p2))
            col.append("#0b0b0b" if cond == "target" else "#52514e")
    y = np.arange(len(ylab))[::-1]
    ax.scatter(P1, y + .12, marker="o", color="#7a3fb0", s=30,
               label=T("TANOVA, окно P1", "TANOVA, P1 window"))
    ax.scatter(P2, y - .12, marker="s", color="#2e8b57", s=26,
               label=T("TANOVA, окно P2", "TANOVA, P2 window"))
    ax.axvline(-np.log10(0.05), color="#b03030", ls="--", lw=1)
    ax.text(-np.log10(0.05), -0.9, " p = 0,05" if ru else " p = 0.05",
            color="#b03030", fontsize=8, va="center")
    ax.set_ylim(-1.3, len(ylab) - .4)
    ax.set_yticks(y, ylab, fontsize=8)
    ax.set_xlabel("−log10 p")
    ax.set_title(T("г. Устойчивость различия топографии (TANOVA по окнам)",
                   "d. Robustness of the topographic difference (window TANOVA)"),
                 fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.3)

    # г. распределение p по повторам при равном числе проб
    ax = fig.add_subplot(gs[0, 2])
    if sub_p:
        lbl = {"target": T("целевые", "target"),
               "nontarget": T("нецелевые", "non-target")}
        bins = np.linspace(0, 1, 21)
        for (cond, wn), ps in sorted(sub_p.items()):
            ax.hist(ps, bins=bins, histtype="step", lw=1.6,
                    label=f"{lbl[cond]}, {wn}: "
                          f"{100 * np.mean(np.array(ps) < .05):.0f}% "
                          + ("p<0,05" if ru else "p<0.05"))
        ax.axvline(0.05, color="#b03030", ls="--", lw=1)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_xlabel(T("p TANOVA в повторе", "TANOVA p per repetition"))
    ax.set_ylabel(T("повторов", "repetitions"))
    ax.set_title(T("в. Равное число проб: доля повторов\nсо значимой TANOVA",
                   "c. Equal trial numbers: share of\nrepetitions with p < 0.05"),
                 fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(T("Проверки: шум, число проб, состав проб",
                   "Checks: noise, trial numbers, trial composition"),
                 fontsize=12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print("  ", out_png)


# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n-target", type=int, default=20)
    ap.add_argument("--n-nontarget", type=int, default=60)
    ap.add_argument("--no-epochs", action="store_true")
    ap.add_argument("--no-cluster", action="store_true")
    ap.add_argument("--lang", default="ru", choices=["ru", "en"])
    a = ap.parse_args()

    meta, arrays, times, ch_names = E.load_cache()
    rows, summary, store = [], [], {}
    idx = {c: cells(meta, arrays, c) for c in ("target", "nontarget")}
    for c in idx:
        print(f"{c}: n = {[len(v) for v in idx[c].values()]}")

    def vals_of(cond, idx_map, arr=None):
        arr = arrays if arr is None else arr
        return [arr[cond][idx_map[n]] for n in GROUPS]

    print("\n== основной анализ (воспроизведение, для сводки)")
    for c in ("target", "nontarget"):
        test_block(vals_of(c, idx[c]), times, a.perm, 11, "основной анализ",
                   c, [], store)

    print("\n== 2.1а шум до стимула")
    base_noise = None
    for c in ("target", "nontarget"):
        g = noise_baseline(vals_of(c, idx[c]), times, c, rows, summary)
        if c == "target":
            base_noise = g

    print("\n== 2.1в отрицательный контроль: −200…0 мс")
    sel = win_mask(times, BASE)
    for c in ("target", "nontarget"):
        v = [x[:, :, sel] for x in vals_of(c, idx[c])]
        test_block(v, times[sel], a.perm, 13, "контроль: −200…0 мс", c, rows,
                   store, windows=False)

    print("\n== 2.1д без участников с < 20 целевыми пробами")
    keep = (lambda m: float(m.get("n_target") or 0) >= 20)
    for c in ("target", "nontarget"):
        ii = cells(meta, arrays, c, keep)
        test_block(vals_of(c, ii), times, a.perm, 15,
                   "без участников < 20 целевых", c, rows, store)

    print("\n== 2.3 целевые: только попадания")
    ih = cells(meta, arrays, "hit")
    test_block(vals_of("hit", ih), times, a.perm, 17,
               "целевые: только попадания", "target", rows, store)

    print("\n== 2.7 фактор Байеса для GFP")
    for c in ("target", "nontarget"):
        bayes_gfp(vals_of(c, idx[c]), times, c, rows, summary)

    print("\n== 2.8 нагрузка × группа")
    load_interaction(meta, arrays, times, a.perm, rows, store)

    print("\n== 2.9 качество записи по группам")
    qc_by_group(meta, idx["target"], rows, summary)

    pm, sub_p = None, {}
    if not a.no_epochs:
        print("\n== проход по эпохам (2.1б, 2.1г, 2.2)")
        ep = epoch_pass(meta, idx["target"], times, a.n_target,
                        a.n_nontarget, a.reps, 41)
        ids = {n: [i for i in idx["target"][n] if i in ep] for n in GROUPS}
        print(f"   ячеек с эпохами: {[len(v) for v in ids.values()]}")

        print("\n== 2.1б остаточный шум (±-среднее)")
        pm = []
        for c, key in (("target", "noise_t"), ("nontarget", "noise_nt")):
            g = [np.array([G.gfp(ep[i][key]).mean() * 1e6 for i in ids[n]])
                 for n in GROUPS]
            p, cl = mw_row(g[0], g[1])
            summary.append(dict(check="2.1б", cond=c,
                                measure="GFP ±-среднего, мкВ",
                                hc=round(float(np.median(g[0])), 3),
                                pd=round(float(np.median(g[1])), 3),
                                p=round(p, 4), CLES=round(cl, 3)))
            rows.append(dict(analysis=f"{PFX} 2.1 шум", contrast=c,
                             comparison=f"{HC_NAME} vs {PD_NAME}",
                             test="GFP ±-среднего (остаточный шум)",
                             n=len(g[0]) + len(g[1]), window_ms="вся эпоха",
                             n_ch="", p=float(p),
                             detail=f"Me здор. {np.median(g[0]):.3f}, "
                                    f"БП {np.median(g[1]):.3f}; CLES {cl:.2f}"))
            print(f"   {c:<10} ±-шум: здор. {np.median(g[0]):.3f}, "
                  f"БП {np.median(g[1]):.3f}, p={p:.4f}")
            if c == "target":
                pm = g

        print("\n== 2.1г равное число проб")
        for c, key in (("target", "t_sub"), ("nontarget", "nt_sub")):
            ii = {n: [i for i in ids[n] if key in ep[i]] for n in GROUPS}
            print(f"   {c}: участников с достаточным числом проб "
                  f"{[len(v) for v in ii.values()]}")
            reps = []
            for r in range(a.reps):
                v = [np.stack([ep[i][key][r] for i in ii[n]]) for n in GROUPS]
                tmp = {}
                test_block(v, times, max(500, a.perm // 4), 100 + r,
                           f"равное число проб, повтор {r + 1}", c, [], tmp,
                           whole=False)
                reps.append(list(tmp.values())[0])
            for wn in WIN:
                ps = [x[f"TANOVA_{wn}"] for x in reps]
                gp = [x[f"GFP_{wn}"] for x in reps]
                sub_p[(c, wn)] = ps
                rows.append(dict(
                    analysis=f"{PFX} 2.1 равное число проб", contrast=c,
                    comparison=f"{HC_NAME} vs {PD_NAME}",
                    test=f"TANOVA, окно {wn}, медиана по повторам",
                    n=sum(len(v) for v in ii.values()),
                    window_ms=f"{WIN[wn][0]*1000:.0f}–{WIN[wn][1]*1000:.0f}",
                    n_ch="", p=float(np.median(ps)),
                    detail=f"N проб {a.n_target if c == 'target' else a.n_nontarget}"
                           f"; повторов {a.reps}; p<0,05 в "
                           f"{100 * np.mean(np.array(ps) < .05):.0f}%; "
                           f"GFP: медиана p {np.median(gp):.3f}"))
            store[("равное число проб (медиана повторов)", c)] = {
                f"TANOVA_{wn}": float(np.median(sub_p[(c, wn)])) for wn in WIN}

        print("\n== 2.2 нецелевые: только верные пропуски")
        ii = {n: [i for i in ids[n] if "cr" in ep[i]] for n in GROUPS}
        n_fa = [float(np.median([ep[i]["n_nt"] - ep[i]["n_cr"] for i in ids[n]]))
                for n in GROUPS]
        print(f"   медиана убранных нецелевых с нажатием: {n_fa}")
        v = [np.stack([ep[i]["cr"] for i in ii[n]]) for n in GROUPS]
        test_block(v, times, a.perm, 19, "нецелевые: только верные пропуски",
                   "nontarget", rows, store)
        summary.append(dict(check="2.2", measure="убрано нецелевых с нажатием"
                            " (медиана на участника)", hc=n_fa[0], pd=n_fa[1]))

    if not a.no_cluster:
        print("\n== 2.4 кластерный тест, нецелевые")
        adj, info = E.adjacency(ch_names)
        E.between_diagnoses(meta, arrays, times, ch_names, adj,
                            min(a.perm, 1000), rows, cluster=True,
                            conds=("nontarget",),
                            header="[v3] 2.4 нецелевые: кластер и области",
                            analysis=f"{PFX} 2.4 нецелевые, кластер и области",
                            show_all=True)

    # таблицы
    E.save_stats(rows, "v3 проверки")
    path = E.TAB / "checks_v3.csv"
    keys = []
    for r in summary:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter=";")
        w.writeheader()
        w.writerows(summary)
    print("  ", path)

    figure(store, base_noise, pm, sub_p,
           E.OUT / "fig_v2" / ("S_checks_v3.png" if a.lang == "ru"
                               else "S_checks_v3_en.png"), a.lang)


if __name__ == "__main__":
    main()
