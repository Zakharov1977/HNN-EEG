# -*- coding: utf-8 -*-
"""Статья 1, ред. 2 (v3), пункт 1.7: клиника -> коды участников -> таблица 1.

Цепочка: фамилия в клиническом файле -> строка листа легенды -> коды сессий
этой строки (ДАТА_A по визитам) -> session_key в sessions.csv -> код участника
(EG_PD_course-p03 и т.п.). Фамилии используются только в памяти для сшивки
и ни в один выходной файл не попадают. Даты в выходные файлы тоже не пишутся.

Входы (все пути — аргументы, чтобы ничего не зашивать):
  --legend      Легенда с клиническими подписями визитов (листы ЭГ_БП,
                КГ_БП_с_ТМС, КГ_Здор_с_ТМС; столбцы fon / course TMS /
                1.5 month / 6 month)
  --pd-course   ЭГ_БП: n-back_v2 ... MoCA_UPDRS_HADS.xlsx
  --pd-single   КГ_БП (одна сессия ТМС): БП_без курса ТМС_МоСА_UPDS_HADS.xlsx
  --hc          Здоровые КГ_ТМС_n-back_MoCA_HADS.xlsx
  --sessions    results_full/tab/sessions.csv
  --beh         behavior_participant.csv (задаёт поведенческую выборку)
  --erp         (необязательно) любой csv со столбцами participant;group_code
                (например erp_cells.csv) — задаёт выборку ВП
  --out         папка вывода (ЛОКАЛЬНАЯ рабочая папка)

Выход:
  clinical_by_code.csv   — клиника по коду участника и визиту, без фамилий
  table1_clinical.csv    — таблица 1 для анализируемых выборок
  table1_clinical.md     — то же в виде, готовом для текста статьи
  link_report.txt        — что не сшилось (только лист и № строки легенды)

Запуск:
  python 48_d_link_clinical.py --legend ... --pd-course ... --pd-single ...
         --hc ... --sessions ... --beh ... [--erp ...] --out ...
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SHEET_TO_CODE = {"ЭГ_БП": "EG_PD_course", "КГ_БП_с_ТМС": "CG_PD_tms",
                 "КГ_Здор_с_ТМС": "CG_HC_tms"}
HC = ["CG_HC_notms", "CG_HC_tms"]
PD = ["CG_PD_tms", "EG_PD_course"]
VISIT_OF = {"fon": 1, "course tms": 2, "1.5 month": 3, "6 month": 4}
ON_WORDS = {"вкл", "акл", "on"}       # «акл» — опечатка «вкл» в исходнике
OFF_WORDS = {"выкл", "off"}


# ----------------------------------------------------------------- утилиты
def norm_name(s):
    s = str(s).strip().lower().replace("ё", "е")
    return re.sub(r"\s+", " ", s)


def surname(s):
    return norm_name(s).split(" ")[0] if str(s).strip() else ""


def norm_visit(s):
    s = str(s).strip().lower()
    s = re.sub(r"\b(dp|gh)\b", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return VISIT_OF.get(s)


def num(x):
    return pd.to_numeric(x, errors="coerce")


def med_iqr(v, nd=1):
    v = pd.Series(v).dropna()
    if v.empty:
        return "—"
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return f"{q2:.{nd}f} [{q1:.{nd}f}–{q3:.{nd}f}]"


# --------------------------------------------------------------- легенда
def read_legend(path):
    """-> список строк: sheet, row_no, key(фамилия), {visit: code}."""
    rows = []
    for sheet in SHEET_TO_CODE:
        d = pd.read_excel(path, sheet_name=sheet, dtype=str)
        name_col = d.columns[1]
        # подписи столбцов бывают двух видов: «fon / 1.5 month …» и
        # «1 этап / 2 этап …» (как в Легенда.xlsx у 30_d_inventory)
        stage = {"ЭГ_БП": {1: 1, 2: 2, 3: 3, 4: 4}}.get(sheet, {1: 1, 2: 3, 3: 4})
        vcols = {}
        for c in d.columns[2:]:
            v = norm_visit(c)
            mm = re.match(r"\s*(\d)\s*этап", str(c))
            if v is None and mm:
                v = stage.get(int(mm.group(1)))
            vcols[c] = v
        vcols = {c: v for c, v in vcols.items() if v}
        for _, r in d.iterrows():
            if (pd.isna(r[name_col]) or not str(r[name_col]).strip()
                    or pd.isna(r.iloc[0])):
                continue
            codes = {}
            for c, v in vcols.items():
                val = r[c]
                if isinstance(val, str) and re.fullmatch(r"\s*\d{8}_\d+\s*", val):
                    codes[v] = val.strip()
            rows.append(dict(sheet=sheet, row_no=str(r.iloc[0]).strip(),
                             full=norm_name(r[name_col]),
                             key=surname(r[name_col]), codes=codes))
    # код, записанный в легенде двум людям одного листа, не используем:
    # сшивка пойдёт по остальным визитам этих людей
    cnt = defaultdict(int)
    for L in rows:
        for c in set(L["codes"].values()):
            cnt[(L["sheet"], c)] += 1
    for L in rows:
        L["codes"] = {v: c for v, c in L["codes"].items()
                      if cnt[(L["sheet"], c)] == 1}
    return rows


def link_legend_to_codes(legend, sess, log):
    """Строка легенды -> код участника через sessions.csv."""
    # (group_code, session_key) -> {participant}, и визит сессии
    s = sess[["group_code", "session_key", "visit", "participant"]].drop_duplicates()
    by_key = defaultdict(set)
    by_ddmm = defaultdict(list)
    for _, r in s.iterrows():
        by_key[(r.group_code, r.session_key)].add((int(r.visit), r.participant))
        d, a = r.session_key.split("_")[0], r.session_key.split("_")[1]
        by_ddmm[(r.group_code, d[:4], a, int(r.visit))].append(r.participant)
    out = {}
    for L in legend:
        gc = SHEET_TO_CODE[L["sheet"]]
        found = set()
        for v, code in L["codes"].items():
            hits = {p for vv, p in by_key.get((gc, code), set()) if vv == v}
            if not hits:   # опечатка года: тот же день-месяц, подход и визит
                d, a = code.split("_")
                cand = set(by_ddmm.get((gc, d[:4], a, v), []))
                if len(cand) == 1:
                    hits = cand
            found |= hits
        tag = f"{L['sheet']} №{L['row_no']}"
        if len(found) == 1:
            out[id(L)] = found.pop()
        elif not found:
            log.append(f"нет сессий в sessions.csv: {tag}")
        else:
            log.append(f"строка легенды ведёт к нескольким кодам "
                       f"{sorted(found)}: {tag} — не привязано")
    return out


# --------------------------------------------------------------- клиника
def read_clinic(path, kind):
    d = pd.read_excel(path, sheet_name=0)
    name_col, visit_col = d.columns[0], d.columns[1]
    d = d[d[name_col].notna()].copy()
    o = pd.DataFrame({
        "_full": d[name_col].map(norm_name),
        "_key": d[name_col].map(surname),
        "visit": d[visit_col].map(norm_visit),
        "sex": num(d.get("Sex")).map({1: "м", 2: "ж"}),
        "age": num(d.get("Age")),
        "edu_higher": (num(d.get("Education 0-высшее")) == 0).astype(float)
        .where(num(d.get("Education 0-высшее")).notna()),
        "moca": num(d["MoCA Total"] if "MoCA Total" in d else d.get("Total")),
        "hads_a": num(d.get("HADS I")),
        "hads_d": num(d.get("HADS II")),
    })
    if kind == "pd":
        items = [c for c in d.columns if str(c).startswith("3.")]
        o["updrs3"] = d[items].apply(num).sum(axis=1, min_count=len(items) - 3)
        o["updrs3_items"] = d[items].apply(num).notna().sum(axis=1)
        o["hy"] = num(d.get("Стадия по Хену и Яру"))
        st = d.get("3b").astype(str).str.strip().str.lower()
        o["med_state"] = np.where(st.isin(ON_WORDS), "ON",
                                  np.where(st.isin(OFF_WORDS), "OFF", "н/д"))
        o["levodopa"] = d.get("3c").astype(str).str.strip().str.lower() \
            .map({"да": 1.0, "нет": 0.0})
        o["min_since_dose"] = num(d.get("3c1"))
        p1 = [c for c in d.columns if re.fullmatch(r"1\.\d+", str(c))]
        p2 = [c for c in d.columns if re.fullmatch(r"2\.\d+", str(c))]
        p4 = [c for c in d.columns if re.fullmatch(r"4\.\d+", str(c))]
        for nm, cc in (("updrs1", p1), ("updrs2", p2), ("updrs4", p4)):
            o[nm] = d[cc].apply(num).sum(axis=1, min_count=max(1, len(cc) - 1))
    return o


def attach(clin, legend, sheets, pid_of, log, label):
    """Фамилия клиники -> строка легенды нужного листа -> код."""
    rows = [L for L in legend if L["sheet"] in sheets]
    by_key = defaultdict(list)
    for L in rows:
        by_key[L["key"]].append(L)
    codes = []
    miss = 0
    for _, r in clin.iterrows():
        cand = by_key.get(r["_key"], [])
        if len(cand) > 1:          # однофамильцы: пробуем полное совпадение
            cand = [L for L in cand if L["full"] == r["_full"]]
        if len(cand) == 1 and id(cand[0]) in pid_of:
            codes.append(pid_of[id(cand[0])])
        else:
            codes.append(None)
            miss += 1
    clin = clin.assign(participant=codes)
    n_people = clin["_key"].nunique()
    n_ok = clin.dropna(subset=["participant"])["_key"].nunique()
    log.append(f"{label}: людей в клиническом файле {n_people}, "
               f"привязано к коду {n_ok}, строк без кода {miss}")
    return clin


# ------------------------------------------------------------ таблица 1
def sample_from_beh(path):
    b = pd.read_csv(path, sep=";")
    b = b[(b.visit == 1) & (b.moment == 1) & (b.load == 2)]
    return {g: set(b[b.group_code.isin(c)].participant)
            for g, c in (("HC", HC), ("PD", PD))}


def sample_from_any(path):
    e = pd.read_csv(path, sep=None, engine="python")
    if "visit" in e:
        e = e[e.visit == 1]
    return {g: set(e[e.group_code.isin(c)].participant)
            for g, c in (("HC", HC), ("PD", PD))}


def table1(clin, samples):
    base = clin[clin.visit == 1].drop_duplicates("participant")
    rows = []

    def add(name, f, key=None):
        r = {"показатель": name}
        vals = {}
        for sname, groups in samples.items():
            for g, ids in groups.items():
                sub = base[base.participant.isin(ids)]
                r[f"{sname}: {g}"] = f(sub, ids)
                vals[(sname, g)] = sub
        if key is not None:
            for sname in samples:
                x = vals[(sname, "HC")][key].dropna()
                y = vals[(sname, "PD")][key].dropna()
                r[f"p ({sname})"] = (f"{stats.mannwhitneyu(x, y).pvalue:.3f}"
                                     if len(x) >= 3 and len(y) >= 3 else "—")
        rows.append(r)

    add("n в анализе", lambda s, ids: str(len(ids)))
    add("n с клиническими данными", lambda s, ids: str(len(s)))
    add("возраст, лет, Me [IQR]", lambda s, ids: med_iqr(s.age, 0), "age")
    add("возраст < 60, n", lambda s, ids: str(int((s.age < 60).sum())))
    add("женщины, n (%)", lambda s, ids:
        f"{int((s.sex == 'ж').sum())} ({100 * (s.sex == 'ж').mean():.0f}%)"
        if len(s) else "—")
    add("высшее образование, n", lambda s, ids:
        str(int(s.edu_higher.sum())) if len(s) else "—")
    add("MoCA, Me [IQR]", lambda s, ids: med_iqr(s.moca, 0), "moca")
    add("MoCA ≤ 25, n", lambda s, ids: str(int((s.moca <= 25).sum())))
    add("HADS-тревога, Me [IQR]", lambda s, ids: med_iqr(s.hads_a, 0), "hads_a")
    add("HADS-депрессия, Me [IQR]", lambda s, ids: med_iqr(s.hads_d, 0), "hads_d")
    if "updrs3" in base:
        add("MDS-UPDRS III, Me [IQR]", lambda s, ids: med_iqr(s.updrs3, 0))
        add("MDS-UPDRS I / II, Me", lambda s, ids:
            f"{s.updrs1.median():.0f} / {s.updrs2.median():.0f}"
            if s.updrs1.notna().any() else "—")
        add("Хён–Яр 1/2/3/4, n", lambda s, ids:
            "/".join(str(int((s.hy == k).sum())) for k in (1, 2, 3, 4))
            if s.hy.notna().any() else "—")
        add("состояние ON / OFF / н/д, n", lambda s, ids:
            f"{int((s.med_state == 'ON').sum())} / "
            f"{int((s.med_state == 'OFF').sum())} / "
            f"{int((s.med_state == 'н/д').sum())}"
            if s.hy.notna().any() else "—")
        add("принимают леводопу, n", lambda s, ids:
            str(int(s.levodopa.sum())) if s.levodopa.notna().any() else "—")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--legend", "--pd-course", "--pd-single", "--hc",
              "--sessions", "--beh", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--erp")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    sess = pd.read_csv(a.sessions, sep=";", dtype={"session_key": str})
    legend = read_legend(a.legend)
    log.append(f"строк легенды: {len(legend)}")
    pid_of = link_legend_to_codes(legend, sess, log)
    log.append(f"строк легенды привязано к кодам: {len(pid_of)}")

    parts = [
        attach(read_clinic(a.pd_course, "pd"), legend, {"ЭГ_БП"}, pid_of, log,
               "БП, курс ТМС"),
        attach(read_clinic(a.pd_single, "pd"), legend, {"КГ_БП_с_ТМС"},
               pid_of, log, "БП, одна сессия ТМС"),
        attach(read_clinic(a.hc, "hc"), legend, {"КГ_Здор_с_ТМС"}, pid_of,
               log, "здоровые, ТМС"),
    ]
    clin = pd.concat(parts, ignore_index=True)
    clin = clin.dropna(subset=["participant"])
    clin["group_code"] = clin.participant.str.split("-").str[0]
    keep = [c for c in clin.columns if not c.startswith("_")]
    clin = clin[["participant", "group_code"] +
                [c for c in keep if c not in ("participant", "group_code")]]
    clin = clin.sort_values(["group_code", "participant", "visit"])
    clin.to_csv(out / "clinical_by_code.csv", sep=";", index=False,
                encoding="utf-8-sig")

    samples = {"поведение": sample_from_beh(a.beh)}
    if a.erp:
        samples["ВП"] = sample_from_any(a.erp)
    t1 = table1(clin, samples)
    t1.to_csv(out / "table1_clinical.csv", sep=";", index=False,
              encoding="utf-8-sig")
    with open(out / "table1_clinical.md", "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(t1.columns) + " |\n")
        f.write("|" + "---|" * len(t1.columns) + "\n")
        for _, r in t1.iterrows():
            f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
        f.write("\nКлиника у здоровых есть только для группы с ТМС; "
                "p — Манн–Уитни по тем, у кого клиника есть.\n")

    # покрытие клиникой анализируемой выборки
    for sname, groups in samples.items():
        for g, ids in groups.items():
            have = set(clin[clin.visit == 1].participant) & ids
            log.append(f"{sname} {g}: в анализе {len(ids)}, "
                       f"с клиникой визита 1 — {len(have)}")
    (out / "link_report.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))
    print("\n" + t1.to_string(index=False))


if __name__ == "__main__":
    main()
