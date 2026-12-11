# -*- coding: utf-8 -*-
"""
Сверка папок «без ТМС» с легендой и с остальными группами.

Зачем. По словам автора, пациентов с БП, не получавших ТМС вовсе, в
исследовании не было. Между тем 30_d_inventory.py создаёт ветвь CG_PD_notms
из папки «КГ_БП без ТМС» (11 сессий, один визит, только момент 1), и 8 из
этих людей вошли в статью 1 как отдельные участники. Если это повторные
визиты или копии записей уже известных пациентов, то в «исходное» сравнение
попали записи после курса ТМС и один человек посчитан дважды.

Что проверяется для каждой сессии папки:
  1. точное совпадение ключа ДАТА_A с кодом легенды (любой лист, любой этап);
  2. та же дата в легенде с другим номером подхода A;
  3. тот же день и месяц в легенде при другом годе (опечатка);
  4. записи с той же датой в папках других групп;
  5. побайтовые копии .eeg в других папках (сначала размер, затем SHA-256).

Приватность: фамилии из легенды на экран и в файл не выводятся — только лист
и номер строки. Выходная таблица содержит даты и остаётся в рабочей папке.

Запуск:
    python 29_d_check_notms.py                       # КГ_БП без ТМС
    python 29_d_check_notms.py --folder "КГ_Здор_без ТМС"
"""
import argparse
import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import openpyxl

DATA = Path(r"C:\Users\Alexander\Desktop\Осмотры\HNN_EEG\ДАННЫЕ")
TAB = Path(r"C:\Users\Alexander\Desktop\Осмотры\HNN_EEG\results_full\tab")

KEY_RE = re.compile(r"^(\d{8})_(\d+)_")


def legend_codes():
    """(лист, № строки, этап) для каждого кода легенды, по всем листам."""
    wb = openpyxl.load_workbook(DATA / "Легенда.xlsx", read_only=True,
                                data_only=True)
    out = defaultdict(list)          # код -> [(лист, №, столбец)]
    for ws in wb.worksheets:
        rows = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h is not None else "" for h in next(rows)]
        for row in rows:
            if not row or row[0] is None:
                continue
            num = row[0]
            for i, v in enumerate(row):
                if i < 2 or v is None:      # № и фамилия не коды
                    continue
                code = str(v).strip()
                if re.fullmatch(r"\d{8}_\d+", code):
                    out[code].append((ws.title, num, header[i]))
    return out


def scan():
    """Все записи: путь, группа (папка верхнего уровня), ключ, размер."""
    recs = []
    for p in DATA.rglob("*.vhdr"):
        m = KEY_RE.match(p.stem)
        if not m:
            continue
        eeg = p.with_suffix(".eeg")
        recs.append(dict(
            group=p.relative_to(DATA).parts[0],
            stage=(p.relative_to(DATA).parts[1]
                   if len(p.relative_to(DATA).parts) >= 3 else ""),
            date=m.group(1), approach=m.group(2),
            key=f"{m.group(1)}_{m.group(2)}", stem=p.stem, eeg=eeg,
            size=eeg.stat().st_size if eeg.exists() else 0))
    return recs


def sha(path, cache={}):
    if path not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        cache[path] = h.hexdigest()
    return cache[path]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="КГ_БП без ТМС")
    args = ap.parse_args()

    legend = legend_codes()
    by_date = defaultdict(list)
    by_daymonth = defaultdict(list)
    for code, hits in legend.items():
        d = code.split("_")[0]
        by_date[d].append(code)
        by_daymonth[d[:4]].append(code)

    recs = scan()
    target = [r for r in recs if r["group"] == args.folder]
    others = [r for r in recs if r["group"] != args.folder]
    if not target:
        print(f"Папка «{args.folder}» не найдена или пуста.")
        return

    other_by_date = defaultdict(set)
    other_by_size = defaultdict(list)
    for r in others:
        other_by_date[r["date"]].add((r["group"], r["stage"], r["key"]))
        if r["size"]:
            other_by_size[r["size"]].append(r)

    sessions = defaultdict(list)
    for r in target:
        sessions[r["key"]].append(r)

    rows = []
    print(f"=== {args.folder}: сессий {len(sessions)}, записей {len(target)}\n")
    for i, (key, rs) in enumerate(sorted(sessions.items()), 1):
        date = key.split("_")[0]
        exact = legend.get(key, [])
        same_day = [c for c in by_date.get(date, []) if c != key]
        typo = [c for c in by_daymonth.get(date[:4], [])
                if c.split("_")[0] != date and c.endswith("_" + key.split("_")[1])]
        in_other = sorted(other_by_date.get(date, set()))
        copies = []
        for r in rs:
            for o in other_by_size.get(r["size"], []):
                if sha(r["eeg"]) == sha(o["eeg"]):
                    copies.append(f"{r['stem']} = {o['group']}/{o['stage']}/{o['stem']}")

        def fmt(codes):
            return "; ".join(f"{c} -> " + ", ".join(
                f"{s} №{n} [{st}]" for s, n, st in legend[c]) for c in codes)

        verdict = ("КОПИЯ ФАЙЛА" if copies else
                   "В ЛЕГЕНДЕ" if exact else
                   "ДАТА ЕСТЬ В ЛЕГЕНДЕ" if same_day else
                   "ВОЗМОЖНА ОПЕЧАТКА ГОДА" if typo else
                   "ДАТА ЕСТЬ В ДРУГОЙ ПАПКЕ" if in_other else
                   "НЕ НАЙДЕНО")
        print(f"[{i:02d}] {key}  ({len(rs)} зап.)  -> {verdict}")
        if exact:
            print(f"     легенда, точно: {fmt([key])}")
        if same_day:
            print(f"     легенда, тот же день: {fmt(same_day)}")
        if typo:
            print(f"     легенда, другой год: {fmt(typo)}")
        for g, st, k in in_other:
            print(f"     та же дата в папке: {g} / {st} / {k}")
        for c in copies:
            print(f"     побайтовая копия: {c}")
        rows.append(dict(n=i, session_key=key, n_rec=len(rs), verdict=verdict,
                         legend_exact=fmt([key]) if exact else "",
                         legend_same_day=fmt(same_day),
                         legend_other_year=fmt(typo),
                         other_folders="; ".join(f"{g}/{st}/{k}" for g, st, k in in_other),
                         byte_copies="; ".join(copies)))

    print("\n=== Итог")
    for v in sorted({r["verdict"] for r in rows}):
        print(f"  {v}: {sum(r['verdict'] == v for r in rows)}")

    TAB.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"\W+", "_", args.folder)   # вне f-строки: Python 3.11
    out = TAB / f"check_{slug}.csv"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    print(f"\n  записано: {out}  (содержит даты — только для рабочей папки)")


if __name__ == "__main__":
    main()
