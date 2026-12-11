# Статья 1, редакция 2 (v3): один запуск всех новых проверок.
# Запускать из папки со скриптами конвейера (там же 33_d_erp.py, 42_d_gfp_tanova.py,
# 02_source_erp.py), предварительно скопировав туда 43_d_microstates.py,
# 48_d_link_clinical.py, 49_d_checks_v3.py, 50_d_eloreta.py и этот файл.
#
#   cd <папка со скриптами>
#   C:\hnn\.venv\Scripts\Activate.ps1
#   .\run_v3.ps1 *> run_v3_log.txt
#
# Время: 49 — около 1–2 ч (основное — проход по эпохам и 20 повторов),
#        43 — 5–15 мин, 50 — 20–40 мин, 48 — секунды.

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$ROOT = "C:\Users\Alexander\Desktop\Осмотры\HNN_EEG"
$TAB  = "$ROOT\results_full\tab"
$CLIN = "$ROOT\Клиника"          # <-- папка с клиническими xlsx; поправить при необходимости

# 0. Резервная копия таблицы статистики: новые строки пишутся с префиксом [v3],
#    старые не трогаются, но копия не помешает.
Copy-Item "$TAB\erp_stats.csv" "$TAB\erp_stats_before_v3.csv" -Force

# 1. Пункт 1.7: клиника -> коды участников -> таблица 1 (локально, без фамилий)
python 48_d_link_clinical.py `
  --legend    "$CLIN\Легенда.xlsx" `
  --pd-course "$CLIN\ЭГ_БП n-back_v2 MoCA_UPDRS_HADS.xlsx" `
  --pd-single "$CLIN\БП_без курса ТМС_МоСА_UPDS_HADS.xlsx" `
  --hc        "$CLIN\Здоровые КГ_ТМС_n-back_MoCA_HADS.xlsx" `
  --sessions  "$TAB\sessions.csv" `
  --beh       "$TAB\behavior_participant.csv" `
  --erp       "$TAB\erp_cells.csv" `
  --out       "$ROOT\results_full\clinical_v3"

# 2. Пункты 2.1–2.4, 2.7–2.9: проверки
python 49_d_checks_v3.py --perm 2000 --reps 20 --n-target 20 --n-nontarget 60

# 3. Пункт 2.5: микросостояния (k по критерию CV; если выберется 3 — повторить с --k 5..7)
python 43_d_microstates.py --kmax 10 --restarts 50
python 43_d_microstates.py --kmax 10 --restarts 50 --lang en

# 4. Пункт 2.6: разведочная eLORETA на шаблоне fsaverage.
#    При первом запуске MNE скачает шаблон (~200 МБ, нужен интернет) в
#    ~\mne_data\MNE-fsaverage-data. Прямая модель считается один раз (~5–10 мин)
#    и сохраняется в deriv\eloreta.
python 50_d_eloreta.py --perm 1000
python 50_d_eloreta.py --perm 1000 --lang en

Write-Host "Готово. Прислать: run_v3_log.txt, tab\checks_v3.csv, tab\microstates_v3.csv,"
Write-Host "tab\erp_stats.csv, tab\eloreta_v3.csv, fig_v2\S_checks_v3.png, fig_v2\S_microstates_*.png, fig_v2\S_eloreta_v3.png,"
Write-Host "clinical_v3\table1_clinical.md и clinical_v3\link_report.txt"
