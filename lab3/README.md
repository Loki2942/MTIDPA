# Лабораторная работа № 3 — k-NN

Проект генерирует набор выручки 500 филиалов, вычисляет рейтинги, строит три итоговые таблицы, обучает k-NN и сохраняет графики и материалы для отчёта.

## Запуск

Нужен Python 3.10 или новее. В PowerShell из этой папки выполните:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python lab3_knn.py
```

Чтобы повторить расчёт с другим случайным seed:

```powershell
python lab3_knn.py --seed 7
```

## Результаты

- `data/revenue_500.txt` — исходный текст: название филиала и 12 месячных значений, разделённых пробелами.
- `results/full_summary.csv`, `results/indicators.csv`, `results/rating_table.csv` — таблицы по убыванию R.
- `results/metrics.json`, `results/classification_report.csv`, `results/confusion_matrix.csv`, `results/predictions.csv` — качество классификации и прогнозы.
- `results/nearest_neighbors.csv`, `results/neighbor_explanation.json` — пять соседей для одного тестового филиала.
- `results/report_materials.md` — формулы, результаты и текстовая заготовка для отчёта.
- `figures/` — графики рейтингов, месячных профилей, матрицы ошибок и ближайших соседей.

Правила категорий реализованы с включением правой границы: `R ≤ 25`, `25 < R ≤ 50`, `50 < R ≤ 75`, `75 < R ≤ 100`. Используются 12 исходных месячных признаков без масштабирования, k = 5 и евклидова метрика.
