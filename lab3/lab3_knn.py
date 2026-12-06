"""Лабораторная работа № 3: генерация данных и классификация филиалов методом k-NN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MONTHS = [f"v{i:02d}" for i in range(1, 13)]
CLASSES = ["отвратительные", "плохие", "средние", "хорошие"]
CLASS_COLORS = {
    "отвратительные": "#9b2226",
    "плохие": "#ee9b00",
    "средние": "#0a9396",
    "хорошие": "#386641",
}
CLASS_INTERVALS = [(0.0, 25.0), (25.0, 50.0), (50.0, 75.0), (75.0, 100.0)]


def classify_rating(rating: float) -> str:
    """Назначает класс по интервалам с включённой правой границей."""
    if rating <= 25:
        return CLASSES[0]
    if rating <= 50:
        return CLASSES[1]
    if rating <= 75:
        return CLASSES[2]
    if rating <= 100:
        return CLASSES[3]
    raise ValueError(f"Рейтинг {rating:.4f} превышает допустимое значение 100")


def make_branch_profile(rng: np.random.Generator, target_rating: float) -> np.ndarray:
    """Создаёт положительный годовой ряд с заданным рейтингом внутри класса.

    К ряду добавляются тренд, сезонность и случайные колебания. Средний уровень
    подбирается из формулы рейтинга, поэтому итоговая выборка сбалансирована.
    """
    scale = target_rating * 5.0
    months = np.arange(12)
    trend_total = rng.uniform(-0.045, 0.045) * scale
    trend = trend_total * np.linspace(-0.5, 0.5, 12)
    seasonal_amplitude = rng.uniform(0.012, 0.035) * scale
    seasonal_phase = rng.uniform(0, 2 * np.pi)
    seasonal = seasonal_amplitude * np.sin(2 * np.pi * months / 12 + seasonal_phase)
    noise = rng.normal(0, rng.uniform(0.003, 0.009) * scale, size=12)

    deviations = trend + seasonal + noise
    deviations -= deviations.mean()
    stability = float(np.abs(np.diff(deviations)).mean())
    annual_trend = float(deviations[-1] - deviations[0])
    average_revenue = (target_rating - 0.4 * stability - 0.4 * annual_trend) / 0.2
    values = np.round(average_revenue + deviations, 4)
    if np.any(values <= 0):
        raise RuntimeError("Генератор получил неположительную месячную выручку")
    return values


def generate_dataset(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rating_ranges = [(2.0, 23.0), (27.0, 48.0), (52.0, 73.0), (77.0, 98.0)]
    records: list[dict[str, object]] = []

    for low, high in rating_ranges:
        for _ in range(125):
            target = float(rng.uniform(low, high))
            values = make_branch_profile(rng, target)
            record: dict[str, object] = {"name": "", **dict(zip(MONTHS, values))}
            records.append(record)

    rng.shuffle(records)
    for index, record in enumerate(records, start=1):
        record["name"] = f"Филиал_{index:03d}"

    frame = pd.DataFrame(records)
    calculate_indicators(frame)
    frame["class"] = frame["R"].map(classify_rating)
    return frame


def calculate_indicators(frame: pd.DataFrame) -> None:
    values = frame[MONTHS].to_numpy(dtype=float)
    frame["V"] = values.mean(axis=1)
    frame["S"] = np.abs(np.diff(values, axis=1)).mean(axis=1)
    frame["T"] = values[:, -1] - values[:, 0]
    frame["R"] = 0.2 * frame["V"] + 0.4 * frame["S"] + 0.4 * frame["T"]


def save_input_file(frame: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        " ".join([str(row["name"]), *(f"{float(row[m]):.4f}" for m in MONTHS)])
        for _, row in frame.iterrows()
    ]
    (DATA_DIR / "revenue_500.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_tables(frame: pd.DataFrame) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ordered = frame.sort_values("R", ascending=False).reset_index(drop=True)
    ordered[["name", *MONTHS, "V", "S", "T", "R"]].to_csv(
        RESULTS_DIR / "full_summary.csv", index=False, encoding="utf-8-sig", float_format="%.4f"
    )
    ordered[["name", "V", "S", "T", "R"]].to_csv(
        RESULTS_DIR / "indicators.csv", index=False, encoding="utf-8-sig", float_format="%.4f"
    )
    ordered[["name", "R"]].to_csv(
        RESULTS_DIR / "rating_table.csv", index=False, encoding="utf-8-sig", float_format="%.4f"
    )


def make_figures(frame: pd.DataFrame, accuracy: float, detail: dict[str, object]) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})

    # 1. Распределение рейтинга с порогами классов.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    band_colors = ["#f4cccc", "#fce5cd", "#fff2cc", "#d9ead3"]
    for (left, right), color in zip(CLASS_INTERVALS, band_colors):
        ax.axvspan(left, right, color=color, alpha=0.55, zorder=0)
    ax.hist(frame["R"], bins=np.arange(0, 101, 2), color="#386cb0", edgecolor="white", alpha=0.9)
    y_top = ax.get_ylim()[1]
    for (left, right), label in zip(CLASS_INTERVALS, CLASSES):
        ax.text((left + right) / 2, y_top * 0.99, label.capitalize(),
                ha="center", va="top", fontsize=8, color="#444444")
    for boundary in (25, 50, 75, 100):
        ax.axvline(boundary, color="#333333", linestyle="--", linewidth=1)
    ax.set(xlim=(0, 100), xlabel="Рейтинг R", ylabel="Количество филиалов",
           title="Распределение рейтинга филиалов")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_rating_distribution.png", dpi=180)
    plt.close(fig)

    # 2. Средняя месячная выручка и стандартное отклонение внутри каждого класса.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(1, 13)
    for label in CLASSES:
        group = frame.loc[frame["class"] == label, MONTHS]
        mean = group.mean().to_numpy()
        std = group.std().to_numpy()
        color = CLASS_COLORS[label]
        ax.plot(x, mean, marker="o", linewidth=2, color=color, label=label.capitalize())
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13)
    ax.set(xticks=x, xlabel="Месяц", ylabel="Выручка",
           title="Средний профиль выручки по классам (полоса: ±1 стандартное отклонение)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_monthly_profiles.png", dpi=180)
    plt.close(fig)

    # 3. Матрица ошибок на тестовой выборке.
    cm = np.asarray(detail["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=np.arange(4), yticks=np.arange(4),
           xticklabels=[label.capitalize() for label in CLASSES],
           yticklabels=[label.capitalize() for label in CLASSES],
           xlabel="Предсказанный класс", ylabel="Фактический класс",
           title=f"Матрица ошибок k-NN (Accuracy = {accuracy:.3f})")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2 if cm.size and cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black", fontsize=12)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Число филиалов")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_confusion_matrix.png", dpi=180)
    plt.close(fig)

    # 4. Расстояния от выбранного тестового филиала до пяти соседей.
    neighbors = detail["neighbors"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = [f"{item['name']} — {item['class']}" for item in neighbors]
    distances = [float(item["distance"]) for item in neighbors]
    colors = [CLASS_COLORS[item["class"]] for item in neighbors]
    y = np.arange(len(neighbors))
    ax.barh(y, distances, color=colors, alpha=0.9)
    ax.set(yticks=y, yticklabels=labels, xlabel="Евклидово расстояние",
           title=f"Пять ближайших соседей для {detail['test_name']}")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_nearest_neighbors.png", dpi=180)
    plt.close(fig)


def write_report_materials(frame: pd.DataFrame, metrics: dict[str, object], detail: dict[str, object]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best = frame.loc[frame["R"].idxmax()]
    worst = frame.loc[frame["R"].idxmin()]
    classes_count = frame["class"].value_counts().reindex(CLASSES, fill_value=0)
    neighbor_lines = "\n".join(
        f"| {item['rank']} | {item['name']} | {item['distance']:.4f} | {item['class']} |"
        for item in detail["neighbors"]
    )
    profile_values = ", ".join(f"{value:.4f}" for value in detail["monthly_revenue"])
    votes = detail["votes"]
    content = f"""# Материалы для отчёта — лабораторная работа № 3

## Постановка задачи

Сгенерированы данные о месячной выручке 500 филиалов (12 месяцев; выручка указана в условных единицах), рассчитаны показатели V, S, T и рейтинг R. Для получения сбалансированной выборки целевые рейтинги выбраны внутри четырёх интервалов, а месячные ряды построены с трендом, сезонностью и небольшим шумом; средний уровень ряда подобран по формуле R. По рейтингу сформированы четыре класса. Для классификации выполнено стратифицированное разбиение 80/20 и обучен k-NN с k = 5 и евклидовой метрикой.

## Формулы

- V = (v01 + … + v12) / 12 — средняя месячная выручка.
- S = (|v02 − v01| + … + |v12 − v11|) / 11 — средний модуль помесячного изменения.
- T = v12 − v01 — изменение выручки за год.
- R = 0,2 · V + 0,4 · S + 0,4 · T.

Для границ действует включение правой границы: R ≤ 25 — «отвратительные»; 25 < R ≤ 50 — «плохие»; 50 < R ≤ 75 — «средние»; 75 < R ≤ 100 — «хорошие».

## Результаты

- Объём данных: {len(frame)} филиалов; обучающая выборка: {metrics['train_size']}; тестовая: {metrics['test_size']}.
- Количество по классам: {', '.join(f'{name} — {int(count)}' for name, count in classes_count.items())}.
- Accuracy: **{metrics['accuracy']:.4f}**.
- Лучший филиал: {best['name']}, R = {best['R']:.4f}.
- Худший филиал: {worst['name']}, R = {worst['R']:.4f}.

## Подробный разбор прогноза

Тестовый объект: **{detail['test_name']}**. Фактический класс: **{detail['true_class']}**; предсказанный класс: **{detail['predicted_class']}**.

Месячная выручка v01–v12: {profile_values}.

| № | Сосед | Расстояние | Класс соседа |
|---:|---|---:|---|
{neighbor_lines}

Голосование соседей: {', '.join(f'{name} — {count}' for name, count in votes.items())}. Итоговый класс выбирается большинством голосов.

## Файлы для отчёта

- `../data/revenue_500.txt` — исходный текстовый набор, значения разделены пробелами.
- `full_summary.csv`, `indicators.csv`, `rating_table.csv` — три таблицы, отсортированные по убыванию R.
- `classification_report.csv`, `confusion_matrix.csv`, `predictions.csv`, `nearest_neighbors.csv` — оценка и детали модели.
- `../figures/01_rating_distribution.png` — распределение рейтингов и пороги классов.
- `../figures/02_monthly_profiles.png` — профили выручки по классам.
- `../figures/03_confusion_matrix.png` — матрица ошибок.
- `../figures/04_nearest_neighbors.png` — расстояния до пяти ближайших соседей выбранного объекта.
"""
    (RESULTS_DIR / "report_materials.md").write_text(content, encoding="utf-8")


def run(seed: int) -> None:
    frame = generate_dataset(seed)
    class_counts = frame["class"].value_counts().reindex(CLASSES, fill_value=0)
    if len(frame) != 500 or not (class_counts == 125).all() or frame["R"].max() > 100:
        raise RuntimeError("Сгенерированные данные не удовлетворяют условиям лабораторной работы")

    save_input_file(frame)
    save_tables(frame)

    features = frame[MONTHS].to_numpy(dtype=float)
    target = frame["class"].to_numpy()
    indices = np.arange(len(frame))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=seed, stratify=target
    )
    model = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
    model.fit(features[train_idx], target[train_idx])
    predicted = model.predict(features[test_idx])
    actual = target[test_idx]
    accuracy = float(accuracy_score(actual, predicted))
    cm = confusion_matrix(actual, predicted, labels=CLASSES)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(classification_report(actual, predicted, labels=CLASSES,
                                       output_dict=True, zero_division=0)).T.to_csv(
        RESULTS_DIR / "classification_report.csv", encoding="utf-8-sig", float_format="%.4f"
    )
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).rename_axis("Фактический класс").to_csv(
        RESULTS_DIR / "confusion_matrix.csv", encoding="utf-8-sig"
    )

    pred_frame = frame.iloc[test_idx][["name", "R", "class"]].copy()
    pred_frame = pred_frame.rename(columns={"class": "actual_class"})
    pred_frame["predicted_class"] = predicted
    pred_frame["correct"] = pred_frame["actual_class"] == pred_frame["predicted_class"]
    pred_frame.to_csv(RESULTS_DIR / "predictions.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    detail_position = 0
    detail_index = int(test_idx[detail_position])
    distances, neighbor_positions = model.kneighbors(features[[detail_index]], n_neighbors=5)
    neighbor_indices = train_idx[neighbor_positions[0]]
    neighbors = []
    for rank, (neighbor_index, distance) in enumerate(zip(neighbor_indices, distances[0]), start=1):
        neighbors.append({
            "rank": rank,
            "name": str(frame.iloc[neighbor_index]["name"]),
            "distance": float(distance),
            "class": str(target[neighbor_index]),
        })
    neighbor_frame = pd.DataFrame(neighbors)
    neighbor_frame.to_csv(RESULTS_DIR / "nearest_neighbors.csv", index=False,
                          encoding="utf-8-sig", float_format="%.4f")
    neighbor_labels = [item["class"] for item in neighbors]
    votes = {label: neighbor_labels.count(label) for label in CLASSES if label in neighbor_labels}
    detail = {
        "test_name": str(frame.iloc[detail_index]["name"]),
        "true_class": str(frame.iloc[detail_index]["class"]),
        "predicted_class": str(model.predict(features[[detail_index]])[0]),
        "monthly_revenue": [float(frame.iloc[detail_index][month]) for month in MONTHS],
        "neighbors": neighbors,
        "votes": votes,
        "confusion_matrix": cm.tolist(),
    }

    metrics = {
        "seed": seed,
        "dataset_size": len(frame),
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "class_counts": {label: int(class_counts[label]) for label in CLASSES},
        "model": "KNeighborsClassifier",
        "n_neighbors": 5,
        "metric": "euclidean",
        "accuracy": accuracy,
        "best_branch": str(frame.loc[frame["R"].idxmax(), "name"]),
        "best_rating": float(frame["R"].max()),
        "worst_branch": str(frame.loc[frame["R"].idxmin(), "name"]),
        "worst_rating": float(frame["R"].min()),
    }
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "neighbor_explanation.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    make_figures(frame, accuracy, detail)
    write_report_materials(frame, metrics, detail)

    print(f"Done: generated {len(frame)} branches; accuracy = {accuracy:.4f}.")
    print("Class counts in required order: " + " / ".join(str(int(count)) for count in class_counts))
    print("Results: results/ | Figures: figures/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Лабораторная работа № 3: классификация k-NN")
    parser.add_argument("--seed", type=int, default=42, help="seed генератора и разбиения (по умолчанию: 42)")
    args = parser.parse_args()
    run(args.seed)


if __name__ == "__main__":
    main()
