"""
Лабораторная работа № 2.
Сравнение последовательного и генетического поиска максимума.

Запуск:
    python lab2_reworked.py --no-show
    python lab2_reworked.py --sizes 100 1000 10000 --trials 50

Зависимость для графиков:
    python -m pip install matplotlib
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns
from math import sqrt
from typing import Optional


# ---------------------------------------------------------------------
# 1. Параметры эксперимента
# ---------------------------------------------------------------------

DEFAULT_SIZES = [
    100, 200, 300, 500, 700, 1_000, 2_000, 3_000,
    5_000, 7_000, 10_000, 20_000, 30_000, 50_000, 100_000, 1_000_000
]


@dataclass(frozen=True)
class GAConfig:
    """Настройки генетического алгоритма."""

    population_size: int = 50
    max_generations: int = 100
    tournament_size: int = 3
    mutation_rate: float = 0.20
    max_mutation_rate: float = 0.50
    patience: int = 20
    min_improvement: float = 0.001


@dataclass
class SearchResult:
    """Результат одного запуска генетического алгоритма."""

    index: int
    generations: int
    fitness_evaluations: int
    final_mutation_rate: float


# ---------------------------------------------------------------------
# 2. Алгоритм точного последовательного поиска
# ---------------------------------------------------------------------

def linear_search(values: list[int]) -> tuple[int, int]:
    """
    Находит индекс максимума полным перебором.

    Возвращает:
        индекс максимума;
        количество сравнений элементов.
    """
    if not values:
        raise ValueError("Массив не должен быть пустым.")

    best_index = 0
    comparisons = 0

    for current_index in range(1, len(values)):
        comparisons += 1
        if values[current_index] > values[best_index]:
            best_index = current_index

    return best_index, comparisons


# ---------------------------------------------------------------------
# 3. Вспомогательные функции генетического алгоритма
# ---------------------------------------------------------------------

def evaluate_population(
    population: list[int],
    values: list[int]
) -> list[int]:
    """Вычисляет приспособленность каждой особи."""
    return [values[index] for index in population]


def create_initial_population(
    array_size: int,
    population_size: int,
    rng: random.Random
) -> list[int]:
    """
    Создаёт начальную популяцию.

    Если элементов массива достаточно, индексы в начальной
    популяции не повторяются. Для маленького массива повторы
    допускаются, чтобы сохранить заданный размер популяции.
    """
    if array_size >= population_size:
        return rng.sample(range(array_size), population_size)

    return [rng.randrange(array_size) for _ in range(population_size)]


def tournament_selection(
    population: list[int],
    fitness: list[int],
    tournament_size: int,
    rng: random.Random
) -> int:
    """Выбирает родителя с помощью турнирного отбора."""
    candidates = [
        rng.randrange(len(population))
        for _ in range(tournament_size)
    ]
    winner_position = max(candidates, key=lambda pos: fitness[pos])
    return population[winner_position]


def crossover(parent_a: int, parent_b: int, bit_count: int, rng: random.Random) -> int:
    """
    Одноточечное скрещивание двоичных представлений индексов.
    Старшие биты берутся у первого родителя, младшие — у второго.
    """
    if bit_count <= 1:
        return parent_a

    split_position = rng.randrange(1, bit_count)
    low_bits_mask = (1 << split_position) - 1

    child = (parent_a & ~low_bits_mask) | (parent_b & low_bits_mask)
    return child


def adapt_mutation_rate(
    base_rate: float,
    maximum_rate: float,
    stagnant_generations: int,
    patience: int
) -> float:
    """
    Постепенно повышает вероятность мутации при отсутствии улучшений.

    При достижении половины patience вероятность начинает расти.
    Максимальное значение ограничено maximum_rate.
    """
    if patience <= 0:
        return base_rate

    progress = min(1.0, stagnant_generations / patience)
    growth = max(0.0, (progress - 0.5) * 2.0)
    return min(maximum_rate, base_rate + growth * (maximum_rate - base_rate))


# ---------------------------------------------------------------------
# 4. Генетический поиск
# ---------------------------------------------------------------------

def genetic_search(
    values: list[int],
    rng: random.Random,
    config: GAConfig
) -> SearchResult:
    """
    Ищет максимум генетическим алгоритмом.

    Используются:
        - случайная начальная популяция;
        - турнирная селекция;
        - одноточечный кроссовер;
        - адаптивная мутация;
        - элитизм;
        - досрочная остановка.
    """
    if not values:
        raise ValueError("Массив не должен быть пустым.")

    if config.population_size < 2:
        raise ValueError("Размер популяции должен быть не меньше 2.")
    if config.max_generations < 0:
        raise ValueError("Количество поколений не может быть отрицательным.")
    if config.tournament_size < 1:
        raise ValueError("Размер турнира должен быть положительным.")
    if not 0 <= config.mutation_rate <= config.max_mutation_rate <= 1:
        raise ValueError("Некорректные значения вероятности мутации.")
    if config.patience < 0 or config.min_improvement < 0:
        raise ValueError("Параметры досрочной остановки не могут быть отрицательными.")

    size = len(values)
    bit_count = max(1, (size - 1).bit_length())

    population = create_initial_population(
        size, config.population_size, rng
    )
    fitness = evaluate_population(population, values)
    evaluations = len(population)

    best_position = max(range(len(population)), key=lambda pos: fitness[pos])
    best_index = population[best_position]

    reference_best = values[best_index]
    stagnant = 0
    completed_generations = 0
    current_mutation_rate = config.mutation_rate

    for generation in range(1, config.max_generations + 1):
        new_population = [best_index]

        while len(new_population) < config.population_size:
            parent_a = tournament_selection(
                population, fitness, config.tournament_size, rng
            )
            parent_b = tournament_selection(
                population, fitness, config.tournament_size, rng
            )

            child = crossover(parent_a, parent_b, bit_count, rng)

            # Защита от выхода за границы массива.
            if child >= size:
                child = parent_a

            # Мутация создаёт новый случайный допустимый индекс.
            if rng.random() < current_mutation_rate:
                child = rng.randrange(size)

            new_population.append(child)

        population = new_population
        fitness = evaluate_population(population, values)
        evaluations += len(population)

        best_position = max(range(len(population)), key=lambda pos: fitness[pos])
        best_index = population[best_position]
        completed_generations = generation

        improvement = values[best_index] - reference_best
        threshold = config.min_improvement * max(1, abs(reference_best))

        if improvement > threshold:
            reference_best = values[best_index]
            stagnant = 0
        else:
            stagnant += 1

        current_mutation_rate = adapt_mutation_rate(
            config.mutation_rate,
            config.max_mutation_rate,
            stagnant,
            config.patience
        )

        if config.patience > 0 and stagnant >= config.patience:
            break

    return SearchResult(
        index=best_index,
        generations=completed_generations,
        fitness_evaluations=evaluations,
        final_mutation_rate=current_mutation_rate
    )


# ---------------------------------------------------------------------
# 5. Расчёт метрик и проведение экспериментов
# ---------------------------------------------------------------------

def relative_error_percent(exact: int, approximate: int) -> Optional[float]:
    """Относительное отклонение найденного значения от точного максимума."""
    if exact == 0:
        return None
    return abs(exact - approximate) / abs(exact) * 100.0


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """95%-й доверительный интервал Уилсона для доли успешных запусков."""
    if trials <= 0:
        return 0.0, 0.0

    z = 1.96
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = (
        z * sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def run_benchmark(
    sizes: list[int],
    trials: int,
    config: GAConfig,
    seed: int
) -> list[dict]:
    """Проводит серию сравнений двух алгоритмов."""
    data_rng = random.Random(seed)
    report = []

    print(
        f"{'N':>9} {'Linear, ms':>12} {'GA, ms':>12} "
        f"{'Exact, %':>10} {'Error, %':>11} {'GA eval.':>11} {'GA gen.':>9}"
    )
    print("-" * 83)

    for size in sizes:
        linear_times = []
        genetic_times = []
        comparison_counts = []
        evaluation_counts = []
        generation_counts = []
        errors = []
        successes = 0

        for trial in range(trials):
            data = list(range(size))
            data_rng.shuffle(data)

            # Отдельный генератор для каждого запуска ГА.
            ga_rng = random.Random(seed + size * 100_003 + trial)

            # Чередуем порядок методов, уменьшая влияние порядка запуска.
            methods = ("linear", "genetic") if trial % 2 == 0 else ("genetic", "linear")

            exact_index = None
            ga_result = None

            for method in methods:
                start = perf_counter_ns()

                if method == "linear":
                    exact_index, comparisons = linear_search(data)
                    elapsed = (perf_counter_ns() - start) / 1_000_000
                    linear_times.append(elapsed)
                    comparison_counts.append(comparisons)
                else:
                    ga_result = genetic_search(data, ga_rng, config)
                    elapsed = (perf_counter_ns() - start) / 1_000_000
                    genetic_times.append(elapsed)
                    evaluation_counts.append(ga_result.fitness_evaluations)
                    generation_counts.append(ga_result.generations)

            exact_value = data[exact_index]
            approximate_value = data[ga_result.index]

            if approximate_value == exact_value:
                successes += 1

            error = relative_error_percent(exact_value, approximate_value)
            if error is not None:
                errors.append(error)

        mean_linear = mean(linear_times)
        mean_genetic = mean(genetic_times)
        success_rate = successes / trials * 100
        mean_error = mean(errors) if errors else 0.0
        low_ci, high_ci = wilson_interval(successes, trials)

        row = {
            "size": size,
            "linear_ms": mean_linear,
            "genetic_ms": mean_genetic,
            "linear_sd_ms": stdev(linear_times) if trials > 1 else 0.0,
            "genetic_sd_ms": stdev(genetic_times) if trials > 1 else 0.0,
            "comparisons_mean": mean(comparison_counts),
            "evaluations_mean": mean(evaluation_counts),
            "generations_mean": mean(generation_counts),
            "successes": successes,
            "success_rate_pct": success_rate,
            "success_ci_low_pct": low_ci * 100,
            "success_ci_high_pct": high_ci * 100,
            "mean_error_pct": mean_error,
            "max_error_pct": max(errors) if errors else 0.0,
        }
        report.append(row)

        print(
            f"{size:9d} {mean_linear:12.4f} {mean_genetic:12.4f} "
            f"{success_rate:10.1f} {mean_error:11.4f} "
            f"{mean(evaluation_counts):11.1f} {mean(generation_counts):9.1f}"
        )

    return report


# ---------------------------------------------------------------------
# 6. Сохранение результатов
# ---------------------------------------------------------------------

def save_results_csv(rows: list[dict], destination: Path) -> None:
    """Сохраняет сводную таблицу эксперимента в CSV."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    with destination.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nТаблица результатов сохранена: {destination.resolve()}")


# ---------------------------------------------------------------------
# 7. Построение графиков
# ---------------------------------------------------------------------

def create_plots(
    rows: list[dict],
    output_dir: Path,
    show: bool
) -> None:
    """Строит графики времени, точности, поколений и отклонения."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit(
            "Для построения графиков установите matplotlib: "
            "python -m pip install matplotlib"
        ) from error

    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = [row["size"] for row in rows]

    def finish(fig, filename: str) -> None:
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=200)
        print(f"График сохранён: {(output_dir / filename).resolve()}")

    # График 1. Время выполнения.
    fig, ax = plt.subplots(figsize=(10, 6))
    for key, deviation_key, label in (
        ("linear_ms", "linear_sd_ms", "Последовательный поиск"),
        ("genetic_ms", "genetic_sd_ms", "Генетический алгоритм"),
    ):
        values = [row[key] for row in rows]
        deviations = [row[deviation_key] for row in rows]
        ax.plot(sizes, values, marker="o", label=label)
        ax.fill_between(
            sizes,
            [max(value - deviation, 1e-9) for value, deviation in zip(values, deviations)],
            [value + deviation for value, deviation in zip(values, deviations)],
            alpha=0.15
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Сравнение времени выполнения")
    ax.set_xlabel("Размер массива N")
    ax.set_ylabel("Среднее время, мс")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    finish(fig, "time_comparison.png")

    # График 2. Доля точных ответов.
    fig, ax = plt.subplots(figsize=(10, 6))
    accuracy = [row["success_rate_pct"] for row in rows]
    low = [row["success_ci_low_pct"] for row in rows]
    high = [row["success_ci_high_pct"] for row in rows]

    ax.plot(sizes, accuracy, marker="o", label="Точные ответы ГА")
    ax.fill_between(sizes, low, high, alpha=0.2, label="95% интервал Уилсона")
    ax.axhline(100, linestyle="--", label="Последовательный поиск")
    ax.set_xscale("log")
    ax.set_ylim(-3, 105)
    ax.set_title("Точность генетического алгоритма")
    ax.set_xlabel("Размер массива N")
    ax.set_ylabel("Точные ответы, %")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    finish(fig, "accuracy_comparison.png")

    # График 3. Количество поколений.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        sizes,
        [row["generations_mean"] for row in rows],
        marker="o",
        label="Среднее число поколений"
    )
    ax.set_xscale("log")
    ax.set_title("Количество поколений генетического алгоритма")
    ax.set_xlabel("Размер массива N")
    ax.set_ylabel("Поколения")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    finish(fig, "generations_comparison.png")

    # График 4. Отклонение.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        sizes,
        [row["mean_error_pct"] for row in rows],
        marker="o",
        label="Среднее отклонение"
    )
    ax.plot(
        sizes,
        [row["max_error_pct"] for row in rows],
        marker="s",
        label="Максимальное отклонение"
    )
    ax.set_xscale("log")
    ax.set_title("Отклонение результата ГА от точного максимума")
    ax.set_xlabel("Размер массива N")
    ax.set_ylabel("Отклонение, %")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    finish(fig, "deviation_comparison.png")

    if show:
        plt.show()

    plt.close("all")


# ---------------------------------------------------------------------
# 8. Демонстрационный пример
# ---------------------------------------------------------------------

def show_example(config: GAConfig, seed: int) -> None:
    """Показывает работу алгоритмов на небольшом массиве."""
    example = [12, -5, 37, 8, 24, 3, 19, 41, 6, 15]

    exact_index, comparisons = linear_search(example)
    ga_result = genetic_search(example, random.Random(seed), config)

    print("\nДЕМОНСТРАЦИОННЫЙ ПРИМЕР")
    print("Массив:", example)
    print(
        f"Последовательный поиск: A[{exact_index}] = "
        f"{example[exact_index]} (сравнений: {comparisons})"
    )
    print(
        f"Генетический алгоритм: A[{ga_result.index}] = "
        f"{example[ga_result.index]}"
    )
    print(
        "Отклонение ГА:",
        f"{relative_error_percent(example[exact_index], example[ga_result.index]):.4f}%"
    )
    print(
        f"Поколений: {ga_result.generations}; "
        f"оценок приспособленности: {ga_result.fitness_evaluations}"
    )


# ---------------------------------------------------------------------
# 9. Проверка параметров и запуск программы
# ---------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--population", type=int, default=50)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--tournament", type=int, default=3)
    parser.add_argument("--mutation", type=float, default=0.20)
    parser.add_argument("--max-mutation", type=float, default=0.50)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-improvement", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("lab2_reworked_results"))
    parser.add_argument("--no-show", action="store_true")

    args = parser.parse_args()

    if any(size < 1 for size in args.sizes):
        parser.error("Размеры массивов должны быть положительными.")
    if args.trials < 1:
        parser.error("Количество запусков должно быть положительным.")
    if args.population < 2 or args.generations < 0:
        parser.error("Некорректный размер популяции или число поколений.")
    if args.tournament < 1:
        parser.error("Размер турнира должен быть положительным.")
    if not 0 <= args.mutation <= args.max_mutation <= 1:
        parser.error("Вероятности мутации должны удовлетворять 0 <= mutation <= max-mutation <= 1.")
    if args.patience < 0 or args.min_improvement < 0:
        parser.error("Параметры досрочной остановки не могут быть отрицательными.")

    return args


def main() -> None:
    args = parse_arguments()

    config = GAConfig(
        population_size=args.population,
        max_generations=args.generations,
        tournament_size=args.tournament,
        mutation_rate=args.mutation,
        max_mutation_rate=args.max_mutation,
        patience=args.patience,
        min_improvement=args.min_improvement
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("ЛАБОРАТОРНАЯ РАБОТА № 2")
    print("СРАВНЕНИЕ ПОСЛЕДОВАТЕЛЬНОГО И ГЕНЕТИЧЕСКОГО ПОИСКА")
    print("=" * 72)
    print(f"Популяция: {config.population_size}")
    print(f"Максимум поколений: {config.max_generations}")
    print(f"Турнир: {config.tournament_size}")
    print(f"Базовая мутация: {config.mutation_rate:.2f}")
    print(f"Максимальная мутация: {config.max_mutation_rate:.2f}")
    print(f"Досрочная остановка: {config.patience} поколений без улучшения")
    print(f"Начальное состояние генератора: {args.seed}")

    show_example(config, args.seed)

    print("\nЭКСПЕРИМЕНТ")
    results = run_benchmark(
        sizes=args.sizes,
        trials=args.trials,
        config=config,
        seed=args.seed
    )

    save_results_csv(results, output_dir / "benchmark_results.csv")
    create_plots(results, output_dir, show=not args.no_show)

    print("\nРабота завершена.")
    print(f"Все результаты находятся в: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
