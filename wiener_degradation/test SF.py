
"""
Исследование влияния объема выборки на точность
оценивания функции надежности.

Модель: Wiener degradation model
Тренд: PowerWithCovariateTrend

Используются существующие классы:
    WienerModel
    PowerWithCovariateTrend
    DegradationDataGenerator
    ParameterEstimator

Результаты:
    1. Доверительные границы функции надежности.
    2. Зависимость ширины интервала от объема выборки.
    3. Оценка межремонтного интервала.
    4. Фактическое покрытие доверительных границ.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy.stats import norm

from wiener_degradation import (
    WienerModel,
    PowerWithCovariateTrend,
    DegradationDataGenerator,
    ParameterEstimator
)


# ============================================================
# 1. ПАРАМЕТРЫ ЭКСПЕРИМЕНТА
# ============================================================

# Истинные параметры:
# theta = [sigma, mu, gamma, beta]

X_TRUE = np.array([
    0.2,
    0.5,
    1.3,
    -0.15
], dtype=float)

Z0 = 50

# Ковариаты и доли групп
COVARIATES = [0.5, 2.5]
WEIGHTS = [0.5, 0.5]

# Объемы выборок
N_VALUES = [10, 20]

# Число повторений Монте-Карло
MC_COUNT = 100

# План наблюдений
MAX_TIME = 20
MOMENTS_COUNT = 21

# Начальное приближение ОМП
X0 = [0.1, 1.2, 1.0, -0.1]

# Уровень надежности для назначения ремонта
R_MIN = 0.95

# Уровень доверия
CONFIDENCE = 0.95

# Временная сетка для расчета надежности
T_GRID = np.linspace(0.0, MAX_TIME, 201)

# Фиксация генератора случайных чисел
SEED = 42

# Файл результатов
RESULTS_FILE = "investigation/sample_size_reliability.csv"


# ============================================================
# 2. СОЗДАНИЕ МОДЕЛИ
# ============================================================

def create_model(x):
    trend = PowerWithCovariateTrend()

    return WienerModel(
        x=np.asarray(x, dtype=float).tolist(),
        trend=trend,
        z0=Z0
    )


# ============================================================
# 3. ФОРМИРОВАНИЕ ПЛАНА НАБЛЮДЕНИЙ
# ============================================================

def make_plan(n):
    """
    Формируем одинаковый план наблюдений
    для всех реализаций Монте-Карло.

    Количество объектов распределяется
    пропорционально WEIGHTS.
    """

    count_per_group = [
        int(n * WEIGHTS[i])
        for i in range(len(WEIGHTS) - 1)
    ]

    count_per_group.append(
        n - sum(count_per_group)
    )

    times = np.linspace(
        0,
        MAX_TIME,
        MOMENTS_COUNT
    )

    times_list = []
    cov_list = []

    for i, cov in enumerate(COVARIATES):

        for _ in range(count_per_group[i]):

            times_list.append(times.tolist())
            cov_list.append(cov)

    return times_list, cov_list


# ============================================================
# 4. РАСЧЕТ ФУНКЦИИ НАДЕЖНОСТИ
# ============================================================

def calculate_reliability(model, x, t_grid):
    """
    Функция надежности:

    R(t, c) = P(Z(t) <= z0)

    Для винеровского процесса:

    R(t,c) = Phi(
        (z0 - mu*rho(t,c)) /
        (sigma*sqrt(rho(t,c)))
    )

    Рассчитывается средневзвешенная надежность
    по группам ковариат.
    """

    sigma, mu, gamma, beta = x

    model.set_params(
        np.asarray(x, dtype=float).tolist()
    )

    reliability = np.zeros(len(t_grid))

    for cov, weight in zip(COVARIATES, WEIGHTS):

        rho = np.array([
            model.f_ro(t, cov)
            for t in t_grid
        ], dtype=float)

        r = np.ones(len(t_grid))

        mask = rho > 1e-12

        arg = (
            Z0 - mu * rho[mask]
        ) / (
            sigma * np.sqrt(rho[mask])
        )

        r[mask] = norm.cdf(arg)

        reliability += weight * r

    return reliability


# ============================================================
# 5. ОДНА РЕАЛИЗАЦИЯ МОНТЕ-КАРЛО
# ============================================================

def run_one_replication(
    model,
    generator,
    estimator,
    n,
    times_list,
    cov_list
):

    # Генерация выборки
    sample = generator.generate_power_with_covariate(
        M=n,
        x=X_TRUE.tolist(),
        z0=Z0,
        covariate=cov_list,
        time=times_list
    )

    # Оценивание параметров методом ОМП
    estimated = estimator.estimate(
        X0.copy(),
        sample
    )

    estimated = np.asarray(
        estimated,
        dtype=float
    )

    # Проверка результата
    if (
        estimated.shape != X_TRUE.shape
        or not np.all(np.isfinite(estimated))
        or estimated[0] <= 0
        or estimated[2] <= 0
    ):
        raise ValueError("Некорректная оценка параметров")

    # Рассчитываем функцию надежности
    reliability = calculate_reliability(
        model,
        estimated,
        T_GRID
    )

    return estimated, reliability


# ============================================================
# 6. ОСНОВНОЙ ЭКСПЕРИМЕНТ
# ============================================================

def run_experiment():

    np.random.seed(SEED)
    model = create_model(X_TRUE)
    generator = DegradationDataGenerator(model)
    estimator = ParameterEstimator(model)

    results = {}

    print("=" * 75)
    print("ВЛИЯНИЕ ОБЪЕМА ВЫБОРКИ НА ФУНКЦИЮ НАДЕЖНОСТИ")
    print("=" * 75)

    for n in N_VALUES:

        print("\n" + "=" * 75)
        print(f"Объем выборки n = {n}")
        print("=" * 75)

        # План наблюдений
        times_list, cov_list = make_plan(n)

        reliability_estimates = []
        parameter_estimates = []

        failed = 0

        # ----------------------------------------------------
        # Monte-Carlo
        # ----------------------------------------------------

        for k in range(MC_COUNT):

            try:

                estimated, reliability = (
                    run_one_replication(
                        model,
                        generator,
                        estimator,
                        n,
                        times_list,
                        cov_list
                    )
                )

                parameter_estimates.append(estimated)
                reliability_estimates.append(reliability)

            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                OverflowError
            ):

                failed += 1

            if (k + 1) % 100 == 0:

                print(
                    f"Выполнено: {k + 1}/{MC_COUNT}; "
                    f"успешных: {len(reliability_estimates)}; "
                    f"ошибок: {failed}"
                )

        if len(reliability_estimates) < 30:

            print(
                "Недостаточно успешных реализаций."
            )
            continue

        reliability_estimates = np.asarray(
            reliability_estimates
        )

        parameter_estimates = np.asarray(
            parameter_estimates
        )

        # ----------------------------------------------------
        # Статистические характеристики
        # ----------------------------------------------------

        mean_reliability = np.mean(
            reliability_estimates,
            axis=0
        )

        lower = np.quantile(
            reliability_estimates,
            (1 - CONFIDENCE) / 2,
            axis=0
        )

        upper = np.quantile(
            reliability_estimates,
            1 - (1 - CONFIDENCE) / 2,
            axis=0
        )

        true_reliability = calculate_reliability(
            model,
            X_TRUE,
            T_GRID
        )

        width = upper - lower

        # Фактическое покрытие истинной функции
        coverage = np.mean(
            (reliability_estimates <=
             true_reliability[None, :])
            &
            (reliability_estimates >=
             true_reliability[None, :]),
            axis=0
        )

        # ----------------------------------------------------
        # Межремонтный интервал
        # ----------------------------------------------------

        def crossing_time(curve):

            indices = np.where(
                curve < R_MIN
            )[0]

            if len(indices) == 0:
                return np.nan

            return T_GRID[indices[0]]

        t_mean = crossing_time(mean_reliability)
        t_lower = crossing_time(lower)
        t_true = crossing_time(true_reliability)

        results[n] = {

            "reliability": reliability_estimates,

            "parameters": parameter_estimates,

            "mean": mean_reliability,

            "lower": lower,

            "upper": upper,

            "width": width,

            "true": true_reliability,

            "mean_width": np.mean(width),

            "max_width": np.max(width),

            "coverage": np.mean(coverage),

            "t_mean": t_mean,

            "t_lower": t_lower,

            "t_true": t_true,

            "successful": len(reliability_estimates),

            "failed": failed
        }

        print(
            f"\nСредняя ширина интервала: "
            f"{np.mean(width):.6f}"
        )

        print(
            f"Максимальная ширина интервала: "
            f"{np.max(width):.6f}"
        )

        print(
            f"Межремонтный интервал (оценка): "
            f"{t_mean:.3f}"
        )

        print(
            f"Межремонтный интервал (нижняя граница): "
            f"{t_lower:.3f}"
        )

        print(
            f"Истинный межремонтный интервал: "
            f"{t_true:.3f}"
        )

    return results


# ============================================================
# 7. ГРАФИК 1. ДОВЕРИТЕЛЬНЫЕ ГРАНИЦЫ
# ============================================================

def plot_reliability(results):

    selected_n = [
        n for n in [10, 50, 200]
        if n in results
    ]

    fig, axes = plt.subplots(
        1,
        len(selected_n),
        figsize=(17, 5),
        sharey=True
    )

    if len(selected_n) == 1:
        axes = [axes]

    for ax, n in zip(axes, selected_n):

        res = results[n]

        ax.plot(
            T_GRID,
            res["true"],
            color="black",
            linewidth=2,
            label="Истинная функция"
        )

        ax.plot(
            T_GRID,
            res["mean"],
            color="blue",
            linewidth=1.5,
            label="Средняя оценка"
        )

        ax.fill_between(
            T_GRID,
            res["lower"],
            res["upper"],
            color="blue",
            alpha=0.2,
            label="95% доверительные границы"
        )

        ax.axhline(
            R_MIN,
            color="red",
            linestyle="--",
            label=f"Rmin = {R_MIN}"
        )

        ax.set_title(f"n = {n}")
        ax.set_xlabel("Время t")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Функция надежности R(t)")

    axes[-1].legend(
        loc="best",
        fontsize=8
    )

    fig.suptitle(
        "Влияние объема выборки на доверительные границы "
        "функции надежности",
        fontsize=13
    )

    plt.tight_layout()
    plt.savefig(
        "reliability_confidence_bands.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 8. ГРАФИК 2. ШИРИНА ДОВЕРИТЕЛЬНОГО ИНТЕРВАЛА
# ============================================================

def plot_interval_width(results):

    n_values = list(results.keys())

    mean_width = [
        results[n]["mean_width"]
        for n in n_values
    ]

    max_width = [
        results[n]["max_width"]
        for n in n_values
    ]

    plt.figure(figsize=(8, 5))

    plt.plot(
        n_values,
        mean_width,
        marker="o",
        label="Средняя ширина"
    )

    plt.plot(
        n_values,
        max_width,
        marker="s",
        label="Максимальная ширина"
    )

    plt.xlabel("Объем выборки n")
    plt.ylabel("Ширина доверительного интервала")

    plt.title(
        "Зависимость ширины доверительного интервала "
        "от объема выборки"
    )

    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "investigation/interval_width.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 9. ГРАФИК 3. МЕЖРЕМОНТНЫЙ ИНТЕРВАЛ
# ============================================================

def plot_maintenance_interval(results):

    n_values = list(results.keys())

    t_mean = [
        results[n]["t_mean"]
        for n in n_values
    ]

    t_lower = [
        results[n]["t_lower"]
        for n in n_values
    ]

    t_true = [
        results[n]["t_true"]
        for n in n_values
    ]

    plt.figure(figsize=(8, 5))

    plt.plot(
        n_values,
        t_mean,
        marker="o",
        label="По средней оценке надежности"
    )

    plt.plot(
        n_values,
        t_lower,
        marker="s",
        label="По нижней доверительной границе"
    )

    plt.axhline(
        np.nanmean(t_true),
        color="black",
        linestyle="--",
        label="Истинное значение"
    )

    plt.xlabel("Объем выборки n")
    plt.ylabel("Межремонтный интервал")

    plt.title(
        "Влияние объема выборки на определение "
        "межремонтного интервала"
    )

    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "maintenance_interval.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 10. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================

def save_results(results):

    rows = []

    for n, res in results.items():

        rows.append({

            "n": n,

            "successful": res["successful"],

            "failed": res["failed"],

            "mean_width": res["mean_width"],

            "max_width": res["max_width"],

            "coverage": res["coverage"],

            "t_mean": res["t_mean"],

            "t_lower": res["t_lower"],

            "t_true": res["t_true"]

        })

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nИТОГОВАЯ ТАБЛИЦА")
    print(df.to_string(index=False))

    print(
        f"\nРезультаты сохранены: {RESULTS_FILE}"
    )


# ============================================================
# 11. ЗАПУСК
# ============================================================

if __name__ == "__main__":

    results = run_experiment()

    if results:

        plot_reliability(results)

        plot_interval_width(results)

        plot_maintenance_interval(results)

        save_results(results)
