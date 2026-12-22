"""Пример использования библиотеки wiener_degradation с визуализацией."""

import numpy as np
import matplotlib.pyplot as plt
from itertools import takewhile
from wiener_degradation import (
    WienerModel, LinearTrend, LinearWithCovariateTrend, PowerWithCovariateTrend, PowerTrend,
    DegradationDataGenerator, ParameterEstimator, ReliabilityCalculator, Wiener_IMF, Wiener_ConditionIMF
)
import numpy as np
import scipy.optimize as sp

# ==============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==============================================================================
def get_params_to_IMF(model, count_obj, cov, weight, z0, maxTime, momentsCount):
    times_list, cov_list = [], []
    count_per_group = [int(count_obj * weight[i]) for i in range(len(weight) - 1)]
    count_per_group.append(count_obj - sum(count_per_group))
    #print(maxTime)
    times = np.linspace(0, maxTime, momentsCount)
    #print(times)
    for i in range(len(cov)):
        print(cov[i],model.inv_f_ro(z0, cov[i]))
        t_max = maxTime #min(maxTime, model.inv_f_ro(z0, cov[i]))
        times_cur = list(takewhile(lambda x: x <= t_max*10000, times))
        for j in range(count_per_group[i]):
            times_list.append(times_cur)
            cov_list.append(cov[i])

    return times_list, cov_list

def plot_results(model, generator, sample, x_true, x_est,
                 model_name, z0, max_time, show="covariate"):

    """Строит процессы деградации и теоретический тренд."""

    fig, ax = plt.subplots(figsize=(12, 6))

    times_list = sample[0]
    deltas_list = sample[1]
    cov_list = sample[3] if len(sample) > 3 else [0] * len(times_list)

    model.set_params(x_true)

    # Реализованные процессы деградации

    for i in range(len(times_list)):

        t = np.asarray(times_list[i])
        z = np.cumsum([0] + list(deltas_list[i]))

        ax.plot(
            t, z,
            color="gray",
            linewidth=1,
            alpha=0.5,
            marker="o",
            markersize=3,
            markerfacecolor="black",
            markeredgecolor="black",
            #label="Процессы деградации" if i == 0 else None
        )

    # Теоретический тренд только в моменты измерений
    unique_covs = list(dict.fromkeys(cov_list))

    for i, cov in enumerate(unique_covs):
        # Моменты измерений для данной ковариаты
        indices = [j for j in range(len(times_list)) if cov_list[j] == cov]

        t = np.asarray(times_list[indices[0]])

        rho = model.f_ro(t, cov)
        trend = model.mu * rho

        ax.plot(
            t,
            trend,
            color="black",
            linestyle="--",
            linewidth=1.5,
            marker="o",
            markersize=4,
            markerfacecolor="white",
            markeredgecolor="black",
            #label="Теоретический тренд" if i == 0 else None
        )
        # Подпись непосредственно у линии тренда
        ax.annotate(
            f"x = {cov}",
            xy=(t[-1], trend[-1]),
            xytext=(-100, -75),
            textcoords="offset points",
            fontsize=20,
            color="black"
        )

    # Критическое значение деградации
    ax.axhline(
        z0,
        color="black",
        linestyle="-",
        linewidth=1.5,
        #label="Критическое значение деградации"
    )

    #ax.set_title(model_name, fontsize=20)
    ax.set_xlabel("Время", fontsize=20)
    ax.set_ylabel("Показатель деградации", fontsize=20)

    ax.tick_params(axis="both", labelsize=20)

    ax.grid(True, linestyle=":", linewidth=0.5, color="gray", alpha=0.5)

    ax.legend(fontsize=20, loc="best", frameon=False)

    plt.tight_layout()
    plt.show()

    model.set_params(x_true)
# ==============================================================================
# ПРИМЕРЫ
# ==============================================================================


def optimize_times(model, M_count, cov, weight,
                   z0, maxTime, momentsCount):
    """
    Оптимизация единого вектора моментов измерений.

    Перед расчётом условной ИМФ общий вектор времени
    фильтруется отдельно для каждой ковариаты:
        t_i <= min(maxTime, model.inv_f_ro(z0, cov[j]))

    Возвращает:
        times — единый оптимальный вектор времени.
    """

    # Максимально допустимое время наблюдения для каждой ковариаты
    t_max_list = np.array([
        maxTime
        for z in cov
    ], dtype=float)

    # Начальный общий план
    initial_times = np.linspace(
        0.0,
        maxTime,
        momentsCount
    )

    # Подготовка временных массивов для каждой ковариаты
    def prepare_times(times):
        return [
            times[times <= t_max + 1e-10]
            for t_max in t_max_list
        ]

    def objective(x):
        # Фиксируем начало эксперимента и конец общего интервала
        times = np.concatenate((
            [0.0],
            np.sort(x),
            [maxTime]
        ))

        # Исключаем совпадающие моменты
        if np.any(np.diff(times) <= 1e-8):
            return 1e20

        times_list = prepare_times(times)
        #print(times_list)
        try:
            imf_calculator = Wiener_IMF(
                model,
                M_count,
                cov,
                weight,
                times_list

            )

            I = np.asarray(
                imf_calculator.getIMF(),
                dtype=float
            )

            sign, logdet = np.linalg.slogdet(I)

            if sign <= 0 or not np.isfinite(logdet):
                return 1e20

            return -logdet

        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return 1e20

    n_internal = momentsCount - 2

    if n_internal <= 0:
        return initial_times

    bounds = [
        (1e-6, maxTime - 1e-6)
        for _ in range(n_internal)
    ]

    result = sp.differential_evolution(
        objective,
        bounds=bounds,
        seed=42,
        polish=True
    )

    times = np.concatenate((
        [0.0],
        np.sort(result.x),
        [maxTime]
    ))

    return times

def make_times_for_cov(model, cov, z0, maxTime, momentsCount, M_count, weight):
    times_list = []
    for z in range(len(cov)):
        t_max = maxTime
        times = np.linspace(0, t_max, momentsCount )
        for i in range(int(weight[z]*M_count)):
            times_list.append(times)

    return times_list
def make_times_from_time(model, cov, z0, maxTime, momentsCount, M_count, weight, times):
    times_list = []
    for z in range(len(cov)-1):
        t_max = maxTime
        times = list(takewhile(lambda x: x <= t_max, times)) #np.linspace(0, t_max, momentsCount )
        for i in range(int(weight[z]*M_count)):
            times_list.append(times)

    t_max = min(maxTime, model.inv_f_ro(z0, cov[-1]))
    times = list(takewhile(lambda x: x <= t_max, times))  # np.linspace(0, t_max, momentsCount )
    for i in range(M_count-len(times_list)):
        times_list.append(times)
    return times_list

def d_criterion(model, M_count, cov, weight, times_list, z0):
    imf = Wiener_IMF(model, M_count, cov, weight, times_list)

    I = np.asarray(imf.getIMF(), dtype=float)
    sign, logdet = np.linalg.slogdet(I)
    if sign <= 0:
        return -np.inf

    return logdet

def objective_cov(cov, model, M_count, weight,
                  z0, maxTime, momentsCount):

    times_list = make_times_for_cov(model, cov, z0, maxTime, momentsCount, M_count, weight)
    criterion = d_criterion(model,  M_count,  cov,  weight,  times_list,  z0)

    return -criterion

def objective_weight(w1, model, M_count,
                     cov, z0, maxTime, momentsCount):

    weight = [w1, 1 - w1]
    times_list = make_times_for_cov(model, cov, z0, maxTime, momentsCount, M_count, weight)
    criterion = d_criterion( model, M_count, cov, weight, times_list, z0)

    return -criterion

def optimize_plan_sequential(
        model,
        M_count,
        cov_initial,
        weight_initial,
        z0,
        maxTime,
        momentsCount,
        cov_bounds):

    cov = np.array(cov_initial, dtype=float)
    weight = np.array(weight_initial, dtype=float)

    # -------------------------------------------------
    # 0. Начальный план
    # -------------------------------------------------

    times_list = make_times_for_cov(model, cov,  z0,  maxTime, momentsCount, M_count, weight)
    print(times_list)
    criterion = d_criterion(model, M_count, cov, weight, times_list, z0)

    print("Начальный план:")
    print("cov =", cov)
    print("weight =", weight)
    print("Phi_D =", criterion)

    # -------------------------------------------------
    # 1. Оптимизация ковариат
    # -------------------------------------------------

    result_cov = sp.differential_evolution(
        objective_cov,
        bounds=cov_bounds,
        args=(
            model,
            M_count,
            weight,
            z0,
            maxTime,
            momentsCount
        )
    )

    cov = result_cov.x
    print("Оптимальный план по нагрузкам: ", cov)
    criterion = d_criterion(model, M_count, cov, weight, times_list, z0)
    print("Phi_D =", criterion)

    # -------------------------------------------------
    # 2. Формирование допустимых времен
    # -------------------------------------------------

    times_list = make_times_for_cov(
        model,
        cov,
        z0,
        maxTime,
        momentsCount,
        M_count,
        weight
    )

    # -------------------------------------------------
    # 3. Оптимизация весов
    # -------------------------------------------------

    result_weight = sp.minimize_scalar(
        objective_weight,
        bounds=(0.001, 0.999),
        method='bounded',
        args=(
            model,
            M_count,
            cov,
            z0,
            maxTime,
            momentsCount
        )
    )

    weight = np.array([
        result_weight.x,
        1.0 - result_weight.x
    ])
    print("Оптимальный план по весам: ", weight)
    criterion = d_criterion(model, M_count, cov, weight, times_list, z0)
    print("Phi_D =", criterion)

    # -------------------------------------------------
    # 4. Оптимизация времен
    # -------------------------------------------------

    times_list = optimize_times(
        model=model,
        M_count=M_count,
        cov=cov,
        weight=weight,
        z0=z0,
        maxTime=maxTime,
        momentsCount=momentsCount
    )

    # -------------------------------------------------
    # 5. Итог
    # -------------------------------------------------
    times_list = make_times_from_time(model, cov, z0, maxTime, momentsCount, M_count, weight, times_list)
    print(times_list)

    criterion = d_criterion(
        model,
        M_count,
        cov,
        weight,
        times_list,
        z0
    )
    print("Оптимальный план по временам: ", times_list)
    print(criterion)

    return cov, weight, times_list, criterion

def example_power_model_covariate():
    """Пример для степенной модели с ковариатами."""
    print("\n" + "=" * 60)
    print("Степенная модель деградации с ковариатами")
    print("=" * 60)

    sigma, mu, gamma, beta, z0 = 0.2, .5, 1., -0.15, 30
    x_true = [sigma, mu, gamma, beta]
    maxTime, momentsCount, M_count = 50, 51, 10 # Увеличил M_count для лучшей оценки

    trend = PowerWithCovariateTrend()
    model = WienerModel(x=x_true, trend=trend, z0=z0)

    cov = [.5 ,  2.]
    weight = [0.5, 0.5]
    times_list, cov_list = get_params_to_IMF(model, M_count, cov, weight, z0, maxTime, momentsCount)

    generator = DegradationDataGenerator(model)
    sample = generator.generate_power_with_covariate(M=M_count, x=x_true, z0=z0, covariate=cov_list, time=times_list)

    estimator = ParameterEstimator(model)
    x0 = [0.1, 1.2, 1.0, -0.1]
    estimated = estimator.estimate(x0, sample)

    print(f"Истинные параметры:   σ={sigma:.3f}, μ={mu:.3f}, γ={gamma:.3f}, β={beta:.3f}")
    print(f"Оценённые параметры:  σ={estimated[0]:.3f}, μ={estimated[1]:.3f}, γ={estimated[2]:.3f}, β={estimated[3]:.3f}")
    print(f"Относительные ошибки: {estimator.compute_errors(x_true, estimated)}\n")

    # Расчет ИМФ
    model.x = x_true
    imf_calculator = Wiener_IMF(model, M_count, cov, weight, times_list)
    analytical_fim = np.array(imf_calculator.getIMF())
    print("Аналитическая ИМФ (Wiener_IMF):\n", analytical_fim.astype('int'))
    print("Определитель ИМФ:", np.linalg.det(analytical_fim))

    # Расчет УИМФ
    condImf_calculator = Wiener_ConditionIMF(model, M_count, cov, weight, times_list, z0)
    cond_analytical_fim = np.array(condImf_calculator.getIMF())
    print("Условная аналитическая ИМФ (Wiener_ConditionIMF):\n", cond_analytical_fim.astype('int'))
    print("Определитель УИМФ:", np.linalg.det(cond_analytical_fim))
    #print(sample[3])
    # === ВИЗУАЛИЗАЦИЯ ===
    plot_results(model, generator, sample, x_true, estimated, "ВДМ со степенной функцией тренда и логарифмической зависимостью от ковариат", z0, maxTime)

    #optimize_plan_sequential(model, M_count, cov, weight, z0,
    #    maxTime, momentsCount, [(0.5, 5),(0.5, 5)])

def example_power_model_covariate_final():
    """Пример для степенной модели с ковариатами."""
    print("\n" + "=" * 60)
    print("Степенная модель деградации с ковариатами")
    print("=" * 60)

    sigma, mu, gamma, beta, z0 = 0.2, .2, 1.7, -0.15, 1000
    x_true = [sigma, mu, gamma, beta]
    maxTime, momentsCount, M_count = 100, 6, 10 # Увеличил M_count для лучшей оценки

    trend = PowerWithCovariateTrend()
    model = WienerModel(x=x_true, trend=trend, z0=z0)

    cov = [.5 ,  5.]
    weight = [0.4, 0.6]
    times_list, cov_list = get_params_to_IMF(model, M_count, cov, weight, z0, maxTime, momentsCount)
    times_list = [[np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)], [np.float64(0.0), np.float64(11.621617282980516), np.float64(31.280421497051528), np.float64(51.09375732467408), np.float64(94.69175210770223), np.float64(100.0)]]
    #times_list =  [[np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)]]
        #[[np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)], [np.float64(0.0), np.float64(9.956158202320388), np.float64(23.850559465071687), np.float64(37.38495054450198), np.float64(37.74149796004181), np.float64(38.108753153382104), np.float64(56.24237270181911), np.float64(59.19142005252883), np.float64(64.83332529442029), np.float64(69.08799232345183), np.float64(100.0)]]


    print(len(times_list))
    generator = DegradationDataGenerator(model)
    sample = generator.generate_power_with_covariate(M=M_count, x=x_true, z0=z0, covariate=cov_list, time=times_list)

    model.x = x_true
    imf_calculator = Wiener_IMF(model, M_count, cov, weight, times_list)
    analytical_fim = np.array(imf_calculator.getIMF())
    print("Аналитическая ИМФ (Wiener_IMF):\n", analytical_fim.astype('int'))
    print("Определитель ИМФ:", np.linalg.det(analytical_fim))

    # Расчет УИМФ
    condImf_calculator = Wiener_ConditionIMF(model, M_count, cov, weight, times_list, z0)
    cond_analytical_fim = np.array(condImf_calculator.getIMF())
    print("Условная аналитическая ИМФ (Wiener_ConditionIMF):\n", cond_analytical_fim.astype('int'))
    print("Определитель УИМФ:", np.linalg.det(cond_analytical_fim))

    #estimator = ParameterEstimator(model)
    #x0 = [0.1, 1.2, 1.0, -0.1]
    #estimated = estimator.estimate(x0, sample)

    #print(f"Истинные параметры:   σ={sigma:.3f}, μ={mu:.3f}, γ={gamma:.3f}, β={beta:.3f}")
    #print(f"Оценённые параметры:  σ={estimated[0]:.3f}, μ={estimated[1]:.3f}, γ={estimated[2]:.3f}, β={estimated[3]:.3f}")
    #print(f"Относительные ошибки: {estimator.compute_errors(x_true, estimated)}\n")

    # === ВИЗУАЛИЗАЦИЯ ===
    plot_results(model, generator, sample, x_true, x_true, "ВДМ со степенной функцией тренда и логарифмической зависимостью от ковариат", z0, maxTime)

def example_linear_model_covariate():
    """Пример для линейной модели с ковариатами."""
    print("\n" + "=" * 60)
    print("Линейноая модель деградации с ковариатами")
    print("=" * 60)

    sigma, mu,  beta, z0 = 0.2, .2, -0.5, 70
    x_true = [sigma, mu, beta]
    maxTime, momentsCount, M_count = 100, 6, 10 # Увеличил M_count для лучшей оценки

    trend = LinearWithCovariateTrend()
    model = WienerModel(x=x_true, trend=trend, z0=z0)

    cov = [.5,  2]
    weight = [0.5, 0.5]
    times_list, cov_list = get_params_to_IMF(model, M_count, cov, weight, z0, maxTime, momentsCount)
    print(times_list)
    generator = DegradationDataGenerator(model)
    sample = generator.generate_linear_with_covariate(M=M_count, x=x_true, z0=z0, covariate=cov_list, time=times_list)

    estimator = ParameterEstimator(model)
    x0 = [0.1, 1.2, -0.1]
    estimated = estimator.estimate(x0, sample)

    print(f"Истинные параметры:   σ={sigma:.3f}, μ={mu:.3f}, β={beta:.3f}")
    print(f"Оценённые параметры:  σ={estimated[0]:.3f}, μ={estimated[1]:.3f},  β={estimated[2]:.3f}")
    print(f"Относительные ошибки: {estimator.compute_errors(x_true, estimated)}\n")

    # Расчет ИМФ
    model.x = x_true
    imf_calculator = Wiener_IMF(model, M_count, cov, weight, times_list)
    analytical_fim = np.array(imf_calculator.getIMF())
    print("Аналитическая ИМФ (Wiener_IMF):\n", analytical_fim.astype('int'))
    print("Определитель ИМФ:", np.linalg.det(analytical_fim))

    # Расчет УИМФ
    condImf_calculator = Wiener_ConditionIMF(model, M_count, cov, weight, times_list, z0)
    cond_analytical_fim = np.array(condImf_calculator.getIMF())
    print("Условная аналитическая ИМФ (Wiener_ConditionIMF):\n", cond_analytical_fim.astype('int'))
    print("Определитель УИМФ:", np.linalg.det(cond_analytical_fim))
    #print(sample[3])
    # === ВИЗУАЛИЗАЦИЯ ===
    plot_results(
        model, generator, sample, x_true, estimated,
        "Степенная модель деградации",
        z0, maxTime,
        show="covariate"
    )
    #optimize_plan_sequential(model, M_count, cov, weight, z0,
    #    maxTime, momentsCount, [(0.1, 5.),(0.1, 5.)])

def example_linear_model_covariate_final():
    """Пример для степенной модели с ковариатами."""
    print("\n" + "=" * 60)
    print("Линейная модель деградации с ковариатами")
    print("=" * 60)

    sigma, mu, beta, z0 = 0.2, .2, -0.5, 70
    x_true = [sigma, mu, beta]
    maxTime, momentsCount, M_count = 100, 6, 10 # Увеличил M_count для лучшей оценки

    trend = LinearWithCovariateTrend()
    model = WienerModel(x=x_true, trend=trend, z0=z0)

    cov = [.5 ,  5.]
    weight = [0.5, 0.5]
    times_list, cov_list = get_params_to_IMF(model, M_count, cov, weight, z0, maxTime, momentsCount)
    #times_list = [[np.float64(0.0), np.float64(1.7865821329177862), np.float64(48.3642276459099), np.float64(77.27647383826844), np.float64(83.48508061948769), np.float64(100.0)], [np.float64(0.0), np.float64(1.7865821329177862), np.float64(48.3642276459099), np.float64(77.27647383826844), np.float64(83.48508061948769), np.float64(100.0)], [np.float64(0.0), np.float64(1.7865821329177862), np.float64(48.3642276459099), np.float64(77.27647383826844), np.float64(83.48508061948769), np.float64(100.0)], [np.float64(0.0), np.float64(1.7865821329177862), np.float64(48.3642276459099), np.float64(77.27647383826844), np.float64(83.48508061948769), np.float64(100.0)], [np.float64(0.0), np.float64(1.7865821329177862)], [np.float64(0.0), np.float64(1.7865821329177862)], [np.float64(0.0), np.float64(1.7865821329177862)], [np.float64(0.0), np.float64(1.7865821329177862)], [np.float64(0.0), np.float64(1.7865821329177862)], [np.float64(0.0), np.float64(1.7865821329177862)]]
    times_list = [[0,20,40,60,80,100],[0,20,40,60,80,100],[0,20,40,60,80,100],[0,20,40,60,80,100],[0,20,40,60,80,100],[0,20,40,60,80,100],[0,20,40,60,80,100],[0,20,40,60,80,100],[0,20,40,60,80,100],[0,20,40,60,80,100]]
    generator = DegradationDataGenerator(model)
    sample = generator.generate_linear_with_covariate(M=M_count, x=x_true, z0=z0, covariate=cov_list, time=times_list)

    model.x = x_true
    imf_calculator = Wiener_IMF(model, M_count, cov, weight, times_list)
    analytical_fim = np.array(imf_calculator.getIMF())
    print("Аналитическая ИМФ (Wiener_IMF):\n", analytical_fim.astype('int'))
    print("Определитель ИМФ:", np.linalg.det(analytical_fim))

    # Расчет УИМФ
    condImf_calculator = Wiener_ConditionIMF(model, M_count, cov, weight, times_list, z0)
    cond_analytical_fim = np.array(condImf_calculator.getIMF())
    print("Условная аналитическая ИМФ (Wiener_ConditionIMF):\n", cond_analytical_fim.astype('int'))
    print("Определитель УИМФ:", np.linalg.det(cond_analytical_fim))

    estimator = ParameterEstimator(model)
    x0 = [0.1, 1.2, 1.0, -0.1]
    estimated = estimator.estimate(x0, sample)

    #print(f"Истинные параметры:   σ={sigma:.3f}, μ={mu:.3f}, γ={gamma:.3f}, β={beta:.3f}")
    #print(f"Оценённые параметры:  σ={estimated[0]:.3f}, μ={estimated[1]:.3f}, γ={estimated[2]:.3f}, β={estimated[3]:.3f}")
    #print(f"Относительные ошибки: {estimator.compute_errors(x_true, estimated)}\n")

    # === ВИЗУАЛИЗАЦИЯ ===
    #plot_results(model, generator, sample, x_true, x_true, "ВДМ с линейной функцией тренда и логарифмической зависимостью от ковариат", z0, maxTime, group_by="trend")

    plot_results(
        model, generator, sample, x_true, estimated,
        "Степенная модель деградации",
        z0, maxTime,
        show="covariate"
    )

if __name__ == "__main__":
    # Настройка стиля графиков для красоты
    plt.style.use('seaborn-v0_8-whitegrid')

    example_power_model_covariate()
    #example_power_model_covariate_final()
    example_linear_model_covariate()
    #example_linear_model_covariate_final()