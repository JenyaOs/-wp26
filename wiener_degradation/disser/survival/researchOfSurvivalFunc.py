"""Пример использования библиотеки wiener_degradation с визуализацией."""

import numpy as np
import matplotlib.pyplot as plt
from itertools import takewhile

from reportlab.platypus.paraparser import fontSizeNormalize

from wiener_degradation import (
    WienerModel, LinearTrend, LinearWithCovariateTrend, PowerWithCovariateTrend, PowerTrend,
    DegradationDataGenerator, ParameterEstimator, ReliabilityCalculator, Wiener_IMF, Wiener_ConditionIMF
)
import numpy as np
import scipy.optimize as sp
#from .reliability_function import reliability_function


import numpy as np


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
        min(maxTime, model.inv_f_ro(z0, z))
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

        t_max = min(maxTime, model.inv_f_ro(z0, cov[z]))
        times = np.linspace(0, t_max, momentsCount )
        for i in range(int(weight[z]*M_count)):
            times_list.append(times)

    return times_list
def make_times_from_time(model, cov, z0, maxTime, momentsCount, M_count, weight, times):
    times_list = []
    for z in range(len(cov)-1):

        t_max = min(maxTime, model.inv_f_ro(z0, cov[z]))
        times = list(takewhile(lambda x: x <= t_max, times)) #np.linspace(0, t_max, momentsCount )
        for i in range(int(weight[z]*M_count)):
            times_list.append(times)

    t_max = min(maxTime, model.inv_f_ro(z0, cov[-1]))
    times = list(takewhile(lambda x: x <= t_max, times))  # np.linspace(0, t_max, momentsCount )
    for i in range(M_count-len(times_list)):
        times_list.append(times)
    return times_list

def d_criterion(model, M_count, cov, weight, times_list, z0):
    imf = Wiener_ConditionIMF(model, M_count, cov, weight, times_list, z0)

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
    '''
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
    '''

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
    '''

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
    '''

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


def reliability_function(model, times, n_simulations=10000):
    """
    Функция надежности степенной модели Винера без ковариат.

    R(t) = P(T_z0 > t),
    T_z0 = inf{t >= 0: X(t) >= z0}.
    """

    sigma = model.sigma
    mu = model.mu
    z0 = model.z

    # Степенной тренд
    rho = np.array([model.f_ro(t) for t in times])
    delta_rho = np.diff(rho)

    # Генерация траекторий
    increments = (
        mu * delta_rho
        + sigma * np.random.normal(
            0, 1, (n_simulations, len(delta_rho))
        ) * np.sqrt(delta_rho)
    )

    trajectories = np.column_stack([
        np.zeros(n_simulations),
        np.cumsum(increments, axis=1)
    ])

    # Расстояние до порога отказа
    left = z0 - trajectories[:, :-1]
    right = z0 - trajectories[:, 1:]

    # Вероятность отсутствия пересечения порога
    bridge = np.where(
        (left > 0) & (right > 0),
        1 - np.exp(
            -2 * left * right
            / (sigma**2 * delta_rho)
        ),
        0
    )

    # Функция надежности
    survival = np.column_stack([
        np.ones(n_simulations),
        np.cumprod(bridge, axis=1)
    ])

    return np.mean(survival, axis=0)

def plot_results1(model, generator, sample, x_true, x_est, model_name, z0, max_time):
    """Строит графики траекторий деградации и функции надёжности с учётом ковариат."""
    fig, (ax1) = plt.subplots(1, 1, figsize=(14, 6))

    times_list = sample[0]
    deltas_list = sample[1]
    cov_list = sample[3] if len(sample) > 3 else None

    # Определяем уникальные значения ковариат
    unique_covs = []
    if cov_list is not None and len(cov_list) > 0:
        # Преобразуем ковариаты в строки для уникальности (на случай, если это списки)
        cov_strings = [str(c) for c in cov_list]
        unique_cov_strings = list(dict.fromkeys(cov_strings))  # Сохраняем порядок
        unique_covs = [cov_list[cov_strings.index(cs)] for cs in unique_cov_strings]

    num_to_plot = min(100, len(times_list))

    # Цветовая палитра для разных нагрузок
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique_covs), 1)))

    # --- График 1: Траектории деградации ---
    plotted_covs = set()

    for i in range(num_to_plot):
        t_i = list(times_list[i])
        z_i = np.cumsum([0] + list(deltas_list[i]))

        # Определяем цвет в зависимости от ковариаты
        if unique_covs and cov_list is not None:
            cov_val = cov_list[i]
            cov_idx = unique_covs.index(cov_val) if cov_val in unique_covs else 0
            color = colors[cov_idx]

            # Добавляем в легенду только первый раз для каждой ковариаты
            cov_label = f"c={cov_val}" if not isinstance(cov_val, list) else f"c={cov_val}"
            if cov_label not in plotted_covs:
                ax1.plot(t_i, z_i, marker='.', alpha=0.6, linewidth=1, color=color, label=cov_label)
                plotted_covs.add(cov_label)
            else:
                ax1.plot(t_i, z_i, marker='.', alpha=0.6, linewidth=1, color=color)
        else:
            ax1.plot(t_i, z_i, marker='.', alpha=0.6, linewidth=1, color='steelblue')

    ax1.axhline(z0, color='red', linestyle='--', linewidth=2, label=f'Порог отказа (z0={z0})')
    ax1.set_title(f"{model_name}")
    ax1.set_xlabel("Время")
    ax1.set_ylabel("Накопленная деградация")
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)

    model.set_params(x_true)

    plt.tight_layout()
    plt.show()

def plot_results(model, generator, sample, x_true, x_est, model_name, z0, max_time,
                font_size=20, title_font_size=20):
    """Строит графики траекторий деградации с учётом ковариат."""

    if title_font_size is None:
        title_font_size = font_size + 2

    fig, ax1 = plt.subplots(1, 1, figsize=(20, 6))

    times_list = sample[0]
    deltas_list = sample[1]
    cov_list = sample[3] if len(sample) > 3 else None

    # Определяем уникальные значения ковариат
    unique_covs = []
    if cov_list is not None and len(cov_list) > 0:
        cov_strings = [str(c) for c in cov_list]
        unique_cov_strings = list(dict.fromkeys(cov_strings))
        unique_covs = [cov_list[cov_strings.index(cs)] for cs in unique_cov_strings]

    num_to_plot = min(100, len(times_list))

    # Цветовая палитра для разных нагрузок
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique_covs), 1)))

    # --- Траектории деградации ---
    plotted_covs = set()

    for i in range(num_to_plot):
        t_i = list(times_list[i])
        z_i = np.cumsum([0] + list(deltas_list[i]))

        if unique_covs and cov_list is not None:
            cov_val = cov_list[i]
            cov_idx = unique_covs.index(cov_val) if cov_val in unique_covs else 0
            color = colors[cov_idx]

            cov_label = f"c={cov_val}"

            if cov_label not in plotted_covs:
                ax1.plot(t_i, z_i, marker='.', alpha=0.6,
                         linewidth=1, color=color, label=cov_label)
                plotted_covs.add(cov_label)
            else:
                ax1.plot(t_i, z_i, marker='.', alpha=0.6,
                         linewidth=1, color=color)
        else:
            ax1.plot(t_i, z_i, marker='.', alpha=0.6,
                     linewidth=1, color='steelblue')

    ax1.axhline(z0, color='red', linestyle='--',
                linewidth=2, label=f'Порог отказа (z0={z0})')

    ax1.set_title(f"{model_name}", fontsize=title_font_size)
    ax1.set_xlabel("Время", fontsize=font_size)
    ax1.set_ylabel("Накопленная деградация", fontsize=font_size)

    # Размер подписей делений координатных осей
    ax1.tick_params(axis='both', labelsize=font_size)

    # Размер текста легенды
    ax1.legend(loc='best', fontsize=font_size)

    ax1.grid(True, alpha=0.3)

    model.set_params(x_true)

    plt.tight_layout()
    plt.show()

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


def example_power_model1():
    """Пример для степенной модели."""
    print("\n" + "=" * 60)
    print("Степенная модель деградации ")
    print("=" * 60)

    sigma, mu, gamma, z0 = 0.5, 1., .4,  5
    x_true = [sigma, mu, gamma]
    maxTime, momentsCount, M_count = 20, 11, 10 # Увеличил M_count для лучшей оценки

    trend = PowerTrend()
    model = WienerModel(x=x_true, trend=trend, z0=z0)
    cov=[0]
    weight = [1.]

    generator = DegradationDataGenerator(model)
    times_list, cov_list = get_params_to_IMF(model, M_count, cov, weight, z0, maxTime, momentsCount)

    sample = generator.generate_power_with_covariate(M=M_count, x=x_true, z0=z0, covariate=cov_list, time=times_list)

    estimator = ParameterEstimator(model)
    x0 = [0.1, 1.2, 1.0]
    estimated = estimator.estimate(x0, sample)

    print(f"Истинные параметры:   σ={sigma:.3f}, μ={mu:.3f}, γ={gamma:.3f}")
    print(f"Оценённые параметры:  σ={estimated[0]:.3f}, μ={estimated[1]:.3f}, γ={estimated[2]:.3f}")
    print(f"Относительные ошибки: {estimator.compute_errors(x_true, estimated)}\n")

    #plot_results(model, generator, sample, x_true, x_true,
    #             "ВДМ со степенной функцией тренда", z0, maxTime)

    model.set_params(estimated)

    times = np.linspace(0, maxTime*20, 201)

    R = reliability_function(model, times)

    plt.figure(figsize=(8, 5))
    plt.plot(times, R, linewidth=2, label="R(t)")
    plt.xlabel("Время")
    plt.ylabel("Функция надежности")
    plt.title("Функция надежности степенной модели Винера")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.show()

def example_power_model1():
    """Пример для степенной модели."""

    print("\n" + "=" * 60)
    print("Степенная модель деградации")
    print("=" * 60)

    sigma, mu, gamma, z0 = 0.5, 1., .4, 5
    x_true = [sigma, mu, gamma]

    maxTime, momentsCount, M_count = 20, 11, 20
    K = 5  # Количество реализаций эксперимента

    trend = PowerTrend()
    model = WienerModel(x=x_true, trend=trend, z0=z0)

    cov = [0]
    weight = [1.]

    generator = DegradationDataGenerator(model)
    estimator = ParameterEstimator(model)

    times = np.linspace(0, maxTime * 20, 201)

    # Истинная функция надежности
    R_true = reliability_function(model, times)

    plt.figure(figsize=(9, 5))

    # K реализаций эксперимента
    for k in range(2):
        trend = PowerTrend()
        model = WienerModel(x=x_true, trend=trend, z0=z0)
        generator = DegradationDataGenerator(model)
        estimator = ParameterEstimator(model)

        times_list, cov_list = get_params_to_IMF(
            model, M_count, cov, weight, z0, maxTime, momentsCount
        )

        sample = generator.generate_power(
            M=M_count,
            x=x_true,
            z0=z0,
            covariate=cov_list,
            time=times_list
        )

        x0 = [0.1, 1.2, 1.0]
        estimated = estimator.estimate(x0, sample)

        print(f"\nЭксперимент {k + 1}")
        print(f"Оценённые параметры: σ={estimated[0]:.3f}, "
              f"μ={estimated[1]:.3f}, γ={estimated[2]:.3f}")
        print(f"Относительные ошибки: "
              f"{estimator.compute_errors(x_true, estimated)}")

        # Расчёт функции надежности по оценённым параметрам
        model.set_params(estimated)
        R = reliability_function(model, times)

        plt.plot(times, R, linewidth=1.5, color='grey')

    # Возвращаем истинные параметры модели
    model.set_params(x_true)
    plt.plot(times, R_true, 'k--', linewidth=2.5, label="Истинная R(t)")

    plt.xlabel("Время", fontSize=20)
    plt.ylabel("Функция надёжности R(t)", fontSize=20)
    #plt.title("Функция надёжности для винеровской деградационной \n модели со степенной функцией тренда")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.show()

def example_power_model(font_size=16, title_font_size=None):
    """Пример для степенной модели."""

    if title_font_size is None:
        title_font_size = font_size + 2

    print("\n" + "=" * 60)
    print("Степенная модель деградации")
    print("=" * 60)

    sigma, mu, gamma, z0 = 0.5, 1., .4, 5
    x_true = [sigma, mu, gamma]

    maxTime, momentsCount, M_count = 20, 11, 10
    K = 100

    trend = PowerTrend()
    model = WienerModel(x=x_true, trend=trend, z0=z0)

    cov = [0]
    weight = [1.]

    generator = DegradationDataGenerator(model)
    estimator = ParameterEstimator(model)

    times = np.linspace(0, maxTime * 20, 201)

    # Истинная функция надежности
    R_true = reliability_function(model, times)

    plt.figure(figsize=(9, 5))

    # K реализаций эксперимента
    for k in range(K):
        trend = PowerTrend()
        model = WienerModel(x=x_true, trend=trend, z0=z0)
        generator = DegradationDataGenerator(model)
        estimator = ParameterEstimator(model)

        times_list, cov_list = get_params_to_IMF(
            model, M_count, cov, weight, z0, maxTime, momentsCount
        )
        times_list= [[np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)], [np.float64(0.0), np.float64(0.0005505648888366466), np.float64(0.017119381952745982), np.float64(0.8621983999794818), np.float64(2.643376364240262), np.float64(11.386830937555343), np.float64(13.53935221570437), np.float64(17.065887982705725), np.float64(17.112372840478187), np.float64(18.05430247526787), np.float64(20.0)]]

        sample = generator.generate_power(
            M=M_count,
            x=x_true,
            z0=z0,
            covariate=cov_list,
            time=times_list
        )

        x0 = [0.1, 1.2, 1.0]
        estimated = estimator.estimate(x0, sample)

        print(f"\nЭксперимент {k + 1}")
        print(f"Оценённые параметры: σ={estimated[0]:.3f}, "
              f"μ={estimated[1]:.3f}, γ={estimated[2]:.3f}")
        print(f"Относительные ошибки: "
              f"{estimator.compute_errors(x_true, estimated)}")

        #optimize_plan_sequential(model, M_count, cov, weight, z0,
        #                         maxTime, momentsCount, [(0.5, 1.6946), (0.5, 1.6946)])

        # Расчёт функции надежности по оценённым параметрам
        model.set_params(estimated)
        R = reliability_function(model, times)

        plt.plot(times, R, linewidth=1.5, color='grey')

    # Возвращаем истинные параметры модели
    model.set_params(x_true)
    plt.plot(times, R_true, 'k--', linewidth=2.5, label="Истинная R(t)")

    plt.xlabel("Время", fontsize=font_size)
    plt.ylabel("Функция надёжности R(t)", fontsize=font_size)

    # Размер подписей делений осей
    plt.tick_params(axis='both', labelsize=font_size)

    #plt.title("Функция надёжности для винеровской деградационной \n модели со степенной функцией тренда",
    #          fontsize=title_font_size)

    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=font_size)
    plt.tight_layout()
    plt.show()

def example_power_model_covariate2():
    """Пример для степенной модели."""
    print("\n" + "=" * 60)
    print("Степенная модель деградации ")
    print("=" * 60)

    sigma, mu, gamma, z0 = 0.5, 1., .2,  5
    x_true = [sigma, mu, gamma]
    maxTime, momentsCount, M_count = 20, 11, 50 # Увеличил M_count для лучшей оценки

    trend = PowerTrend()
    model = WienerModel(x=x_true, trend=trend, z0=z0)
    cov=[0]
    weight = [1.]

    generator = DegradationDataGenerator(model)
    times_list, cov_list = get_params_to_IMF(model, M_count, cov, weight, z0, maxTime, momentsCount)

    sample = generator.generate_power_with_covariate(M=M_count, x=x_true, z0=z0, covariate=cov_list, time=times_list)

    estimator = ParameterEstimator(model)
    x0 = [0.1, 1.2, 1.0]
    estimated = estimator.estimate(x0, sample)

    print(f"Истинные параметры:   σ={sigma:.3f}, μ={mu:.3f}, γ={gamma:.3f}")
    print(f"Оценённые параметры:  σ={estimated[0]:.3f}, μ={estimated[1]:.3f}, γ={estimated[2]:.3f}")
    print(f"Относительные ошибки: {estimator.compute_errors(x_true, estimated)}\n")

    plot_results(model, generator, sample, x_true, x_true,
                 "ВДМ со степенной функцией тренда и логарифмической зависимостью от ковариат", z0, maxTime)


if __name__ == "__main__":
    # Настройка стиля графиков для красоты
    plt.style.use('seaborn-v0_8-whitegrid')

    example_power_model()
    #example_power_model_covariate2()
