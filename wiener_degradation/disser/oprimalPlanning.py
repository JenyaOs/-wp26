"""
Пошаговое D-оптимальное планирование эксперимента
для Wiener-модели со степенным трендом и ковариатой.

Модель:
    PowerWithCovariateTrend

Параметры:
    theta = [sigma, mu, gamma, beta]

Оптимизируются ПОСЛЕДОВАТЕЛЬНО:

    Этап 1. Уровни нагрузки / ковариаты
    Этап 2. Веса уровней нагрузки
    Этап 3. Времена измерений

Критерий D-оптимальности:

    Phi_D = log(det(I(theta, xi)))

где I(theta, xi) - аналитическая ИМФ Wiener_IMF.

После последовательной оптимизации выполняется
финальная проверка D-плана.

Результаты сохраняются в:

    optimal_plan_results1.txt
"""

import numpy as np

from scipy.optimize import differential_evolution, minimize

from wiener_degradation import (
    WienerModel,
    PowerWithCovariateTrend,
    Wiener_IMF,
)


# ============================================================
# ПАРАМЕТРЫ МОДЕЛИ
# ============================================================

TRUE_THETA = np.array([
    0.2,       # sigma
    0.5,       # mu
    1.3,       # gamma
    -0.15,     # beta
])

Z0 = 50.0

# ------------------------------------------------------------
# Число уровней нагрузки
# ------------------------------------------------------------

N_STRESSES = 2

# ------------------------------------------------------------
# Общее число изделий
#
# Оно используется для формирования целочисленного плана.
# ------------------------------------------------------------

N_UNITS = 20

# ------------------------------------------------------------
# Число измерений на одну траекторию
#
# Фиксируем количество измерений.
# Иначе D-критерий будет просто стремиться увеличить
# количество наблюдений.
# ------------------------------------------------------------

N_TIME_POINTS = 21

# ------------------------------------------------------------
# Максимальное календарное время
# ------------------------------------------------------------

T_MAX = 20.0

# ------------------------------------------------------------
# Допустимый диапазон нагрузок
# ------------------------------------------------------------

STRESS_MIN = 0.5
STRESS_MAX = 8.0

# ------------------------------------------------------------
# Начальный план
# ------------------------------------------------------------

INITIAL_STRESSES = np.array([
    0.5,
    2.5
])

INITIAL_WEIGHTS = np.array([
    0.5,
    0.5
])

# ------------------------------------------------------------
# Сетка кандидатов для времени.
#
# Используется для защиты от слишком сложной непрерывной
# оптимизации и для контроля критического времени.
# ------------------------------------------------------------

TIME_GRID_SIZE = 101

# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================


def normalize_weights(weights):
    """
    Нормализация весов.
    """

    weights = np.asarray(
        weights,
        dtype=float
    )

    weights = np.maximum(
        weights,
        1e-8
    )

    return weights / np.sum(weights)


def critical_time(
    model,
    stress
):
    """
    Время достижения критического значения z0.

    Используется существующий метод модели:

        model.inv_f_ro(z0, c)
    """

    try:

        t = model.inv_f_ro(
            Z0,
            float(stress)
        )

        if not np.isfinite(t):
            return T_MAX

        return float(t)

    except Exception:
        return 0.0


def get_time_limit(
    model,
    stress
):
    """
    Допустимый конец наблюдения для данного уровня нагрузки.
    """

    t_critical = critical_time(
        model,
        stress
    )

    return min(
        T_MAX,
        max(
            1e-6,
            t_critical
        )
    )


# ============================================================
# ФОРМИРОВАНИЕ ВРЕМЕННОГО ПЛАНА
# ============================================================


def build_times_for_stress(
    model,
    stress,
    normalized_times
):
    """
    Преобразует нормированные времена [0, 1]
    в реальные времена.

    normalized_times:
        значения от 0 до 1.

    Реальное время:

        t = normalized_t * t_limit

    где t_limit ограничен T_MAX и моментом
    достижения критического значения.
    """

    t_limit = get_time_limit(
        model,
        stress
    )

    normalized_times = np.asarray(
        normalized_times,
        dtype=float
    )

    normalized_times = np.clip(
        normalized_times,
        0.0,
        1.0
    )

    times = (
        normalized_times
        * t_limit
    )

    # Начало эксперимента обязательно t=0
    times[0] = 0.0

    # Строго возрастающий план
    times = np.maximum.accumulate(
        times
    )

    # Убираем совпадения
    for i in range(1, len(times)):

        if times[i] <= times[i - 1]:

            times[i] = min(
                t_limit,
                times[i - 1]
                + max(
                    1e-6,
                    t_limit / 10000
                )
            )

    return times.tolist()


# ============================================================
# РАСПРЕДЕЛЕНИЕ ИЗДЕЛИЙ ПО НАГРУЗКАМ
# ============================================================


def weights_to_counts(
    weights,
    n_units
):
    """
    Перевод непрерывных весов в целое количество изделий.

    Сумма counts всегда равна n_units.
    """

    weights = normalize_weights(
        weights
    )

    raw_counts = (
        weights
        * n_units
    )

    counts = np.floor(
        raw_counts
    ).astype(int)

    remainder = (
        n_units
        - np.sum(counts)
    )

    fractional = (
        raw_counts
        - counts
    )

    order = np.argsort(
        fractional
    )[::-1]

    for i in range(remainder):
        counts[
            order[i]
        ] += 1

    # Защита: каждый уровень должен иметь
    # хотя бы одно изделие.
    for i in range(len(counts)):

        if counts[i] == 0:

            donor = np.argmax(
                counts
            )

            if counts[donor] > 1:

                counts[donor] -= 1
                counts[i] = 1

    return counts


def counts_to_weights(
    counts
):
    """
    Обратное преобразование.
    """

    counts = np.asarray(
        counts,
        dtype=float
    )

    return counts / np.sum(
        counts
    )


# ============================================================
# ФОРМИРОВАНИЕ ПОЛНОГО ПЛАНА
# ============================================================


def build_plan(
    model,
    stresses,
    weights,
    normalized_times
):
    """
    Формирует полный экспериментальный план.

    Возвращает:

        covariates
        weights
        times_list
        counts
    """

    stresses = np.asarray(
        stresses,
        dtype=float
    )

    weights = normalize_weights(
        weights
    )

    counts = weights_to_counts(
        weights,
        N_UNITS
    )

    times_list = []

    covariates = []

    # Для каждого уровня нагрузки
    for i, stress in enumerate(stresses):

        level_times = build_times_for_stress(
            model,
            stress,
            normalized_times[i]
        )

        # Все изделия данного уровня получают
        # одинаковый временной план.
        for _ in range(counts[i]):

            covariates.append(
                float(stress)
            )

            times_list.append(
                level_times.copy()
            )

    return (
        covariates,
        weights,
        times_list,
        counts
    )


# ============================================================
# D-КРИТЕРИЙ
# ============================================================


def calculate_d_criterion(
    model,
    stresses,
    weights,
    normalized_times
):
    """
    Рассчитывает:

        log(det(IMF))

    Чем больше значение, тем больше
    D-оптимальность плана.
    """

    try:

        (
            covariates,
            actual_weights,
            times_list,
            counts
        ) = build_plan(
            model,
            stresses,
            weights,
            normalized_times
        )

        # Важно:
        # Wiener_IMF ожидает уникальные уровни нагрузок
        # и их групповые веса.

        imf_calculator = Wiener_IMF(
            model,
            N_UNITS,
            list(stresses),
            list(actual_weights),
            times_list
        )

        imf = np.asarray(
            imf_calculator.getIMF(),
            dtype=float
        )

        if imf.shape != (4, 4):
            return -1e12

        if not np.all(
            np.isfinite(imf)
        ):
            return -1e12

        # Симметризация только для борьбы
        # с численной погрешностью.
        imf = (
            imf
            + imf.T
        ) / 2.0

        sign, logdet = np.linalg.slogdet(
            imf
        )

        if sign <= 0:
            return -1e12

        if not np.isfinite(logdet):
            return -1e12

        return float(logdet)

    except Exception:
        return -1e12


# ============================================================
# СОЗДАНИЕ МОДЕЛИ
# ============================================================


def create_model():
    """
    Создаёт WienerModel с существующим классом тренда.
    """

    trend = PowerWithCovariateTrend()

    return WienerModel(
        x=TRUE_THETA.tolist(),
        trend=trend,
        z0=Z0
    )


# ============================================================
# ЭТАП 1.
# ОПТИМИЗАЦИЯ НАГРУЗОК
# ============================================================


def optimize_stresses(
    model,
    initial_stresses,
    weights,
    normalized_times
):
    """
    Этап 1.

    Оптимизируются только нагрузки.

    Веса и времена фиксированы.
    """

    print("\n")
    print("=" * 80)
    print("ЭТАП 1. ОПТИМИЗАЦИЯ НАГРУЗОК")
    print("=" * 80)

    def objective(stresses):

        value = calculate_d_criterion(
            model,
            stresses,
            weights,
            normalized_times
        )

        return -value

    bounds = [
        (
            STRESS_MIN,
            STRESS_MAX
        )
        for _ in range(N_STRESSES)
    ]

    result_global = differential_evolution(
        objective,
        bounds=bounds,
        maxiter=20,
        popsize=10,
        tol=1e-5,
        seed=42,
        polish=False,
        disp=True
    )

    # Локальная настройка
    result_local = minimize(
        objective,
        result_global.x,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": 100,
            "ftol": 1e-10
        }
    )

    stresses = result_local.x

    print(
        "\nНачальные нагрузки:"
    )
    print(
        initial_stresses
    )

    print(
        "\nОптимальные нагрузки:"
    )
    print(
        stresses
    )

    print(
        "\nD-критерий:"
    )
    print(
        -result_local.fun
    )

    return stresses, result_local


# ============================================================
# ЭТАП 2.
# ОПТИМИЗАЦИЯ ВЕСОВ
# ============================================================


def optimize_weights(
    model,
    stresses,
    initial_weights,
    normalized_times
):
    """
    Этап 2.

    Оптимизируются веса уровней нагрузки.

    Нагрузки фиксированы.
    Времена фиксированы.
    """

    print("\n")
    print("=" * 80)
    print("ЭТАП 2. ОПТИМИЗАЦИЯ ВЕСОВ")
    print("=" * 80)

    def objective(weights):

        value = calculate_d_criterion(
            model,
            stresses,
            weights,
            normalized_times
        )

        return -value

    bounds = [
        (
            0.01,
            0.99
        )
        for _ in range(N_STRESSES)
    ]

    constraints = {
        "type": "eq",
        "fun": lambda x:
            np.sum(x) - 1.0
    }

    # --------------------------------------------------------
    # Для двух уровней можно использовать SLSQP.
    # --------------------------------------------------------

    result = minimize(
        objective,
        normalize_weights(
            initial_weights
        ),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 200,
            "ftol": 1e-10,
            "disp": True
        }
    )

    weights = normalize_weights(
        result.x
    )

    # Реальные целочисленные доли для N_UNITS
    counts = weights_to_counts(
        weights,
        N_UNITS
    )

    actual_weights = counts_to_weights(
        counts
    )

    print(
        "\nНачальные веса:"
    )
    print(
        initial_weights
    )

    print(
        "\nОптимальные непрерывные веса:"
    )
    print(
        weights
    )

    print(
        "\nРаспределение изделий:"
    )
    print(
        counts
    )

    print(
        "\nФактические веса при N_UNITS:"
    )
    print(
        actual_weights
    )

    print(
        "\nD-критерий:"
    )

    print(
        calculate_d_criterion(
            model,
            stresses,
            actual_weights,
            normalized_times
        )
    )

    return actual_weights, result


# ============================================================
# ЭТАП 3.
# ОПТИМИЗАЦИЯ ВРЕМЕН
# ============================================================


def optimize_times(
    model,
    stresses,
    weights,
    initial_times
):
    """
    Этап 3.

    Оптимизируются времена измерений.

    Нагрузки и веса фиксированы.

    Для каждого уровня нагрузки оптимизируется
    свой набор временных точек.

    Первое время всегда равно 0.
    Последнее время ограничено критическим временем.
    """

    print("\n")
    print("=" * 80)
    print("ЭТАП 3. ОПТИМИЗАЦИЯ ВРЕМЕН")
    print("=" * 80)

    # --------------------------------------------------------
    # Все времена кроме t=0 параметризуются
    # нормированными координатами [0, 1].
    #
    # Чтобы сохранить порядок времен, сортируем
    # значения внутри objective.
    # --------------------------------------------------------

    n_variables = (
        N_STRESSES
        * (N_TIME_POINTS - 1)
    )

    initial_vector = []

    for i in range(N_STRESSES):

        t_limit = get_time_limit(
            model,
            stresses[i]
        )

        current_times = np.asarray(
            initial_times[i],
            dtype=float
        )

        current_times = current_times / t_limit

        current_times = np.clip(
            current_times,
            0.0,
            1.0
        )

        # t=0 не оптимизируем
        initial_vector.extend(
            current_times[1:]
        )

    initial_vector = np.asarray(
        initial_vector
    )

    bounds = [
        (
            1e-4,
            1.0
        )
        for _ in range(n_variables)
    ]

    def vector_to_times(vector):

        result = []

        position = 0

        for i in range(N_STRESSES):

            values = vector[
                position:
                position
                + N_TIME_POINTS
                - 1
            ]

            position += (
                N_TIME_POINTS - 1
            )

            # Сортируем времена
            values = np.sort(
                values
            )

            normalized = np.concatenate(
                [
                    [0.0],
                    values
                ]
            )

            result.append(
                normalized
            )

        return result

    def objective(vector):

        normalized_times = vector_to_times(
            vector
        )

        value = calculate_d_criterion(
            model,
            stresses,
            weights,
            normalized_times
        )

        return -value

    result_global = differential_evolution(
        objective,
        bounds=bounds,
        maxiter=20,
        popsize=8,
        tol=1e-5,
        seed=42,
        polish=False,
        disp=True
    )

    result_local = minimize(
        objective,
        result_global.x,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": 200,
            "ftol": 1e-10
        }
    )

    normalized_times = vector_to_times(
        result_local.x
    )

    # --------------------------------------------------------
    # Переводим в реальные времена
    # --------------------------------------------------------

    optimal_times = []

    for i in range(N_STRESSES):

        optimal_times.append(
            build_times_for_stress(
                model,
                stresses[i],
                normalized_times[i]
            )
        )

    print(
        "\nОптимальные времена:"
    )

    for i in range(N_STRESSES):

        print(
            f"\nНагрузка "
            f"{stresses[i]:.6f}:"
        )

        print(
            optimal_times[i]
        )

        print(
            "Критическое время:",
            critical_time(
                model,
                stresses[i]
            )
        )

    print(
        "\nD-критерий:"
    )

    print(
        -result_local.fun
    )

    return optimal_times, result_local


# ============================================================
# ПРЕОБРАЗОВАНИЕ В НОРМИРОВАННЫЕ ВРЕМЕНА
# ============================================================


def times_to_normalized(
    model,
    stresses,
    times
):
    """
    Переводит реальные времена обратно
    в нормированные.
    """

    normalized = []

    for i, stress in enumerate(stresses):

        t_limit = get_time_limit(
            model,
            stress
        )

        values = (
            np.asarray(
                times[i],
                dtype=float
            )
            / t_limit
        )

        normalized.append(
            np.clip(
                values,
                0.0,
                1.0
            )
        )

    return normalized


# ============================================================
# ФИНАЛЬНАЯ ОЦЕНКА ПЛАНА
# ============================================================


def evaluate_plan(
    model,
    stresses,
    weights,
    times
):
    """
    Финальная оценка оптимального плана.
    """

    normalized_times = times_to_normalized(
        model,
        stresses,
        times
    )

    d_value = calculate_d_criterion(
        model,
        stresses,
        weights,
        normalized_times
    )

    (
        covariates,
        actual_weights,
        times_list,
        counts
    ) = build_plan(
        model,
        stresses,
        weights,
        normalized_times
    )

    imf_calculator = Wiener_IMF(
        model,
        N_UNITS,
        list(stresses),
        list(actual_weights),
        times_list
    )

    imf = np.asarray(
        imf_calculator.getIMF(),
        dtype=float
    )

    imf = (
        imf + imf.T
    ) / 2.0

    sign, logdet = np.linalg.slogdet(
        imf
    )

    determinant = np.linalg.det(
        imf
    )

    return {
        "stresses": np.asarray(
            stresses
        ),
        "weights": np.asarray(
            actual_weights
        ),
        "counts": np.asarray(
            counts
        ),
        "times": times,
        "imf": imf,
        "determinant": determinant,
        "logdet": logdet,
        "sign": sign,
        "d_criterion": d_value
    }


# ============================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================


def save_results(
    filename,
    initial,
    final
):
    """
    Сохраняет результаты в текстовый файл.
    """

    with open(
        filename,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "D-ОПТИМАЛЬНОЕ ПЛАНИРОВАНИЕ "
            "ЭКСПЕРИМЕНТА\n"
        )

        f.write(
            "=" * 90
            + "\n\n"
        )

        f.write(
            "Модель: PowerWithCovariateTrend\n"
        )

        f.write(
            f"theta = {TRUE_THETA.tolist()}\n"
        )

        f.write(
            f"Z0 = {Z0}\n"
        )

        f.write(
            f"N_UNITS = {N_UNITS}\n"
        )

        f.write(
            f"N_TIME_POINTS = {N_TIME_POINTS}\n"
        )

        f.write(
            f"T_MAX = {T_MAX}\n\n"
        )

        # ----------------------------------------------------
        # Начальный план
        # ----------------------------------------------------

        f.write(
            "=" * 90
            + "\n"
        )

        f.write(
            "НАЧАЛЬНЫЙ ПЛАН\n"
        )

        f.write(
            "=" * 90
            + "\n\n"
        )

        f.write(
            "Нагрузки:\n"
        )

        f.write(
            np.array2string(
                initial["stresses"],
                precision=8
            )
            + "\n\n"
        )

        f.write(
            "Веса:\n"
        )

        f.write(
            np.array2string(
                initial["weights"],
                precision=8
            )
            + "\n\n"
        )

        f.write(
            "Количество изделий:\n"
        )

        f.write(
            np.array2string(
                initial["counts"]
            )
            + "\n\n"
        )

        f.write(
            "Времена:\n"
        )

        for i, times in enumerate(
            initial["times"]
        ):

            f.write(
                f"  Уровень {i}: "
                f"{times}\n"
            )

        f.write(
            "\n"
        )

        f.write(
            f"det(I) = "
            f"{initial['determinant']:.12e}\n"
        )

        f.write(
            f"log(det(I)) = "
            f"{initial['logdet']:.12e}\n\n"
        )

        # ----------------------------------------------------
        # Финальный план
        # ----------------------------------------------------

        f.write(
            "=" * 90
            + "\n"
        )

        f.write(
            "ФИНАЛЬНЫЙ D-ОПТИМАЛЬНЫЙ ПЛАН\n"
        )

        f.write(
            "=" * 90
            + "\n\n"
        )

        f.write(
            "Оптимальные нагрузки:\n"
        )

        f.write(
            np.array2string(
                final["stresses"],
                precision=10
            )
            + "\n\n"
        )

        f.write(
            "Оптимальные веса:\n"
        )

        f.write(
            np.array2string(
                final["weights"],
                precision=10
            )
            + "\n\n"
        )

        f.write(
            "Количество изделий:\n"
        )

        f.write(
            np.array2string(
                final["counts"]
            )
            + "\n\n"
        )

        f.write(
            "Оптимальные времена:\n"
        )

        for i, times in enumerate(
            final["times"]
        ):

            f.write(
                f"\n"
                f"Уровень нагрузки "
                f"{i} "
                f"(S={final['stresses'][i]:.10f}):\n"
            )

            f.write(
                np.array2string(
                    np.asarray(times),
                    precision=10
                )
            )

            f.write(
                "\n"
            )

        f.write(
            "\n"
        )

        f.write(
            "Аналитическая ИМФ:\n"
        )

        f.write(
            np.array2string(
                final["imf"],
                precision=10,
                suppress_small=False
            )
        )

        f.write(
            "\n\n"
        )

        f.write(
            f"det(I) = "
            f"{final['determinant']:.12e}\n"
        )

        f.write(
            f"log(det(I)) = "
            f"{final['logdet']:.12e}\n"
        )

        f.write(
            f"D-критерий = "
            f"{final['d_criterion']:.12e}\n"
        )

        # ----------------------------------------------------
        # Улучшение
        # ----------------------------------------------------

        improvement = (
            final["logdet"]
            - initial["logdet"]
        )

        determinant_ratio = (
            final["determinant"]
            / initial["determinant"]
        )

        f.write(
            "\n"
            + "=" * 90
            + "\n"
        )

        f.write(
            "УЛУЧШЕНИЕ D-ПЛАНА\n"
        )

        f.write(
            "=" * 90
            + "\n\n"
        )

        f.write(
            f"Изменение log(det): "
            f"{improvement:.12e}\n"
        )

        f.write(
            f"Отношение определителей: "
            f"{determinant_ratio:.12e}\n"
        )


# ============================================================
# MAIN
# ============================================================


def main():

    print("=" * 80)
    print(
        "ПОШАГОВОЕ D-ОПТИМАЛЬНОЕ "
        "ПЛАНИРОВАНИЕ"
    )
    print("=" * 80)

    model = create_model()

    # --------------------------------------------------------
    # Начальные времена.
    #
    # Равномерная сетка до критического времени
    # для каждого уровня нагрузки.
    # --------------------------------------------------------

    initial_times = []

    initial_normalized_times = (
        np.linspace(
            0.0,
            1.0,
            N_TIME_POINTS
        )
        for _ in range(
            N_STRESSES
        )
    )

    initial_normalized_times = list(
        initial_normalized_times
    )

    for i in range(
        N_STRESSES
    ):

        initial_times.append(
            build_times_for_stress(
                model,
                INITIAL_STRESSES[i],
                initial_normalized_times[i]
            )
        )

    # --------------------------------------------------------
    # Начальный D-план
    # --------------------------------------------------------

    initial_result = evaluate_plan(
        model,
        INITIAL_STRESSES,
        INITIAL_WEIGHTS,
        initial_times
    )

    print(
        "\nНачальный D-критерий:"
    )

    print(
        initial_result[
            "d_criterion"
        ]
    )

    # --------------------------------------------------------
    # ЭТАП 1 — НАГРУЗКИ
    # --------------------------------------------------------

    optimized_stresses, _ = (
        optimize_stresses(
            model,
            INITIAL_STRESSES,
            INITIAL_WEIGHTS,
            initial_normalized_times
        )
    )

    # Времена после изменения нагрузки
    # перестраиваем относительно новых
    # критических моментов.

    times_after_stress = []

    for i in range(
        N_STRESSES
    ):

        times_after_stress.append(
            build_times_for_stress(
                model,
                optimized_stresses[i],
                initial_normalized_times[i]
            )
        )

    # --------------------------------------------------------
    # ЭТАП 2 — ВЕСА
    # --------------------------------------------------------

    optimized_weights, _ = (
        optimize_weights(
            model,
            optimized_stresses,
            INITIAL_WEIGHTS,
            initial_normalized_times
        )
    )

    # --------------------------------------------------------
    # ЭТАП 3 — ВРЕМЕНА
    # --------------------------------------------------------

    optimized_times, _ = (
        optimize_times(
            model,
            optimized_stresses,
            optimized_weights,
            times_after_stress
        )
    )

    # --------------------------------------------------------
    # ФИНАЛЬНАЯ ОЦЕНКА
    # --------------------------------------------------------

    final_result = evaluate_plan(
        model,
        optimized_stresses,
        optimized_weights,
        optimized_times
    )

    # --------------------------------------------------------
    # Вывод
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print(
        "ФИНАЛЬНЫЙ РЕЗУЛЬТАТ"
    )
    print("=" * 80)

    print(
        "\nНагрузки:"
    )

    print(
        final_result[
            "stresses"
        ]
    )

    print(
        "\nВеса:"
    )

    print(
        final_result[
            "weights"
        ]
    )

    print(
        "\nКоличество изделий:"
    )

    print(
        final_result[
            "counts"
        ]
    )

    print(
        "\nВремена:"
    )

    for i, times in enumerate(
        final_result["times"]
    ):

        print(
            f"  S = "
            f"{final_result['stresses'][i]:.6f}:"
        )

        print(
            "   ",
            times
        )

    print(
        "\nАналитическая ИМФ:"
    )

    print(
        final_result[
            "imf"
        ]
    )

    print(
        "\ndet(I):"
    )

    print(
        final_result[
            "determinant"
        ]
    )

    print(
        "\nlog(det(I)):"
    )

    print(
        final_result[
            "logdet"
        ]
    )

    print(
        "\nУлучшение log(det):"
    )

    print(
        final_result["logdet"]
        - initial_result["logdet"]
    )

    # --------------------------------------------------------
    # Сохранение
    # --------------------------------------------------------

    save_results(
        "optimal_plan_results1.txt",
        initial_result,
        final_result
    )

    print(
        "\nРезультаты сохранены:"
    )

    print(
        "optimal_plan_results1.txt"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()