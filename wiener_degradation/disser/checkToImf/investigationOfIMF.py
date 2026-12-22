"""
Исследование сходимости аналитической ИМФ.
Модель:  PowerWithCovariateTrend
Параметры:  theta = [sigma, mu, gamma, beta]
Исследуется сходимость:  Cov(theta_hat) -> inverse(I(theta))
где:
    I(theta)       - аналитическая ИМФ Wiener_IMF
    Cov(theta_hat) - эмпирическая ковариационная матрица оценок
Дополнительно рассчитывается:
    empirical_IMF = Cov(theta_hat)^(-1) и сравниваются определители:

    det(I_analytical)
    det(I_empirical)

Результаты сохраняются в:
    cond_imf_results.txt
"""

import numpy as np
import matplotlib.pyplot as plt

from wiener_degradation import (
    WienerModel,
    PowerWithCovariateTrend,
    DegradationDataGenerator,
    ParameterEstimator,
    Wiener_IMF,
)


# ============================================================
# ПАРАМЕТРЫ ИССЛЕДОВАНИЯ
# ============================================================

# Истинные параметры модели
X_TRUE = np.array([
    0.2,      # sigma
    0.5,      # mu
    1.3,      # gamma
    -0.15,    # beta
])

Z0 = 15

# Ковариаты и их веса
COVARIATES = [0.5, 2.5]
WEIGHTS = [0.5, 0.5]

MAX_TIME = 20
MOMENTS_COUNT = 21

# Количество Monte-Carlo реализаций
N_REPLICATIONS = 100

# Объёмы выборки
M_VALUES = [20]

# Начальное приближение для MLE
X0 = [0.5, 0.5, 1.8, 0.8]

# ============================================================
# ПОДГОТОВКА ПЛАНА НАБЛЮДЕНИЙ
# ============================================================

def make_plan(model, M):
    """
    Формирует time и cov_list так же,
    как в basic_usage.py.
    """

    times_list = []
    cov_list = []

    count_per_group = [
        int(M * WEIGHTS[i])
        for i in range(len(WEIGHTS) - 1)
    ]

    count_per_group.append(
        M - sum(count_per_group)
    )

    times = np.linspace(
        0,
        MAX_TIME,
        MOMENTS_COUNT
    )

    for i in range(len(COVARIATES)):

        t_max = min(
            MAX_TIME,
            model.inv_f_ro(
                Z0,
                COVARIATES[i]
            )
        )

        times_cur = [
            t for t in times
            if t <= t_max
        ]

        for _ in range(count_per_group[i]):
            times_list.append(times_cur)
            cov_list.append(COVARIATES[i])

    print(times_list, сov_list)
    return times_list, cov_list


# ============================================================
# АНАЛИТИЧЕСКАЯ ИМФ
# ============================================================

def calculate_analytical_imf(model, M, times_list):
    """
    Аналитическая ИМФ рассчитывается один раз
    для каждого M.

    Не нужно рассчитывать её внутри Monte-Carlo.
    """

    imf_calculator = Wiener_IMF(
        model,
        M,
        COVARIATES,
        WEIGHTS,
        times_list
    )

    analytical_imf = np.asarray(
        imf_calculator.getIMF(),
        dtype=float
    )

    return analytical_imf


# ============================================================
# MONTE CARLO ДЛЯ ОДНОГО M
# ============================================================

def run_monte_carlo(
    model,
    generator,
    estimator,
    M,
    times_list,
    cov_list,
    n_replications
):
    """
    Выполняет Monte-Carlo эксперимент
    и возвращает оценки параметров.
    """

    estimates = np.empty(
        (n_replications, 4),
        dtype=float
    )

    for k in range(n_replications):

        # ----------------------------------------------------
        # ВАЖНО:
        # estimator.estimate() изменяет model.x.
        # Поэтому перед каждой новой генерацией
        # возвращаем истинные параметры.
        # ----------------------------------------------------

        model.set_params(
            X_TRUE.tolist()
        )

        sample = generator.generate_power_with_covariate(
            M=M,
            x=X_TRUE.tolist(),
            z0=Z0,
            covariate=cov_list,
            time=times_list
        )

        estimated = estimator.estimate(
            X0,
            sample
        )

        estimates[k, :] = np.asarray(
            estimated,
            dtype=float
        )

        if (
            (k + 1) % 50 == 0
            or k == 0
        ):
            print(
                f"      MC {k + 1:4d}/{n_replications}"
            )

    return estimates


# ============================================================
# МЕТРИКИ СХОДИМОСТИ
# ============================================================

def calculate_metrics(
    empirical_cov,
    theoretical_cov
):
    """
    Метрики сравнения эмпирической
    и теоретической ковариационных матриц.
    """

    diff = (
        empirical_cov
        - theoretical_cov
    )

    # Абсолютная ошибка по норме Фробениуса
    frobenius_error = np.linalg.norm(
        diff,
        ord="fro"
    )

    # Норма теоретической матрицы
    theoretical_norm = np.linalg.norm(
        theoretical_cov,
        ord="fro"
    )

    # Относительная ошибка
    relative_frobenius_error = (
        frobenius_error
        / theoretical_norm
    )

    # Максимальная ошибка элемента
    max_absolute_error = np.max(
        np.abs(diff)
    )

    # Относительная ошибка диагонали
    diagonal_relative_error = np.abs(
        np.diag(diff)
        / np.diag(theoretical_cov)
    )

    return {
        "frobenius_error":
            frobenius_error,

        "relative_frobenius_error":
            relative_frobenius_error,

        "max_absolute_error":
            max_absolute_error,

        "diagonal_relative_error":
            diagonal_relative_error,
    }


# ============================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В TXT
# ============================================================

def save_results(
    results,
    filename="imf_results.txt"
):
    """
    Сохраняет все результаты исследования
    в текстовый файл.
    """

    with open(
        filename,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "ИССЛЕДОВАНИЕ СХОДИМОСТИ ИМФ\n"
        )

        f.write(
            "=" * 90 + "\n\n"
        )

        f.write(
            "Модель: PowerWithCovariateTrend\n"
        )

        f.write(
            "Параметры: [sigma, mu, gamma, beta]\n"
        )

        f.write(
            f"Истинные параметры: "
            f"{X_TRUE.tolist()}\n"
        )

        f.write(
            f"Z0 = {Z0}\n"
        )

        f.write(
            f"Ковариаты = {COVARIATES}\n"
        )

        f.write(
            f"Веса = {WEIGHTS}\n"
        )

        f.write(
            f"Monte-Carlo реализаций = "
            f"{N_REPLICATIONS}\n"
        )

        f.write(
            "\n"
        )

        # ====================================================
        # РЕЗУЛЬТАТЫ ДЛЯ КАЖДОГО M
        # ====================================================

        for result in results:

            M = result["M"]

            f.write(
                "\n"
                + "=" * 90
                + "\n"
            )

            f.write(
                f"M = {M}\n"
            )

            f.write(
                "=" * 90
                + "\n\n"
            )

            # ------------------------------------------------
            # Средняя оценка
            # ------------------------------------------------

            f.write(
                "Средняя оценка параметров:\n"
            )

            f.write(
                np.array2string(
                    result["mean_estimate"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Смещение
            # ------------------------------------------------

            f.write(
                "Смещение:\n"
            )

            f.write(
                np.array2string(
                    result["bias"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Аналитическая ИМФ
            # ------------------------------------------------

            f.write(
                "АНАЛИТИЧЕСКАЯ ИМФ:\n"
            )

            f.write(
                np.array2string(
                    result["analytical_imf"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Определитель аналитической ИМФ
            # ------------------------------------------------

            f.write(
                "Определитель аналитической ИМФ:\n"
            )

            f.write(
                f"{result['det_analytical_imf']:.12e}\n"
            )

            f.write(
                "\n"
            )

            f.write(
                "log(det) аналитической ИМФ:\n"
            )

            f.write(
                f"{result['logdet_analytical_imf']:.12e}\n"
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Теоретическая ковариация
            # ------------------------------------------------

            f.write(
                "ТЕОРЕТИЧЕСКАЯ КОВАРИАЦИЯ "
                "I^(-1):\n"
            )

            f.write(
                np.array2string(
                    result["theoretical_cov"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Эмпирическая ковариация
            # ------------------------------------------------

            f.write(
                "ЭМПИРИЧЕСКАЯ КОВАРИАЦИОННАЯ "
                "МАТРИЦА:\n"
            )

            f.write(
                np.array2string(
                    result["empirical_cov"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Эмпирическая ИМФ
            # ------------------------------------------------

            f.write(
                "ЭМПИРИЧЕСКАЯ ИМФ = Cov^(-1):\n"
            )

            f.write(
                np.array2string(
                    result["empirical_imf"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Определитель эмпирической ИМФ
            # ------------------------------------------------

            f.write(
                "Определитель эмпирической ИМФ:\n"
            )

            f.write(
                f"{result['det_empirical_imf']:.12e}\n"
            )

            f.write(
                "\n"
            )

            f.write(
                "log(det) эмпирической ИМФ:\n"
            )

            f.write(
                f"{result['logdet_empirical_imf']:.12e}\n"
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Сравнение определителей
            # ------------------------------------------------

            f.write(
                "Отношение определителей:\n"
            )

            f.write(
                "det(empirical IMF) / "
                "det(analytical IMF) = "
            )

            f.write(
                f"{result['det_ratio']:.12e}\n"
            )

            f.write(
                "\n"
            )

            f.write(
                "Разность log(det):\n"
            )

            f.write(
                f"{result['logdet_difference']:.12e}\n"
            )

            f.write(
                "\n\n"
            )

            # ------------------------------------------------
            # Метрики
            # ------------------------------------------------

            metrics = result["metrics"]

            f.write(
                "МЕТРИКИ СХОДИМОСТИ\n"
            )

            f.write(
                "-" * 90
                + "\n"
            )

            f.write(
                "Ошибка Фробениуса:\n"
            )

            f.write(
                f"{metrics['frobenius_error']:.12e}\n\n"
            )

            f.write(
                "Относительная ошибка "
                "Фробениуса:\n"
            )

            f.write(
                f"{metrics['relative_frobenius_error']:.12e}\n\n"
            )

            f.write(
                "Максимальная абсолютная "
                "ошибка элемента:\n"
            )

            f.write(
                f"{metrics['max_absolute_error']:.12e}\n\n"
            )

            f.write(
                "Относительная ошибка "
                "диагональных элементов:\n"
            )

            f.write(
                np.array2string(
                    metrics[
                        "diagonal_relative_error"
                    ],
                    precision=10
                )
            )

            f.write(
                "\n\n"
            )

    print(
        f"\nРезультаты сохранены в файл: "
        f"{filename}"
    )


# ============================================================
# ОСНОВНОЙ ЭКСПЕРИМЕНТ
# ============================================================

def run_experiment():

    print("=" * 80)
    print(
        "ИССЛЕДОВАНИЕ СХОДИМОСТИ ИМФ"
    )
    print(
        "Степенная модель с ковариатами"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # Создаём модель один раз
    # --------------------------------------------------------

    trend = PowerWithCovariateTrend()

    model = WienerModel(
        x=X_TRUE.tolist(),
        trend=trend,
        z0=Z0
    )

    generator = DegradationDataGenerator(
        model
    )

    estimator = ParameterEstimator(
        model
    )

    results = []

    for M in M_VALUES:

        print("\n" + "=" * 80)
        print(f"M = {M}")
        print("=" * 80)

        # ----------------------------------------------------
        # 1. План наблюдений
        # ----------------------------------------------------

        model.set_params(
            X_TRUE.tolist()
        )

        times_list, cov_list = make_plan(
            model,
            M
        )

        # ----------------------------------------------------
        # 2. Аналитическая ИМФ
        # ----------------------------------------------------

        print(
            "\nРасчёт аналитической ИМФ..."
        )

        analytical_imf = (
            calculate_analytical_imf(
                model,
                M,
                times_list
            )
        )

        # ----------------------------------------------------
        # Определитель аналитической ИМФ
        # ----------------------------------------------------

        sign_a, logdet_a = (
            np.linalg.slogdet(
                analytical_imf
            )
        )

        det_analytical_imf = (
            np.linalg.det(
                analytical_imf
            )
        )

        # ----------------------------------------------------
        # Теоретическая ковариация
        # ----------------------------------------------------

        theoretical_cov = (
            np.linalg.inv(
                analytical_imf
            )
        )

        print(
            "\nАналитическая ИМФ:"
        )

        print(
            analytical_imf
        )

        print(
            "\nОпределитель аналитической ИМФ:"
        )

        print(
            det_analytical_imf
        )

        # ----------------------------------------------------
        # 3. Monte Carlo
        # ----------------------------------------------------

        print(
            f"\nЗапуск {N_REPLICATIONS} "
            f"Monte-Carlo реализаций..."
        )

        estimates = run_monte_carlo(
            model,
            generator,
            estimator,
            M,
            times_list,
            cov_list,
            N_REPLICATIONS
        )

        # ----------------------------------------------------
        # 4. Проверяем оценки
        # ----------------------------------------------------

        valid_mask = np.all(
            np.isfinite(estimates),
            axis=1
        )

        valid_estimates = (
            estimates[valid_mask]
        )

        invalid_count = (
            len(estimates)
            - len(valid_estimates)
        )

        if len(valid_estimates) < 2:

            raise RuntimeError(
                f"Для M={M} недостаточно "
                f"корректных оценок параметров."
            )

        # ----------------------------------------------------
        # 5. Эмпирическая ковариация
        # ----------------------------------------------------

        empirical_cov = np.cov(
            valid_estimates,
            rowvar=False,
            ddof=1
        )

        # ----------------------------------------------------
        # 6. Эмпирическая ИМФ
        # ----------------------------------------------------

        empirical_imf = (
            np.linalg.inv(
                empirical_cov
            )
        )

        # ----------------------------------------------------
        # 7. Определитель эмпирической ИМФ
        # ----------------------------------------------------

        det_empirical_imf = (
            np.linalg.det(
                empirical_imf
            )
        )

        sign_e, logdet_e = (
            np.linalg.slogdet(
                empirical_imf
            )
        )

        # ----------------------------------------------------
        # 8. Сравнение определителей
        # ----------------------------------------------------

        det_ratio = (
            det_empirical_imf
            / det_analytical_imf
        )

        logdet_difference = (
            logdet_e
            - logdet_a
        )

        # ----------------------------------------------------
        # 9. Средняя оценка
        # ----------------------------------------------------

        mean_estimate = np.mean(
            valid_estimates,
            axis=0
        )

        bias = (
            mean_estimate
            - X_TRUE
        )

        # ----------------------------------------------------
        # 10. Метрики сходимости
        # ----------------------------------------------------

        metrics = calculate_metrics(
            empirical_cov,
            theoretical_cov
        )

        # ----------------------------------------------------
        # 11. Сохраняем всё
        # ----------------------------------------------------

        result = {

            "M": M,

            "analytical_imf":
                analytical_imf,

            "det_analytical_imf":
                det_analytical_imf,

            "logdet_analytical_imf":
                logdet_a,

            "theoretical_cov":
                theoretical_cov,

            "empirical_cov":
                empirical_cov,

            "empirical_imf":
                empirical_imf,

            "det_empirical_imf":
                det_empirical_imf,

            "logdet_empirical_imf":
                logdet_e,

            "det_ratio":
                det_ratio,

            "logdet_difference":
                logdet_difference,

            "mean_estimate":
                mean_estimate,

            "bias":
                bias,

            "metrics":
                metrics,

            "valid_replications":
                len(valid_estimates),

            "invalid_replications":
                invalid_count,
        }

        results.append(
            result
        )

        # ----------------------------------------------------
        # 12. Вывод в консоль
        # ----------------------------------------------------

        print(
            "\nСредняя оценка параметров:"
        )
        print(
            mean_estimate
        )

        print(
            "\nСмещение:"
        )
        print(
            bias
        )

        print(
            "\nЭмпирическая ковариационная матрица:"
        )
        print(
            empirical_cov
        )

        print(
            "\nЭмпирическая ИМФ:"
        )
        print(
            empirical_imf
        )

        print(
            "\nОпределитель аналитической ИМФ:"
        )
        print(
            f"{det_analytical_imf:.10e}"
        )

        print(
            "\nОпределитель эмпирической ИМФ:"
        )
        print(
            f"{det_empirical_imf:.10e}"
        )

        print(
            "\nОтношение определителей:"
        )
        print(
            f"{det_ratio:.10e}"
        )

        print(
            "\nОтносительная ошибка "
            "Фробениуса:"
        )

        print(
            metrics[
                "relative_frobenius_error"
            ]
        )

    return results


# ============================================================
# ГРАФИК СХОДИМОСТИ
# ============================================================

def plot_convergence(results):

    M = np.array([
        r["M"]
        for r in results
    ])

    frobenius = np.array([
        r["metrics"][
            "relative_frobenius_error"
        ]
        for r in results
    ])

    max_error = np.array([
        r["metrics"][
            "max_absolute_error"
        ]
        for r in results
    ])

    det_ratio = np.array([
        r["det_ratio"]
        for r in results
    ])

    # --------------------------------------------------------
    # 1. Относительная ошибка матриц
    # --------------------------------------------------------

    plt.figure(
        figsize=(9, 6)
    )

    plt.loglog(
        M,
        frobenius,
        marker="o"
    )

    plt.xlabel("M")

    plt.ylabel(
        r"$||\hat{Cov} - I^{-1}||_F / ||I^{-1}||_F$"
    )

    plt.title(
        "Сходимость ковариационной матрицы"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.show()

    # --------------------------------------------------------
    # 2. Максимальная ошибка
    # --------------------------------------------------------

    plt.figure(
        figsize=(9, 6)
    )

    plt.loglog(
        M,
        max_error,
        marker="o"
    )

    plt.xlabel("M")

    plt.ylabel(
        "Максимальная абсолютная ошибка"
    )

    plt.title(
        "Максимальная ошибка элементов матрицы"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.show()

    # --------------------------------------------------------
    # 3. Отношение определителей
    # --------------------------------------------------------

    plt.figure(
        figsize=(9, 6)
    )

    plt.semilogx(
        M,
        det_ratio,
        marker="o"
    )

    plt.axhline(
        1.0,
        linestyle="--"
    )

    plt.xlabel("M")

    plt.ylabel(
        "det(empirical IMF) / det(analytical IMF)"
    )

    plt.title(
        "Сходимость определителя ИМФ"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.show()


# ============================================================
# ТОЧКА ВХОДА
# ============================================================

if __name__ == "__main__":

    results = run_experiment()

    # --------------------------------------------------------
    # Сохраняем подробный текстовый отчёт
    # --------------------------------------------------------

    save_results(
        results,
        "imf_results.txt"
    )

    # --------------------------------------------------------
    # Строим графики
    # --------------------------------------------------------

    plot_convergence(
        results
    )