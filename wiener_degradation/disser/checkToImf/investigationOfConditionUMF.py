"""
Исследование сходимости условной аналитической ИМФ.

Модель:
    LinearWithCovariateTrend

Параметры:
    theta = [sigma, mu, beta]

Основная проверка:
    Cov(theta_hat) -> I(theta)^(-1)

Дополнительная проверка:
    Cov(theta_hat)^(-1) -> I(theta)

Сравниваются:
    1. аналитическая ИМФ;
    2. теоретическая ковариация I^(-1);
    3. эмпирическая ковариация оценок;
    4. эмпирическая ИМФ = Cov^(-1);
    5. определители и log(det);
    6. отдельные элементы I14, I24, I44.

Результаты сохраняются в:
    cond_imf_results.txt
"""

import numpy as np
import matplotlib.pyplot as plt

from wiener_degradation import (
    WienerModel,
    LinearWithCovariateTrend,
    DegradationDataGenerator,
    ParameterEstimator,
    Wiener_ConditionIMF,
)


# ============================================================
# ПАРАМЕТРЫ ИССЛЕДОВАНИЯ
# ============================================================

X_TRUE = np.array([
    0.2,      # sigma
    0.5,      # mu
    -0.15,    # beta
], dtype=float)

Z0 = 12

COVARIATES = [0.5, 2.5]
WEIGHTS = [0.5, 0.5]

MAX_TIME = 20
MOMENTS_COUNT = 21

N_REPLICATIONS = 1000

M_VALUES = [20, 50, 100, 500]

X0 = np.array([
    0.2,
    0.5,
    -0.25
], dtype=float)


# ============================================================
# ПЛАН НАБЛЮДЕНИЙ
# ============================================================

def make_plan(model, M):
    """
    Формирует план наблюдений.

    Для каждой группы ковариат используется
    свой максимально допустимый момент времени,
    определяемый через inv_f_ro(Z0, cov).

    Возвращаются:
        times_list
        cov_list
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
        0.0,
        MAX_TIME,
        MOMENTS_COUNT
    )

    for i, covariate in enumerate(COVARIATES):

        t_max = min(
            MAX_TIME,
            model.inv_f_ro(
                Z0,
                covariate
            )
        )

        times_cur = [
            t for t in times
            if t <= t_max
        ]

        for _ in range(count_per_group[i]):
            times_list.append(
                list(times_cur)
            )
            cov_list.append(
                covariate
            )
    return times_list, cov_list


# ============================================================
# АНАЛИТИЧЕСКАЯ УСЛОВНАЯ ИМФ
# ============================================================

def calculate_analytical_imf(
    model,
    M,
    times_list
):
    """
    Рассчитывает условную аналитическую ИМФ
    для заданного плана наблюдений.
    """

    imf_calculator = Wiener_ConditionIMF(
        model,
        M,
        COVARIATES,
        WEIGHTS,
        times_list,
        Z0
    )

    analytical_imf = np.asarray(
        imf_calculator.getIMF(),
        dtype=float
    )

    return analytical_imf


# ============================================================
# MONTE CARLO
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
    Выполняет Monte-Carlo эксперимент.

    Возвращает массив оценок:
        shape = (n_replications, 3)
    """

    estimates = np.full(
        (n_replications, 3),
        np.nan,
        dtype=float
    )

    for k in range(n_replications):

        # После предыдущей оценки model.x мог измениться.
        # Перед генерацией возвращаем истинные параметры.
        model.set_params(
            X_TRUE.tolist()
        )

        sample = (
            generator.generate_linear_with_covariate(
                M=M,
                x=X_TRUE.tolist(),
                z0=Z0,
                covariate=cov_list,
                time=times_list
            )
        )

        estimated = (
            estimator.estimate_conditional(
                X0.tolist(),
                sample
            )
        )

        estimated = np.asarray(
            estimated,
            dtype=float
        )

        if (
            estimated.shape == (3,)
            and np.all(np.isfinite(estimated))
        ):
            estimates[k] = estimated

        if (
            (k + 1) % 100 == 0
            or k == 0
        ):
            print(
                f"      MC {k + 1:5d}/{n_replications}"
            )

    return estimates


# ============================================================
# ПРОВЕРКА МАТРИЦ
# ============================================================

def matrix_diagnostics(matrix):
    """
    Диагностика симметричности и положительной
    определённости матрицы.
    """

    matrix = np.asarray(
        matrix,
        dtype=float
    )

    symmetry_error = np.linalg.norm(
        matrix - matrix.T,
        ord="fro"
    )

    eigenvalues = np.linalg.eigvalsh(
        (matrix + matrix.T) / 2.0
    )

    return {
        "symmetry_error": symmetry_error,
        "min_eigenvalue": np.min(eigenvalues),
        "positive_definite": np.all(
            eigenvalues > 0
        ),
    }


# ============================================================
# МЕТРИКИ СРАВНЕНИЯ МАТРИЦ
# ============================================================

def calculate_matrix_metrics(
    empirical,
    theoretical
):
    """
    Метрики сравнения двух матриц.

    Основные метрики:
        ||A-B||_F
        ||A-B||_F / ||B||_F
        max |a_ij-b_ij|
        относительные ошибки диагонали.
    """

    empirical = np.asarray(
        empirical,
        dtype=float
    )

    theoretical = np.asarray(
        theoretical,
        dtype=float
    )

    diff = empirical - theoretical

    frobenius_error = np.linalg.norm(
        diff,
        ord="fro"
    )

    theoretical_norm = np.linalg.norm(
        theoretical,
        ord="fro"
    )

    relative_frobenius_error = (
        frobenius_error
        / theoretical_norm
    )

    max_absolute_error = np.max(
        np.abs(diff)
    )

    diagonal_relative_error = (
        np.abs(
            np.diag(diff)
            / np.diag(theoretical)
        )
    )

    # Максимальная относительная ошибка
    # по всем элементам.
    denominator = np.abs(theoretical)

    relative_element_error = np.zeros_like(
        denominator
    )

    nonzero = denominator > 0

    relative_element_error[nonzero] = (
        np.abs(diff[nonzero])
        / denominator[nonzero]
    )

    max_relative_element_error = np.max(
        relative_element_error[nonzero]
    )

    return {
        "frobenius_error":
            frobenius_error,

        "relative_frobenius_error":
            relative_frobenius_error,

        "max_absolute_error":
            max_absolute_error,

        "max_relative_element_error":
            max_relative_element_error,

        "diagonal_relative_error":
            diagonal_relative_error,
    }


# ============================================================
# ОТДЕЛЬНЫЕ β-СВЯЗАННЫЕ ЭЛЕМЕНТЫ
# ============================================================

def beta_elements(matrix):
    """
    Для матрицы [sigma, mu, beta]:

        I14 -> [0, 2]
        I24 -> [1, 2]
        I44 -> [2, 2]
    """

    matrix = np.asarray(
        matrix,
        dtype=float
    )

    return {
        "I14": matrix[0, 2],
        "I24": matrix[1, 2],
        "I44": matrix[2, 2],
    }


def calculate_beta_metrics(
    empirical_imf,
    analytical_imf
):
    """
    Отдельное сравнение элементов,
    связанных с beta.
    """

    emp = beta_elements(
        empirical_imf
    )

    ana = beta_elements(
        analytical_imf
    )

    result = {}

    for name in ["I14", "I24", "I44"]:

        absolute_error = (
            emp[name] - ana[name]
        )

        denominator = abs(
            ana[name]
        )

        if denominator > 0:
            relative_error = (
                abs(absolute_error)
                / denominator
            )
        else:
            relative_error = np.nan

        result[name] = {
            "analytical": ana[name],
            "empirical": emp[name],
            "absolute_error": absolute_error,
            "relative_error": relative_error,
        }

    return result


# ============================================================
# ОПРЕДЕЛИТЕЛЬ
# ============================================================

def calculate_determinant(matrix):
    """
    Возвращает det и log(det).

    Использование slogdet позволяет контролировать
    знак определителя.
    """

    sign, logdet = np.linalg.slogdet(
        matrix
    )

    det = np.linalg.det(
        matrix
    )

    return {
        "sign": sign,
        "det": det,
        "logdet": logdet,
    }


# ============================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================

def save_results(
    results,
    filename="cond_imf_results.txt"
):

    with open(
        filename,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "ИССЛЕДОВАНИЕ СХОДИМОСТИ "
            "УСЛОВНОЙ ИМФ\n"
        )

        f.write("=" * 90 + "\n\n")

        f.write(
            "Модель: LinearWithCovariateTrend\n"
        )

        f.write(
            "Параметры: [sigma, mu, beta]\n"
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

        f.write("\n")

        for result in results:

            M = result["M"]

            f.write("\n" + "=" * 90 + "\n")
            f.write(f"M = {M}\n")
            f.write("=" * 90 + "\n\n")

            f.write(
                f"Корректных реализаций: "
                f"{result['valid_replications']}\n"
            )

            f.write(
                f"Некорректных реализаций: "
                f"{result['invalid_replications']}\n\n"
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
                    precision=10
                )
            )

            f.write("\n\n")

            # ------------------------------------------------
            # Смещение
            # ------------------------------------------------

            f.write("Смещение:\n")

            f.write(
                np.array2string(
                    result["bias"],
                    precision=10
                )
            )

            f.write("\n\n")

            # ------------------------------------------------
            # Аналитическая ИМФ
            # ------------------------------------------------

            f.write(
                "АНАЛИТИЧЕСКАЯ УСЛОВНАЯ ИМФ:\n"
            )

            f.write(
                np.array2string(
                    result["analytical_imf"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write("\n\n")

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

            f.write("\n\n")

            # ------------------------------------------------
            # Эмпирическая ковариация
            # ------------------------------------------------

            f.write(
                "ЭМПИРИЧЕСКАЯ КОВАРИАЦИЯ:\n"
            )

            f.write(
                np.array2string(
                    result["empirical_cov"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write("\n\n")

            # ------------------------------------------------
            # Эмпирическая ИМФ
            # ------------------------------------------------

            f.write(
                "ЭМПИРИЧЕСКАЯ ИМФ = "
                "Cov(theta_hat)^(-1):\n"
            )

            f.write(
                np.array2string(
                    result["empirical_imf"],
                    precision=10,
                    suppress_small=False
                )
            )

            f.write("\n\n")

            # ------------------------------------------------
            # Метрики ковариации
            # ------------------------------------------------

            cov_metrics = (
                result["covariance_metrics"]
            )

            f.write(
                "СРАВНЕНИЕ КОВАРИАЦИОННЫХ МАТРИЦ\n"
            )

            f.write("-" * 90 + "\n")

            f.write(
                "Ошибка Фробениуса:\n"
            )

            f.write(
                f"{cov_metrics['frobenius_error']:.12e}\n"
            )

            f.write(
                "Относительная ошибка Фробениуса:\n"
            )

            f.write(
                f"{cov_metrics['relative_frobenius_error']:.12e}\n"
            )

            f.write(
                "Максимальная абсолютная ошибка:\n"
            )

            f.write(
                f"{cov_metrics['max_absolute_error']:.12e}\n"
            )

            f.write(
                "Максимальная относительная ошибка "
                "элемента:\n"
            )

            f.write(
                f"{cov_metrics['max_relative_element_error']:.12e}\n"
            )

            f.write(
                "Относительная ошибка диагонали:\n"
            )

            f.write(
                np.array2string(
                    cov_metrics[
                        "diagonal_relative_error"
                    ],
                    precision=10
                )
            )

            f.write("\n\n")

            # ------------------------------------------------
            # Метрики ИМФ
            # ------------------------------------------------

            imf_metrics = (
                result["imf_metrics"]
            )

            f.write(
                "СРАВНЕНИЕ ИМФ\n"
            )

            f.write("-" * 90 + "\n")

            f.write(
                "Ошибка Фробениуса:\n"
            )

            f.write(
                f"{imf_metrics['frobenius_error']:.12e}\n"
            )

            f.write(
                "Относительная ошибка Фробениуса:\n"
            )

            f.write(
                f"{imf_metrics['relative_frobenius_error']:.12e}\n"
            )

            f.write(
                "Максимальная абсолютная ошибка:\n"
            )

            f.write(
                f"{imf_metrics['max_absolute_error']:.12e}\n"
            )

            f.write(
                "Максимальная относительная ошибка "
                "элемента:\n"
            )

            f.write(
                f"{imf_metrics['max_relative_element_error']:.12e}\n"
            )

            f.write(
                "Относительная ошибка диагонали:\n"
            )

            f.write(
                np.array2string(
                    imf_metrics[
                        "diagonal_relative_error"
                    ],
                    precision=10
                )
            )

            f.write("\n\n")

            # ------------------------------------------------
            # β-элементы
            # ------------------------------------------------

            f.write(
                "ЭЛЕМЕНТЫ, СВЯЗАННЫЕ С beta\n"
            )

            f.write("-" * 90 + "\n")

            for name in [
                "I14",
                "I24",
                "I44"
            ]:

                item = (
                    result["beta_metrics"][name]
                )

                f.write(
                    f"{name}:\n"
                )

                f.write(
                    f"  аналитический = "
                    f"{item['analytical']:.12e}\n"
                )

                f.write(
                    f"  эмпирический   = "
                    f"{item['empirical']:.12e}\n"
                )

                f.write(
                    f"  абсолютная ошибка = "
                    f"{item['absolute_error']:.12e}\n"
                )

                f.write(
                    f"  относительная ошибка = "
                    f"{item['relative_error']:.12e}\n"
                )

            f.write("\n")

            # ------------------------------------------------
            # Определители
            # ------------------------------------------------

            f.write(
                "ОПРЕДЕЛИТЕЛИ\n"
            )

            f.write("-" * 90 + "\n")

            f.write(
                f"det(I) = "
                f"{result['det_analytical']:.12e}\n"
            )

            f.write(
                f"log(det(I)) = "
                f"{result['logdet_analytical']:.12e}\n"
            )

            f.write(
                f"det(I_emp) = "
                f"{result['det_empirical']:.12e}\n"
            )

            f.write(
                f"log(det(I_emp)) = "
                f"{result['logdet_empirical']:.12e}\n"
            )

            f.write(
                f"det(I_emp)/det(I) = "
                f"{result['det_ratio']:.12e}\n"
            )

            f.write(
                f"log(det(I_emp)) - log(det(I)) = "
                f"{result['logdet_difference']:.12e}\n"
            )

            f.write("\n")

            # ------------------------------------------------
            # Диагностика матриц
            # ------------------------------------------------

            f.write(
                "ДИАГНОСТИКА МАТРИЦ\n"
            )

            f.write("-" * 90 + "\n")

            for matrix_name, key in [
                (
                    "Аналитическая ИМФ",
                    "analytical_imf_diagnostics"
                ),
                (
                    "Теоретическая ковариация",
                    "theoretical_cov_diagnostics"
                ),
                (
                    "Эмпирическая ИМФ",
                    "empirical_imf_diagnostics"
                ),
                (
                    "Эмпирическая ковариация",
                    "empirical_cov_diagnostics"
                ),
            ]:

                d = result[key]

                f.write(
                    f"{matrix_name}:\n"
                )

                f.write(
                    f"  ошибка симметрии = "
                    f"{d['symmetry_error']:.12e}\n"
                )

                f.write(
                    f"  min eigenvalue = "
                    f"{d['min_eigenvalue']:.12e}\n"
                )

                f.write(
                    f"  положительно определена = "
                    f"{d['positive_definite']}\n"
                )

            f.write("\n")

    print(
        f"\nРезультаты сохранены: {filename}"
    )


# ============================================================
# ОСНОВНОЙ ЭКСПЕРИМЕНТ
# ============================================================

def run_experiment():

    print("=" * 80)
    print("ИССЛЕДОВАНИЕ СХОДИМОСТИ УСЛОВНОЙ ИМФ")
    print("Модель: LinearWithCovariateTrend")
    print("=" * 80)

    trend = LinearWithCovariateTrend()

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
        # 1. План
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
            "\nРасчёт аналитической условной ИМФ..."
        )

        analytical_imf = (
            calculate_analytical_imf(
                model,
                M,
                times_list
            )
        )

        # ----------------------------------------------------
        # 3. Теоретическая ковариация
        # ----------------------------------------------------

        theoretical_cov = np.linalg.inv(
            analytical_imf
        )

        # ----------------------------------------------------
        # 4. Monte Carlo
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
        # 5. Корректные оценки
        # ----------------------------------------------------

        valid_mask = np.all(
            np.isfinite(estimates),
            axis=1
        )

        valid_estimates = (
            estimates[valid_mask]
        )

        valid_replications = (
            len(valid_estimates)
        )

        invalid_replications = (
            len(estimates)
            - valid_replications
        )

        if valid_replications < 2:
            raise RuntimeError(
                f"M={M}: недостаточно "
                f"корректных реализаций."
            )

        # ----------------------------------------------------
        # 6. Эмпирическая ковариация
        # ----------------------------------------------------

        empirical_cov = np.cov(
            valid_estimates,
            rowvar=False,
            ddof=1
        )

        # ----------------------------------------------------
        # 7. Эмпирическая ИМФ
        # ----------------------------------------------------

        empirical_imf = np.linalg.inv(
            empirical_cov
        )

        # ----------------------------------------------------
        # 8. Метрики
        # ----------------------------------------------------

        covariance_metrics = (
            calculate_matrix_metrics(
                empirical_cov,
                theoretical_cov
            )
        )

        imf_metrics = (
            calculate_matrix_metrics(
                empirical_imf,
                analytical_imf
            )
        )

        beta_metrics = (
            calculate_beta_metrics(
                empirical_imf,
                analytical_imf
            )
        )

        # ----------------------------------------------------
        # 9. Определители
        # ----------------------------------------------------

        analytical_det = (
            calculate_determinant(
                analytical_imf
            )
        )

        empirical_det = (
            calculate_determinant(
                empirical_imf
            )
        )

        det_ratio = (
            empirical_det["det"]
            / analytical_det["det"]
        )

        logdet_difference = (
            empirical_det["logdet"]
            - analytical_det["logdet"]
        )

        # ----------------------------------------------------
        # 10. Средняя оценка и смещение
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
        # 11. Диагностика
        # ----------------------------------------------------

        analytical_imf_diagnostics = (
            matrix_diagnostics(
                analytical_imf
            )
        )

        theoretical_cov_diagnostics = (
            matrix_diagnostics(
                theoretical_cov
            )
        )

        empirical_imf_diagnostics = (
            matrix_diagnostics(
                empirical_imf
            )
        )

        empirical_cov_diagnostics = (
            matrix_diagnostics(
                empirical_cov
            )
        )

        # ----------------------------------------------------
        # 12. Сохраняем
        # ----------------------------------------------------

        result = {

            "M": M,

            "mean_estimate":
                mean_estimate,

            "bias":
                bias,

            "valid_replications":
                valid_replications,

            "invalid_replications":
                invalid_replications,

            "analytical_imf":
                analytical_imf,

            "theoretical_cov":
                theoretical_cov,

            "empirical_cov":
                empirical_cov,

            "empirical_imf":
                empirical_imf,

            "covariance_metrics":
                covariance_metrics,

            "imf_metrics":
                imf_metrics,

            "beta_metrics":
                beta_metrics,

            "det_analytical":
                analytical_det["det"],

            "logdet_analytical":
                analytical_det["logdet"],

            "det_empirical":
                empirical_det["det"],

            "logdet_empirical":
                empirical_det["logdet"],

            "det_ratio":
                det_ratio,

            "logdet_difference":
                logdet_difference,

            "analytical_imf_diagnostics":
                analytical_imf_diagnostics,

            "theoretical_cov_diagnostics":
                theoretical_cov_diagnostics,

            "empirical_imf_diagnostics":
                empirical_imf_diagnostics,

            "empirical_cov_diagnostics":
                empirical_cov_diagnostics,
        }

        results.append(
            result
        )

        # ----------------------------------------------------
        # 13. Краткий вывод
        # ----------------------------------------------------

        print(
            "\nСредняя оценка:"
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
            "\nОтносительная ошибка "
            "Cov-матрицы:"
        )
        print(
            covariance_metrics[
                "relative_frobenius_error"
            ]
        )

        print(
            "\nОтносительная ошибка ИМФ:"
        )
        print(
            imf_metrics[
                "relative_frobenius_error"
            ]
        )

        print(
            "\nβ-связанные элементы:"
        )

        for name in [
            "I14",
            "I24",
            "I44"
        ]:

            item = beta_metrics[name]

            print(
                f"{name}: "
                f"analytic={item['analytical']:.6e}, "
                f"empirical={item['empirical']:.6e}, "
                f"relative error="
                f"{item['relative_error']:.6e}"
            )

        print(
            "\nОтношение определителей:"
        )

        print(
            det_ratio
        )

    return results


# ============================================================
# ГРАФИКИ
# ============================================================

def plot_convergence(results):

    M = np.array([
        r["M"]
        for r in results
    ])

    covariance_error = np.array([
        r["covariance_metrics"][
            "relative_frobenius_error"
        ]
        for r in results
    ])

    imf_error = np.array([
        r["imf_metrics"][
            "relative_frobenius_error"
        ]
        for r in results
    ])

    det_ratio = np.array([
        r["det_ratio"]
        for r in results
    ])

    # --------------------------------------------------------
    # 1. Covariance
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.loglog(
        M,
        covariance_error,
        marker="o"
    )

    plt.xlabel("M")
    plt.ylabel(
        r"$\|\widehat{Cov}-I^{-1}\|_F/\|I^{-1}\|_F$"
    )

    plt.title(
        "Сходимость эмпирической ковариации"
    )

    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # 2. IMF
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.loglog(
        M,
        imf_error,
        marker="o"
    )

    plt.xlabel("M")
    plt.ylabel(
        r"$\|\widehat I-I\|_F/\|I\|_F$"
    )

    plt.title(
        "Сходимость эмпирической ИМФ"
    )

    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # 3. Определитель
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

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
        r"$\det(\widehat I)/\det(I)$"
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

    save_results(
        results,
        "cond_imf_results10.txt"
    )

    plot_convergence(
        results
    )