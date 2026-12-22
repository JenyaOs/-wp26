import numpy as np
import math

from wiener_degradation import WienerModel
from wiener_degradation.trends import LinearWithCovariateTrend
from wiener_degradation.imf import Wiener_ConditionIMF


# ============================================================
# ПАРАМЕТРЫ ТЕСТА
# ============================================================

X_TRUE = np.array([0.2, 0.5, -0.15], dtype=float)

Z0 = 12.0

COVARIATES = [0.5, 2.5]
WEIGHTS = [0.5, 0.5]

M = 50

MAX_TIME = 20.0
MOMENTS_COUNT = 21

EPS = 1e-5


# ============================================================
# ЧИСЛЕННЫЙ ГЕССИАН
# ============================================================

def numerical_hessian(func, x, eps=1e-5):
    """
    Численный Hessian центральными разностями.
    """

    x = np.asarray(x, dtype=float)
    n = len(x)

    H = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(n):

            ei = np.zeros(n)
            ej = np.zeros(n)

            ei[i] = eps
            ej[j] = eps

            H[i, j] = (
                func(x + ei + ej)
                - func(x + ei - ej)
                - func(x - ei + ej)
                + func(x - ei - ej)
            ) / (4.0 * eps ** 2)

    return H


# ============================================================
# ФУНКЦИЯ C
# ============================================================

def C_function(model, x, t, cov, z0):
    """
    C = (z0 - mu*rho) / (sigma*sqrt(2*rho))
    """

    sigma = x[0]
    mu = x[1]

    model.set_params(x.tolist())

    rho = model.f_ro(t, cov)

    if rho <= 0:
        raise ValueError(
            f"rho <= 0: rho={rho}, t={t}, cov={cov}"
        )

    return (
        z0 - mu * rho
    ) / (
        sigma * np.sqrt(2.0 * rho)
    )


# ============================================================
# F = Phi(C)
# ============================================================

def F_function(model, x, t, cov, z0):
    """
    F = Phi(C) =
        0.5 * (1 + erf(C))
    """

    C = C_function(
        model=model,
        x=x,
        t=t,
        cov=cov,
        z0=z0
    )

    F = 0.5 * (1.0 + math.erf(C))

    if F <= 0:
        raise ValueError(
            f"F <= 0: F={F}, C={C}"
        )

    return F


# ============================================================
# ЧИСЛЕННАЯ ПРОВЕРКА d2_C
# ============================================================

def check_d2_C(
        model,
        condition_imf,
        times_list,
        cov_list,
        x_true,
        z0,
        eps=1e-5
):
    """
    Сравнение:

        аналитический d2_C

    и

        численный Hessian функции C.
    """

    print("\n")
    print("=" * 80)
    print("1. ПРОВЕРКА ВТОРЫХ ПРОИЗВОДНЫХ C")
    print("=" * 80)

    # В классе Wiener_ConditionIMF используются
    # исходные индексы параметров модели:
    #
    # 0 -> sigma
    # 1 -> mu
    # 3 -> beta
    #
    # Несмотря на то, что фактический вектор
    # LinearWithCovariateTrend имеет 3 параметра:
    #
    # [sigma, mu, beta]

    indices = [0, 1, 3]

    max_error = 0.0

    for i in range(len(times_list)):

        t = times_list[i][-1]
        cov = cov_list[i]

        # ----------------------------------------------------
        # Численный Hessian C
        # ----------------------------------------------------

        def C_numeric(x):
            return C_function(
                model=model,
                x=x,
                t=t,
                cov=cov,
                z0=z0
            )

        H_num_full = numerical_hessian(
            C_numeric,
            x_true,
            eps
        )

        # У нас x = [sigma, mu, beta],
        # поэтому beta имеет индекс 2 в численном векторе.
        H_num = H_num_full

        # ----------------------------------------------------
        # Аналитический Hessian C
        #
        # Для Wiener_ConditionIMF beta имеет индекс 3
        # во внутренних формулах.
        # ----------------------------------------------------

        H_analytical = np.zeros((3, 3))

        for a, k in enumerate(indices):
            for b, m in enumerate(indices):

                H_analytical[a, b] = \
                    condition_imf.d2_C(i, k, m)

        # ----------------------------------------------------
        # Сравнение
        # ----------------------------------------------------

        difference = H_analytical - H_num

        abs_error = np.abs(difference)

        max_error_i = np.max(abs_error)

        max_error = max(
            max_error,
            max_error_i
        )

        print(f"\nОбъект {i}")
        print(f"t = {t}")
        print(f"cov = {cov}")

        print("\nАналитический Hessian C:")
        print(H_analytical)

        print("\nЧисленный Hessian C:")
        print(H_num)

        print("\nРазность:")
        print(difference)

        print(
            "\nМаксимальная абсолютная ошибка:",
            max_error_i
        )

    print("\n" + "-" * 80)
    print(
        "МАКСИМАЛЬНАЯ ОШИБКА ПО ВСЕМ ОБЪЕКТАМ:",
        max_error
    )
    print("-" * 80)

    return max_error


# ============================================================
# ЧИСЛЕННАЯ ПРОВЕРКА SUM(log(F))
# ============================================================

def conditional_correction_plan(
        model,
        x,
        times_list,
        cov_list,
        z0
):
    """
    Сумма:

        sum_i log(F_i)

    для того же плана, который используется
    Wiener_ConditionIMF.
    """

    sigma = x[0]
    mu = x[1]

    if sigma <= 0 or mu <= 0:
        return 1e100

    # КРИТИЧЕСКО ВАЖНО:
    # обновляем все параметры модели, включая beta.
    model.set_params(x.tolist())

    correction = 0.0

    for i in range(len(times_list)):

        t = times_list[i][-1]
        cov = cov_list[i]

        rho = model.f_ro(t, cov)

        if rho <= 1e-14:
            return 1e100

        C = (
            z0 - mu * rho
        ) / (
            sigma * np.sqrt(2.0 * rho)
        )

        F = 0.5 * (
            1.0 + math.erf(C)
        )

        if F <= 1e-14:
            return 1e100

        correction += np.log(F)

    return correction

# ============================================================
# ПРОВЕРКА d2_lnF
# ============================================================

def check_part2(
        model,
        condition_imf,
        times_list,
        cov_list,
        x_true,
        z0,
        eps=1e-5
):
    """
    Сравнение аналитической part2:

        d2/dtheta^2 sum log(F_i)

    с численным Hessian той же функции.
    """

    print("\n")
    print("=" * 80)
    print("2. ПРОВЕРКА УСЛОВНОЙ ПОПРАВКИ PART 2")
    print("=" * 80)

    # --------------------------------------------------------
    # Аналитическая part 2
    # --------------------------------------------------------

    analytical_part2 = np.array(
        condition_imf.getIMF_part2(),
        dtype=float
    )

    # --------------------------------------------------------
    # Численный Hessian
    # --------------------------------------------------------

    numerical_part2 = numerical_hessian(
        lambda x: conditional_correction_plan(
            model=model,
            x=x,
            times_list=times_list,
            cov_list=cov_list,
            z0=z0
        ),
        x_true,
        eps
    )

    # --------------------------------------------------------
    # Сравнение
    # --------------------------------------------------------

    difference = (
        analytical_part2
        - numerical_part2
    )

    relative_error = (
        np.abs(difference)
        / np.maximum(
            np.abs(numerical_part2),
            1e-12
        )
    )

    print("\nАНАЛИТИЧЕСКАЯ PART 2:")
    print(analytical_part2)

    print("\nЧИСЛЕННЫЙ HESSIAN sum(log(F)):")
    print(numerical_part2)

    print("\nРАЗНОСТЬ:")
    print(difference)

    print("\nОТНОСИТЕЛЬНАЯ ОШИБКА:")
    print(relative_error)

    print("\nМаксимальная абсолютная ошибка:")
    print(np.max(np.abs(difference)))

    print("\nМаксимальная относительная ошибка:")
    print(np.max(relative_error))

    # --------------------------------------------------------
    # Отдельно элементы
    # --------------------------------------------------------

    names = [
        ["sigma-sigma", "sigma-mu", "sigma-beta"],
        ["mu-sigma", "mu-mu", "mu-beta"],
        ["beta-sigma", "beta-mu", "beta-beta"]
    ]

    print("\n" + "-" * 80)
    print("ПОЭЛЕМЕНТНОЕ СРАВНЕНИЕ")
    print("-" * 80)

    for i in range(3):
        for j in range(3):

            a = analytical_part2[i, j]
            n = numerical_part2[i, j]

            if abs(n) > 1e-12:
                ratio = a / n
                rel = abs(a - n) / abs(n)
            else:
                ratio = np.nan
                rel = np.nan

            print(
                f"{names[i][j]:12s} | "
                f"analytic = {a: .10e} | "
                f"numeric = {n: .10e} | "
                f"ratio = {ratio: .8f} | "
                f"rel.err = {rel: .4e}"
            )

    return analytical_part2, numerical_part2


# ============================================================
# ПРОВЕРКА d2_C_1 VS d2_C
# ============================================================

def check_two_d2C_implementations(
        condition_imf,
        times_list
):
    """
    В классе есть две реализации:

        d2_C_1
        d2_C

    Для одного и того же объекта они должны совпадать.
    """

    print("\n")
    print("=" * 80)
    print("3. ПРОВЕРКА d2_C_1 VS d2_C")
    print("=" * 80)

    indices = [0, 1, 3]

    max_error = 0.0

    for i in range(len(times_list)):

        for k in indices:
            for m in indices:

                a = condition_imf.d2_C_1(
                    i,
                    k,
                    m
                )

                b = condition_imf.d2_C(
                    i,
                    k,
                    m
                )

                error = abs(a - b)

                max_error = max(
                    max_error,
                    error
                )

                if error > 1e-8:

                    print(
                        f"i={i}, k={k}, m={m}: "
                        f"d2_C_1={a:.12e}, "
                        f"d2_C={b:.12e}, "
                        f"diff={error:.12e}"
                    )

    print(
        "\nМаксимальная разность "
        "между d2_C_1 и d2_C:",
        max_error
    )

    return max_error


# ============================================================
# ФОРМИРОВАНИЕ ПЛАНА
# ============================================================

def make_plan(model):
    """
    Формирование фиксированного плана.

    ВАЖНО:
    здесь НЕ генерируются случайные данные.
    """

    times_list = []
    cov_list = []

    base_times = np.linspace(
        0.0,
        MAX_TIME,
        MOMENTS_COUNT
    )

    for cov in COVARIATES:

        t_critical = model.inv_f_ro(
            Z0,
            cov
        )

        t_max = min(
            MAX_TIME,
            t_critical
        )

        times = base_times[
            base_times <= t_max + 1e-12
        ]

        # На всякий случай включаем критическую
        # конечную точку, если она не попала из-за
        # сетки np.linspace.
        if len(times) == 0:
            times = np.array([0.0])

        times_list.extend(
            [times.copy()]
            * int(round(M * WEIGHTS[
                COVARIATES.index(cov)
            ]))
        )

        cov_list.extend(
            [cov]
            * int(round(M * WEIGHTS[
                COVARIATES.index(cov)
            ]))
        )

    # Защита от возможного несовпадения
    # из-за округления весов.
    while len(times_list) < M:
        times_list.append(
            times_list[-1].copy()
        )
        cov_list.append(
            cov_list[-1]
        )

    times_list = times_list[:M]
    cov_list = cov_list[:M]

    return times_list, cov_list


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ЧИСТАЯ ВЕРИФИКАЦИЯ Wiener_ConditionIMF")
    print("Модель: LinearWithCovariateTrend")
    print("=" * 80)

    print("\nИстинные параметры:")
    print(X_TRUE)

    print("\nКритическое значение:")
    print(Z0)

    print("\nКовариаты:")
    print(COVARIATES)

    print("\nВесы:")
    print(WEIGHTS)

    print("\nКоличество объектов:")
    print(M)

    # --------------------------------------------------------
    # Модель
    # --------------------------------------------------------

    model = WienerModel(
        X_TRUE.tolist(),
        LinearWithCovariateTrend(),
        Z0
    )

    model.set_params(
        X_TRUE.tolist()
    )

    # --------------------------------------------------------
    # Фиксированный план
    # --------------------------------------------------------

    print("\nФормирование фиксированного плана...")

    times_list, cov_list = make_plan(
        model
    )

    print(
        "Количество объектов в плане:",
        len(times_list)
    )

    print("\nПервые объекты плана:")

    for i in range(
        min(5, len(times_list))
    ):
        print(
            f"i={i}: "
            f"cov={cov_list[i]}, "
            f"t_last={times_list[i][-1]}, "
            f"n_times={len(times_list[i])}"
        )

    # --------------------------------------------------------
    # Wiener_ConditionIMF
    # --------------------------------------------------------

    condition_imf = Wiener_ConditionIMF(
        model=model,
        n=M,
        cov=COVARIATES,
        weight=WEIGHTS,
        time=times_list,
        z0=Z0
    )

    # --------------------------------------------------------
    # 1. Проверяем d2_C
    # --------------------------------------------------------

    error_d2c = check_d2_C(
        model=model,
        condition_imf=condition_imf,
        times_list=times_list,
        cov_list=cov_list,
        x_true=X_TRUE,
        z0=Z0,
        eps=EPS
    )

    # --------------------------------------------------------
    # 2. Проверяем две реализации d2_C
    # --------------------------------------------------------

    error_two_d2c = check_two_d2C_implementations(
        condition_imf=condition_imf,
        times_list=times_list
    )

    # --------------------------------------------------------
    # 3. Проверяем part2
    # --------------------------------------------------------

    analytical_part2, numerical_part2 = check_part2(
        model=model,
        condition_imf=condition_imf,
        times_list=times_list,
        cov_list=cov_list,
        x_true=X_TRUE,
        z0=Z0,
        eps=EPS
    )

    # --------------------------------------------------------
    # 4. Проверяем getIMF = part1 + part2
    # --------------------------------------------------------

    analytical_part1 = np.array(
        condition_imf.getIMF_part1(),
        dtype=float
    )

    analytical_imf = np.array(
        condition_imf.getIMF(),
        dtype=float
    )

    consistency_error = np.max(
        np.abs(
            analytical_imf
            - (
                analytical_part1
                + analytical_part2
            )
        )
    )

    print("\n")
    print("=" * 80)
    print("4. ПРОВЕРКА getIMF = part1 + part2")
    print("=" * 80)

    print("\npart1:")
    print(analytical_part1)

    print("\npart2:")
    print(analytical_part2)

    print("\ngetIMF:")
    print(analytical_imf)

    print(
        "\nМаксимальная ошибка:",
        consistency_error
    )

    # --------------------------------------------------------
    # ИТОГ
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("ИТОГ")
    print("=" * 80)

    print(
        f"\nmax error d2_C              = "
        f"{error_d2c:.6e}"
    )

    print(
        f"max error d2_C_1 vs d2_C    = "
        f"{error_two_d2c:.6e}"
    )

    print(
        f"max error getIMF consistency = "
        f"{consistency_error:.6e}"
    )

    print("\nПроверка part2 завершена.")

    print(
        "\nЕсли ошибка part2 мала, то аналитическая "
        "условная поправка подтверждена непосредственно "
        "численным дифференцированием той же функции."
    )


if __name__ == "__main__":
    main()