
import numpy as np
import matplotlib.pyplot as plt
from itertools import takewhile
from wiener_degradation import (
    WienerModel, LinearTrend, LinearWithCovariateTrend, PowerWithCovariateTrend, PowerTrend,
    DegradationDataGenerator, ParameterEstimator, ReliabilityCalculator, Wiener_IMF, Wiener_ConditionIMF, estimation
)


def get_params_to_IMF(model, count_obj, cov, weight, z0, maxTime, momentsCount):
    times_list, cov_list = [], []
    count_per_group = [int(count_obj * weight[i]) for i in range(len(weight) - 1)]
    count_per_group.append(count_obj - sum(count_per_group))
    print(maxTime)
    times = np.linspace(0, maxTime, momentsCount)
    print(times)
    for i in range(len(cov)):
        print(cov[i],model.inv_f_ro(z0, cov[i]))
        t_max = min(maxTime, model.inv_f_ro(z0, cov[i]))
        times_cur = list(takewhile(lambda x: x <= t_max, times))
        for j in range(count_per_group[i]):
            times_list.append(times_cur)
            cov_list.append(cov[i])

    return times_list, cov_list

def example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times):
    """Проверка оценок ОМП степенной модели с ковариатами методом Монте-Карло."""

    print("\n" + "=" * 75)
    print("ПРОВЕРКА ОМП МЕТОДОМ МОНТЕ-КАРЛО")
    print("Степенная модель деградации с ковариатами")
    print("=" * 75)

    # Истинные параметры
    sigma, mu,  beta, z0 = x_true[0], x_true[1], x_true[2], z0
    x_true = np.array([sigma, mu, beta], dtype=float)

    # Параметры эксперимента
    #maxTime = 20
    #momentsCount = 21
    M_count = 10
    MC_COUNT = 10000

    trend = LinearWithCovariateTrend()
    model = WienerModel(x=x_true.tolist(), trend=trend, z0=z0)

    cov = i_cov
    weight = i_weight

    # План эксперимента фиксируем на всех MC-реализациях
    times_list, cov_list = times, cov


    estimates = []
    failed = 0

    for k in range(MC_COUNT):
        try:
            model = WienerModel(x=x_true.tolist(), trend=trend, z0=z0)
            generator = DegradationDataGenerator(model)
            sample = generator.generate_linear_with_covariate(
                M=10,
                x=x_true.tolist(),
                z0=z0,
                covariate=cov_list,
                time=times_list
            )

            estimator = ParameterEstimator(model)
            x0 = [0.1, 0.1, -0.1]
            estimated = estimator.estimate(x0, sample)
            #print(estimated)
            # Не включаем некорректные результаты в статистику
            if (
                estimated.shape != x_true.shape
                or not np.all(np.isfinite(estimated))
            ):
                failed += 1
                continue

            estimates.append(estimated)

        except (ValueError, RuntimeError, FloatingPointError):
            failed += 1
            continue

        if (k + 1) % 100 == 0:
            print(
                f"Выполнено: {k + 1}/{MC_COUNT}; "
                f"успешных оценок: {len(estimates)}"
            )

    if len(estimates) < 2:
        print("Недостаточно успешных реализаций для анализа.")
        return

    estimates = np.asarray(estimates)

    # Статистические характеристики оценок
    mean_est = np.mean(estimates, axis=0)
    bias = mean_est - x_true
    variance = np.var(estimates, axis=0, ddof=1)
    std = np.sqrt(variance)
    rmse = np.sqrt(np.mean((estimates - x_true) ** 2, axis=0))

    relative_bias = np.full_like(bias, np.nan)
    nonzero = np.abs(x_true) > 1e-12
    relative_bias[nonzero] = bias[nonzero] / x_true[nonzero] * 100

    names = ["sigma", "mu", "gamma", "beta"]

    print("\n" + "=" * 75)
    print("РЕЗУЛЬТАТЫ МОНТЕ-КАРЛО")
    print("=" * 75)
    print(f"Объём одной выборки M: {M_count}")
    print(f"Число реализаций: {MC_COUNT}")
    print(f"Успешных оценок: {len(estimates)}")
    print(f"Неуспешных реализаций: {failed}")

    print(
        f"\n{'Параметр':<10}"
        f"{'Истинное':>12}"
        f"{'Среднее':>12}"
        f"{'Смещение':>12}"
        f"{'Дисперсия':>14}"
        f"{'Std':>10}"
        f"{'RMSE':>10}"
    )

    for i, name in enumerate(names):
        print(
            f"{name:<10}"
            f"{x_true[i]:>12.5f}"
            f"{mean_est[i]:>12.5f}"
            f"{bias[i]:>12.5f}"
            f"{variance[i]:>14.6g}"
            f"{std[i]:>10.5f}"
            f"{rmse[i]:>10.5f}"
        )

    print("\nОтносительное смещение, %:")
    for name, value in zip(names, relative_bias):
        print(f"{name:<10}: {value: .3f}")

    # Эмпирическая ковариационная матрица оценок
    cov_est = np.cov(estimates, rowvar=False, ddof=1)

    print("\nЭмпирическая ковариационная матрица оценок:")
    print(cov_est)

    print("\nКорреляционная матрица оценок:")
    print(np.corrcoef(estimates, rowvar=False))

    return {
        "estimates": estimates,
        "mean": mean_est,
        "bias": bias,
        "relative_bias_percent": relative_bias,
        "variance": variance,
        "std": std,
        "rmse": rmse,
        "covariance": cov_est,
        "failed": failed,
    }


#test_init
'''
x_true = [0.200, 0.200, -0.5]
z0 = 70
i_cov = [0.5,0.5,0.5,0.5,0.5,2,2,2,2,2]
i_weight = [0.5,0.5]
times = [[  0.,  20.,  40.,    60.,    80.,  100.] for i in range (10)]
result = example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times)



#test1
x_true = [0.200, 0.200, -0.5]
z0 = 70
i_cov = [1, 1, 1, 1, 1, 5,5,5,5,5]
i_weight = [0.5,0.5]
times = [[  0.,  20.,  40.,    60.,    80.,  100.] for i in range (10)]
result = example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times)
'''
#test2
x_true = [0.200, 0.200, -0.5]
z0 = 70
i_cov = [.5, .5, .5, .5, .5, 2.5,2.5,2.5,2.5,2.5]
i_weight = [0.5,0.5]
times = [[  0.,  20.,  40.,    60.,    80.,  100.] for i in range (10)]
result = example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times)


