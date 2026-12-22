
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
    sigma, mu, gamma, beta, z0 = x_true[0], x_true[1], x_true[2], x_true[3], z0
    x_true = np.array([sigma, mu, gamma, beta], dtype=float)

    # Параметры эксперимента
    #maxTime = 20
    #momentsCount = 21
    M_count = 20
    MC_COUNT = 10000

    trend = PowerWithCovariateTrend()
    model = WienerModel(x=x_true.tolist(), trend=trend, z0=z0)

    cov = i_cov
    weight = i_weight

    # План эксперимента фиксируем на всех MC-реализациях
    times_list, cov_list = times, cov
    generator = DegradationDataGenerator(model)
    estimator = ParameterEstimator(model)


    estimates = []
    failed = 0

    for k in range(MC_COUNT):
        try:
            model = WienerModel(x=x_true.tolist(), trend=trend, z0=z0)
            generator = DegradationDataGenerator(model)
            sample = generator.generate_power_with_covariate(
                M=20,
                x=x_true.tolist(),
                z0=z0,
                covariate=cov_list,
                time=times_list
            )

            estimator = ParameterEstimator(model)
            x0 = [0.1, 0.1, 1.5, -0.1]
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
x_true = [0.200, 0.200, 1.700, -0.150]
z0 = 1000
i_cov = [0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5, 2,2,2,2,2,2,2,2,2,2]
i_weight = [0.5,0.5]
times = [[  0.,  10.,  20.,  30.,  40.,  50.,  60.,  70.,  80.,  90., 100.] for i in range (20)]
result = example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times)

#test1
x_true = [0.200, 0.200, 1.700, -0.150]
z0 =  1000
i_cov = [0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5, 5,5,5,5,5,5,5,5,5,5]
i_weight = [0.4,0.6]
times = [[np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)], [np.float64(0.0), np.float64(3.9376831347993715), np.float64(14.668909990519289), np.float64(19.373066855200552), np.float64(41.833091977662605), np.float64(50.992084250889135), np.float64(85.69284968659886), np.float64(86.48094905166616), np.float64(87.68022357522858), np.float64(87.74845316933013), np.float64(100.0)]]
result = example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times)

#test2
x_true = [0.200, 0.200, 1.700, -0.150]
z0 =  1000
i_cov = [0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5, 5,5,5,5,5,5,5,5,5,5]
i_weight = [0.5,0.5]
times = [[np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666), np.float64(71.04090505077554), np.float64(100.0)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666), np.float64(71.04090505077554), np.float64(100.0)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666), np.float64(71.04090505077554), np.float64(100.0)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666), np.float64(71.04090505077554), np.float64(100.0)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666), np.float64(71.04090505077554), np.float64(100.0)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666), np.float64(71.04090505077554), np.float64(100.0)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666), np.float64(71.04090505077554), np.float64(100.0)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666), np.float64(71.04090505077554), np.float64(100.0)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)], [np.float64(0.0), np.float64(7.971600467489004), np.float64(16.69050020286631), np.float64(29.23200529519456), np.float64(52.227180312738234), np.float64(52.27445150804799), np.float64(64.53107492797577), np.float64(67.05352217467673), np.float64(70.49489773264666)]]
result = example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times)

#test3
x_true = [0.200, 0.200, 1.700, -0.150]
z0 =  1000
i_cov = [0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5, 2.54,2.54,2.54,2.54,2.54,2.54,2.54,2.54,2.54,2.54]
i_weight = [0.45,0.55]
times = [[np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)], [np.float64(0.0), np.float64(13.187055498966274), np.float64(27.300754339287558), np.float64(33.50773460185128), np.float64(35.16398736225065), np.float64(50.19411128109452), np.float64(58.17935874662945), np.float64(75.66680887086768), np.float64(79.94059365951586), np.float64(88.5792755311879), np.float64(100.0)]]
result = example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times)

#test4
x_true = [0.200, 0.200, 1.700, -0.150]
z0 =  1000
i_cov = [4.998,4.998,4.998,4.998,4.998,4.998,4.998,4.998,4.998,4.998, 2.68324924,2.68324924,2.68324924,2.68324924,2.68324924, 2.68324924,2.68324924,2.68324924,2.68324924,2.68324924]
i_weight = [0.6,0.4]
times = [[np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885), np.float64(71.67513420823079), np.float64(93.52651899141557), np.float64(95.92560385507807), np.float64(100.0)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885)], [np.float64(0.0), np.float64(5.599458620521155), np.float64(10.61501816552893), np.float64(23.099559400729177), np.float64(24.62780734024684), np.float64(63.223789550153576), np.float64(65.34868695166885)]]

result = example_power_model_covariate_mc(x_true, z0, i_cov, i_weight, times)
