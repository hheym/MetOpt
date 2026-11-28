from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_FORMULA = "x**2 + 10 * (1 - cos(2 * pi * x))"


def make_function(formula):
    expression = compile(formula, "<formula>", "eval")

    math_names = {
        "__builtins__": {},
        "sin": np.sin,
        "cos": np.cos,
        "sqrt": np.sqrt,
        "exp": np.exp,
        "log": np.log,
        "abs": np.abs,
        "pi": np.pi,
        "e": np.e,
    }

    def function(x):
        return eval(expression, math_names, {"x": x})

    return function


def intersection(left_x, left_y, right_x, right_y, L):
    cross_x = (left_x + right_x) / 2 + (left_y - right_y) / (2 * L)
    cross_y = left_y - L * (cross_x - left_x)
    return cross_x, cross_y


def find_minimum(function, a, b, L, eps):
    points = [(a, function(a)), (b, function(b))]
    if not all(np.isfinite(value) for _, value in points):
        raise ValueError("Значения функции на концах отрезка могут быть неверными")

    best_x, best_y = min(points, key=lambda point: point[1])
    iterations = 0

    while True:
        lower_y = float("inf")

        for i in range(len(points) - 1):
            left_x, left_y = points[i]
            right_x, right_y = points[i + 1]
            cross_x, cross_y = intersection(left_x, left_y, right_x, right_y, L)

            if cross_y < lower_y:
                lower_y = cross_y
                next_x = cross_x
                insert_at = i + 1

        if best_y - lower_y < eps:
            return best_x, best_y, iterations, points

        if iterations >= 5000:
            raise ValueError("За 5000 итераций заданная точность не достигнута.")

        if not points[insert_at - 1][0] < next_x < points[insert_at][0]:
            raise ValueError("Проверь константу L и заданную точность.")

        next_y = function(next_x)
        if not np.isfinite(next_y):
            raise ValueError(f"Функция не определена при x = {next_x}.")

        points.insert(insert_at, (next_x, next_y))
        iterations += 1

        if next_y < best_y:
            best_x, best_y = next_x, next_y


def main():
    formula = input(f"f(x) [{DEFAULT_FORMULA}]: ").strip() or DEFAULT_FORMULA
    a = float(input("Левая граница [-2.2]: ").strip() or "-2.2")
    b = float(input("Правая граница [2.3]: ").strip() or "2.3")
    eps = float(input("Точность [0.01]: ").strip() or "0.01")

    if not all(np.isfinite(value) for value in (a, b, eps)) or a >= b or eps <= 0:
        raise ValueError("Нужны конечные числа, a < b и eps > 0.")

    function = make_function(formula)

    if formula == DEFAULT_FORMULA:
        L = 2 * max(abs(a), abs(b)) + 20 * np.pi
    else:
        L = float(input("Верхняя оценка |f'(x)| на отрезке, L: "))

    if not np.isfinite(L) or L <= 0:
        raise ValueError("L должна быть положительным конечным числом.")

    start_time = perf_counter()
    best_x, best_y, iterations, points = find_minimum(function, a, b, L, eps)
    elapsed_time = perf_counter() - start_time

    print(f"x минимума = {best_x:.6f}")
    print(f"f(x) = {best_y:.6f}")
    print(f"Итераций = {iterations}")
    print(f"Время поиска = {elapsed_time * 1000:.3f} мс")

    x = np.linspace(a, b, 500)
    y = np.broadcast_to(function(x), x.shape)
    plt.plot(x, y, label="Исходная функция")

    if formula == DEFAULT_FORMULA and a <= 0 <= b:
        plt.scatter(0, 0, color="red", zorder=3, label="Известный минимум")

    line_x = [points[0][0]]
    line_y = [points[0][1]]

    for i in range(len(points) - 1):
        left_x, left_y = points[i]
        right_x, right_y = points[i + 1]
        cross_x, cross_y = intersection(left_x, left_y, right_x, right_y, L)
        line_x.extend([cross_x, right_x])
        line_y.extend([cross_y, right_y])

    plt.plot(line_x, line_y, color="purple", label="Итоговая ломаная")
    plt.scatter(
        best_x,
        best_y,
        color="green",
        marker="x",
        s=100,
        zorder=4,
        label="Найденный минимум",
    )

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()
