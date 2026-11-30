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
        "tan": np.tan,
        "sqrt": np.sqrt,
        "exp": np.exp,
        "log": np.log,
        "abs": np.abs,
        "pi": np.pi,
        "e": np.e,
    }

    def function(x):
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                value = eval(expression, math_names, {"x": x})
        except NameError as error:
            raise ValueError(f"Неизвестное имя в формуле: {error.name}.") from None
        except ZeroDivisionError:
            raise ValueError("Деление на ноль при вычислении функции.") from None
        except (FloatingPointError, OverflowError):
            raise ValueError(
                "Функция не определена в проверяемой точке или возникло переполнение."
            ) from None

        if not np.isrealobj(value) or not np.all(np.isfinite(value)):
            raise ValueError("Функция должна возвращать конечные вещественные значения.")
        return value

    return function


def intersection(left_x, left_y, right_x, right_y, L):
    cross_x = (left_x + right_x) / 2 + (left_y - right_y) / (2 * L)
    cross_y = left_y - L * (cross_x - left_x)
    return cross_x, cross_y


def find_minimum(function, a, b, L, eps, max_iterations=5000):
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
            # При корректной L секущая по модулю не круче L.
            width = right_x - left_x
            change = abs(right_y - left_y)
            bound = L * width
            tolerance = 8 * np.finfo(float).eps * max(abs(left_y), abs(right_y), bound)
            if change - bound > tolerance:
                raise ValueError(f"L = {L:g} слишком мала. Увеличьте L.")

            cross_x, cross_y = intersection(left_x, left_y, right_x, right_y, L)
            if not np.isfinite(cross_x) or not np.isfinite(cross_y):
                raise ValueError("Не удалось вычислить конечную нижнюю оценку.")
            # Не выходим за границу из-за округления. Граница сама по себе допустима.
            cross_x = min(right_x, max(left_x, cross_x))
            cross_y = min(left_y, right_y, cross_y)

            if cross_y < lower_y:
                lower_y = cross_y
                next_x = cross_x
                insert_at = i + 1

        gap = best_y - lower_y
        if gap < 0:
            raise ValueError("Нижняя оценка выше лучшего значения. Проверьте L.")

        if gap < eps:
            return best_x, best_y, iterations, points, gap, True

        if iterations >= max_iterations:
            return best_x, best_y, iterations, points, gap, False

        if not points[insert_at - 1][0] < next_x < points[insert_at][0]:
            raise ValueError("Не удалось разделить отрезок. Проверьте L и точность.")

        next_y = function(next_x)
        if not np.isfinite(next_y):
            raise ValueError(f"Функция не определена при x = {next_x}.")

        points.insert(insert_at, (next_x, next_y))
        iterations += 1

        if next_y < best_y:
            best_x, best_y = next_x, next_y


def estimate_L(function, a, b):
    x = np.linspace(a, b, 1001)
    y = np.broadcast_to(function(x), x.shape)
    max_slope = np.max(np.abs(np.diff(y) / np.diff(x)))
    return 1.2 * max_slope if max_slope > 0 else 1.0


def main():
    formula = input(f"f(x) [{DEFAULT_FORMULA}]: ").strip() or DEFAULT_FORMULA
    a = float(input("Левая граница [-2.2]: ").strip() or "-2.2")
    b = float(input("Правая граница [2.3]: ").strip() or "2.3")
    eps = float(input("Точность [0.01]: ").strip() or "0.01")

    if not all(np.isfinite(value) for value in (a, b, eps)) or a >= b or eps <= 0:
        raise ValueError("Нужны конечные числа, a < b и eps > 0.")

    function = make_function(formula)
    is_rastrigin = formula == DEFAULT_FORMULA
    if is_rastrigin:
        suggested_L = 2 * max(abs(a), abs(b)) + 20 * np.pi
    else:
        suggested_L = estimate_L(function, a, b)
        print("Подсказка L по сетке с запасом 20 % может пропустить крутой участок.")

    entered_L = input(f"L [{suggested_L:.12g}]: ").strip()
    L = float(entered_L) if entered_L else suggested_L
    if not np.isfinite(L) or L <= 0:
        raise ValueError("L должна быть положительным конечным числом.")

    solve_and_plot(function, a, b, L, eps, is_rastrigin)


def solve_and_plot(function, a, b, L, eps, is_rastrigin=False):
    x = np.linspace(a, b, 500)
    y = np.broadcast_to(function(x), x.shape)

    start_time = perf_counter()
    best_x, best_y, iterations, points, gap, converged = find_minimum(function, a, b, L, eps)
    elapsed_time = perf_counter() - start_time

    if converged:
        print("Критерий остановки выполнен для указанной L.")
    else:
        print("Достигнут лимит итераций. Заданная точность не достигнута.")

    print(f"Лучший найденный x = {best_x:.6f}")
    print(f"f(x) = {best_y:.6f}")
    print(f"Разность верхней и нижней оценок = {gap:.6g}")
    print(f"Итераций = {iterations}")
    print(f"Время поиска = {elapsed_time * 1000:.3f} мс")

    plt.plot(x, y, label="Исходная функция")

    if is_rastrigin and a <= 0 <= b:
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
        label="Лучшая найденная точка",
    )

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


def run_program():
    try:
        main()
    except (ValueError, SyntaxError, ArithmeticError, TypeError) as error:
        print(f"Ошибка: {error}")


if __name__ == "__main__":
    run_program()
