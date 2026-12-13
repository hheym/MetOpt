"""
Гибридный метод оптимизации: ABC + Нелдер–Мид, вариант № 11.
Автор: Забродин М.А., группа К3340

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))
    best_path — координаты точек, в которых обновлялось лучшее решение

Правила:
  * все компоненты гибрида — собственная реализация; scipy.optimize и другие готовые оптимизаторы запрещены;
  * не импортируйте functions.py и не используйте известный минимум: метод знает только f и bounds;
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    pop_size=40,
    local_share=0.2,
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.best_path = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.best_path.append(self.best_x.copy())
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {
            "x": x,
            "f": self.best_f,
            "nfe": self.nfe,
            "history": self.history,
            "switches": self.switches,
            "snapshots": self.snapshots,
            "best_path": self.best_path,
        }


def make_candidate(current, other, coordinate, phi):
    candidate = current.copy()
    candidate[coordinate] += phi * (current[coordinate] - other[coordinate])
    return candidate


def try_source(B, pop, values, trials, index, rng):
    other_index = rng.integers(len(pop) - 1)
    if other_index >= index:
        other_index += 1

    coordinate = rng.integers(2)
    phi = rng.uniform(-1, 1)

    candidate = make_candidate(pop[index], pop[other_index], coordinate, phi)
    candidate = B.clip(candidate)
    candidate_value = B.eval(candidate)

    if candidate_value < values[index]:
        pop[index] = candidate
        values[index] = candidate_value
        trials[index] = 0
    else:
        trials[index] += 1


def global_stage(B: Budget, rng, budget, pop_size, limit=50, **_):
    if budget <= 0 or B.left <= 0:
        return

    B.stage("глобальный поиск ABC")
    stop = B.nfe + min(budget, B.left)
    size = min(pop_size, stop - B.nfe)

    pop = rng.uniform(B.lo, B.hi, size=(size, 2))
    values = np.array([B.eval(point) for point in pop])
    trials = np.zeros(size, dtype=int)
    B.snap("старт", pop)

    weights = np.arange(size, 0, -1, dtype=float)
    probabilities = weights / weights.sum()

    while size >= 2 and B.nfe < stop:
        for index in range(size):
            if B.nfe >= stop:
                break
            try_source(B, pop, values, trials, index, rng)

        ranked_indices = np.argsort(values)
        for _ in range(size):
            if B.nfe >= stop:
                break
            index = rng.choice(ranked_indices, p=probabilities)
            try_source(B, pop, values, trials, index, rng)
        # Разведчик заменяет источник после серии неудач.
        stale_index = np.argmax(trials)
        if B.nfe < stop and trials[stale_index] > limit:
            pop[stale_index] = rng.uniform(B.lo, B.hi)
            values[stale_index] = B.eval(pop[stale_index])
            trials[stale_index] = 0

    B.snap("конец глобального этапа", pop)


def local_stage(B: Budget, rng, budget, random_start=False, **_):
    stop = B.nfe + min(budget, B.left)
    if B.nfe >= stop:
        return

    B.stage("Нелдер–Мид")

    start = B.best_x
    start_value = B.best_f
    if random_start or start is None:
        start = rng.uniform(B.lo, B.hi)
        start_value = B.eval(start)

    simplex = [start.copy()]
    values = [start_value]
    step = (B.hi - B.lo) * 0.05

    for coordinate in range(2):
        if B.nfe >= stop:
            return

        vertex = start.copy()
        if start[coordinate] + step[coordinate] <= B.hi[coordinate]:
            vertex[coordinate] += step[coordinate]
        else:
            vertex[coordinate] -= step[coordinate]

        simplex.append(vertex)
        values.append(B.eval(vertex))

    B.snap("начальный симплекс", simplex)
    while B.nfe < stop:
        best, second, worst = np.argsort(values)

        if max(np.linalg.norm(point - simplex[best]) for point in simplex) <= 1e-8:
            break

        center = (simplex[best] + simplex[second]) / 2
        direction = center - simplex[worst]
        reflected = B.clip(center + direction)
        reflected_value = B.eval(reflected)

        if reflected_value < values[best]:
            simplex[worst] = reflected
            values[worst] = reflected_value

            if B.nfe < stop:
                expanded = B.clip(center + 2 * direction)
                expanded_value = B.eval(expanded)
                if expanded_value < reflected_value:
                    simplex[worst] = expanded
                    values[worst] = expanded_value
            continue

        if reflected_value < values[second]:
            simplex[worst] = reflected
            values[worst] = reflected_value
            continue

        if B.nfe >= stop:
            break

        outside = reflected_value < values[worst]
        target = reflected if outside else simplex[worst]
        contracted = B.clip((center + target) / 2)
        contracted_value = B.eval(contracted)

        if contracted_value < values[worst] and (
            not outside or contracted_value <= reflected_value
        ):
            simplex[worst] = contracted
            values[worst] = contracted_value
            continue

        for index in (second, worst):
            if B.nfe >= stop:
                break
            simplex[index] = (simplex[best] + simplex[index]) / 2
            values[index] = B.eval(simplex[index])

    B.snap("конечный симплекс", simplex)


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    if p["local_share"] == 1.0:
        while B.left > 0:
            local_stage(B, rng, B.left, random_start=True)
    else:
        n_local = int(max_nfe * p["local_share"])
        global_stage(B, rng, max_nfe - n_local, **p)
        local_stage(B, rng, B.left, **p)
    return B.result()
