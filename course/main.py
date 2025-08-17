from decimal import Decimal, getcontext

import matplotlib.pyplot as plt
import numpy as np

from common import print_matrix

MAX_VALUE = 1000
MIN_VALUE = -1000

MIN_SIZE = 10
MAX_SIZE = 200
SIZE_STEP = 1

ONE_SIZE_ITER = 3


def givens_rotation(A, i, j):
    """Вычисление матрицы вращения Гивенса для элементов A[i, j] и A[j, j]."""
    a = A[i, i]
    b = A[j, i]

    r = np.sqrt(a**2 + b**2)
    c = a / r
    s = -b / r

    G = np.eye(A.shape[0])
    G[i, i] = c
    G[j, j] = c
    G[i, j] = s
    G[j, i] = -s

    return G, r


def apply_rotation(A, b, i, j):
    """Применение преобразования Гивенса к матрице A и вектору b."""
    G, r = givens_rotation(A, i, j)
    # G = np.vectorize(Decimal)(G)
    A = np.dot(G.T, A)
    b = np.dot(G.T, b)
    return A, b


def rotation_method(A, b):
    """Решение СЛАУ A * x = b с помощью метода вращений Гивенса."""
    A = A.copy()
    b = b.copy()

    n = A.shape[0]

    counter = 0

    for i in range(n - 1):
        for j in range(i + 1, n):
            if A[j, i] != 0:
                A, b = apply_rotation(A, b, i, j)
                counter += 1

    x = [0 for _ in range(n)]
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1 :], x[i + 1 :])) / A[i, i]

    return np.array(x).T, counter


def compute_error(A, b, x):
    X_COPY = x.copy().T

    X_COPY = A @ X_COPY
    # diff = [abs(b[i] - X_COPY[i]) for i in range(len(X_COPY))]

    diff = np.linalg.norm(b - X_COPY)

    return np.linalg.norm(diff)


sizes = range(MIN_SIZE, MAX_SIZE, SIZE_STEP)
diff = []
counters = []

for size in sizes:

    temp_diff = []
    temp_counter = []

    value = size / sizes[-1]
    value = float(f"{value:.2f}")
    print(f"{int(value * 100)}%", end="\r")

    for _ in range(ONE_SIZE_ITER):
        A = np.random.uniform(MAX_VALUE, MIN_VALUE, size=(size, size))
        b = np.random.uniform(MAX_VALUE, MIN_VALUE, size=(size, 1))

        x, counter = rotation_method(A, b)

        error = compute_error(A, b, x)

        temp_diff.append(error)
        temp_counter.append(counter)

    diff.append(np.median(temp_diff))
    counters.append(np.median(temp_counter))


lower_quantile = np.percentile(diff, 20)
upper_quantile = np.percentile(diff, 80)


outlier_indices = [
    i for i, x in enumerate(diff) if x < lower_quantile or x > upper_quantile
]

filtered_diff = diff.copy()


for idx in outlier_indices:
    if idx == 0 or idx == len(diff) - 1:
        filtered_diff[idx] = diff[idx]
        continue
    filtered_diff[idx] = (diff[idx - 1] + diff[idx + 1]) / 2  #


# Построение графика
plt.figure()
plt.plot(filtered_diff, color="green", label="Отфильтрованные данные")
plt.plot(diff, color="red", alpha=0.5, label="Все данные")
plt.yscale("log")
plt.xlabel("Размер матрицы")
plt.ylabel("Ошибка решения")
plt.title("Точность решения")
plt.grid(True)
plt.legend()
plt.savefig("course/точность_решения.png")


x = np.array(sizes)
degree = 3

coefficients = np.polyfit(x, filtered_diff, degree)
polynomial = np.poly1d(coefficients)


x_fit = np.linspace(0, len(filtered_diff) - 1, 1000)
y_fit = polynomial(x_fit)
plt.plot(x_fit, y_fit, color="blue", label=f"Аппроксимация полиномом степени {degree}")

plt.yscale("log")
plt.xlabel("Размер матрицы")
plt.ylabel("Ошибка решения")
plt.title("Аппроксимация отфильтрованных данных")
plt.grid(True)
plt.legend()
plt.savefig("course/аппроксимация_отфильтрованных_данных.png")


plt.figure()
plt.plot(counters, color="blue", label="Количество операций")
plt.xlabel("Размер матрицы")
plt.ylabel("Количество операций")
plt.title("Количество операций")
plt.grid(True)
plt.legend()
plt.savefig("course/количество_операций.png")
