# тема: градиентный спуск
# src: https://ru.wikipedia.org/wiki/Метод_сопряжённых_градиентов_(СЛАУ)

import sys
from decimal import Decimal, getcontext

from common import *

MAX_VALUE = 2000
MIN_VALUE = 1000


def generate_matrix(
    n: int,
    m: int,
    min_value: float = 1.0,
    max_value: float = 10.0,
) -> np.ndarray:
    if n > m:
        raise ValueError("n must be less or equal than m")

    A = np.random.uniform(min_value, max_value, size=(n, m))
    A = A @ A.T + n * np.eye(n)

    if n != m:
        b = np.random.uniform(min_value, max_value, size=(n, np.abs(n - m)))

        M = np.hstack((A, b.reshape(-1, 1)))

    else:
        M = A

    return M


def grad_descent_method(
    A: np.ndarray,
    B: np.ndarray,
    x0: np.ndarray = None,
    eps: float = 1e-10,
    max_iter: int = 10**5,
) -> tuple:
    n = A.shape[0]
    x = x0.copy() if x0 is not None else np.random.random(n) * 200
    x_new = x.copy()

    # x = np.vectorize(Decimal)(x)
    # x_new = np.vectorize(Decimal)(x_new)

    r = B - np.dot(A, x)
    z = r.copy()

    # r = np.vectorize(Decimal)(r)
    # z = np.vectorize(Decimal)(z)

    iter_count = 0

    for k in range(max_iter):
        Az = np.dot(A, z)

        alpha = np.dot(r, r) / np.dot(z, Az)

        # print_matrix(x, f" x_{k}")

        x = x + alpha * z

        r_next = r - alpha * Az

        if (np.linalg.norm(r_next) / np.linalg.norm(B)) < eps:
            break

        beta = np.dot(r_next, r_next) / np.dot(r, r)

        z = r_next + beta * z
        r = r_next

        iter_count += 1

    return x, iter_count


sys.stdout = open("lab9.txt", "w")

getcontext().prec = 100
size = (7, 8)

M = generate_matrix(*size, MIN_VALUE, MAX_VALUE).astype(np.double)
# M = np.random.uniform(0, 1, size=size)
# M /= np.max(M)

print_matrix(M, "Matrix")

# M = np.vectorize(Decimal)(M)
A = M[:, :-1]
B = M[:, -1]

ans, iter_count = grad_descent_method(A, B)

np_ans = np.linalg.solve(A.astype(np.double), B.astype(np.double))


# ans = np.vectorize(Decimal)(ans)
# np_ans = np.vectorize(Decimal)(np_ans)

print("Количество итераций:", iter_count)


print_matrix(ans, "Answer")

print_matrix(np_ans, "np.linalg.solve")

compare_ans(ans, np_ans, " Difference with np.linalg.solve")


A = M[:, :-1]
B = M[:, -1]
compare_with_origin(A, B, ans, "Difference Origin")

compare_with_origin(A, B, np_ans, "Difference Origin  np.linalg.solve")


iters_count = []

np_total_diff = []
total_diff = []

for i in range(10):

    M = generate_matrix(*size, MIN_VALUE, MAX_VALUE)
    # M /= np.max(M)

    # M = np.vectorize(Decimal)(M)

    A = M[:, :-1]
    B = M[:, -1]

    ans, iter_count = grad_descent_method(A, B, eps=1e-1)

    np_ans = np.linalg.solve(A.astype(np.double), B.astype(np.double))

    # ans = np.vectorize(Decimal)(ans)
    # np_ans = np.vectorize(Decimal)(np_ans)

    iters_count.append(iter_count)

    np_total_diff.append(compare_ans(ans, np_ans, use_print=False))

    total_diff.append(compare_with_origin(A, B, ans, use_print=False))


print("Среднее количество итераций:", np.mean(iters_count))

print_matrix(np.mean(np_total_diff, axis=0), "Mean difference with np.linalg.solve")

print_matrix(np.mean(total_diff, axis=0), "Mean differenc with Origin")
