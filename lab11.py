# тема: Ричардсон

import sys

import numpy as np

from common import compare_ans, compare_with_origin, print_matrix
from lab10 import rotation_with_barriers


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


def richardson(
    A: np.ndarray,
    b: np.ndarray,
    k: int,
    eps: float = 1e-10,
    max_iter: int = 1000,
) -> tuple:

    n = A.shape[0]
    x = np.ones(n)
    x = x / np.linalg.norm(x)

    eigvals = rotation_with_barriers(A, p=8)[0]

    e_min = eigvals.min()
    e_max = eigvals.max()

    gm = e_min / e_max
    ro0 = (1 - gm) / (1 + gm)

    tau0 = 2 / (e_max + e_min)

    iters = 0

    while iters < max_iter:
        x_copy = x.copy()

        for j in range(k):

            nu0 = np.pi * (2 * j - 1) / (2 * k)
            tau = tau0 / (1 + ro0 * np.cos(nu0))
            x = x + tau * (b - A @ x)

        iters += k

        if np.linalg.norm(x - x_copy) < eps:
            break

    return x, iters


if __name__ == "__main__":

    sys.stdout = open("lab11.txt", "w")

    size = (6, 7)
    # M = generate_matrix(*size).astype(np.double)
    # M /= np.max(M)

    M = np.array([[2, 1, 4], [1, 2, 5]])

    A = M[:, :-1]
    b = M[:, -1]

    ans, iters = richardson(
        A,
        b,
        k=10,
        eps=1e-3,
        max_iter=10**6,
    )

    np_ans = np.linalg.solve(M[:, :-1], M[:, -1])

    compare_ans(ans, np_ans, header=f"Ans with np.linalg.solve | Iters: {iters}")

    compare_with_origin(A, b, ans, header=f"Ans with origin | Iters:{iters}")
