# тема: простая итерация

import sys

import numpy as np

from common import *


def simple_iter(
    A: np.ndarray,
    x0: np.ndarray = None,
    eps: float = 1e-10,
    max_iter: int = 10**5,
) -> tuple:
    n = A.shape[0]

    x = x0.copy() if x0 is not None else np.random.rand(n)

    x = x / np.linalg.norm(x)

    l = 0

    for iter in range(max_iter):
        y = A @ x
        l_new = y @ x

        if np.abs(l - l_new) < eps:
            break

        x = y / np.linalg.norm(y)
        l = l_new

    return x, l, iter


if __name__ == "__main__":

    sys.stdout = open("lab12.txt", "w")

    # M = np.array(
    #     [
    #         [-0.168700, 0.353699, 0.008540, 0.733624],
    #         [0.353699, 0.056519, -0.723182, -0.076440],
    #         [0.008540, -0.723182, 0.015938, 0.342333],
    #         [0.733624, -0.076440, 0.342333, -0.045744],
    #     ]
    # )

    M1 = np.array(
        [
            [-0.168700, 0.353699, 0.008540, 0.733624],
            [0.353699, 0.056519, -0.723182, -0.076440],
            [0.008540, -0.723182, 0.015938, 0.342333],
            [0.733624, -0.076440, 0.342333, -0.045744],
        ]
    )

    eigenvalues1 = np.array([-0.943568, -0.744036, 0.687843, 0.857774])

    M2 = np.array(
        [
            [2.2, 1.0, 0.5, 2.0],
            [1.0, 1.3, 2, 1],
            [0.5, 2, 0.5, 1.6],
            [2, 1, 1.6, 2],
        ]
    )

    eigenvalues2 = np.array([5.652, 1.545, -1.420, 0.2226])

    M3 = np.array(
        [
            [1, 0.42, 0.54, 0.66],
            [0.42, 1, 0.32, 0.44],
            [0.54, 0.32, 1, 0.22],
            [0.66, 0.44, 0.22, 1],
        ]
    )

    eigenvalues3 = np.array([2.3227, 0.7967, 0.6383, 0.2423])

    eigvec, eigval, iters = simple_iter(M1, eps=1e-6, max_iter=10**5)
    ans = max(eigenvalues1, key=lambda x: abs(x))

    print("M1")
    print("Eigval:\t", eigval)
    print("Ans:\t", ans)
    print("Diff:\t ", np.abs(ans - eigval))
    print("Iter:\t", iters)

    eigvec, eigval, iters = simple_iter(M2, eps=1e-3, max_iter=10**5)
    ans = max(eigenvalues2, key=lambda x: abs(x))

    print()
    print("M2")
    print("Eigval:\t", eigval)
    print("Ans:\t", ans)
    print("Diff:\t ", np.abs(ans - eigval))
    print("Iter:\t", iters)

    eigvec, eigval, iters = simple_iter(M3, eps=1e-4, max_iter=10**5)
    ans = max(eigenvalues3, key=lambda x: abs(x))

    print()
    print("M3")
    print("Eigval:\t", eigval)
    print("Ans:\t", ans)
    print("Diff:\t ", np.abs(ans - eigval))
    print("Iter:\t", iters)
