# тема: обратная итерация
# src: методичка

import sys

import numpy as np

from common import *
from lab4 import get_BC, solve


def reverse_iter(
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

        l_new = 1 / np.max(x)

        if np.abs(l_new - l) < eps:
            break

        M = np.hstack([A, (x * l_new).reshape(-1, 1)])

        A = M[:, :-1]
        X = M[:, -1]
        B, C = get_BC(A)

        x = solve(B, C, X)

        l = l_new

    return x, l, iter


if __name__ == "__main__":

    sys.stdout = open("lab13.txt", "w")

    # M = np.array(
    #     [
    #         [2.2, 1.0, 0.5, 2.0],
    #         [1.0, 1.3, 2, 1],
    #         [0.5, 2, 0.5, 1.6],
    #         [2, 1, 1.6, 2],
    #     ]
    # )

    # # size = (6, 6)
    # # M = generate_symmetric_matrix(*size).astype(np.double)
    # # M /= np.max(M)

    # eigvec, eigval, iters = simple_iter(M, eps=1e-16, max_iter=10**5)
    # np_eigvals, np_eigvecs = np.linalg.eig(M)
    # np_eigval = np.min(np.abs(np_eigvals))

    # print("Eigenvalue", eigval)
    # print("Eiggvalue np diff", abs(np_eigval - eigval))
    # print()

    # print_matrix(eigvec, f"Eigenvec iters={iters}")

    # eigvec_diff = (M @ eigvec) / eigval - eigvec

    # print_matrix(eigvec_diff, "Eigenvec diff")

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

    eigvec, eigval, iters = reverse_iter(M1, eps=1e-16, max_iter=10**5)
    ans = min(eigenvalues1, key=lambda x: abs(x))

    print("M1")
    print("Eigval:\t", eigval)
    print("Ans:\t", ans)
    print("Diff:\t ", np.abs(ans - eigval))
    print("Iter:\t", iters)

    eigvec, eigval, iters = reverse_iter(M2, eps=1e-16, max_iter=10**5)
    ans = min(eigenvalues2, key=lambda x: abs(x))

    print()
    print("M2")
    print("Eigval:\t", eigval)
    print("Ans:\t", ans)
    print("Diff:\t ", np.abs(ans - eigval))
    print("Iter:\t", iters)

    eigvec, eigval, iters = reverse_iter(M3, eps=1e-16, max_iter=10**5)
    ans = min(eigenvalues3, key=lambda x: abs(x))

    print()
    print("M3")
    print("Eigval:\t", eigval)
    print("Ans:\t", ans)
    print("Diff:\t ", np.abs(ans - eigval))
    print("Iter:\t", iters)
