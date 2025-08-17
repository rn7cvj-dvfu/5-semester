# тема: вращение с преградами
# src: методичка

import sys

import numpy as np

from common import *


def sign(x: float):
    if x >= 0:
        return 1
    else:
        return -1


def find_max_off_diagonal_element(D: np.ndarray, sigma: np.float64) -> tuple:
    n = D.shape[0]
    max_val = -np.inf
    max_idx = (-1, -1)

    for i in range(n):
        for j in range(n):

            if i == j:
                continue

            if D[i, j] > max_val and np.abs(D[i, j]) >= sigma:
                max_val = D[i, j]
                max_idx = (i, j)

    return max_idx


def rotation_with_barriers(
    A: np.ndarray,
    p: int = 4,
) -> np.ndarray:
    A = A.copy()
    n = A.shape[0]

    if np.linalg.det(A) == 0:
        raise ValueError("matrix is singular")

    counter = 0

    for k in range(1, p + 1):
        sigma = np.sqrt(np.max(np.abs(np.diag(np.diag(A))))) * 10 ** (-k)

        while True:

            if counter > 10**9:
                raise ValueError("inf cycle")

            idx = find_max_off_diagonal_element(A, sigma)

            if idx == (-1, -1):
                break

            i, j = idx

            d = np.sqrt((A[i, i] - A[j, j]) ** 2 + 4 * A[i, j] ** 2)

            s = sign(A[i, j] * (A[i, i] - A[j, j])) * np.sqrt(
                1 / 2 * (1 - np.linalg.norm(A[i, i] - A[j, j]) / d)
            )

            c = np.sqrt(1 / 2 * (1 + np.linalg.norm(A[i, i] - A[j, j]) / d))

            T = np.eye(n)

            T[i, i] = c
            T[j, j] = c
            T[i, j] = -s
            T[j, i] = s

            counter += 1

            A = T.T @ A @ T

    return np.diag(A), counter


if __name__ == "__main__":

    sys.stdout = open("lab10.txt", "w")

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

    matrices = [M1, M2, M3]
    vals = [eigenvalues1, eigenvalues2, eigenvalues3]

    for i in range(len(matrices)):
        eigenvalues, counter = rotation_with_barriers(matrices[i], p=4)

        np_eigenvalues = np.linalg.eigvals(matrices[i])

        e1 = np.array(sorted(eigenvalues))
        e2 = np.array(sorted(vals[i]))
        e3 = np.array(sorted(np_eigenvalues))

        print_matrix(matrices[i], f"Исходная матрица")

        print("Количество итераций:", counter)

        print()

        print_matrix(
            e1, "Собственные значения, найденные методом вращений с преградами"
        )

        compare_ans(e1, e2, "Сравнение с данными собственными значение")

        compare_ans(e1, e3, "Сравнение с np.linalg.eigvals")
