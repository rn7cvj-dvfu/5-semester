# тема: метод квадратного корня (1.1.4)

from cmath import sqrt as csqrt

import numpy as np
from tabulate import tabulate

from common import compare_ans, compare_with_origin, print_matrix

def generate_symmetric_matrix(n: int) -> np.ndarray:

    M = np.random.uniform(-1, 1, size=(n, n) )
    
    return M @ M.T


def generate_s(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    S = np.zeros((n, n), dtype=np.complex128)

    S[0, 0] = np.sqrt(A[0, 0])
    S[0, 1:] = A[0, 1:] / S[0, 0]

    for i in range(1, n):
        S[i, i] = csqrt(A[i, i] - sum(S[:i, i] ** 2))

        for j in range(i + 1, n):
            S[i, j] = (A[i, j] - sum(S[:i, i] * S[:i, j])) / S[i, i]

    return S


def square_solve(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    x = np.zeros(n, dtype=np.complex128)
    y = np.zeros(n, dtype=np.complex128)

    S = generate_s(A[:, :-1])

    for i in range(n):
        y[i] = (A[i, -1] - sum(S[j , i] * y[j] for j in range(i))) / S[i, i]

    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(S[i, j] * x[j] for j in range(i + 1, n))) / S[i, i]

    return np.array(x)


size = 10

A = generate_symmetric_matrix(size)

B = np.random.uniform(-1, 1, size=(size, 1))

ans = square_solve(np.hstack((A, B)))
np_ans = np.linalg.solve(A, B)


print_matrix(A, "Matrix A")

print_matrix(B , 'Matrix B')

compare_ans(ans, np_ans ,  "Difference NP")

compare_with_origin(A, B, ans, "Difference with origin")