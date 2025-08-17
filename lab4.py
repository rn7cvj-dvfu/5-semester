# тема: Схема Халецкого (1.1.5)

from decimal import Decimal, getcontext

import numpy as np
from tabulate import tabulate

getcontext().prec = 50


def get_origin_diff(A, X_ORIGING, X):

    X = X.T

    X = A @ X

    diff = [abs(X_ORIGING[i] - X[i]) for i in range(len(X_ORIGING))]

    return np.array(diff)


def print_matrix(matrix, header=None):

    if len(matrix.shape) == 1:
        matrix = matrix.reshape((1, matrix.shape[0]))

    str_matrix = [[str(cell) for cell in row] for row in matrix]
    s = f"{tabulate(str_matrix, tablefmt='fancy_grid' , maxcolwidths=10  )}\n"

    if header is not None:
        header = str(header).center(len(s.split("\n")[0]))
        print(header)

    print(s)


def get_BC(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]

    B = np.zeros((n, n))
    C = np.eye(n)

    for i in range(n):
        for j in range(n):

            if i >= j and j > 0:
                B[i, j] = A[i, j] - sum(B[i, k] * C[k, j] for k in range(j))
            else:
                B[i, 0] = A[i, 0]

            if 0 < i and i < j:
                C[i, j] = (A[i, j] - sum(B[i, k] * C[k, j] for k in range(i))) / B[i, i]
            else:
                C[0, j] = A[0, j] / B[0, 0]

    return B, C


# def solve(
#     A: np.ndarray,
#     X: np.ndarray,
#     B: np.ndarray,
#     C: np.ndarray,
# ) -> np.ndarray:


#     # y = np.linalg.inv(B) @ X
#     # x = np.linalg.inv(C) @ y

#     n = A.shape[0]

#     y = np.zeros(n)
#     x = np.zeros(n)

#     y[0] = (X[0]) / B[0, 0]

#     for i in range(1, n):
#         y[i] = (X[i] - sum(B[i, k] * y[k] for k in range(i ))) / B[i, i]

#     x[n - 1] = y[n - 1]

#     for i in range(1, n)[::-1]:
#         x[i] = y[i] - sum(C[i, j] * x[j] for j in range(i , n))


#     return x


def solve(B, C, X):
    y = solve_y(B, X)
    x = solve_x(C, y)

    return x


def solve_y(B, X):
    x = np.zeros_like(X, dtype=float)
    n = len(X)
    for i in range(n):
        sum_ax = sum(B[i, j] * x[j] for j in range(i))
        x[i] = (X[i] - sum_ax) / B[i, i]

    return x


def solve_x(C, y):
    x = np.zeros_like(y, dtype=float)
    n = len(y)
    for i in range(n - 1, -1, -1):
        sum_ax = sum(C[i, j] * x[j] for j in range(i + 1, n))
        x[i] = (y[i] - sum_ax) / C[i, i]

    return x


if __name__ == "__main__":

    size = (3, 4)
    M = np.random.uniform(-1000, 1000, size=(size[0], size[1]))

    A = M[:, :-1]
    X = M[:, -1]

    B, C = get_BC(A)

    ans = solve(B, C, X)
    np_ans = np.linalg.solve(A, X)

    np_diff = np.array([abs(ans[i] - np_ans[i]) for i in range(len(ans))])

    origin_diff = get_origin_diff(A, X, ans)

    np_origin_diff = get_origin_diff(A, X, np_ans)

    print_matrix(M, "Origin")

    print_matrix(A, "Matrix A")

    print_matrix(X, "Matrix X")

    print_matrix(B, "Matrix B")

    print_matrix(C, "Matrix C")

    print_matrix(ans, "Solution")

    print_matrix(np_ans, "Numpy solve")

    print_matrix(B @ C - A, "B @ C - A")

    print_matrix(np_diff, "Solution / Numpy diff ")

    print_matrix(origin_diff, "Origin diff ")

    # print_matrix(np_origin_diff, "Numpy Origin diff ")
