import numpy as np
from tabulate import tabulate
import random

# random.seed(42)


def compare_ans(a : np.array , n : np.array , header=None , use_print = True,) -> None:

    diff = [abs(a[i] - n[i]) for i in range(len(a))]

    if use_print:
        print_matrix(np.array(diff) , header)

    return diff

def compare_with_origin(A , B , X , header=None , use_print = True,) -> np.array:

    X_COPY = X.copy().T

    X_COPY = A @ X_COPY
    diff = [abs(B[i] - X_COPY[i]) for i in range(len(X_COPY))]

    # return np.array(diff)

    if use_print:
        print_matrix(np.array(diff) , header)

    return diff

def print_matrix(matrix, header=None):

    if len(matrix.shape) == 1:
        matrix = matrix.reshape((1, matrix.shape[0]))

    str_matrix = [[str(cell) for cell in row] for row in matrix]
    s = f"{tabulate(str_matrix, tablefmt='fancy_grid' , maxcolwidths=10)}\n"

    if header is not None:
        header = str(header).center(len(s.split("\n")[0]))
        print(header)

    print(s)

def generate_dominant_matrix(
    n: int,
    m: int,
    min_border: int = -100,
    max_border: int = 100,
) -> np.ndarray:
    if n > m:
        raise ValueError("n must be less or equal than m")

    A = np.random.uniform(min_border, max_border, size=(n, n))

    for i in range(n):
        row_sum = np.sum(np.abs(A[i, :])) - np.abs(A[i, i])

        if A[i, i] >= 0:
            A[i, i] = row_sum + np.random.uniform(1, 10)
        else:
            A[i, i] = -(row_sum + np.random.uniform(1, 10))

    if n != m:
        b = np.random.uniform(min_border, max_border, size=(n, np.abs(n - m)))
        M = np.hstack((A, b)).astype(np.double)

    else:
        M = A

    return M