import random

import numpy as np
from tabulate import tabulate

random.seed(42)
np.random.seed(42)


def compare_ans(a: np.array, n: np.array, header=None) -> None:

    diff = [abs(a[i] - n[i]) for i in range(len(a))]

    print_matrix(np.array(diff), header)


def compare_with_origin(A, B, X, header=None) -> None:

    X_COPY = X.copy().T

    X_COPY = A @ X_COPY
    diff = [abs(B[i] - X_COPY[i]) for i in range(len(X_COPY))]

    # return np.array(diff)

    print_matrix(np.array(diff), header)


def print_matrix(matrix: np.ndarray, header=None):

    if len(matrix.shape) == 1:
        matrix = matrix.reshape((1, matrix.shape[0]))

    str_matrix = [[str(cell) for cell in row] for row in matrix]
    s = f"{tabulate(str_matrix, tablefmt='fancy_grid' ,)}\n"

    if header is not None:
        header = str(header).center(len(s.split("\n")[0]))
        print(header)

    print(s)


def print_matrix_latex(matrix: np.ndarray, header: str = None):
    if len(matrix.shape) == 1:
        matrix = matrix.reshape((1, matrix.shape[0]))

    matrix = matrix.round(3)
    str_matrix = [[str(cell) for cell in row] for row in matrix]
    s = (
        "$$ \\begin{bmatrix} "
        + " \\\\ ".join([" & ".join(row) for row in str_matrix])
        + " \\end{bmatrix} $$"
    )
    if header is not None:
        print(header)
    print(s)


def generate_vector(size: int, low=-10, high=10) -> np.ndarray:
    return np.random.uniform(low, high, size)


def generate_matrix(size: tuple, low=-10, high=10) -> np.ndarray:
    rand_matrix = np.random.uniform(low, high, size=size)
    return rand_matrix
