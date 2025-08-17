import sys

import numpy as np
from common import print_matrix, print_matrix_latex


def make_matrix(A: np.ndarray, b: np.ndarray, c: np.ndarray):
    return np.vstack(
        (
            np.hstack((np.reshape(b, (A.shape[0], 1)), A, np.eye(A.shape[0]))),
            np.hstack(((np.array([0])), c, np.zeros((A.shape[0])))),
        )
    )


def make_dual_matrix(A: np.ndarray, b: np.ndarray, c: np.ndarray):
    return np.vstack(
        (
            np.hstack((np.reshape(c, (A.T.shape[0], 1)), -A.T, np.eye(A.T.shape[0]))),
            np.hstack(((np.array([0])), -b, np.zeros((A.T.shape[0])))),
        )
    )


def simplex(
    simplex_matrix: np.ndarray,
    n: int,
    m: int,
):
    while True:
        index_of_element = simplex_matrix[-1, 1:].argmin()

        if simplex_matrix[-1, 1:][index_of_element] >= 0:
            break

        else:
            min_element = np.inf
            min_line = 0
            index_of_element += 1

            for line in range(simplex_matrix.shape[0] - 1):
                if (
                    simplex_matrix[line, index_of_element] > 0
                    and simplex_matrix[line, 0]
                    / simplex_matrix[
                        line,
                        index_of_element,
                    ]
                    < min_element
                ):
                    min_line = line
                    min_element = (
                        simplex_matrix[line, 0]
                        / simplex_matrix[
                            line,
                            index_of_element,
                        ]
                    )

            print(
                f"Разрешающий элемент:\t{simplex_matrix[min_line, int(index_of_element)]:.3f} \n"
                + f"Строка:             \t{min_line + 1} \n"
                + f"Колонка:            \t{int(index_of_element) + 1}\n"
            )

            print_matrix(simplex_matrix)
            print()

            simplex_matrix[min_line, :] = (
                simplex_matrix[min_line, :]
                / simplex_matrix[
                    min_line,
                    index_of_element,
                ]
            )

            for line in range(simplex_matrix.shape[0]):
                if line == min_line:
                    continue

                simplex_matrix[line, :] = (
                    simplex_matrix[line, :]
                    - simplex_matrix[min_line, :]
                    * simplex_matrix[line, index_of_element]
                )

    ans = np.zeros(m)

    for i in range(n - 1):
        for j in range(1, m + 1):
            if simplex_matrix[i, j] == 1:
                ans[j - 1] = simplex_matrix[i, 0]
                break

    print_matrix(simplex_matrix, header="Итоговая матрица")

    return simplex_matrix[-1, 0], simplex_matrix, ans


def dual_simplex(
    simplex_matrix: np.ndarray,
    n: int,
    m: int,
):
    while True:
        index_of_element = simplex_matrix[:-1, 0].argmin()

        if simplex_matrix[:-1, 0][index_of_element] >= 0:
            break

        else:
            min_element = np.inf
            min_column = 0

            for column in range(1, simplex_matrix.shape[1]):
                if simplex_matrix[-1, column] == 0:
                    continue

                if (
                    simplex_matrix[index_of_element, column] < 0
                    and abs(
                        simplex_matrix[-1, column]
                        / simplex_matrix[index_of_element, column]
                    )
                    < min_element
                ):
                    min_column = column
                    min_element = abs(
                        simplex_matrix[-1, column]
                        / simplex_matrix[index_of_element, column]
                    )

            print(
                f"Разрешающий элемент:\t{simplex_matrix[int(index_of_element), min_column]:.3f} \n"
                + f"Колонка:            \t{min_column + 1} \n"
                + f"Строка:             \t{int(index_of_element) + 1}\n"
            )

            print_matrix(simplex_matrix)
            print()

            simplex_matrix[index_of_element, :] /= simplex_matrix[
                index_of_element, min_column
            ]

            for line in range(simplex_matrix.shape[0]):
                if line == index_of_element:
                    continue

                simplex_matrix[line, :] -= (
                    simplex_matrix[index_of_element, :]
                    * simplex_matrix[line, min_column]
                )

    ans = np.zeros(m)

    for i in range(n - 1):
        for j in range(1, m + 1):
            if simplex_matrix[i, j] == 1:
                ans[j - 1] = simplex_matrix[i, 0]
                break

    print_matrix(simplex_matrix, header="Итоговая матрица")

    return simplex_matrix[-1, 0], simplex_matrix, ans


def main():

    A = np.array(
        [
            [25, 68, 11, 68, 30, 55],
            [11, 60, 35, 44, 24, 44],
            [38, 18, 25, 52, 62, 11],
            [62, 41, 51, 27, 50, 41],
            [92, 16, 50, 10, 90, 37],
            [85, 69, 48, 81, 28, 60],
            [32, 17, 44, 65, 42, 17],
            [60, 13, 87, 52, 47, 93],
        ]
    )

    b = np.array([8, 30, 33, 39, 55, 78, 84, 94])

    c = np.array([28, 77, 81, 82, 88, 93])

    # print_matrix_latex(A, header="A")
    # print_matrix_latex(b, header="b")
    # print_matrix_latex(c, header="c")

    print("Решение задачи прямым симплекс-методом", end="\n\n")

    x1 = simplex(
        make_matrix(A, b, -c),
        n=A.shape[1],
        m=A.shape[0],
    )

    print()
    print()

    print("Решение задачи двойственным симплекс-методом", end="\n\n")

    x2 = dual_simplex(
        make_dual_matrix(A, b, -c),
        n=A.shape[0],
        m=A.shape[1],
    )

    # print()
    print("Решение задачи прямым симплекс-методом: ", x1[0])
    print("Решение задачи двойственным симплекс-методом: ", x2[0])

    print()

    print_matrix(x1[2], header="Найденное оптимальное решение симвлекс методос: ")
    # print_matrix_latex(x1[2])

    print_matrix(
        x2[2],
        header="Найденное оптимальное решение двойственным симвлекс методос: ",
    )
    # print_matrix_latex(x2[2])


if __name__ == "__main__":

    sys.stdout = open("./lab3/output.txt", "w")
    main()
