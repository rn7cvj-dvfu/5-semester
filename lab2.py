# тема: Схема Гаусса с выбором главного элемента

import sys

import numpy as np

from common import compare_ans, compare_with_origin, print_matrix


def printMatrix(M):
    for i in range(len(M)):
        for j in range(len(M[i])):
            print(f"{M[i][j]:.2f}", end="\t")
        print()


def findMax(M):

    mx = None
    index_i = None
    index_j = None

    for i in range(len(M)):
        for j in range(len(M[i]) - 1):
            if mx is None or abs(M[i][j]) > abs(mx):
                mx = M[i][j]
                index_i = i
                index_j = j

    return (mx, index_i, index_j)


def cutMax(M):

    mx, i_mx, j_mx = findMax(M)

    m = [-M[i][j_mx] / M[i_mx][j_mx] for i in range(len(M))]
    mx_row = M[i_mx]
    alphas = [mx_row[i] / mx for i in range(len(mx_row))]

    M1 = np.zeros(M.shape)

    for i in range(len(M1)):
        if i == i_mx:
            continue

        for j in range(len(M1[i])):
            if j == j_mx:
                continue

            M1[i][j] = M[i][j] + mx_row[j] * m[i]

    return {
        "origin": M1,
        "a": alphas[:-1],
        "b": alphas[-1],
    }


def cutToTriangular(M):
    alphas = []
    betas = []

    for i in range(min(M.shape)):
        ans = cutMax(M)

        M = ans["origin"]
        # printMatrix(M)
        # print('-' * 20)

        alphas.append(ans["a"])
        betas.append(ans["b"])

    return {
        "a": alphas,
        "b": betas,
    }


def solveSystem(M):
    min_matrix = cutToTriangular(M)

    alphas = min_matrix["a"]
    betas = min_matrix["b"]

    ans = {}

    for i in range(len(alphas) - 1, -1, -1):
        eq = alphas[i]

        for index, coef in ans.items():
            betas[i] = betas[i] - eq[index] * coef
            eq[index] = 0

        counter = 0

        for k in range(len(eq)):
            if eq[k] != 0 and ans.get(k) is None:
                ans[k] = betas[i] / eq[k]
                counter += 1

        if counter > 1:
            raise Exception("No single solution")

    return {k: ans[k] for k in sorted(ans)}


if __name__ == "__main__":

    sys.stdout = open("lab2.txt", "w")

    origin_diffs = []
    np_diffs = []

    for i in range(1, 100):

        size = (10, 11)
        M = np.random.uniform(-1000, 1000, size=size)

        A = M[:, :-1]
        B = M[:, -1]

        ans = solveSystem(M)
        ans = np.array(list(ans.values()))

        np_ans = np.linalg.solve(A, B)

        origin_diffs.append(compare_with_origin(A, B, ans, use_print=False))
        np_diffs.append(compare_ans(ans, np_ans, use_print=False))

    mean_origin = np.mean(origin_diffs, axis=0)
    mean_np = np.mean(np_diffs, axis=0)

    print("Проекра на матрицах 10 на 11")
    print()

    print_matrix(mean_origin, header="Средняя разница при проверки подставкой")
    print_matrix(mean_np, header="Средняя разница при сравнении с numpy")
