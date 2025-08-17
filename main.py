import numpy as np

# from tabulate import tabulate


# def print_matrix(matrix: np.ndarray, header=None):

#     # if len(matrix.shape) == 1:
#     #     matrix = matrix.reshape((1, matrix.shape[0]))

#     str_matrix = [[str(cell) for cell in row] for row in matrix]
#     s = f"{tabulate(str_matrix, tablefmt='fancy_grid' ,)}\n"

#     if header is not None:
#         header = str(header).center(len(s.split("\n")[0]))
#         print(header)

#     print(s)


def hurwitz(coefficients):

    n = len(coefficients)
    H = np.zeros((n, n))

    for i in range(n):
        right = 2 * i + 1

        for j in range(n):

            if right > n - 1 or right < 0:
                right -= 1
                continue

            H[i][right] = coefficients[j]
            right -= 1

    for i in range(n):
        determinant_value = np.linalg.det(H[: i + 1, : i + 1])
        if determinant_value < 0:
            return False

    return True


def shipart(coefficients):

    if any(x <= 0 for x in coefficients):
        return False

    n = len(coefficients)
    H = np.zeros((n, n))

    for i in range(n):
        right = 2 * i + 1
        for j in range(n):

            if right > n - 1 or right < 0:
                right -= 1
                continue

            H[i][right] = coefficients[j]
            right -= 1

    for i in range(n, 2):
        determinant_value = np.linalg.det(H[: i + 1, : i + 1])
        if determinant_value < 0:
            return False

    return True


def michailov(coefficients):

    if len(coefficients) > 6:
        raise Exception("Метод Михайлова не применим для более 6 коэффициентов")

    if coefficients[-1] * coefficients[-2] <= 0:
        return False

    pis = coefficients[1::2]
    n = coefficients[::2]

    pis = [pis[i] * (-1) ** i for i in range(len(pis))]
    n = [n[i] * (-1) ** i for i in range(len(n))]

    pis_roots = np.roots(pis)
    n_roots = np.roots(n)

    pis_roots.sort()
    n_roots.sort()

    is_complex = np.any(np.imag(pis_roots) != 0) and np.any(np.imag(n_roots) != 0)

    if is_complex:
        raise Exception("Метод Михайлова не применим для комплексных чисел")

    if pis_roots[0] < 0:
        return False

    for i in range(min(len(pis_roots), len(n_roots))):
        if pis_roots[i] >= n_roots[i]:
            return False

    return True


# coefficients = [1 , 5 , 6]
coefficients = [1, 2, 7, 8, 10, 6]
hur = hurwitz(coefficients)
shi = shipart(coefficients)
mic = michailov(coefficients)

print("Условие Гурвица: " + ("Устойчива." if hur else "Неустойчива."))

print("Условие Льенара—Шипара.: " + ("Устойчива." if shi else "Неустойчива."))

print("Условие Михайлова: " + ("Устойчива." if mic else "Неустойчива."))
