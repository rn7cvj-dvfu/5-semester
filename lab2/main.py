import sys
import numpy as np
import random

from tabulate import tabulate

from common import print_matrix, generate_matrix, generate_vector


def f(A, x, b):
    return 1 / 2 * x.T @ A @ x + b @ x


def F(
    A: np.ndarray, 
    b: np.ndarray, 
    x0: np.ndarray, 
    x: np.ndarray, 
    r: int,
) -> np.ndarray:
    
    
    result = A @ x[: len(x0)] + 2 * x[-1] * (x[: len(x0)] - x0) + b
    result = np.append(result, np.linalg.norm(x[: len(x0)] - x0) ** 2 - r**2)
    return result


def jacobian(A: np.ndarray, x0: np.ndarray, x: np.ndarray):
    n = len(x0)
    J = np.zeros((n + 1, n + 1))
    J[:n, :n] = A + 2 * x[-1] * np.eye(n)
    J[:n, n] = 2 * (x[:n] - x0)
    J[n, :n] = 2 * (x[:n] - x0)
    return J


def newton(A, x0, r, b, guess, eps=1e-6):
    xk = [guess]

    f_val = F(A, b, x0, guess, r)
    j = jacobian(A, x0, guess)
    rev_j = np.linalg.inv(j)
    xk.append(xk[0] - rev_j @ f_val)

    while np.linalg.norm(xk[-1] - xk[-2]) >= eps:
        f1 = F(A, b, x0, xk[-1], r)
        j1 = jacobian(A, x0, xk[-1])
        rev_j1 = np.linalg.inv(j1)
        xk.append(xk[-1] - rev_j1 @ f1)

    return xk[-1]




sys.stdout = file = open("lab2/output.txt", "w")


A = generate_matrix((4, 4))
A = np.array( [
    [1.04369742, 0.49037756, 0.77984053, 0.56504329],
    [0.49037756, 0.32016763, 0.52036595, 0.24351757],
    [0.77984053, 0.52036595, 0.95781495, 0.73743834],
    [0.56504329, 0.24351757, 0.73743834, 1.47289463],
])

# # b = generate_vector(4)
b = np.array([-9.0862669, 5.02398637, 6.08057186, -5.57370357])

# # x0 = generate_vector(4)
x_0 = np.array([-2.19209309, -8.18363996, 4.06291502, 8.49511355])


# r = random.randint(20, 70)
r = 44

np.set_printoptions(precision=2, suppress=True, linewidth=100)


print_matrix(A, header="Матрица A")

print_matrix(b , header="Вектор b")

print_matrix(x_0 , header="Вектор x0")

print(f"Радиус r: {r}")
print()


x_min = -np.linalg.inv(A) @ b
print_matrix(x_min, header="Точка подозрительная на минимум")

print(f"Значение функции f в точке минимума: {f(A, x_min, b)}")

print()
print(f"||x - x0||: {np.linalg.norm(x_min - x_0)}, Радиус r: {r}\n")


guesses = np.array(
    [

        np.array([ *x_0 , 0 ])  + np.array([r, 0 ,0 ,0 ,r]),
        np.array([ *x_0 , 0 ])  + np.array([ -r, 0 ,0 ,0 ,r]),

        np.array([ *x_0 , 0 ])  + np.array([0 ,r, 0 ,0 ,r]),
        np.array([ *x_0 , 0 ])  + np.array([ 0, -r, 0 ,0 ,r]),

        np.array([ *x_0 , 0 ])  + np.array([0 , 0 ,r,0 ,r]),
        np.array([ *x_0 , 0 ])  + np.array([0 , 0, -r, 0 ,r]),

        np.array([ *x_0 , 0 ])  + np.array([0 ,0 ,0, r ,r]),
        np.array([ *x_0 , 0 ])  + np.array([0 ,0 ,0 , -r,r]),

    ]
)


for i in range(len(guesses)):
    print_matrix(guesses[i], header="Начальное приближение " + str(i + 1))

print()


results = []

for i, guess in enumerate(guesses):

    res = newton(A, x_0, r, b, guess)
    

    data = np.array([*guess , f(A , res[:4] , b) , *res[:4] , res[-1]  ])

    data = [data]

    headers = ["Начальное приближение" , "" , "" , "" , "" , "f(x_i)" , "x_i" , "" , "" , "" , "y_i"]

    s = f"{tabulate(data, tablefmt='fancy_grid' , maxcolwidths=10 , headers=headers)}\n"

    print("Итерация: ", i + 1)
    print(s)

    results.append(
        {
            "i" : i,
            "start" : guess,
            "f(x)" : f(A , res[:4] , b),
            "x" : res[:4],
            "y" : res[-1]
        }
    )


filtered_results = list(filter(lambda x: x["y"] >= 0, results))

print("Результаты при y >= 0")
print()

for i, res in enumerate(filtered_results):

    data = np.array([*res["start"] , res["f(x)"] , *res["x"] , res["y"]  ])

    data = [data]

    headers = ["Начальное приближение" , "" , "" , "" , "" , "f(x_i)" , "x_i" , "" , "" , "" , "y_i"]

    s = f"{tabulate(data, tablefmt='fancy_grid' , maxcolwidths=10 , headers=headers)}\n"

    print("Итерация: ", res["i"] + 1)
    print(s)

