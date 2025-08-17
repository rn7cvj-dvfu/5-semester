# тема: простая итерация. релаксация (1.2.1, ...)

from decimal import Decimal, getcontext

import sys

import random


import numpy as np
from tabulate import tabulate

from common import compare_ans, compare_with_origin, print_matrix , generate_dominant_matrix

MAX_VALUE = 1000
MIN_VALUE = 10



def simple_iteration(
    A: np.ndarray,
    B: np.ndarray,
    eps : np.double = 1e-16,
    max_iter : int = 10 ** 5,
) -> np.ndarray:

    n = A.shape[0]

    for i in range(n):
        if np.abs(A[i, i]) <= np.abs(sum(A[i, 0:i])) + np.abs(sum(A[i, i + 1 :])):
            raise ValueError("Matrix is not diagonally dominant")


    alpha = np.array([ [ -A[i, j] / A[i, i] if i != j else 0 for j in range(n)] for i in range(n)])
    beta = np.array([B[i] / A[i, i] for i in range(n)])

    iter_count = 0

    xk = beta
    xk_prev = beta + alpha @ xk

    while np.linalg.norm(xk_prev - xk) > eps:
        xk_prev = xk
        xk = beta + alpha @ xk_prev

        iter_count += 1

        if iter_count >= max_iter:
            break

    return xk, iter_count

def relaxation_method(
    A: np.ndarray,
    B: np.ndarray,
    omega: float,
    x0: np.ndarray = None,
    eps: np.double = 1e-16,
    max_iter : int =10 ** 5,
) -> tuple:
    
    
    # n = A.shape[0]
    # x = x0.copy() if x0 is not None else np.zeros(n)
    # x = np.vectorize(Decimal)(x)

    n = A.shape[0]
    x = x0.copy() if x0 is not None else np.zeros(n)
    x = np.vectorize(Decimal)(x)
    A = np.vectorize(Decimal)(A)
    B = np.vectorize(Decimal)(B)
    omega = Decimal(omega)


    for i in range(n):
        if np.abs(A[i, i]) <= np.abs(sum(A[i, 0:i])) + np.abs(sum(A[i, i + 1 :])):
            raise ValueError("Matrix is not diagonally dominant")


    iter_count = 0
    while True:
        x_old = x.copy()

        for i in range(n):
           
            sum1 = np.dot(A[i, :i], x[:i])
            sum2 = np.dot(A[i, i + 1 :], x_old[i + 1 :])
            x[i] = (1 - omega) * x_old[i] + omega  * (B[i] - sum1 - sum2) / A[i, i]


        if iter_count >= max_iter:
            iter_count += 1
            break

        if np.linalg.norm(x_old - x) <= eps:
            iter_count += 1
            break
            
        iter_count += 1

    return np.array(x, dtype=np.float64), iter_count


sys.stdout = open("lab8.txt", "w")



getcontext().prec = 100
size = (10 , 11)

M = generate_dominant_matrix(*size , MIN_VALUE , MAX_VALUE).astype(np.double)


# M = np.vectorize(Decimal)(M)
A = M[:, :-1]
B = M[:, -1]


simple_ans , simple_counter = simple_iteration(A, B)

np_ans = np.linalg.solve(A, B)
# np_ans = np.vectorize(Decimal)(np_ans)

compare_ans(simple_ans , np_ans , f"Simple iteration difference with np.linalg.solve IterCount={simple_counter}")

compare_with_origin(A, B, simple_ans , "Simple iteration difference Origin")

omegas = [ 0.1 , 0.25, 0.5 , 1 , 1.5 , 1.75 ]

for omega in omegas:

    rel_ans , rel_counter = relaxation_method(A , B , omega)

    compare_ans(rel_ans , np_ans , f"Relaxation difference with np.linalg.solve with omega={omega} IterCount={rel_counter}")

    compare_with_origin(A, B, rel_ans , f"Relaxation difference Origin with omega={omega}")

