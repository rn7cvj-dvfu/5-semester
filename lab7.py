# тема: метод отражений (1.1.6)


from decimal import Decimal, getcontext

import sys

import numpy as np
from tabulate import tabulate

from common import compare_ans, compare_with_origin, print_matrix

MAX_VALUE = 1000
MIN_VALUE = -1000


def calculate_pk(matrix_A, k):
    n = matrix_A.shape[0]  #
    pk = np.zeros(n)     

    a_kk = matrix_A[k, k]

    sum_squares = np.sum(matrix_A[k:, k]**2)

    sigma_k = 1 if a_kk >= 0 else -1

    pk[k] = a_kk + sigma_k * np.sqrt(sum_squares)

    pk[k + 1:] = matrix_A[k + 1:, k]

    return pk


# def find_QR(A : np.ndarray, B : np.ndarray) -> tuple[ np.ndarray , np.ndarray]:


#     n = A.shape[0]
#     Q = np.ones((n , n))  
#     R = A.copy()    

#     all_p = []

#     for k in range(n - 1):
        
#         p_k = calculate_pk(R, k) 
#         P = np.zeros((n, n))

#         all_p.append(P)

#         for i in range(n):
#             for j in range(n):
#                 P[i, j] = (1 if i == j else 0) - 2 * p_k[i] * p_k[j] / np.float64(
#                     np.sum(p_k[k:n] ** 2)
#                 )


#         R = P @ R

#     Q = np.linalg.multi_dot(all_p)

#     return Q, R

def find_QR_recursive(A: np.ndarray, k: int, all_p: list = []) -> tuple[np.ndarray, np.ndarray]:
    n = A.shape[0]
    if k == n - 1:
        return np.eye(n), A

    p_k = calculate_pk(A, k)
    P = np.eye(n) - 2 * np.outer(p_k, p_k) / np.sum(p_k[k:n] ** 2)
    all_p.append(P)

    R = P @ A
    Q_next, R_next = find_QR_recursive(R, k + 1, all_p)

    Q = P @ Q_next
    return Q, R_next

def find_QR(A: np.ndarray,) -> tuple[np.ndarray, np.ndarray]:

    Q, R = find_QR_recursive(A, 0)
    return Q, R
    
def solve(A , B) -> np.ndarray:
    n = A.shape[0]
    x = np.zeros(n)
    Q, R = find_QR(A)

    g = np.dot(Q.T, B)


    for i in range(n - 1, -1, -1):
        x[i] = (g[i] - sum(R[i, j] * x[j] for j in range(i + 1, n))) / R[i, i]

    return x

sys.stdout = open("lab7.txt", "w")

getcontext().prec = 100
size = (10 , 11)

M = np.random.uniform(MIN_VALUE, MAX_VALUE, size=(size[0], size[1]))

M = M.astype(np.float64)

A = M[:, :-1]
B = M[:, -1]

M = np.vectorize(Decimal)(M)
A = M[:, :-1]
B = M[:, -1]

A = np.array(A.tolist(), dtype=np.float64)
B = np.array(B.tolist(), dtype=np.float64)

Q, R = find_QR(A)

Q_np, R_np = np.linalg.qr(A)

print_matrix(np.abs(Q - Q_np), "Q diff")

print_matrix(np.abs(R - R_np), "R diff")


x = solve(A, B)

np_x = np.linalg.solve(A, B)

compare_ans(x , np_x , "Difference with np.linalg.solve")

compare_with_origin(A, B, x , "Difference Origin")

np_total_diff = [ ]
total_diff = []

for i in range(100):

    M = np.random.uniform(MIN_VALUE, MAX_VALUE, size=(size[0], size[1]))

    M = M.astype(np.float64)

    # A = M[:,:-1]
    # B = M[:, -1]

    M = np.vectorize(Decimal)(M)
    A = M[:, :-1]
    B = M[:, -1]

    A = np.array(A.tolist(), dtype=np.float64)
    B = np.array(B.tolist(), dtype=np.float64)

    x = solve(A , B)


    np_X = np.linalg.solve(A, B)

    np_total_diff.append(compare_ans(x , np_X , use_print=False))

    total_diff.append(compare_with_origin(A, B, x , use_print=False))


np_total_mean = np.mean(np_total_diff , axis=0)
total_mean = np.mean(total_diff , axis=0)

print_matrix(np_total_mean , "Mean difference with np.linalg.solve")

print_matrix(total_mean , "Mean difference with origin")