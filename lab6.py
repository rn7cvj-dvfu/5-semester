# тема: Окаймления

# Строки / Столбцы

from decimal import Decimal, getcontext

import sys

import numpy as np
from tabulate import tabulate

from common import compare_ans, compare_with_origin, print_matrix

MAX_VALUE = 1000
MIN_VALUE = -1000

def okaimleniy(A: np.ndarray) -> np.ndarray:


    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square")
    
    if A.shape[0] == 1:

        return np.array([[1 / A[0, 0]]])

    An_1 = okaimleniy(A[:-1, :-1])


    u = A[:,-1][:-1]
    v = A[-1 ,: ][:-1]


    a = A[-1, -1] -  np.dot(v, np.dot(An_1, u))

    A_inv = np.zeros((A.shape[0] , A.shape[1]))

    A_inv[:-1, :-1] = An_1 + np.outer( np.dot(An_1 , u),  np.dot(v , An_1)) / a

    A_inv[:-1, -1] = - np.dot(An_1 , u) / a

    A_inv[-1, :-1] =  - np.dot(v , An_1) / a

    A_inv[-1, -1] = 1 / a


    # b = np.dot(An_1 , u)
    # g = np.dot(v , An_1)

    # a = A[-1, -1] + sum(A[ -1 , i]  * b[i] for i in range(A.shape[0] - 1) )

    # A_inv = np.zeros((A.shape[0] , A.shape[1]))

    # for i in range(A.shape[0] - 1):
    #     for k in range(A.shape[1] - 1):
    #         A_inv[i ,k] = An_1[i ,k] + b[i] * g[k] / a
    
    # for i in range(A.shape[0] - 1):
    #     A_inv[i , -1] = b[i] / a

    # for k in range(A.shape[1] - 1):
    #     A_inv[-1 , k] = g[k] / a

    # A_inv[-1, -1] = 1 / a

    return A_inv


# def okaimleniy(A: np.ndarray) -> np.ndarray:


#     A_inv = np.array([[1 / A[0, 0]]])

#     for k in range(1, A.shape[0]):

#         A_inv_k = A_inv

#         u = A[:k, k]
#         v = A[k, :k]
#         a = A[k, k]

#         d_k = a - np.dot(v, np.dot(A_inv_k, u))

#         A_inv_new = np.zeros((k + 1, k + 1))

#         A_inv_new[:k, :k] = (
#             A_inv_k
#             + np.outer(
#                 np.dot(A_inv_k, u),
#                 np.dot(v, A_inv_k),
#             )
#             / d_k
#         )
#         A_inv_new[:k, k] = -np.dot(A_inv_k, u) / d_k
#         A_inv_new[k, :k] = -np.dot(v, A_inv_k) / d_k
#         A_inv_new[k, k] = 1 / d_k

#         A_inv = A_inv_new

#     return A_inv



# sys.stdout = open("lab6.txt", "w")

getcontext().prec = 100
size = (10 , 11)

M = np.random.uniform(MIN_VALUE, MAX_VALUE, size=(size[0], size[1]))

M = M.astype(np.float64)

# A = M[:, :-1]
# B = M[:, -1]

M = np.vectorize(Decimal)(M)
A = M[:, :-1]
B = M[:, -1]

A = np.array(A.tolist(), dtype=np.float64)
B = np.array(B.tolist(), dtype=np.float64)

A_inv = okaimleniy(A)

np_A_inv = np.linalg.inv(A)

compare_ans(A_inv , np_A_inv , "Difference with np.linalg.inv")

X = A_inv @ B
np_X = np.linalg.solve(A, B)

compare_ans(X , np_X , "Difference with np.linalg.solve")

compare_with_origin(A, B, X , "Difference Origin")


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

    A_inv = okaimleniy(A)

    X = A_inv @ B

    np_X = np.linalg.solve(A, B)

    np_total_diff.append(compare_ans(X , np_X , use_print=False))

    total_diff.append(compare_with_origin(A, B, X , use_print=False))


np_total_mean = np.mean(np_total_diff , axis=0)
total_mean = np.mean(total_diff , axis=0)

print_matrix(np_total_mean , "Mean difference with np.linalg.solve")

print_matrix(total_mean , "Mean difference with origin")