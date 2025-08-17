# тема: Метод оптимального исключения (1.1.3)

import numpy as np
from decimal import Decimal, getcontext

getcontext().prec = 50

def findMaxes(M: np.ndarray) -> np.ndarray:
 
    maxCols = []

    # Проходим по каждой строке матрицы M
    for i in range(M.shape[0]):

        # Создаем список кортежей (индекс столбца, абсолютное значение элемента)
        # Исключаем столбцы, которые уже добавлены в max_cols
        candidates = [(k, abs(M[i, k])) for k in range(M.shape[0]) if k not in maxCols]
        
        max_col = max(candidates, key=lambda x: x[1])[0]
        
        maxCols.append(max_col)

    return maxCols

def rearrangeMatrix(M, maxСols):
    done = []

    for i in range(len(maxСols)):
        if (maxСols[i], i) in done or (i, maxСols[i]) in done:
            continue

        done.append((maxСols[i], i))

        # Переставляем строки
        M[[i, maxСols[i]]] = M[[maxСols[i], i]]

    return M

def basicElimination(M):

    for i in range(M.shape[0]):
        for j in range(i):
            M[i, :] -= M[i, j] * M[j, :]

        M[i, :] /= M[i, i]


        for j in range(i):
            M[j, :] -= M[j, i] * M[i, :]

        # print(M)
        # print('-' * 10)

    return M

def solve(M):
    ans = []
    for i in range(M.shape[0]):
        index = np.argmax(np.abs(M[:, i]))
        ans.append((index, M[index, -1]))

    return list(map(lambda x: np.float64(x[1]), sorted(ans, key=lambda x: x[0])))


def optimal(M):


    # cols = findMaxes(M)

    cols = np.array([i  for i in range(M.shape[0])])


    # print(M)
    # print(cols)
    # print(rearrangeMatrix(M, cols))
    # print(basicElimination(rearrangeMatrix(M, cols)))

    # n_cols = findMaxes(M)
    n_cols =  np.array([i  for i in range(M.shape[0])])

    return solve(basicElimination(rearrangeMatrix(M, n_cols)))




size = (10,11)
M = np.random.uniform(-1000, 1000, size=(size[0], size[1])  )

M_COPY = M.copy()

# print(M)

M = M.astype(float)

ans = optimal(M)
np_ans = np.linalg.solve(M_COPY[:, :-1], M_COPY[:, -1])



diff = [abs(np_ans[i] - ans[i]) for i in range(len(np_ans))]

print("Решение с помощью numpy:")


for i in np_ans:
    print(f"{i}")


print()
print("-" * 20)
print()

print("Решение с помощью алгоритма:")

for i in ans:
    value = float(i)
    print(f"{value}")

print()
print("-" * 20)
print()


print("Разница:")

for i in diff:
    print(i)


print()
print("-" * 20)
print()

print('Проверка')

A = M_COPY[:, :-1]

B = np.matrix(ans).T

x = A @ B
print(x)

print()

x_0 = M_COPY[:, -1].reshape(-1, 1)

print(x_0)

print()

diff = [x_0[i] - x[i] for i in range(len(x_0))]

for i in diff:
    print(i)