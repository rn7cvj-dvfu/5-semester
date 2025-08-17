import matplotlib.pyplot as plt
import numpy as np


# Функция для вычисления числа обусловленности матрицы
def condition_number(A):
    return np.linalg.norm(A, 2) * np.linalg.norm(np.linalg.inv(A), 2)


MATRIX_COUNT = 1000
MIN_N = 2
MAX_N = 10

num_matrices = 1000  #
sizes = np.random.randint(2, 21, size=num_matrices)  # Случайные размеры от 2 до 20

condition_numbers = []


for _ in range(MATRIX_COUNT):
    n = np.random.randint(MIN_N, MAX_N)
    A = np.random.rand(n, n)

    # Применяем QR-разложение для получения ортогональной матрицы
    Q, _ = np.linalg.qr(A)

    mu_2_A = condition_number(Q)

    condition_numbers.append(mu_2_A)

passed = all([num == 1] for num in condition_numbers)

print(
    f"Все {MATRIX_COUNT} матриц { 'удовлетворяют' if passed else 'не удовлетворяют' } условию"
)
