

import numpy as np

MATRIX_COUNT = 1000
MIN_N = 2
MAX_N = 10

results = []

for _ in range(MATRIX_COUNT):
    n = np.random.randint(MIN_N, MAX_N)
    A = np.random.rand(n, n)

    frobenius_norm = np.sqrt(np.sum(A**2))
    infinity_norm = np.max(np.sum(np.abs(A), axis=1))

    lower_bound = frobenius_norm / np.sqrt(n)
    upper_bound = frobenius_norm * np.sqrt(n)

    results.append(lower_bound <= infinity_norm <= upper_bound)

passed = all(results)
print(
    f"Все {MATRIX_COUNT} матриц { 'удовлетворяют' if passed else 'не удовлетворяют' } неравенству"
)
