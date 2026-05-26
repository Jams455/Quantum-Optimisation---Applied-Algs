import numpy as np



M = np.array([
    [1, 0, 0, 0, 0],
    [0, 2, 0, 0, 0],
    [0, 0, 1493, 0, 0],
    [0, 0, 0, 10, 0],
    [0, 0, 0, 0, 690]
])




print(np.diag(M))

M_compare = np.diag(np.diag(M))

print(np.array_equal(M_compare, M))
