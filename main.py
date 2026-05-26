import functools as ft
import numpy as np

I2 = np.array([
    [1, 0],
    [0, 1]
])

pauli_x = np.array([
    [0, 1],
    [1, 0]
])

pauli_y = np.array([
    [0, -1j],
    [1j, 0]
])

pauli_z = np.array([
    [1, 0],
    [0, -1]
])

paulis = [pauli_x, pauli_y, pauli_z]

# Pauli x (i=0), y (i=1), z (i=2) on qubit j out of n operator 
def Pauli(i, j, n):
    assert n >= 2
    assert 0 <= j < n
    assert 0 <= i <= 2

    matrices = [I2] * j + [paulis[i]] + [I2] * (n - j - 1)

    pauli_i_j = ft.reduce(np.kron, matrices)

    return pauli_i_j

def IsDiagonal(M):
    M_cpy = np.diag(np.diag(M))

    return np.array_equal(M_cpy, M)

def H_Ising(M):
    shape = np.shape(M)
    
    assert len(shape) == 2
    assert shape[0] == shape[1]

    kappa = 0.5
    n = shape[0]

    assert n >= 2

    # Create H_ising
    H_ising = np.zeros((2**n, 2**n))

    for k in range(n):
        for j in range(n):
            H_ising += M[k][j] * np.dot(Pauli(2, k, n), Pauli(2, j, n))

    for j in range(n):
        H_ising += kappa * Pauli(2, j, n)

    for k in range(n):
        for j in range(n):
            H_ising -= (M[k][j] + M[j][k]) * Pauli(2, j, n)
    
    return H_ising



#############################################################
######################### Main Code #########################
#############################################################

M = np.array([
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 1],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0]
])




H_ising = H_Ising(M)
n = np.shape(M)[0]

min = 2**32
min_ind = 10**5

for i in range(2**n):
    for j in range(2**n):
        val = H_ising[i][j]
        if H_ising[i][j] != 0:
            assert i == j
            if val <= min:
                min = val
                min_ind = i
            print(val)

soln_ket = np.zeros(2**n)
soln_ket[min_ind-1] = 1

print(soln_ket)
