import functools as ft
import numpy as np
import scipy
import matplotlib.pyplot as plt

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

    pauli_shape = np.shape(pauli_i_j)

    assert len(pauli_shape) == 2
    assert pauli_shape[0] == pauli_shape[1]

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

def Find_Lowest_Energy_State(H_ising):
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

    soln_ket = np.zeros(2**n)
    soln_ket[min_ind] = 1

    return soln_ket

def Measure(curr_state_ket, measurement_ket):
    psi = curr_state_ket
    phi = measurement_ket

    return np.vdot((np.vdot(phi, psi)), np.vdot(phi, psi)) / (np.vdot(phi, phi) * np.vdot(psi, psi))

def H(t, t_max, H_ising):
    n = np.shape(M)[0]
    return - A(t, t_max) * ft.reduce(np.add, [Pauli(0, i, n) for i in range(n)]) + B(t, t_max) * H_ising

def A(t, t_max):
    return 1 - t / t_max

def B(t, t_max):
    return t / t_max

def Calc_Us(H_ising, t_max, q):
    n = np.shape(M)[0]

    Us = []

    for k in range(1, q + 1):
        U_dt = scipy.linalg.expm(- 1j * t_max * H(k * t_max / q, t_max, H_ising) / q)
        Us.append(U_dt)

    return Us

def Calc_Probs(Us, psi_0, lesk):
    probs = []

    psi_t = psi_0

    for i in range(len(Us)):
        U_dt = Us.pop(0)
        psi_t = np.dot(U_dt, psi_t)

        prob = Measure(psi_t, lesk)

        probs.append(prob)

    return probs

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

lowest_energy_state_ket = Find_Lowest_Energy_State(H_ising)

psi_0 = np.array([1] * np.size(lowest_energy_state_ket)) / np.sqrt(np.size(lowest_energy_state_ket))



t_maxs = [1, 2, 5, 10, 100]
q = 1000

Us_i = [Calc_Us(H_ising, t_max, q) for t_max in t_maxs]
probs_i = [Calc_Probs(Us, psi_0, lowest_energy_state_ket) for Us in Us_i]




x = np.linspace(0, 1, 1000)

fig = plt.subplot()

for t_max, probs in zip(t_maxs, probs_i):
    fig.plot(x, probs, lw=1.5, ls='-', label = f"t_max = {t_max}")


fig.set_xlabel("t / t_max")
fig.set_ylabel("Success Probability")

fig.legend()

plt.show()
