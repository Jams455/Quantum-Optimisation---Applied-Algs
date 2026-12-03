import functools as ft
import numpy as np
import scipy
import matplotlib.pyplot as plt

cm = 1/2.54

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

    # Create an ordered list of matrices
    matrices = [I2] * j + [paulis[i]] + [I2] * (n - j - 1)

    # Calculate tensor product of matrices in the list
    pauli_i_j = ft.reduce(np.kron, matrices)

    pauli_shape = np.shape(pauli_i_j)

    assert len(pauli_shape) == 2
    assert pauli_shape[0] == pauli_shape[1]

    return pauli_i_j

# Constructs Ising Hamiltonian from adjacency matrix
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

# Finds the lowest energy state of H_ising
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

# Using non-degenerate Born rule to calculate probability
def Measure(psi, a):
    return np.abs(np.vdot(a, psi))**2 / np.real(np.vdot(a, a) * np.vdot(psi, psi))

def H(t, t_max, H_known, H_ising):
    return - A(t, t_max) * H_known + B(t, t_max) * H_ising

def A(t, t_max):
    return 1 - t / t_max

def B(t, t_max):
    return t / t_max

# [  H(0) , H(1) , ... , H(q-1)  ]
def Calc_H_ts(H_known, H_ising, t_max, q):
    dt = t_max / q

    H_ts = [H(k * dt, t_max, H_known, H_ising) for k in range(q)]

    return H_ts

# [  U(dt, 0) , U(2dt, dt) , ... , U(qdt, (q-1)dt)  ]
def Calc_dU_ts(H_ts, t_max, q):
    dt = t_max / q
    U_ts = [scipy.linalg.expm(- 1j * H_ts[k] * dt) for k in range(q)]

    return U_ts

# [  U(dt, 0) , U(2dt, 0) , ... , U(qdt, 0)  ]
def Calc_U_ts(dU_ts):
    U_ts = [dU_ts[0]]

    for i in range(1, len(dU_ts)):
        U_ts.append(np.dot(dU_ts[i], U_ts[i - 1]))

    return U_ts

# [  Psi(dt) , Psi(2dt) , ... , Psi(qdt)  ]
def Calc_Psi_ts(U_ts, psi_0):
    psi_ts = [np.dot(U_t, psi_0) for U_t in U_ts]
    
    return psi_ts

# Calculate probability of an array of wfn values being in a particular state
def Calc_Probs(a_n, Psi_ts):
    return [Measure(a_n, Psi_t) for Psi_t in Psi_ts]

def Calc_Probabilities(Phi_ts, Psi_ts):
    probs = []

    for Phi_t, Psi_t in zip(Phi_ts, Psi_ts):
        probs.append(Measure(Phi_t, Psi_t))

    return probs

def Calc_GS_Wfns(H_ts):
    gs_wfns = []

    for H_t in H_ts:
        (eigvals, eigvecs) = np.linalg.eig(H_t)

        min_ind = np.argmin(eigvals)

        gs_wfns.append(eigvecs[:, min_ind])

    return gs_wfns

#############################################################
######################### Main Code #########################
#############################################################

# Adjacency matix
M = np.array([
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 1],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0]
])

N = len(M)

# Different times to evolve the quantum system to
t_maxs = [1, 2, 5, 10, 100]

# How many time-steps to do
q = 1000

# Compute easy Hamiltonian
H_known = ft.reduce(np.add, [Pauli(0, i, N) for i in range(N)])

# Compute ground state of easy Hamiltonain
(eig_vals, eig_vecs) = np.linalg.eig(H_known)
eig_val_max_ind = np.argmax(eig_vals)
psi_0 = eig_vecs[:, eig_val_max_ind]

# Compute Ising Hamiltonian from adjacency matrix
H_ising = H_Ising(M)

# Find ground state if Ising Hamiltonian
optimal_solution = Find_Lowest_Energy_State(H_ising)

# Calc instantaneous Hamiltonians
H_ts_i = [Calc_H_ts(H_known, H_ising, t_max, q) for t_max in t_maxs]

# Calc infinitessimal propagators
dU_ts_i = [Calc_dU_ts(H_ts_i[i], t_maxs[i], q) for i in range(len(t_maxs))]

# Calc total propagators
U_ts_i = [Calc_U_ts(dU_ts) for dU_ts in dU_ts_i]

# Evolve initial wavefunction by each propagator
Psi_ts_i = [Calc_Psi_ts(U_ts, psi_0) for U_ts in U_ts_i]

# Success probabilities of finding MIS
success_probabilities_i = [[Measure(optimal_solution, Psi_t) for Psi_t in Psi_ts] for Psi_ts in Psi_ts_i]

# Calculate eigenvalues and eigenvecs of instantaneous Hamiltonians
H_ts = np.asarray(H_ts_i)                   # (n_tmax, q, dim, dim)
evals, evecs = np.linalg.eigh(H_ts)         # evals: (n_tmax, q, dim)
                                            # evecs: (n_tmax, q, dim, dim)

ground_states = evecs[..., :, 0]            # (n_tmax, q, dim)
ground_energies = evals[..., 0]             # (n_tmax, q)
gap = evals[..., 1] - evals[..., 0]         # (n_tmax, q)

# Probability of being in the instantaneous ground state
gs_prob_i = np.array([Calc_Probabilities(ground_states[i], Psi_ts_i[i])
                      for i in range(len(Psi_ts_i))])      # (n_tmax, q)

# Derivative per timestep (your original), and per unit time
dts = np.array(t_maxs) / q                                 # (n_tmax,)
gs_prob_deriv_i = np.gradient(gs_prob_i, axis=1)           # per step
rate = -gs_prob_deriv_i / dts[:, None]                     # leaving rate, per unit time

# Normalised time axis
x = np.arange(q) / q


#############################################################
#################### Success Probability ####################
#############################################################

h = 8.97  # cm
w = 20.84 # cm

fig, ax = plt.subplots(figsize=(w*cm, h*cm))

for t_max, probs in zip(t_maxs, success_probabilities_i):
    ax.plot(x, probs, lw=1.5, ls='-', label=f"t_max = {t_max}")

ax.set_xlabel("t / t_max", fontsize=16)
ax.set_ylabel("Success Probability", fontsize=16)
ax.legend()
fig.subplots_adjust(left=0.085, top=0.98, right=0.98, bottom=0.16)
plt.show()

#############################################################
###################### GS Probability #######################
#############################################################

h = 8.97  # cm
w = 20.84 # cm

fig, ax = plt.subplots(figsize=(w*cm, h*cm))

for t_max, gs_probs in zip(t_maxs, gs_prob_i):
    ax.plot(x, gs_probs, lw=1.5, ls='-', label=f"t_max = {t_max}")

ax.set_xlabel("t / t_max")
ax.set_ylabel("Ground state probability")
ax.legend()
fig.subplots_adjust(left=0.095, top=0.98, right=0.98)
plt.show()

#############################################################
####################### GS Prob Deriv #######################
#############################################################

h = 8.97  # cm
w = 20.84 # cm

fig, ax = plt.subplots(figsize=(w*cm, h*cm))

for t_max, deriv in zip(t_maxs, gs_prob_deriv_i):
    ax.plot(x, deriv, lw=1.5, ls='-', label=f"t_max = {t_max}")

ax.set_xlabel("t / t_max")
ax.set_ylabel("Ground state probability derivative")
ax.legend()
fig.subplots_adjust(left=0.16, top=0.98, right=0.98)
plt.show()

#############################################################
##################### Spectrum Plotter ######################
#############################################################

E = evals[-1]                          # (q, dim)
tm = t_maxs[-1]
t = np.arange(q) * tm / q

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(t, E[:, 1:], color="gray", lw=0.8)
ax.plot(t, E[:, 0], color="C3", lw=2, label="ground state")
ax.set_xlabel("t")
ax.set_ylabel("Energy")
ax.set_title(f"Spectrum, $t_{{max}}$ = {tm}")
ax.legend()
plt.show()

#############################################################
######################### Rate vs Gap #######################
#############################################################

h = 8.97  # cm
w = 20.84 # cm

fig, ax = plt.subplots(figsize=(w*cm, h*cm))

for t_max, r, g in zip(t_maxs, rate, gap):
    ax.plot(g, r, lw=1.5, ls='-', label=f"t_max = {t_max}")

ax.set_xlabel("Spectral gap $E_1 - E_0$")
ax.set_ylabel("Rate of leaving ground state $-dP_{gs}/dt$")
ax.legend()
fig.subplots_adjust(left=0.16, top=0.98, right=0.98)
plt.show()
