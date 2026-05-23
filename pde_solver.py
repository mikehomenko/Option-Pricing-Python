import numpy as np
import scipy.linalg as linalg

def pde_implicit_lu(S_max, K, T, r, sigma, N_s, N_t):
    """
    Criteria #6 & #7: Solves Black-Scholes PDE via Implicit Finite Differences.
    Uses LU Decomposition to factorize the matrix once, reducing solve time.
    """
    # 1. Discretize the Grid
    dS = S_max / N_s
    dt = T / N_t
    S = np.linspace(0, S_max, N_s + 1)
    
    # 2. Terminal Condition (Payoff at expiration)
    V = np.maximum(S - K, 0)
    
    # 3. Formulate the Tridiagonal Matrix 'A'
    # These represent the differential operators scaled by step sizes
    i = np.arange(1, N_s) 
    
    alpha = -0.5 * dt * (sigma**2 * i**2 - r * i)
    beta  = 1 + dt * (sigma**2 * i**2 + r)
    gamma = -0.5 * dt * (sigma**2 * i**2 + r * i)
    
    A = np.zeros((N_s - 1, N_s - 1))
    np.fill_diagonal(A, beta)
    np.fill_diagonal(A[1:], alpha[1:])
    np.fill_diagonal(A[:, 1:], gamma[:-1])
    
    # 4. LU Decomposition (The Engineering Standard)
    # Factorize A exactly ONCE. This turns an O(N^3) bottleneck into an O(N) sweep.
    lu, piv = linalg.lu_factor(A)
    
    # 5. Backward Time Stepping
    for step in range(N_t - 1, -1, -1):
        b = V[1:N_s].copy()
        
        # Enforce Boundary Conditions
        # Lower boundary (S=0) -> Call is worthless
        # Upper boundary (S=S_max) -> Delta approaches 1
        t_current = step * dt
        upper_bound = S_max - K * np.exp(-r * (T - t_current))
        b[-1] -= gamma[-1] * upper_bound 
        
        # Solve the linear system for the current time step
        V[1:N_s] = linalg.lu_solve((lu, piv), b)
        
    return S, V

# --- Execution Test ---
S_max, K, T, r, sigma = 200.0, 100.0, 1.0, 0.05, 0.20
N_s, N_t = 100, 1000 

S_grid, V_grid = pde_implicit_lu(S_max, K, T, r, sigma, N_s, N_t)

# Find the calculated price where the underlying Stock = 100
index_100 = int(100 / (S_max / N_s))
print(f"PDE Grid Price for S=100: {V_grid[index_100]:.4f}")