import numpy as np
from blackscholes import black_scholes_price

def delta_forward(S, K, T, r, sigma, h):
    """Calculates Delta using Forward Difference."""
    return (black_scholes_price(S + h, K, T, r, sigma) - black_scholes_price(S, K, T, r, sigma)) / h

def delta_central(S, K, T, r, sigma, h):
    """Calculates Delta using Central Difference."""
    return (black_scholes_price(S + h, K, T, r, sigma) - black_scholes_price(S - h, K, T, r, sigma)) / (2 * h)

def gamma_central(S, K, T, r, sigma, h):
    """Calculates Gamma using Second-Order Central Difference."""
    return (black_scholes_price(S + h, K, T, r, sigma) - 2 * black_scholes_price(S, K, T, r, sigma) + black_scholes_price(S - h, K, T, r, sigma)) / (h**2)

# ==========================================
# Experiment: Floating-Point Precision & Step Size
# ==========================================
S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

print("Criterion #1 & #4: Finite Difference Error Analysis\n")
print(f"{'Step Size (h)':<15} | {'Forward Delta':<15} | {'Central Delta':<15} | {'Gamma':<15}")
print("-" * 68)

# Test exponentially smaller step sizes
for power in range(1, 13):
    h = 10**(-power)
    
    df = delta_forward(S, K, T, r, sigma, h)
    dc = delta_central(S, K, T, r, sigma, h)
    gam = gamma_central(S, K, T, r, sigma, h)
    
    # Format output for clear visual alignment
    print(f"1e-{power:<12} | {df:<15.6f} | {dc:<15.6f} | {gam:<15.6f}")