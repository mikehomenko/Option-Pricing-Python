import numpy as np
from scipy.stats import norm
from blackscholes import black_scholes_price

# 1. The Derivative (Vega)
def bs_vega(S, K, T, r, sigma):
    """Calculates the partial derivative of option price with respect to volatility."""
    # Ensure time is positive to avoid division by zero
    T = max(T, 1e-10)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    
    # norm.pdf is the probability density function
    return S * np.sqrt(T) * norm.pdf(d1)

# 2. The Newton-Raphson Solver
def implied_volatility(target_price, S, K, T, r, max_iter=100, tol=1e-6):
    """Solves for implied volatility using the Newton-Raphson method."""
    
    # Initial guess: 20% volatility is a standard starting point
    sigma = 0.20 
    
    for i in range(max_iter):
        price = black_scholes_price(S, K, T, r, sigma) 
        
        diff = price - target_price
        
        if abs(diff) < tol:
            print(f"Converged in {i} iterations.")
            return sigma, i #added i return for comparison
            
        # Calculate the derivative (Vega)
        v = bs_vega(S, K, T, r, sigma)
        
        # Failsafe: If Vega is near zero, the tangent line is flat, and the algorithm will shoot to infinity.
        if v < 1e-8:
            print("Algorithm failed: Vega is too small (flat gradient).")
            return np.nan
            
        # The Newton-Raphson update step
        sigma = sigma - (diff / v)
        
    print("Algorithm failed to converge within max iterations.")
    return np.nan

#Bisection for root finding comparison

def iv_bisection(target_price, S, K, T, r, low=1e-6, high=2.0, tol=1e-6, max_iter=100):
    """Criterion #2: Bisection Method for Root Finding."""
    for i in range(max_iter):
        mid = (low + high) / 2
        price = black_scholes_price(S, K, T, r, mid)
        diff = price - target_price
        
        if abs(diff) < tol:
            return mid, i  # Return result AND iteration count
        
        if diff > 0:
            high = mid
        else:
            low = mid
            
    return mid, max_iter

# --- Execution ---
# Let's say the market is pricing this option at 12.50
market_price = 12.50
S = 100.0
K = 100.0
T = 1.0
r = 0.05

iv_value, iters = implied_volatility(market_price, S, K, T, r)
iv = implied_volatility(market_price, S, K, T, r)
print(f"Calculated Implied Volatility: {iv_value:.4f} (or {iv*100:.2f}%)")