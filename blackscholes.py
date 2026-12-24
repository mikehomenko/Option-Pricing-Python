import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def calculate_d1_d2(S, K, T, r, sigma):
    """Calculates d1 and d2 parameters."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def black_scholes_price(S, K, T, r, sigma, option_type='call'):
    """Computes the Black-Scholes price for a call or put option."""
    # Handle edge case where time to expiry is zero
    if T <= 0:
        if option_type == 'call':
            return np.maximum(0.0, S - K)
        return np.maximum(0.0, K - S)

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma)
    
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("Invalid option_type. Use 'call' or 'put'.")
    
    return price

# --- Execution and Visualization ---
 
# Define static parameters
strike_price = 100.0
time_to_maturity = 1.0  # 1 year
risk_free_rate = 0.05   # 5%
volatility = 0.20       # 20%

# Generate an array of underlying stock prices from 50 to 150
stock_prices = np.linspace(50, 150, 100)

# Vectorized computation (no loops needed)
call_prices = black_scholes_price(stock_prices, strike_price, time_to_maturity, risk_free_rate, volatility, 'call')
put_prices = black_scholes_price(stock_prices, strike_price, time_to_maturity, risk_free_rate, volatility, 'put')

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(stock_prices, call_prices, label='Call Option', linewidth=2)
plt.plot(stock_prices, put_prices, label='Put Option', linewidth=2)

# Aesthetics
plt.axvline(x=strike_price, color='black', linestyle='--', label='Strike Price (K=100)')
plt.axhline(y=0, color='black', linewidth=0.5)
plt.title('Black-Scholes Option Pricing Model')
plt.xlabel('Underlying Asset Price (S)')
plt.ylabel('Option Theoretical Value')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Render
plt.show()