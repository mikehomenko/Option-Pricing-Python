import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d, CubicSpline

# 1. The Discrete Market Data
# Strikes: 90, 95, 100, 105, 110
strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
# Implied Volatilities (The "Smile"): Options further from the current price cost more
ivs = np.array([0.28, 0.24, 0.20, 0.22, 0.26]) 

# Generate a dense array of 100 points between 90 and 110 for smooth plotting
dense_strikes = np.linspace(90, 110, 100)

# 2. Linear Interpolation (The Naive Approach)
linear_engine = interp1d(strikes, ivs, kind='linear')
iv_linear = linear_engine(dense_strikes)

# 3. Cubic Spline Interpolation (The Engineering Standard)
spline_engine = CubicSpline(strikes, ivs)
iv_spline = spline_engine(dense_strikes)

# ==========================================
# Proof of Concept (Visualization for your Report)
# ==========================================
plt.figure(figsize=(10, 6))

# Plot the raw data
plt.plot(strikes, ivs, 'ko', markersize=8, label='Market Data (Discrete)')

# Plot the interpolations
plt.plot(dense_strikes, iv_linear, 'r--', label='Linear Interpolation')
plt.plot(dense_strikes, iv_spline, 'b-', linewidth=2, label='Cubic Spline Interpolation')

plt.title('Volatility Smile: Linear vs. Cubic Spline Interpolation')
plt.xlabel('Strike Price (K)')
plt.ylabel('Implied Volatility (σ)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()