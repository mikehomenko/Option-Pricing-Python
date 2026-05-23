import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Import your underlying engines
# Ensure these function names match exactly what you wrote in your files
from blackscholes import black_scholes_price
from solvers import iv_newton
from pde_solver import pde_implicit_lu

st.set_page_config(page_title="Options Pricing Engine", layout="wide")
st.title("Numerical Methods: Options Pricing Engine")

st.sidebar.header("Market Parameters")
S = st.sidebar.slider("Stock Price (S)", 50.0, 150.0, 100.0)
K = st.sidebar.slider("Strike Price (K)", 50.0, 150.0, 100.0)
T = st.sidebar.slider("Time to Maturity (T)", 0.1, 3.0, 1.0)
r = st.sidebar.slider("Risk-Free Rate (r)", 0.0, 0.15, 0.05)
sigma = st.sidebar.slider("Volatility (σ)", 0.05, 1.0, 0.20)

tab1, tab2, tab3 = st.tabs(["Analytical Baseline", "Implied Volatility (Inverse)", "PDE Solver (Linear Systems)"])

with tab1:
    st.subheader("Black-Scholes (Ground Truth)")
    bs_price = black_scholes_price(S, K, T, r, sigma)
    st.metric(label="Theoretical Call Price", value=f"${bs_price:.4f}")

with tab2:
    st.subheader("Newton-Raphson Root Finding")
    target_price = st.number_input("Observed Market Price", value=10.50)
    if st.button("Calculate IV"):
        iv, iters = iv_newton(target_price, S, K, T, r)
        st.success(f"Converged in {iters} iterations.")
        st.metric(label="Implied Volatility", value=f"{iv*100:.2f}%")

with tab3:
    st.subheader("Implicit Finite Difference & LU Decomposition")
    st.write("Solving the Black-Scholes PDE across a discretized grid.")
    if st.button("Solve Grid"):
        # Using a slightly smaller grid for instant web response
        S_grid, V_grid = pde_implicit_lu(200.0, K, T, r, sigma, 100, 500)
        
        # Plotting the PDE output
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(S_grid, V_grid, label='PDE Option Value', color='cyan')
        ax.plot(S_grid, np.maximum(S_grid - K, 0), '--', label='Intrinsic Payoff', color='white', alpha=0.5)
        ax.set_xlim(50, 150)
        ax.set_ylim(0, 60)
        ax.set_facecolor('#1e1e1e')
        fig.patch.set_facecolor('#121212')
        ax.grid(color='#333', alpha=0.5)
        ax.legend()
        st.pyplot(fig)