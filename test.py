from solvers import implied_volatility, iv_bisection

market_price = 10.50
S,K,T,r = 100, 100, 1, 0.5

iv_newton_val, iters_newton = implied_volatility(market_price, S, K, T, r)
iv_bisec_val, iters_bisec = iv_bisection(market_price, S,K,T,r)

print("Comparison results: ")
print(f"Newton-Raphson: Result={iv_newton_val:.4f}, Iterations={iters_newton}")
print(f"Bisection:      Result={iv_bisec_val:.4f}, Iterations={iters_bisec}")