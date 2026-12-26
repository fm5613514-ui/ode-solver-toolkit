"""
Automatic test table for the ODE Solver Toolkit.
Run:  python test_cases.py
"""
import sympy as sp
from main import (x, t, first_order_solve, second_order_solve, laplace_solve,
                  exp_model, parse_expression)

results = []


def record(no, desc, inp, expected, output, passed):
    results.append((no, desc, inp, expected, output, passed))


def same(expr1, expr2):
    return sp.simplify(expr1 - expr2) == 0


# 1 First order separable
sol = first_order_solve("2*x*y", 0, 1)
record(1, "First order (separable)", "y'=2xy, y(0)=1",
       "y = exp(x^2)", str(sol.rhs), same(sol.rhs, sp.exp(x**2)))

# 2 First order linear
sol = first_order_solve("exp(-x) - 2*y", 0, 0)
record(2, "First order (linear)", "y'+2y=e^-x, y(0)=0",
       "y = e^-x - e^-2x", str(sol.rhs), same(sol.rhs, sp.exp(-x) - sp.exp(-2*x)))

# 3 Second order distinct real roots
sol = second_order_solve(1, -3, 2, "exp(3*x)", (0, 0))
exp3 = sp.exp(x)/2 - sp.exp(2*x) + sp.exp(3*x)/2
record(3, "Second order (distinct roots)", "y''-3y'+2y=e^3x, y(0)=0, y'(0)=0",
       "y = e^x/2 - e^2x + e^3x/2", str(sol.rhs), same(sol.rhs, exp3))

# 4 Second order repeated root
sol = second_order_solve(1, 4, 4, "0", (1, 0))
record(4, "Second order (repeated root)", "y''+4y'+4y=0, y(0)=1, y'(0)=0",
       "y = (1+2x)e^-2x", str(sol.rhs), same(sol.rhs, (1 + 2*x)*sp.exp(-2*x)))

# 5 Second order complex roots
sol = second_order_solve(1, 2, 5, "0", (1, 0))
exp5 = sp.exp(-x)*(sp.cos(2*x) + sp.sin(2*x)/2)
record(5, "Second order (complex roots)", "y''+2y'+5y=0, y(0)=1, y'(0)=0",
       "y = e^-x (cos2x + 0.5 sin2x)", str(sol.rhs), same(sol.rhs, exp5))

# 6 Laplace transform
F, Ys, pf, yt = laplace_solve(1, 3, 2, "2", 0, 0)
record(6, "Laplace transform", "y''+3y'+2y=2, y(0)=0, y'(0)=0",
       "y = 1 - 2e^-t + e^-2t", str(yt), same(yt, 1 - 2*sp.exp(-t) + sp.exp(-2*t)))

# 7 Cooling model T(30)
k, exact, rows, curves = exp_model(90, 25, 60, 10, 30, [5, 1])
record(7, "Cooling model", "T0=90, Ta=25, T(10)=60, find T(30)",
       "35.1479", "%.4f" % exact(30), abs(float(exact(30)) - 35.1479) < 0.001)

# 8 RK4 more accurate than Euler
euler_err, rk4_err = rows[2][3], rows[3][3]
record(8, "RK4 vs Euler accuracy (h=1)", "Cooling data, h=1",
       "RK4 error < Euler error", "Euler %.4f, RK4 %.7f" % (euler_err, rk4_err),
       rk4_err < euler_err)

# 9 Population model
k, exact, rows, curves = exp_model(1000, 0, 2000, 5, 24, [1])
record(9, "Population model", "P0=1000, doubles in 5 h, find P(24)",
       "27857.6", "%.1f" % exact(24), abs(float(exact(24)) - 27857.6) < 1)

# 10 Invalid input: a = 0
try:
    second_order_solve(0, 2, 1, "0")
    out, ok = "no error", False
except ValueError as e:
    out, ok = "Error: " + str(e)[:45], True
record(10, "Invalid input (a = 0)", "a=0, b=2, c=1",
       "Error message", out, ok)

# 11 Invalid input: not an equation
try:
    parse_expression("abc$%", {x})
    out, ok = "no error", False
except ValueError as e:
    out, ok = "Error: " + str(e)[:45], True
record(11, "Invalid input (bad text)", "abc$%",
       "Error message", out, ok)

print("%-3s %-30s %-6s" % ("No", "Test", "Result"))
print("-" * 45)
for no, desc, inp, exp, out, ok in results:
    print("%-3d %-30s %-6s" % (no, desc, "PASS" if ok else "FAIL"))
    print("    Input   :", inp)
    print("    Expected:", exp)
    print("    Output  :", out)
print("-" * 45)
passed = sum(1 for r in results if r[5])
print("Passed %d of %d tests" % (passed, len(results)))