"""
Part D: Laplace transform solution of an initial value problem
y'' + 3y' + 2y = 2,  y(0) = 0,  y'(0) = 0
"""
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

t, s = sp.symbols('t s', positive=True)
Y = sp.symbols('Y')


def run_part_d():
    print("=" * 60)
    print("PART D: Laplace transform")
    print("Problem: y'' + 3y' + 2y = 2, y(0)=0, y'(0)=0")

    # Step 1: transform the equation
    # L{y''} = s^2 Y - s y(0) - y'(0) ; L{y'} = sY - y(0) ; L{2} = 2/s
    y0, yp0 = 0, 0
    rhs = sp.laplace_transform(sp.Integer(2), t, s, noconds=True)
    print("L{2} =", rhs)
    eq = sp.Eq((s**2*Y - s*y0 - yp0) + 3*(s*Y - y0) + 2*Y, rhs)
    print("Transformed equation:", eq)

    # Step 2: solve for Y(s)
    Ys = sp.solve(eq, Y)[0]
    print("Y(s) =", sp.factor(Ys))

    # Step 3: partial fractions
    pf = sp.apart(Ys, s)
    print("Partial fractions: Y(s) =", pf)

    # Step 4: inverse Laplace transform
    yt = sp.simplify(sp.inverse_laplace_transform(pf, s, t))
    yt = yt.subs(sp.Heaviside(t), 1)
    print("y(t) =", yt)

    # Verify the solution in the original ODE and initial conditions
    chk = sp.simplify(yt.diff(t, 2) + 3*yt.diff(t) + 2*yt - 2)
    print("Check ODE (should be 0):", chk)
    print("y(0) =", yt.subs(t, 0), " y'(0) =", yt.diff(t).subs(t, 0))

    # Step 5: plot for 0 <= t <= 6
    fn = sp.lambdify(t, yt, "numpy")
    tv = np.linspace(0, 6, 300)
    plt.figure(figsize=(8, 5))
    plt.plot(tv, fn(tv), "b-", linewidth=2, label="y(t) = 1 - 2e^(-t) + e^(-2t)")
    plt.axhline(1, color="r", linestyle="--", label="Steady state y = 1")
    plt.title("Laplace solution of y'' + 3y' + 2y = 2")
    plt.xlabel("Time t (s)")
    plt.ylabel("y(t)")
    plt.grid(True)
    plt.legend()
    plt.show()

    print("Long-term behaviour: as t -> infinity, e^(-t) and e^(-2t) -> 0,")
    print("so y(t) -> 1. The solution settles at the steady state y = 1.")


if __name__ == "__main__":
    run_part_d()