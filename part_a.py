"""
Part A: First Order Differential Equations
Solves a first order ODE with an initial condition, prints the general
and particular solution, and verifies by substitution.
"""
import sympy as sp

x = sp.symbols('x')
y = sp.Function('y')


def _verify(ode, sol):
    """Substitute a solution into the ODE and print the check."""
    lhs = ode.lhs.subs(y(x), sol.rhs).doit()
    rhs = ode.rhs.subs(y(x), sol.rhs).doit()
    check = sp.simplify(lhs - rhs)
    print("Substitution check (LHS - RHS) =", check)
    print("Verified:", "YES" if check == 0 else "NO")


def solve_first_order(ode, ics, aina, method):
    """ode: sympy Eq. ics: dict e.g. {y(0): 1}, or None if no initial condition."""
    print("=" * 60)
    print("Equation :", ode)
    print("Type     :", aina)
    print("Method   :", method)

    # General solution (may be a list when there are several branches)
    general = sp.dsolve(ode, y(x))
    gen_list = general if isinstance(general, list) else [general]
    for g in gen_list:
        print("General solution    :", g)

    if ics is None:                       # no initial condition given
        for g in gen_list:
            _verify(ode, g)
        return general

    # Particular solution
    particular = sp.dsolve(ode, y(x), ics=ics)
    par_list = particular if isinstance(particular, list) else [particular]
    for p in par_list:
        print("Particular solution :", p)
        _verify(ode, p)
    return particular


def solve_exact(M, N, x0, y0):
    """Exact equation M dx + N dy = 0 solved by hand-method in code."""
    print("=" * 60)
    print("Equation : (%s) dx + (%s) dy = 0" % (M, N))
    print("Type     : Exact")
    print("Method   : Check dM/dy = dN/dx, then find F(x,y) = C")
    Y = sp.symbols('Y')
    My, Nx = sp.diff(M, Y), sp.diff(N, x)
    print("dM/dy =", My, "  dN/dx =", Nx)
    if sp.simplify(My - Nx) != 0:
        print("Error: equation is not exact.")
        return None
    F = sp.integrate(M, x)                       # integrate M w.r.t x
    g = sp.integrate(sp.simplify(N - sp.diff(F, Y)), Y)
    F = F + g
    print("General solution    : F(x,y) =", F, "= C")
    if x0 is not None:                   # initial condition given
        C = F.subs({x: x0, Y: y0})
        print("Particular solution :", F, "=", C)
    # Verification: dF/dx = M and dF/dy = N
    ok = sp.simplify(sp.diff(F, x) - M) == 0 and sp.simplify(sp.diff(F, Y) - N) == 0
    print("Verified (dF/dx = M and dF/dy = N):", "YES" if ok else "NO")
    return F


if __name__ == "__main__":
    # 1. Separable: dy/dx = 2xy, y(0)=1
    solve_first_order(sp.Eq(y(x).diff(x), 2*x*y(x)), {y(0): 1},
                      "Separable", "Separate variables and integrate")
    # 2. Linear: y' + 2y = e^(-x), y(0)=0
    solve_first_order(sp.Eq(y(x).diff(x) + 2*y(x), sp.exp(-x)), {y(0): 0},
                      "Linear", "Integrating factor e^(2x)")
    # 3. Exact: (2xy+3)dx + (x^2+4y)dy = 0, y(0)=1
    Y = sp.symbols('Y')
    solve_exact(2*x*Y + 3, x**2 + 4*Y, 0, 1)