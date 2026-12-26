"""
Part B: Second Order Linear ODEs with constant coefficients
Solves a*y'' + b*y' + c*y = f(x)
Finds roots of the characteristic equation, identifies the case,
and prints the general solution.
"""
import sympy as sp

x = sp.symbols('x')
r = sp.symbols('r')
y = sp.Function('y')


def solve_second_order(a, b, c, f=0):
    print("=" * 60)
    ode = sp.Eq(a*y(x).diff(x, 2) + b*y(x).diff(x) + c*y(x), f)
    print("Equation :", ode)

    # Step 1: characteristic equation  a r^2 + b r + c = 0
    char = a*r**2 + b*r + c
    print("Characteristic equation :", char, "= 0")

    # Step 2: discriminant and roots
    D = b**2 - 4*a*c
    roots = sp.solve(char, r)
    print("Discriminant D = b^2 - 4ac =", D)
    print("Roots :", roots)

    # Step 3: identify the case
    if D > 0:
        case = "Distinct real roots"
        print("Case  :", case, "-> yh = C1*e^(r1 x) + C2*e^(r2 x)")
    elif D == 0:
        case = "Repeated real root"
        print("Case  :", case, "-> yh = (C1 + C2 x) e^(r x)")
    else:
        case = "Complex conjugate roots"
        print("Case  :", case, "-> yh = e^(alpha x)(C1 cos(beta x) + C2 sin(beta x))")

    # Step 4: general solution (homogeneous + particular if f != 0)
    sol = sp.dsolve(ode, y(x))
    print("General solution :", sol)

    # Step 5: verify by substitution
    lhs = ode.lhs.subs(y(x), sol.rhs).doit()
    check = sp.simplify(lhs - ode.rhs)
    print("Substitution check (LHS - RHS) =", check)
    print("Verified:", "YES" if check == 0 else "NO")
    return sol


if __name__ == "__main__":
    # 1. Distinct real roots with f(x): y'' - 3y' + 2y = e^(3x)
    solve_second_order(1, -3, 2, sp.exp(3*x))
    # 2. Repeated root: y'' + 4y' + 4y = 0
    solve_second_order(1, 4, 4, 0)
    # 3. Complex roots: y'' + 2y' + 5y = 0
    solve_second_order(1, 2, 5, 0)