"""
ODE Solver Toolkit - main program (menu driven)
Arusha Technical College - Differential Equations (GSU 07312)
Language: Python (SymPy, NumPy, Matplotlib)

Run:  python main.py
"""
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                        implicit_multiplication_application,
                                        convert_xor)

from part_c import euler, rk4
from steps import (explain_first_order, explain_exact,
                   explain_second_order, explain_laplace)

x = sp.symbols('x')
y = sp.Function('y')
t, s = sp.symbols('t s', positive=True)
Ysym = sp.Symbol('Y')
TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)


# ----------------------------------------------------------------------
# Input helpers (validation)
# ----------------------------------------------------------------------
def parse_expression(text, allowed):
    """Turn text such as '2*x*y' or 'exp(-x)' into a SymPy expression.
    allowed = set of symbols the expression may contain."""
    text = text.strip()
    if text == "":
        raise ValueError("Empty input.")
    local = {'x': x, 'y': Ysym, 't': t, 'e': sp.E, 'E': sp.E, 'pi': sp.pi}
    try:
        expr = parse_expr(text, local_dict=local, transformations=TRANS)
    except Exception:
        raise ValueError("Cannot understand '%s'. Use forms like 2*x*y or exp(-x)." % text)
    expr = sp.sympify(expr)
    if not expr.free_symbols.issubset(allowed):
        raise ValueError("Unsupported symbols in '%s'. Allowed: %s"
                         % (text, ", ".join(str(a) for a in allowed) or "numbers only"))
    return expr


def read_number(prompt, positive=False, nonzero=False):
    """Keep asking until the user enters a valid number (e.g. 3, -2.5, 1/2)."""
    while True:
        text = input(prompt).strip()
        try:
            val = sp.Rational(text)
        except Exception:
            print("  Error: '%s' is not a number. Please enter a number." % text)
            continue
        if positive and val <= 0:
            print("  Error: the value must be greater than zero.")
            continue
        if nonzero and val == 0:
            print("  Error: the value must not be zero.")
            continue
        return val


def read_expression(prompt, allowed):
    while True:
        try:
            return parse_expression(input(prompt), allowed)
        except ValueError as err:
            print("  Error:", err)


def read_yes_no(prompt):
    while True:
        ans = input(prompt + " (y/n): ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("  Error: please type y or n.")


# ----------------------------------------------------------------------
# Pure solver functions (used by test_cases.py)
# ----------------------------------------------------------------------
def first_order_solve(rhs_text, x0, y0):
    """Solve dy/dx = F(x,y), y(x0)=y0. Returns the particular solution (Eq)."""
    rhs = parse_expression(rhs_text, {x, Ysym})
    ode = sp.Eq(y(x).diff(x), rhs.subs(Ysym, y(x)))
    try:
        sol = sp.dsolve(ode, y(x), ics={y(x0): y0})
    except Exception:
        raise ValueError("This first order equation is not supported.")
    if isinstance(sol, list):
        sol = sol[0]
    return sol


def second_order_solve(a, b, c, f_text, ics=None):
    """Solve a y'' + b y' + c y = f(x). ics = (y(0), y'(0)) or None."""
    if a == 0:
        raise ValueError("Coefficient a must not be zero (not a second order equation).")
    f = parse_expression(f_text, {x})
    ode = sp.Eq(a*y(x).diff(x, 2) + b*y(x).diff(x) + c*y(x), f)
    try:
        if ics is None:
            return sp.dsolve(ode, y(x))
        return sp.dsolve(ode, y(x),
                         ics={y(0): ics[0], y(x).diff(x).subs(x, 0): ics[1]})
    except Exception:
        raise ValueError("This second order equation is not supported.")


def laplace_solve(a, b, c, f_text, y0, yp0):
    """Solve a y'' + b y' + c y = f(t) with y(0)=y0, y'(0)=yp0 by Laplace.
    Returns (F(s), Y(s), partial fractions, y(t))."""
    if a == 0:
        raise ValueError("Coefficient a must not be zero (not a second order equation).")
    f = parse_expression(f_text, {t})
    try:
        F = sp.laplace_transform(f, t, s, noconds=True)
        Y = sp.Symbol('Y')
        eq = sp.Eq(a*(s**2*Y - s*y0 - yp0) + b*(s*Y - y0) + c*Y, F)
        Ys = sp.solve(eq, Y)[0]
        try:
            pf = sp.apart(Ys, s)
        except Exception:
            pf = Ys
        yt = sp.inverse_laplace_transform(pf, s, t)
        yt = sp.simplify(yt.subs(sp.Heaviside(t), 1))
    except Exception:
        raise ValueError("Laplace method could not solve this equation.")
    return F, Ys, pf, yt


def exp_model(y0, yinf, y1, t1, t_target, steps):
    """Model dy/dt = k (y - yinf), y(0)=y0, y(t1)=y1.
    Cooling: yinf = room temperature.  Population growth: yinf = 0."""
    y0, yinf, y1, t1, t_target = [float(v) for v in (y0, yinf, y1, t1, t_target)]
    if y0 == yinf:
        raise ValueError("Initial value equals the limiting value: nothing changes.")
    ratio = (y1 - yinf) / (y0 - yinf)
    if ratio <= 0:
        raise ValueError("Data is not consistent with this model (check the values).")
    k = np.log(ratio) / t1
    f = lambda tt, v: k * (v - yinf)
    exact = lambda tt: yinf + (y0 - yinf) * np.exp(k * np.asarray(tt))
    rows, curves = [], {}
    for h in steps:
        te, ye = euler(f, 0, y0, t_target, h)
        tr, yr = rk4(f, 0, y0, t_target, h)
        rows.append(("Euler", h, ye[-1], float(np.max(np.abs(ye - exact(te))))))
        rows.append(("RK4", h, yr[-1], float(np.max(np.abs(yr - exact(tr))))))
        curves[("Euler", h)] = (te, ye)
        curves[("RK4", h)] = (tr, yr)
    return k, exact, rows, curves


# ----------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------
def plot_model(title, xlabel, ylabel, t_target, exact, curves):
    tt = np.linspace(0, t_target, 300)
    plt.figure(figsize=(9, 6))
    plt.plot(tt, exact(tt), "k-", linewidth=2, label="Analytical")
    styles = {"Euler": ["r--o", "m--"], "RK4": ["b:s", "g-."]}
    count = {"Euler": 0, "RK4": 0}
    for (name, h), (tv, yv) in curves.items():
        plt.plot(tv, yv, styles[name][count[name] % 2], label="%s h=%g" % (name, h))
        count[name] += 1
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()
    plt.show()


# ----------------------------------------------------------------------
# Menu actions
# ----------------------------------------------------------------------
def menu_first_order():
    print("\n--- First order equations ---")
    print("1. dy/dx = F(x,y)   (separable, linear, exact, ...)")
    print("2. Exact equation   M dx + N dy = 0")
    choice = input("Choose 1 or 2: ").strip()
    if choice not in ("1", "2"):
        print("Error: invalid choice.")
        return
    if choice == "1":
        rhs = read_expression("Enter F(x,y) for dy/dx = F(x,y)  e.g. 2*x*y : ", {x, Ysym})
    else:
        M = read_expression("Enter M(x,y) : ", {x, Ysym})
        N = read_expression("Enter N(x,y) : ", {x, Ysym})
    # The initial condition is optional
    x0 = y0 = None
    if read_yes_no("Is an initial condition given?"):
        x0 = read_number("Initial condition: x0 = ")
        y0 = read_number("Initial condition: y(x0) = ")
    try:
        if choice == "1":
            explain_first_order(rhs, x0, y0)
        else:
            explain_exact(M, N, x0, y0)
    except Exception:
        print("Error: this equation is not supported by the program.")


def menu_second_order():
    print("\n--- Second order: a y'' + b y' + c y = f(x) ---")
    a = read_number("a = ", nonzero=True)
    b = read_number("b = ")
    c = read_number("c = ")
    f = read_expression("f(x) (type 0 for homogeneous) : ", {x})
    ics = None
    if read_yes_no("Do you have initial conditions y(0), y'(0)?"):
        y0 = read_number("y(0) = ")
        yp0 = read_number("y'(0) = ")
        ics = (y0, yp0)
    try:
        explain_second_order(a, b, c, f, ics)
    except Exception:
        print("Error: this second order equation is not supported.")


def menu_laplace():
    print("\n--- Laplace transform: a y'' + b y' + c y = f(t) ---")
    a = read_number("a = ", nonzero=True)
    b = read_number("b = ")
    c = read_number("c = ")
    f = read_expression("f(t) e.g. 2 or exp(-t) : ", {t})
    y0 = read_number("y(0) = ")
    yp0 = read_number("y'(0) = ")
    tmax = read_number("Plot from t = 0 to t = ", positive=True)
    try:
        yt = explain_laplace(a, b, c, f, y0, yp0)
    except Exception:
        print("Error: the Laplace method could not solve this equation.")
        return
    fn = sp.lambdify(t, yt, "numpy")
    tv = np.linspace(0, float(tmax), 300)
    yv = fn(tv) * np.ones_like(tv)
    plt.figure(figsize=(8, 5))
    plt.plot(tv, yv, "b-", linewidth=2, label="y(t)")
    plt.title("Laplace solution of %s y'' + %s y' + %s y = %s" % (a, b, c, f))
    plt.xlabel("Time t (s)")
    plt.ylabel("y(t)")
    plt.grid(True)
    plt.legend()
    plt.show()
    print("Long-term behaviour: limit of y(t) as t -> infinity =",
          sp.limit(yt, t, sp.oo))


def menu_numerical():
    print("\n--- Numerical model (analytical + Euler + RK4) ---")
    print("1. Newton's law of cooling")
    print("2. Population growth")
    choice = input("Choose 1 or 2: ").strip()
    if choice == "1":
        y0 = read_number("Initial temperature (C) : ")
        yinf = read_number("Surrounding temperature (C) : ")
        t1 = read_number("Known time t1 (minutes) : ", positive=True)
        y1 = read_number("Temperature at t1 (C) : ")
        tt = read_number("Find temperature at time (minutes) : ", positive=True)
        title, xl, yl, unit = "Newton's law of cooling", "Time (minutes)", "Temperature (C)", "C"
    elif choice == "2":
        y0 = read_number("Initial population : ", positive=True)
        yinf = 0
        t1 = read_number("Known time t1 (hours) : ", positive=True)
        y1 = read_number("Population at t1 : ", positive=True)
        tt = read_number("Find population at time (hours) : ", positive=True)
        title, xl, yl, unit = "Population growth", "Time (hours)", "Population", ""
    else:
        print("Error: invalid choice.")
        return
    h1 = read_number("Step size 1 (e.g. 5) : ", positive=True)
    h2 = read_number("Step size 2 (e.g. 1) : ", positive=True)
    try:
        k, exact, rows, curves = exp_model(y0, yinf, y1, t1, tt, [float(h1), float(h2)])
    except ValueError as err:
        print("Error:", err)
        return
    print("\nk = %.6f   Analytical value at t=%s : %.4f %s" % (k, tt, exact(float(tt)), unit))
    print("\n%-8s %-8s %-14s %-14s" % ("Method", "h", "Value", "Max error"))
    for name, h, val, err in rows:
        print("%-8s %-8g %-14.6f %-14.8f" % (name, h, val, err))
    print("\nRK4 is more accurate than Euler: its error is O(h^4) while Euler's is O(h).")
    plot_model(title + ": Analytical vs Euler vs RK4", xl, yl, float(tt), exact, curves)


def main():
    while True:
        print("\n" + "=" * 50)
        print("        ODE SOLVER TOOLKIT")
        print("=" * 50)
        print("1. First order differential equation")
        print("2. Second order differential equation")
        print("3. Laplace transform (initial value problem)")
        print("4. Numerical model (cooling / population)")
        print("0. Exit")
        choice = input("Choose an option: ").strip()
        if choice == "1":
            menu_first_order()
        elif choice == "2":
            menu_second_order()
        elif choice == "3":
            menu_laplace()
        elif choice == "4":
            menu_numerical()
        elif choice == "0":
            print("Goodbye!")
            break
        else:
            print("Error: invalid option. Please type 0, 1, 2, 3 or 4.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nProgram stopped.")