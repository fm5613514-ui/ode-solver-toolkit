"""
steps.py - step-by-step explained solutions for the ODE Solver Toolkit.
Each function prints: the type of equation, the method, every step with an
explanation, the general solution, the particular solution (if an initial
condition is given) and a check by substitution.
"""
import sympy as sp

x = sp.symbols('x')
y = sp.Function('y')
Ysym = sp.Symbol('Y')
C1, C2 = sp.symbols('C1 C2')
t, s = sp.symbols('t s', positive=True)


# ----------------------------------------------------------------------
# Printing helpers
# ----------------------------------------------------------------------
def fmt(expr):
    """Readable text: ** becomes ^ and the helper symbol Y is shown as y."""
    return str(expr).replace('**', '^').replace('Y', 'y')


def fmtL(expr):
    """Like fmt, but keeps Y (the Laplace transform of y)."""
    return str(expr).replace('**', '^')


def title(text):
    print("\n" + "=" * 66)
    print(text)
    print("=" * 66)


def line(text):
    print("    " + text)


class Steps:
    """Counts and prints the steps: Step 1, Step 2, ..."""
    def __init__(self):
        self.n = 0

    def __call__(self, text):
        self.n += 1
        print("\nStep %d: %s" % (self.n, text))


def _verify(step, ode, sol_rhs):
    """Substitute y = sol_rhs into the ODE and print the check."""
    step("Check the answer by substituting it back into the equation.")
    lhs = ode.lhs.subs(y(x), sol_rhs).doit()
    rhs = ode.rhs.subs(y(x), sol_rhs).doit()
    check = sp.simplify(lhs - rhs)
    line("Left side - Right side = %s" % fmt(check))
    line("Verified: YES" if check == 0 else "Verified: NO")


def _apply_ic(step, general_list, x0, y0):
    """Use y(x0) = y0 to find C1 in each general solution (rhs expressions)."""
    step("Use the initial condition y(%s) = %s to find the constant C1." % (x0, y0))
    results = []
    for g in general_list:
        eq = sp.Eq(g.subs(x, x0), y0)
        line("Substitute x = %s and y = %s:  %s" % (x0, y0, fmt(eq.lhs) + " = " + fmt(eq.rhs)))
        try:
            sols = sp.solve(eq, C1)
        except Exception:
            sols = []
        for val in sols:
            if val.is_real is False:
                continue
            line("C1 = %s" % fmt(val))
            results.append(sp.simplify(g.subs(C1, val)))
    if not results:
        line("No value of C1 fits this initial condition.")
    return results


# ----------------------------------------------------------------------
# FIRST ORDER
# ----------------------------------------------------------------------
def explain_first_order(rhs, x0=None, y0=None):
    """Solve dy/dx = rhs(x, Y) with explained steps. rhs uses the symbol Y."""
    F = rhs.subs(Ysym, y(x))
    ode = sp.Eq(y(x).diff(x), F)
    title("FIRST ORDER EQUATION:  dy/dx = %s" % fmt(rhs))
    if x0 is not None:
        print("Initial condition: y(%s) = %s" % (x0, y0))

    hints = sp.classify_ode(ode, y(x))
    parts = sp.separatevars(rhs, symbols=[x, Ysym], dict=True)

    if parts is not None and Ysym in parts and 'separable' in hints:
        _separable(ode, rhs, parts, x0, y0)
    elif '1st_linear' in hints:
        _linear(ode, rhs, x0, y0)
    elif _try_exact_from_rhs(rhs, x0, y0):
        pass
    else:
        _fallback(ode, hints, x0, y0)


def _separable(ode, rhs, parts, x0, y0):
    step = Steps()
    gx = sp.simplify(parts['coeff'] * parts.get(x, 1))
    hy = parts[Ysym]
    print("Type: separable.   Method: separation of variables.")

    step("Check the type. The right side can be written as g(x) * h(y).")
    line("g(x) = %s" % fmt(gx))
    line("h(y) = %s" % fmt(hy))

    step("Separate the variables: put all y terms with dy and all x terms with dx.")
    line("dy / (%s) = (%s) dx" % (fmt(hy), fmt(gx)))

    step("Integrate both sides.")
    line("integral of  1/(%s) dy  =  integral of  (%s) dx" % (fmt(hy), fmt(gx)))
    Fy = sp.integrate(1 / hy, Ysym)
    Gx = sp.integrate(gx, x)

    step("Evaluate the two integrals.")
    line("%s  =  %s + C" % (fmt(Fy), fmt(Gx)))

    step("Solve for y to get the general solution.")
    try:
        general = sp.dsolve(ode, y(x))
    except Exception:
        general = None
    if general is None:
        line("Could not solve for y in closed form. The answer above is implicit.")
        return
    gen_list = general if isinstance(general, list) else [general]
    line("(The constant e^C is renamed C1.)")
    print("\nGENERAL SOLUTION:")
    for g in gen_list:
        line("y = %s" % fmt(g.rhs))

    finals = [g.rhs for g in gen_list]
    if x0 is not None:
        finals = _apply_ic(step, finals, x0, y0)
        print("\nPARTICULAR SOLUTION:")
        for p in finals:
            line("y = %s" % fmt(p))
    for p in finals:
        _verify(step, ode, p)


def _linear(ode, rhs, x0, y0):
    step = Steps()
    print("Type: first order linear.   Method: integrating factor.")
    P = sp.simplify(-sp.diff(rhs, Ysym))
    Q = sp.simplify(rhs + P * Ysym)

    step("Write the equation in the form  y' + P(x) y = Q(x).")
    line("P(x) = %s" % fmt(P))
    line("Q(x) = %s" % fmt(Q))

    step("Find the integrating factor  IF = e^(integral of P dx).")
    mu = sp.simplify(sp.exp(sp.integrate(P, x)))
    line("IF = %s" % fmt(mu))

    step("Multiply the whole equation by the IF. The left side becomes a derivative.")
    line("d/dx ( (%s) * y ) = (%s) * (%s)" % (fmt(mu), fmt(mu), fmt(Q)))

    step("Integrate both sides.")
    I = sp.integrate(sp.simplify(mu * Q), x)
    line("(%s) * y = %s + C1" % (fmt(mu), fmt(I)))

    step("Divide by the IF to get the general solution.")
    general = sp.simplify(sp.expand((I + C1) / mu))
    print("\nGENERAL SOLUTION:")
    line("y = %s" % fmt(general))

    finals = [general]
    if x0 is not None:
        finals = _apply_ic(step, finals, x0, y0)
        print("\nPARTICULAR SOLUTION:")
        for p in finals:
            line("y = %s" % fmt(p))
    for p in finals:
        _verify(step, ode, p)


def _try_exact_from_rhs(rhs, x0, y0):
    """dy/dx = num/den  ->  M dx + N dy = 0 with M = -num, N = den."""
    num, den = sp.fraction(sp.together(rhs))
    M, N = -num, den
    if sp.simplify(sp.diff(M, Ysym) - sp.diff(N, x)) != 0:
        return False
    print("Type: exact.   Method: find F(x,y) with F_x = M and F_y = N.")
    explain_exact(M, N, x0, y0, show_title=False)
    return True


SLOW_HINTS = ('lie_group', '1st_power_series', 'nth_power_series', 'almost_linear')


def _fallback(ode, hints, x0, y0):
    step = Steps()
    usable = [h for h in hints if h not in SLOW_HINTS and not h.endswith('_Integral')]
    if not usable:
        print("Type: not recognised.")
        print("Error: this equation is not supported by the program.")
        return
    hint = usable[0]
    print("Type: %s" % hint)
    step("This type has no detailed step-by-step template in the program, "
         "so SymPy's dsolve (method: %s) is used to find the solution." % hint)
    try:
        general = sp.dsolve(ode, y(x), hint=hint)
    except Exception:
        print("Error: this equation is not supported by the program.")
        return
    gen_list = general if isinstance(general, list) else [general]
    print("\nGENERAL SOLUTION:")
    for g in gen_list:
        line("%s = %s" % (fmt(g.lhs), fmt(g.rhs)))
    sols = gen_list
    if x0 is not None:
        try:
            part = sp.dsolve(ode, y(x), hint=hint, ics={y(x0): y0})
        except Exception:
            print("Error: could not apply the initial condition.")
            return
        sols = part if isinstance(part, list) else [part]
        step("Apply the initial condition y(%s) = %s." % (x0, y0))
        print("\nPARTICULAR SOLUTION:")
        for p in sols:
            line("%s = %s" % (fmt(p.lhs), fmt(p.rhs)))
    for p in sols:
        if p.lhs == y(x):
            _verify(step, ode, p.rhs)


# ----------------------------------------------------------------------
# EXACT
# ----------------------------------------------------------------------
def explain_exact(M, N, x0=None, y0=None, show_title=True):
    """Exact equation M dx + N dy = 0 (M, N use the symbols x and Y)."""
    step = Steps()
    if show_title:
        title("EXACT EQUATION:  (%s) dx + (%s) dy = 0" % (fmt(M), fmt(N)))
        print("Type: exact.   Method: find F(x,y) with F_x = M and F_y = N.")
        if x0 is not None:
            print("Initial condition: y(%s) = %s" % (x0, y0))

    step("Identify M (the part with dx) and N (the part with dy).")
    line("M = %s" % fmt(M))
    line("N = %s" % fmt(N))

    step("Test for exactness: the equation is exact when dM/dy = dN/dx.")
    My, Nx = sp.diff(M, Ysym), sp.diff(N, x)
    line("dM/dy = %s" % fmt(My))
    line("dN/dx = %s" % fmt(Nx))
    if sp.simplify(My - Nx) != 0:
        line("They are NOT equal, so this equation is not exact.")
        return None
    line("They are equal, so the equation is exact.")

    step("Because it is exact, there is a function F(x,y) with F_x = M and F_y = N. "
         "Integrate M with respect to x.")
    F0 = sp.integrate(M, x)
    line("F = %s + g(y)" % fmt(F0))

    step("Differentiate F with respect to y and compare with N to find g'(y).")
    gp = sp.simplify(N - sp.diff(F0, Ysym))
    line("F_y = %s + g'(y) = %s" % (fmt(sp.diff(F0, Ysym)), fmt(N)))
    line("g'(y) = %s" % fmt(gp))
    if x in gp.free_symbols:
        line("g'(y) still contains x, so something is wrong with the equation.")
        return None

    step("Integrate g'(y) to find g(y).")
    g = sp.integrate(gp, Ysym)
    line("g(y) = %s" % fmt(g))
    F = F0 + g

    step("Write the general solution F(x,y) = C.")
    print("\nGENERAL SOLUTION:")
    line("%s = C" % fmt(F))

    if x0 is not None:
        step("Use the initial condition y(%s) = %s to find C." % (x0, y0))
        Cval = sp.simplify(F.subs({x: x0, Ysym: y0}))
        line("C = %s" % fmt(Cval))
        print("\nPARTICULAR SOLUTION:")
        line("%s = %s" % (fmt(F), fmt(Cval)))

    step("Check the answer: dF/dx must equal M and dF/dy must equal N.")
    ok1 = sp.simplify(sp.diff(F, x) - M) == 0
    ok2 = sp.simplify(sp.diff(F, Ysym) - N) == 0
    line("dF/dx = %s   (equals M: %s)" % (fmt(sp.diff(F, x)), "YES" if ok1 else "NO"))
    line("dF/dy = %s   (equals N: %s)" % (fmt(sp.diff(F, Ysym)), "YES" if ok2 else "NO"))
    line("Verified: YES" if ok1 and ok2 else "Verified: NO")
    return F


# ----------------------------------------------------------------------
# SECOND ORDER
# ----------------------------------------------------------------------
def explain_second_order(a, b, c, f, ics=None):
    """a y'' + b y' + c y = f(x). ics = (y(0), y'(0)) or None."""
    step = Steps()
    a, b, c, f = [sp.sympify(v) for v in (a, b, c, f)]
    r = sp.Symbol('r')
    ode = sp.Eq(a*y(x).diff(x, 2) + b*y(x).diff(x) + c*y(x), f)
    title("SECOND ORDER EQUATION:  (%s) y'' + (%s) y' + (%s) y = %s"
          % (fmt(a), fmt(b), fmt(c), fmt(f)))
    print("Type: second order linear with constant coefficients.")
    print("Method: characteristic equation" +
          (" + undetermined coefficients." if f != 0 else "."))
    if ics is not None:
        print("Initial conditions: y(0) = %s, y'(0) = %s" % (ics[0], ics[1]))

    step("Write the characteristic equation by replacing y'' by r^2, y' by r and y by 1.")
    char = a*r**2 + b*r + c
    line("%s = 0" % fmt(char))

    step("Find the discriminant D = b^2 - 4ac and the roots.")
    D = b**2 - 4*a*c
    roots = sp.solve(char, r)
    line("D = (%s)^2 - 4(%s)(%s) = %s" % (fmt(b), fmt(a), fmt(c), fmt(D)))
    line("Roots: " + ",  ".join("r = %s" % fmt(v) for v in roots))

    step("Decide the case and write the homogeneous solution y_h.")
    if D > 0:
        r1, r2 = roots
        line("D > 0: two distinct real roots.")
        line("Formula: y_h = C1 e^(r1 x) + C2 e^(r2 x)")
        yh = C1*sp.exp(r1*x) + C2*sp.exp(r2*x)
    elif D == 0:
        r1 = roots[0]
        line("D = 0: one repeated real root.")
        line("Formula: y_h = (C1 + C2 x) e^(r x)")
        yh = (C1 + C2*x)*sp.exp(r1*x)
    else:
        alpha = sp.simplify(-b / (2*a))
        beta = sp.simplify(sp.sqrt(-D) / (2*abs(a)))
        line("D < 0: complex roots  alpha +/- beta i  with alpha = %s, beta = %s."
             % (fmt(alpha), fmt(beta)))
        line("Formula: y_h = e^(alpha x) (C1 cos(beta x) + C2 sin(beta x))")
        yh = sp.exp(alpha*x) * (C1*sp.cos(beta*x) + C2*sp.sin(beta*x))
    line("y_h = %s" % fmt(yh))

    if f != 0:
        step("The right side f(x) = %s is not zero, so find a particular solution y_p."
             % fmt(f))
        try:
            full = sp.dsolve(ode, y(x))
            yp = sp.simplify(full.rhs.subs({C1: 0, C2: 0}))
        except Exception:
            print("Error: could not find the particular solution for this f(x).")
            return None
        line("y_p = %s" % fmt(yp))
        res = sp.simplify(a*yp.diff(x, 2) + b*yp.diff(x) + c*yp - f)
        line("Check of y_p:  a y_p'' + b y_p' + c y_p - f(x) = %s" % fmt(res))
    else:
        step("The right side is zero (homogeneous equation), so y_p = 0.")
        yp = sp.Integer(0)

    step("The general solution is y = y_h + y_p.")
    general = yh + yp
    print("\nGENERAL SOLUTION:")
    line("y = %s" % fmt(general))

    final = general
    if ics is not None:
        y0, yp0 = ics
        step("Use y(0) = %s and y'(0) = %s to find C1 and C2." % (y0, yp0))
        e1 = sp.Eq(general.subs(x, 0), y0)
        e2 = sp.Eq(sp.diff(general, x).subs(x, 0), yp0)
        line("From y(0):   %s = %s" % (fmt(e1.lhs), fmt(e1.rhs)))
        line("From y'(0):  %s = %s" % (fmt(e2.lhs), fmt(e2.rhs)))
        sol = sp.solve([e1, e2], [C1, C2], dict=True)
        if not sol:
            line("No constants fit these initial conditions.")
            return general
        line("C1 = %s,  C2 = %s" % (fmt(sol[0][C1]), fmt(sol[0][C2])))
        final = sp.simplify(general.subs(sol[0]))
        print("\nPARTICULAR SOLUTION:")
        line("y = %s" % fmt(final))

    _verify(step, ode, final)
    return final


# ----------------------------------------------------------------------
# LAPLACE
# ----------------------------------------------------------------------
def explain_laplace(a, b, c, f, y0, yp0):
    """a y'' + b y' + c y = f(t), y(0)=y0, y'(0)=yp0 by Laplace transform."""
    step = Steps()
    Y = sp.Symbol('Y')
    title("LAPLACE TRANSFORM:  (%s) y'' + (%s) y' + (%s) y = %s"
          % (fmtL(a), fmtL(b), fmtL(c), fmtL(f)))
    print("Initial conditions: y(0) = %s, y'(0) = %s" % (y0, yp0))
    print("Method: Laplace transform, partial fractions, inverse transform.")

    step("Take the Laplace transform of every term using these rules:")
    line("L{y''} = s^2 Y - s y(0) - y'(0)")
    line("L{y'}  = s Y - y(0)")
    line("L{y}   = Y")
    F = sp.laplace_transform(f, t, s, noconds=True)
    line("L{f(t)} = L{%s} = %s" % (fmtL(f), fmtL(F)))

    step("Put in the initial conditions and write the transformed equation.")
    left = a*(s**2*Y - s*y0 - yp0) + b*(s*Y - y0) + c*Y
    line("%s = %s" % (fmtL(left), fmtL(F)))

    step("Solve for Y(s).")
    Ys = sp.solve(sp.Eq(left, F), Y)[0]
    line("Y(s) = %s" % fmtL(sp.factor(Ys)))

    step("Split Y(s) into partial fractions.")
    try:
        pf = sp.apart(Ys, s)
    except Exception:
        pf = Ys
    line("Y(s) = %s" % fmtL(pf))

    step("Take the inverse Laplace transform of each term to get y(t).")
    yt = sp.inverse_laplace_transform(pf, s, t)
    yt = sp.simplify(yt.subs(sp.Heaviside(t), 1))
    print("\nSOLUTION:")
    line("y(t) = %s" % fmtL(yt))

    step("Check the answer: the equation and both initial conditions.")
    res = sp.simplify(a*yt.diff(t, 2) + b*yt.diff(t) + c*yt - f)
    line("a y'' + b y' + c y - f(t) = %s" % fmtL(res))
    line("y(0) = %s   (should be %s)" % (fmtL(sp.simplify(yt.subs(t, 0))), y0))
    line("y'(0) = %s   (should be %s)" % (fmtL(sp.simplify(yt.diff(t).subs(t, 0))), yp0))
    ok = (res == 0 and sp.simplify(yt.subs(t, 0) - y0) == 0
          and sp.simplify(yt.diff(t).subs(t, 0) - yp0) == 0)
    line("Verified: YES" if ok else "Verified: NO")
    return yt