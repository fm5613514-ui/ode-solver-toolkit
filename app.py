"""
ODE Solver Toolkit - WEB VERSION (opens in the browser)
Run:  streamlit run app.py
It uses the same solvers as main.py (steps.py and main.py).
"""
import io
import contextlib

import matplotlib
matplotlib.use("Agg")                       # draw graphs without a pop-up window
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
import streamlit as st

from main import parse_expression, exp_model, x, t, Ysym
from steps import (explain_first_order, explain_exact,
                   explain_second_order, explain_laplace)

st.set_page_config(page_title="ODE Solver Toolkit", page_icon="📐", layout="wide")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def get_number(label, default, key, positive=False, nonzero=False):
    """Text box that accepts numbers like 3, -2.5 or 1/2. Returns None if invalid."""
    text = st.text_input(label, value=default, key=key)
    try:
        val = sp.Rational(text.strip())
    except Exception:
        st.error("'%s' is not a number." % text)
        return None
    if positive and val <= 0:
        st.error("%s must be greater than zero." % label)
        return None
    if nonzero and val == 0:
        st.error("%s must not be zero." % label)
        return None
    return val


def get_expr(label, default, allowed, key, help_text=None):
    """Text box for an expression such as 2*x*y or exp(-x). Returns None if invalid."""
    text = st.text_input(label, value=default, key=key, help=help_text)
    try:
        return parse_expression(text, allowed)
    except ValueError as err:
        st.error(str(err))
        return None


def run_and_capture(fn, *args):
    """Run a solver that prints its steps, and return (printed text, result)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args)
    return buf.getvalue(), result


def show_steps(text):
    st.subheader("Step-by-step solution")
    st.code(text.strip(), language="text")


def initial_condition_inputs(prefix):
    """Optional initial condition for first order equations."""
    given = st.checkbox("An initial condition is given", key=prefix + "_ic")
    if not given:
        return True, None, None
    c1, c2 = st.columns(2)
    with c1:
        x0 = get_number("x0", "0", prefix + "_x0")
    with c2:
        y0 = get_number("y(x0)", "1", prefix + "_y0")
    return (x0 is not None and y0 is not None), x0, y0


# ----------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------
st.title("ODE Solver Toolkit")
st.caption("Differential Equations (GSU 07312) - enter an equation and get the "
           "answer with every step explained.")

kind = st.sidebar.radio("Choose the type of problem", [
    "First order: dy/dx = F(x, y)",
    "First order: exact equation",
    "Second order equation",
    "Laplace transform",
    "Numerical model (cooling / population)",
])
st.sidebar.markdown("---")
st.sidebar.markdown("**How to type expressions**\n\n"
                    "- multiply with `*`  (2*x*y)\n"
                    "- powers with `^`  (x^2)\n"
                    "- `exp(-x)`, `sin(2*x)`, `cos(x)`\n"
                    "- fractions like `1/2` are allowed")

# ---------------------------- FIRST ORDER ----------------------------
if kind.startswith("First order: dy/dx"):
    st.header("First order equation:  dy/dx = F(x, y)")
    st.write("Separable, linear and exact equations are explained step by step.")
    rhs = get_expr("F(x, y)", "2*x*y", {x, Ysym}, "fo_rhs",
                   "Example: 2*x*y   or   x - y   or   x/y")
    ok_ic, x0, y0 = initial_condition_inputs("fo")
    if st.button("Solve", type="primary", key="fo_go"):
        if rhs is None or not ok_ic:
            st.warning("Please correct the input above.")
        else:
            try:
                text, _ = run_and_capture(explain_first_order, rhs, x0, y0)
                show_steps(text)
            except Exception:
                st.error("This equation is not supported by the program.")

# ----------------------------- EXACT --------------------------------
elif kind.startswith("First order: exact"):
    st.header("Exact equation:  M dx + N dy = 0")
    M = get_expr("M(x, y)", "2*x*y + 3", {x, Ysym}, "ex_M", "The part that multiplies dx")
    N = get_expr("N(x, y)", "x^2 + 4*y", {x, Ysym}, "ex_N", "The part that multiplies dy")
    ok_ic, x0, y0 = initial_condition_inputs("ex")
    if st.button("Solve", type="primary", key="ex_go"):
        if M is None or N is None or not ok_ic:
            st.warning("Please correct the input above.")
        else:
            try:
                text, _ = run_and_capture(explain_exact, M, N, x0, y0)
                show_steps(text)
            except Exception:
                st.error("This equation is not supported by the program.")

# --------------------------- SECOND ORDER ----------------------------
elif kind.startswith("Second order"):
    st.header("Second order:  a y'' + b y' + c y = f(x)")
    c1, c2, c3 = st.columns(3)
    with c1:
        a = get_number("a", "1", "so_a", nonzero=True)
    with c2:
        b = get_number("b", "-3", "so_b")
    with c3:
        c = get_number("c", "2", "so_c")
    f = get_expr("f(x)  (type 0 if the right side is zero)", "exp(3*x)", {x}, "so_f")
    given = st.checkbox("Initial conditions y(0), y'(0) are given", key="so_ic")
    ics, ics_ok = None, True
    if given:
        d1, d2 = st.columns(2)
        with d1:
            y0 = get_number("y(0)", "0", "so_y0")
        with d2:
            yp0 = get_number("y'(0)", "0", "so_yp0")
        ics_ok = y0 is not None and yp0 is not None
        ics = (y0, yp0)
    if st.button("Solve", type="primary", key="so_go"):
        if None in (a, b, c, f) or not ics_ok:
            st.warning("Please correct the input above.")
        else:
            try:
                text, _ = run_and_capture(explain_second_order, a, b, c, f, ics)
                show_steps(text)
            except Exception:
                st.error("This second order equation is not supported.")

# ----------------------------- LAPLACE -------------------------------
elif kind.startswith("Laplace"):
    st.header("Laplace transform:  a y'' + b y' + c y = f(t)")
    c1, c2, c3 = st.columns(3)
    with c1:
        a = get_number("a", "1", "lp_a", nonzero=True)
    with c2:
        b = get_number("b", "3", "lp_b")
    with c3:
        c = get_number("c", "2", "lp_c")
    f = get_expr("f(t)", "2", {t}, "lp_f", "Example: 2   or   exp(-t)")
    d1, d2, d3 = st.columns(3)
    with d1:
        y0 = get_number("y(0)", "0", "lp_y0")
    with d2:
        yp0 = get_number("y'(0)", "0", "lp_yp0")
    with d3:
        tmax = get_number("Plot for t from 0 to", "6", "lp_tmax", positive=True)
    if st.button("Solve", type="primary", key="lp_go"):
        if None in (a, b, c, f, y0, yp0, tmax):
            st.warning("Please correct the input above.")
        else:
            try:
                text, yt = run_and_capture(explain_laplace, a, b, c, f, y0, yp0)
                show_steps(text)
                fn = sp.lambdify(t, yt, "numpy")
                tv = np.linspace(0, float(tmax), 300)
                yv = fn(tv) * np.ones_like(tv)
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.plot(tv, yv, "b-", linewidth=2, label="y(t)")
                ax.set_title("Laplace solution of %s y'' + %s y' + %s y = %s" % (a, b, c, f))
                ax.set_xlabel("Time t")
                ax.set_ylabel("y(t)")
                ax.grid(True)
                ax.legend()
                st.pyplot(fig)
                st.info("Long-term behaviour: limit of y(t) as t goes to infinity = %s"
                        % sp.limit(yt, t, sp.oo))
            except Exception:
                st.error("The Laplace method could not solve this equation.")

# ------------------------------ NUMERICAL ----------------------------
else:
    st.header("Numerical model: analytical, Euler and RK4")
    model = st.selectbox("Model", ["Newton's law of cooling", "Population growth"])
    if model.startswith("Newton"):
        c1, c2 = st.columns(2)
        with c1:
            y0 = get_number("Initial temperature (C)", "100", "nm_y0")
            t1 = get_number("Known time t1 (minutes)", "10", "nm_t1", positive=True)
            tt = get_number("Find the temperature at time (minutes)", "30", "nm_tt", positive=True)
        with c2:
            yinf = get_number("Surrounding temperature (C)", "20", "nm_yinf")
            y1 = get_number("Temperature at t1 (C)", "60", "nm_y1")
        xl, yl, unit = "Time (minutes)", "Temperature (C)", "C"
    else:
        c1, c2 = st.columns(2)
        with c1:
            y0 = get_number("Initial population", "500", "nm_p0", positive=True)
            t1 = get_number("Known time t1 (hours)", "3", "nm_pt1", positive=True)
        with c2:
            y1 = get_number("Population at t1", "1000", "nm_p1", positive=True)
            tt = get_number("Find the population at time (hours)", "12", "nm_ptt", positive=True)
        yinf = sp.Integer(0)
        xl, yl, unit = "Time (hours)", "Population", ""
    d1, d2 = st.columns(2)
    with d1:
        h1 = get_number("Step size 1", "5", "nm_h1", positive=True)
    with d2:
        h2 = get_number("Step size 2", "1", "nm_h2", positive=True)
    if st.button("Solve", type="primary", key="nm_go"):
        if None in (y0, yinf, y1, t1, tt, h1, h2):
            st.warning("Please correct the input above.")
        else:
            try:
                k, exact, rows, curves = exp_model(y0, yinf, y1, t1, tt,
                                                   [float(h1), float(h2)])
            except ValueError as err:
                st.error(str(err))
            else:
                st.success("k = %.6f      Analytical value at t = %s :  %.4f %s"
                           % (k, tt, exact(float(tt)), unit))
                st.table([{"Method": m, "Step size h": "%g" % h,
                           "Value at t": "%.6f" % v, "Maximum error": "%.8f" % e}
                          for m, h, v, e in rows])
                tg = np.linspace(0, float(tt), 300)
                fig, ax = plt.subplots(figsize=(9, 5))
                ax.plot(tg, exact(tg), "k-", linewidth=2, label="Analytical")
                styles = {"Euler": ["r--o", "m--"], "RK4": ["b:s", "g-."]}
                count = {"Euler": 0, "RK4": 0}
                for (name, h), (tv, yv) in curves.items():
                    ax.plot(tv, yv, styles[name][count[name] % 2], label="%s h=%g" % (name, h))
                    count[name] += 1
                ax.set_title(model + ": Analytical vs Euler vs RK4")
                ax.set_xlabel(xl)
                ax.set_ylabel(yl)
                ax.grid(True)
                ax.legend()
                st.pyplot(fig)
                st.info("RK4 is more accurate than Euler: its error is O(h^4) "
                        "while Euler's is O(h).")