"""
Part C: Newton's Law of Cooling - analytical and numerical solution
Model : dT/dt = k (T - Ta),  T(0) = 90,  Ta = 25 C
Data  : T(10) = 60 C, find T(30)
Euler and RK4 are written by us (no library solvers).
"""
import numpy as np
import matplotlib.pyplot as plt

Ta, T0 = 25.0, 90.0                      # ambient and initial temperature (C)
k = np.log((60 - Ta) / (T0 - Ta)) / 10   # from T(10) = 60  ->  k = ln(35/65)/10
t_end = 30.0                             # minutes


def f(t, T):
    """Right-hand side of the ODE: dT/dt = k (T - Ta)"""
    return k * (T - Ta)


def exact(t):
    """Analytical solution: T(t) = Ta + (T0 - Ta) e^(kt)"""
    return Ta + (T0 - Ta) * np.exp(k * t)


def euler(f, t0, y0, t_end, h):
    """Euler method: y_{n+1} = y_n + h f(t_n, y_n)"""
    n = int(round((t_end - t0) / h))
    t = np.linspace(t0, t_end, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return t, y


def rk4(f, t0, y0, t_end, h):
    """Fourth-order Runge-Kutta method"""
    n = int(round((t_end - t0) / h))
    t = np.linspace(t0, t_end, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


def run_part_c():
    print("=" * 60)
    print("PART C: Newton's law of cooling")
    print("Model     : dT/dt = k (T - %.0f), T(0) = %.0f" % (Ta, T0))
    print("k = ln(35/65)/10 = %.6f per minute" % k)
    print("Analytical: T(t) = 25 + 65 e^(%.6f t)" % k)
    print("T(30) analytical = %.4f C" % exact(30))

    steps = [5.0, 1.0]
    results = {}
    print("\n%-8s %-8s %-14s %-14s" % ("Method", "h", "T(30)", "Max error"))
    for h in steps:
        te, ye = euler(f, 0, T0, t_end, h)
        tr, yr = rk4(f, 0, T0, t_end, h)
        err_e = np.max(np.abs(ye - exact(te)))
        err_r = np.max(np.abs(yr - exact(tr)))
        results[h] = (te, ye, tr, yr)
        print("%-8s %-8.1f %-14.6f %-14.8f" % ("Euler", h, ye[-1], err_e))
        print("%-8s %-8.1f %-14.6f %-14.8f" % ("RK4", h, yr[-1], err_r))

    # One graph: analytical, Euler and RK4 for both step sizes
    tt = np.linspace(0, t_end, 300)
    plt.figure(figsize=(9, 6))
    plt.plot(tt, exact(tt), "k-", linewidth=2, label="Analytical")
    plt.plot(results[5.0][0], results[5.0][1], "r--o", label="Euler h=5")
    plt.plot(results[1.0][0], results[1.0][1], "m--", label="Euler h=1")
    plt.plot(results[5.0][2], results[5.0][3], "b:s", label="RK4 h=5")
    plt.plot(results[1.0][2], results[1.0][3], "g-.", label="RK4 h=1")
    plt.title("Newton's Law of Cooling: Analytical vs Euler vs RK4")
    plt.xlabel("Time t (minutes)")
    plt.ylabel("Temperature T (°C)")
    plt.grid(True)
    plt.legend()
    plt.show()

    print("\nConclusion: RK4 is far more accurate than Euler because its error")
    print("is O(h^4) (Euler is O(h)); halving h improves RK4 much more.")
    print("Meaning: after 30 minutes the sample cools to about %.2f C," % exact(30))
    print("approaching the room temperature of 25 C.")


if __name__ == "__main__":
    run_part_c()