# ODE Solver Toolkit

Arusha Technical College - Bachelor of Computer Science, NTA Level 7-2
Module: Differential Equations (GSU 07312)
Language: Python 3

## What the program does
- Part A: solves first order equations (separable, linear, exact) and verifies by substitution
- Part B: solves second order equations with constant coefficients (distinct, repeated, complex roots)
- Part C: cooling and population models solved analytically, by our own Euler and RK4 methods, with graphs and error table
- Part D: solves initial value problems using the Laplace transform
- Part E: menu-driven main program with input validation

## Installation
1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH").
2. Install the libraries:

    pip install sympy numpy scipy matplotlib

## How to run
Put all files in one folder, open it in a terminal and type:

    python main.py

To run the automatic test table:

    python test_cases.py

To run one part alone:

    python part_a.py
    python part_b.py
    python part_c.py
    python part_d.py

## How to use
1. Choose an option from the menu (1 to 4, or 0 to exit).
2. Enter the values asked. Numbers can be written as 3, -2.5 or 1/2.
3. Write expressions with * for multiplication and ^ or ** for powers,
   for example: 2*x*y, exp(-x), sin(2*x), x^2 + 1.
4. For second order and Laplace problems type 0 when f(x) is zero.
5. Close each graph window to continue.

If you type something invalid, the program shows an error message and asks again.

## Files
- main.py: menu and input validation
- part_a.py, part_b.py, part_c.py, part_d.py: solvers for each part
- test_cases.py: test table (11 cases)
- README.md: this file