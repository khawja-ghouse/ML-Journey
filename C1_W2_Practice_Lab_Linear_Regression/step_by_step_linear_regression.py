"""
STEP-BY-STEP: Practice Lab - Linear Regression with One Variable
----------------------------------------------------------------
You are the CEO of a restaurant franchise, deciding which cities to expand
to next. You have profit/population data for cities that already have a
restaurant. Goal: fit f(x) = w*x + b to predict profit from population, so
you can estimate profit in a NEW city before opening there.

We go through this one small step at a time - only the current step's
code lives in this file, ask for the next step when you're ready.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)
_data_path = os.path.join(os.path.dirname(__file__), 'data', 'ex1data1.txt')


# ======================================================================
# STEP 1: THE PROBLEM
# ======================================================================
# x_train = population of a city, in units of 10,000 (so 6.1101 means a
#           population of 61,101)
# y_train = the restaurant's average monthly profit in that city, in
#           units of $10,000 (so 17.592 means $175,920; a negative value
#           is a monthly LOSS)
# This is linear regression with ONE feature (population) - the simplest
# case of everything you've already done with 4 features.
print("=" * 70)
print("STEP 1: THE PROBLEM")
print("=" * 70)
print("Goal: fit f(x) = w*x + b, where x = city population (10,000s),")
print("y = restaurant's monthly profit ($10,000s), so we can predict")
print("profit for a city BEFORE opening a restaurant there.")


# ======================================================================
# STEP 2: LOAD AND INSPECT THE DATA
# ======================================================================
# ex1data1.txt has one (population, profit) pair per line. Column 0 is
# x_train (population), column 1 is y_train (profit). Both are 1-D
# arrays - only one feature this time, so no "n features" dimension.
data = np.loadtxt(_data_path, delimiter=',')
x_train = data[:, 0]
y_train = data[:, 1]

print("\n" + "=" * 70)
print("STEP 2: LOAD AND INSPECT THE DATA")
print("=" * 70)
print(f"Type of x_train: {type(x_train)}")
print(f"First five elements of x_train: {x_train[:5]}")
print(f"Type of y_train: {type(y_train)}")
print(f"First five elements of y_train: {y_train[:5]}")
print(f"The shape of x_train is: {x_train.shape}")
print(f"The shape of y_train is: {y_train.shape}")
print(f"Number of training examples (m): {len(x_train)}")


# ======================================================================
# STEP 3: VISUALIZE THE DATA
# ======================================================================
# Only one feature, so a single scatter plot (population vs. profit)
# shows the whole dataset at a glance.
print("\n" + "=" * 70)
print("STEP 3: VISUALIZE THE DATA")
print("=" * 70)
print("Scatter plot of profit vs. population - look for a roughly")
print("linear trend before fitting a line to it.")

plt.scatter(x_train, y_train, marker='x', c='r')
plt.title("Profits vs. Population per city")
plt.ylabel('Profit in $10,000')
plt.xlabel('Population of City in 10,000s')
plt.show()


# ======================================================================
# STEP 4: COMPUTE COST (Exercise 1)
# ======================================================================
# J(w,b) = (1/2m) * sum((f_wb(x_i) - y_i)^2), where f_wb(x_i) = w*x_i + b.
# Same formula as the multi-feature labs, just with scalar w, x instead
# of vectors - one feature means no dot product needed, just w * x[i].
def compute_cost(x, y, w, b):
    m = x.shape[0]
    cost_sum = 0.0
    for i in range(m):
        f_wb = w * x[i] + b
        cost = (f_wb - y[i]) ** 2
        cost_sum = cost_sum + cost
    total_cost = (1 / (2 * m)) * cost_sum
    return total_cost


print("\n" + "=" * 70)
print("STEP 4: COMPUTE COST (Exercise 1)")
print("=" * 70)
initial_w = 2
initial_b = 1
cost = compute_cost(x_train, y_train, initial_w, initial_b)
print(f"Cost at initial w: {cost:.3f}")
print("Expected output: Cost at initial w: 75.203")
