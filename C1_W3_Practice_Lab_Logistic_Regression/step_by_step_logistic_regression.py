"""
STEP-BY-STEP: Practice Lab - Logistic Regression
--------------------------------------------------
You are the administrator of a university admissions department. For
each past applicant you have their scores on two entrance exams and
whether they were admitted. Goal: fit f(x) = g(w.x + b) to estimate the
PROBABILITY that a NEW applicant gets admitted, based on their two exam
scores, where g is the sigmoid function.

We go through this one small step at a time - only the current step's
code lives in this file, ask for the next step when you're ready.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)
_data_path = os.path.join(os.path.dirname(__file__), 'data', 'ex2data1.txt')
_data_path_2 = os.path.join(os.path.dirname(__file__), 'data', 'ex2data2.txt')


# ======================================================================
# STEP 1: THE PROBLEM
# ======================================================================
# X_train = scores on exam 1 and exam 2 for each applicant (2 features)
# y_train = the admissions decision
#           y_train = 1 if the applicant was admitted
#           y_train = 0 if the applicant was NOT admitted
# Unlike linear regression (which predicts a continuous value), logistic
# regression predicts the PROBABILITY that y = 1, by squashing a linear
# combination of the features through the sigmoid function g.
print("=" * 70)
print("STEP 1: THE PROBLEM")
print("=" * 70)
print("Goal: fit f(x) = g(w.x + b), where x = [exam1_score, exam2_score]")
print("and g is the sigmoid function, so we can estimate the PROBABILITY")
print("that a new applicant gets admitted, based on their exam scores.")


# ======================================================================
# STEP 2: LOAD AND INSPECT THE DATA
# ======================================================================
# ex2data1.txt has one (exam1, exam2, admitted) triple per line. Columns
# 0-1 are X_train (the two exam scores), column 2 is y_train (0 or 1).
data = np.loadtxt(_data_path, delimiter=',')
X_train = data[:, :2]
y_train = data[:, 2]

print("\n" + "=" * 70)
print("STEP 2: LOAD AND INSPECT THE DATA")
print("=" * 70)
print(f"First five elements in X_train:\n{X_train[:5]}")
print(f"Type of X_train: {type(X_train)}")
print(f"First five elements in y_train: {y_train[:5]}")
print(f"Type of y_train: {type(y_train)}")
print(f"The shape of X_train is: {X_train.shape}")
print(f"The shape of y_train is: {y_train.shape}")
print(f"We have m = {len(y_train)} training examples")


# ======================================================================
# STEP 3: VISUALIZE THE DATA
# ======================================================================
# Two features this time (exam 1 score, exam 2 score), so we scatter
# them against each other and mark admitted ('k+') vs. not-admitted
# ('yo') examples differently to see if a line could separate them.
print("\n" + "=" * 70)
print("STEP 3: VISUALIZE THE DATA")
print("=" * 70)
print("Scatter plot of exam 2 score vs. exam 1 score - admitted")
print("applicants marked '+' and rejected applicants marked 'o'.")

admitted = y_train == 1
not_admitted = y_train == 0
plt.plot(X_train[admitted, 0], X_train[admitted, 1], 'k+', label='Admitted')
plt.plot(X_train[not_admitted, 0], X_train[not_admitted, 1], 'yo', label='Not admitted')
plt.ylabel('Exam 2 score')
plt.xlabel('Exam 1 score')
plt.legend(loc='upper right')
plt.show()


# ======================================================================
# STEP 4: SIGMOID FUNCTION (Exercise 1)
# ======================================================================
# g(z) = 1 / (1 + e^-z). z can be a scalar or a numpy array - np.exp()
# applies elementwise, so the same one-line formula works for both.
def sigmoid(z):
    g = 1 / (1 + np.exp(-z))
    return g


print("\n" + "=" * 70)
print("STEP 4: SIGMOID FUNCTION (Exercise 1)")
print("=" * 70)
value = 0
print(f"sigmoid({value}) = {sigmoid(value)}")
print("Expected output: sigmoid(0) = 0.5")

print(f"sigmoid([-1, 0, 1, 2]) = {sigmoid(np.array([-1, 0, 1, 2]))}")
print("Expected output: [0.26894142 0.5 0.73105858 0.88079708]")


# ======================================================================
# STEP 5: COMPUTE COST (Exercise 2)
# ======================================================================
# J(w,b) = (1/m) * sum(loss(f_wb(x_i), y_i)), where the loss for a
# single example is the (binary) cross-entropy
#   loss = -y_i*log(f_wb(x_i)) - (1-y_i)*log(1-f_wb(x_i))
# and f_wb(x_i) = sigmoid(z_wb) with z_wb = w.x_i + b. *argv is unused
# here - it only exists so this function has the same signature as the
# regularized version we'll add later.
def compute_cost(X, y, w, b, *argv):
    m, n = X.shape
    loss_sum = 0.0
    for i in range(m):
        z_wb = 0.0
        for j in range(n):
            z_wb_ij = X[i, j] * w[j]
            z_wb += z_wb_ij
        z_wb += b
        f_wb = sigmoid(z_wb)
        loss = -y[i] * np.log(f_wb) - (1 - y[i]) * np.log(1 - f_wb)
        loss_sum += loss
    total_cost = (1 / m) * loss_sum
    return total_cost


print("\n" + "=" * 70)
print("STEP 5: COMPUTE COST (Exercise 2)")
print("=" * 70)
m, n = X_train.shape

initial_w = np.zeros(n)
initial_b = 0.
cost = compute_cost(X_train, y_train, initial_w, initial_b)
print(f"Cost at initial w and b (zeros): {cost:.3f}")
print("Expected output: Cost at initial w and b (zeros): 0.693")

test_w = np.array([0.2, 0.2])
test_b = -24.
cost = compute_cost(X_train, y_train, test_w, test_b)
print(f"Cost at test w and b (non-zeros): {cost:.3f}")
print("Expected output: Cost at test w and b (non-zeros): 0.218")


# ======================================================================
# STEP 6: COMPUTE GRADIENT (Exercise 3)
# ======================================================================
# dJ/db = (1/m) * sum(f_wb(x_i) - y_i)
# dJ/dw_j = (1/m) * sum((f_wb(x_i) - y_i) * x_i_j)
# Looks like the linear regression gradient, but f_wb is now sigmoid(z)
# instead of a plain linear function, so the formula computes something
# different under the hood.
def compute_gradient(X, y, w, b, *argv):
    m, n = X.shape
    dj_dw = np.zeros(w.shape)
    dj_db = 0.0

    for i in range(m):
        z_wb = 0.0
        for j in range(n):
            z_wb += X[i, j] * w[j]
        z_wb += b
        f_wb = sigmoid(z_wb)

        dj_db_i = f_wb - y[i]
        dj_db += dj_db_i

        for j in range(n):
            dj_dw[j] += (f_wb - y[i]) * X[i, j]

    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_db, dj_dw


print("\n" + "=" * 70)
print("STEP 6: COMPUTE GRADIENT (Exercise 3)")
print("=" * 70)
initial_w = np.zeros(n)
initial_b = 0.
dj_db, dj_dw = compute_gradient(X_train, y_train, initial_w, initial_b)
print(f"dj_db at initial w and b (zeros): {dj_db}")
print(f"dj_dw at initial w and b (zeros): {dj_dw.tolist()}")
print("Expected output: dj_db: -0.1, dj_dw: [-12.00921658929115, -11.262842205513591]")

test_w = np.array([0.2, -0.5])
test_b = -24
dj_db, dj_dw = compute_gradient(X_train, y_train, test_w, test_b)
print(f"dj_db at test w and b: {dj_db}")
print(f"dj_dw at test w and b: {dj_dw.tolist()}")
print("Expected output: dj_db: -0.5999999999991071, "
      "dj_dw: [-44.8313536178737957, -44.37384124953978]")


# ======================================================================
# STEP 7: PREDICT (Exercise 4)
# ======================================================================
# Once w and b are learned, f_wb(x_i) = sigmoid(w.x_i + b) gives the
# PROBABILITY that example i belongs to class 1. To turn that into a
# hard 0/1 prediction we threshold at 0.5:
#   f_wb(x_i) >= 0.5  ->  predict 1
#   f_wb(x_i) <  0.5  ->  predict 0
def predict(X, w, b):
    m, n = X.shape
    p = np.zeros(m)

    for i in range(m):
        z_wb = 0.0
        for j in range(n):
            z_wb += X[i, j] * w[j]
        z_wb += b

        f_wb = sigmoid(z_wb)
        p[i] = f_wb >= 0.5

    return p


print("\n" + "=" * 70)
print("STEP 7: PREDICT (Exercise 4)")
print("=" * 70)
np.random.seed(1)
tmp_w = np.random.randn(2)
tmp_b = 0.3
tmp_X = np.random.randn(4, 2) - 0.5
tmp_p = predict(tmp_X, tmp_w, tmp_b)
print(f"Output of predict: shape {tmp_p.shape}, value {tmp_p}")
print("Expected output: shape (4,), value [0. 1. 1. 1.]")


# ======================================================================
# STEP 8: PART 2 -> PART 3: THE NEW PROBLEM (REGULARIZED LOGISTIC REGRESSION)
# ======================================================================
# You are the product manager of a factory and want to predict whether
# microchips from a fabrication plant pass quality assurance (QA), using
# the results of two different tests on each microchip.
# X_train = results of test 1 and test 2 for each microchip (2 features)
# y_train = the QA decision
#           y_train = 1 if the microchip was accepted
#           y_train = 0 if the microchip was rejected
# This dataset can't be separated by a straight line, so plain logistic
# regression with 2 features will underfit it - we'll need more
# features (via feature mapping) and regularization to avoid overfitting.
print("\n" + "=" * 70)
print("STEP 8: PART 2 -> PART 3: THE NEW PROBLEM (REGULARIZED LOGISTIC REGRESSION)")
print("=" * 70)
print("Goal: predict whether a microchip passes QA from its two test")
print("scores. The data isn't linearly separable, so we'll map the two")
print("features to many polynomial features and regularize to avoid")
print("overfitting that richer feature set.")


# ======================================================================
# STEP 9: LOAD AND VISUALIZE THE NEW DATA
# ======================================================================
# ex2data2.txt has one (test1, test2, accepted) triple per line, same
# layout as ex2data1.txt. We reuse the X_train/y_train names, now for
# the microchip dataset.
data = np.loadtxt(_data_path_2, delimiter=',')
X_train = data[:, :2]
y_train = data[:, 2]

print("\n" + "=" * 70)
print("STEP 9: LOAD AND VISUALIZE THE NEW DATA")
print("=" * 70)
print(f"X_train: {X_train[:5]}")
print(f"Type of X_train: {type(X_train)}")
print(f"y_train: {y_train[:5]}")
print(f"Type of y_train: {type(y_train)}")
print(f"The shape of X_train is: {X_train.shape}")
print(f"The shape of y_train is: {y_train.shape}")
print(f"We have m = {len(y_train)} training examples")

accepted = y_train == 1
rejected = y_train == 0
plt.plot(X_train[accepted, 0], X_train[accepted, 1], 'k+', label='Accepted')
plt.plot(X_train[rejected, 0], X_train[rejected, 1], 'yo', label='Rejected')
plt.ylabel('Microchip Test 2')
plt.xlabel('Microchip Test 1')
plt.legend(loc='upper right')
plt.show()
print("The data can't be separated into positive and negative examples")
print("by a straight line - a plain linear decision boundary won't work.")


# ======================================================================
# STEP 10: FEATURE MAPPING (given, not graded)
# ======================================================================
# map_feature(x1, x2) expands the 2 raw features into all polynomial
# terms of x1 and x2 up to the 6th power: x1, x2, x1^2, x1*x2, x2^2,
# x1^3, ..., x1*x2^5, x2^6 - 27 features total. This lets a (still
# linear-in-its-parameters) logistic regression model fit a nonlinear
# decision boundary in the original 2-D space.
def map_feature(X1, X2):
    X1 = np.atleast_1d(X1)
    X2 = np.atleast_1d(X2)
    degree = 6
    out = []
    for i in range(1, degree + 1):
        for j in range(i + 1):
            out.append((X1 ** (i - j)) * (X2 ** j))
    return np.stack(out, axis=1)


print("\n" + "=" * 70)
print("STEP 10: FEATURE MAPPING (given, not graded)")
print("=" * 70)
print(f"Original shape of data: {X_train.shape}")
X_mapped = map_feature(X_train[:, 0], X_train[:, 1])
print(f"Shape after feature mapping: {X_mapped.shape}")
print(f"X_train[0]: {X_train[0]}")
print(f"mapped X_train[0]: {X_mapped[0]}")


# ======================================================================
# STEP 11: COST FUNCTION FOR REGULARIZED LOGISTIC REGRESSION (Exercise 5)
# ======================================================================
# J_reg(w,b) = J(w,b) + (lambda/(2m)) * sum(w_j^2), where J(w,b) is the
# plain cross-entropy cost from compute_cost. The regularization term
# penalizes large weights (overfitting) - note b is NOT regularized.
def compute_cost_reg(X, y, w, b, lambda_=1):
    m, n = X.shape

    # Calls the compute_cost function that you implemented above
    cost_without_reg = compute_cost(X, y, w, b)

    reg_cost = 0.0
    for j in range(n):
        reg_cost_j = w[j] ** 2
        reg_cost = reg_cost + reg_cost_j
    reg_cost = (lambda_ / (2 * m)) * reg_cost

    # Add the regularization cost to get the total cost
    total_cost = cost_without_reg + reg_cost

    return total_cost


print("\n" + "=" * 70)
print("STEP 11: COST FUNCTION FOR REGULARIZED LOGISTIC REGRESSION (Exercise 5)")
print("=" * 70)
np.random.seed(1)
initial_w = np.random.rand(X_mapped.shape[1]) - 0.5
initial_b = 0.5
lambda_ = 0.5
cost = compute_cost_reg(X_mapped, y_train, initial_w, initial_b, lambda_)
print(f"Regularized cost: {cost}")
print("Expected output: Regularized cost: 0.6618252552483948")


# ======================================================================
# STEP 12: GRADIENT FOR REGULARIZED LOGISTIC REGRESSION (Exercise 6)
# ======================================================================
# dJ_reg/db = dJ/db (same as the unregularized gradient - b isn't
# regularized), but dJ_reg/dw_j = dJ/dw_j + (lambda/m) * w_j. So we
# reuse compute_gradient and just add the extra regularization term
# onto each dj_dw[j].
def compute_gradient_reg(X, y, w, b, lambda_=1):
    m, n = X.shape

    dj_db, dj_dw = compute_gradient(X, y, w, b)

    for j in range(n):
        dj_dw_j_reg = (lambda_ / m) * w[j]
        dj_dw[j] = dj_dw[j] + dj_dw_j_reg

    return dj_db, dj_dw


print("\n" + "=" * 70)
print("STEP 12: GRADIENT FOR REGULARIZED LOGISTIC REGRESSION (Exercise 6)")
print("=" * 70)
np.random.seed(1)
initial_w = np.random.rand(X_mapped.shape[1]) - 0.5
initial_b = 0.5
lambda_ = 0.5
dj_db, dj_dw = compute_gradient_reg(X_mapped, y_train, initial_w, initial_b, lambda_)
print(f"dj_db: {dj_db}")
print(f"First few elements of regularized dj_dw:\n{dj_dw[:4].tolist()}")
print("Expected output: dj_db: 0.07138288792343")
print("Expected first few elements of regularized dj_dw:")
print("[-0.010386028450548, 0.011409852883280, 0.0536273463274, 0.003140278267313]")
