"""
STEP-BY-STEP: Linear Regression using Scikit-Learn (Gradient Descent)
----------------------------------------------------------------------
Everything in the previous labs - predict(), compute_cost(),
compute_gradient(), gradient_descent(), z-score normalization - was
written by hand so you'd understand what's happening under the hood.
scikit-learn packages all of that into a few lines. We go through this
one small step at a time - only the current step's code lives in this
file, ask for the next step when you're ready.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

np.set_printoptions(precision=2, suppress=True)
_data_path = os.path.join(os.path.dirname(__file__), 'data', 'houses.txt')


# ======================================================================
# STEP 1: WHY SCIKIT-LEARN?
# ======================================================================
# scikit-learn (https://scikit-learn.org) is an open-source, widely used
# ML toolkit. It contains ready-made implementations of the SAME
# algorithms we've been hand-coding. Here we use its gradient-descent
# based linear regressor: sklearn.linear_model.SGDRegressor. Just like
# our own gradient_descent(), it expects normalized input for best
# results - so sklearn.preprocessing.StandardScaler (z-score
# normalization) comes along with it.
print("=" * 70)
print("STEP 1: WHY SCIKIT-LEARN?")
print("=" * 70)
print("SGDRegressor  -> gradient descent, same math as our compute_gradient()")
print("StandardScaler -> z-score normalization, same math as our")
print("                  zscore_normalize_features() from the previous lab")


# ======================================================================
# STEP 2: LOAD THE DATA SET
# ======================================================================
# Same 100-house, 4-feature dataset as the feature-scaling lab - size,
# bedrooms, floors, age predicting price.
data = np.loadtxt(_data_path, delimiter=',')
X_train = data[:, :4]
y_train = data[:, 4]
X_features = ["size(sqft)", "bedrooms", "floors", "age"]

print("\n" + "=" * 70)
print("STEP 2: LOAD THE DATA SET")
print("=" * 70)
print(f"X_train shape: {X_train.shape}")
print(f"X_features: {X_features}")
print(f"X_train:\n{X_train}")
print(f"y_train:\n{y_train}")


# ======================================================================
# STEP 3: SCALE/NORMALIZE THE TRAINING DATA
# ======================================================================
# StandardScaler().fit_transform(X) does exactly what our
# zscore_normalize_features() did by hand: subtract each column's mean,
# divide by each column's std. "Peak to peak" (max - min) shrinks from
# wildly different per-feature ranges down to a similar small range.
scaler = StandardScaler()
X_norm = scaler.fit_transform(X_train)

print("\n" + "=" * 70)
print("STEP 3: SCALE/NORMALIZE THE TRAINING DATA")
print("=" * 70)
print(f"Peak to Peak range by column in Raw        X: {np.ptp(X_train, axis=0)}")
print(f"Peak to Peak range by column in Normalized X: {np.ptp(X_norm, axis=0)}")
print("Same effect as our own zscore_normalize_features() - just one line.")
print()
print("min/max range per feature, before vs. after normalization:")
for j in range(len(X_features)):
    raw_min, raw_max = X_train[:, j].min(), X_train[:, j].max()
    norm_min, norm_max = X_norm[:, j].min(), X_norm[:, j].max()
    print(f"  {X_features[j]:<12}: raw [{raw_min:>8.2f}, {raw_max:>8.2f}]  ->  "
          f"normalized [{norm_min:>6.2f}, {norm_max:>6.2f}]")

fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for i in range(len(ax)):
    ax[i].hist(X_train[:, i], bins=20)
    ax[i].set_xlabel(X_features[i])
ax[0].set_ylabel("count")
fig.suptitle("Step 3: feature distributions BEFORE normalization")
plt.show()

fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for i in range(len(ax)):
    ax[i].hist(X_norm[:, i], bins=20)
    ax[i].set_xlabel(X_features[i])
ax[0].set_ylabel("count")
fig.suptitle("Step 3: feature distributions AFTER normalization")
plt.show()


# ======================================================================
# STEP 4: CREATE AND FIT THE REGRESSION MODEL
# ======================================================================
# SGDRegressor(max_iter=1000) creates the model; .fit(X_norm, y_train)
# runs gradient descent internally (iterating over the training data,
# updating w and b) until it converges or hits max_iter. This replaces
# our whole gradient_descent() loop with two lines.
sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, y_train)

print("\n" + "=" * 70)
print("STEP 4: CREATE AND FIT THE REGRESSION MODEL")
print("=" * 70)
print(sgdr)
print(f"number of iterations completed: {sgdr.n_iter_}, number of weight updates: {sgdr.t_}")


# ======================================================================
# STEP 5: VIEW THE FITTED PARAMETERS
# ======================================================================
# sklearn calls them coef_ (our w) and intercept_ (our b). They were fit
# on the NORMALIZED features, same as our own w_norm/b_norm from the
# previous lab - the two approaches should land on very similar values.
b_norm = sgdr.intercept_
w_norm = sgdr.coef_

print("\n" + "=" * 70)
print("STEP 5: VIEW THE FITTED PARAMETERS")
print("=" * 70)
print(f"model parameters: w: {w_norm}, b: {b_norm}")
print("These are coefficients for the NORMALIZED features, just like the")
print("w_norm/b_norm we solved for by hand in the feature-scaling lab.")


# ======================================================================
# STEP 6: MAKE PREDICTIONS
# ======================================================================
# Two ways to get the same predictions: sgdr.predict(X_norm) does it for
# you, or np.dot(X_norm, w_norm) + b_norm does the identical computation
# manually - proving the model is really just f(x) = w.x + b underneath.
y_pred_sgd = sgdr.predict(X_norm)
y_pred = np.dot(X_norm, w_norm) + b_norm

print("\n" + "=" * 70)
print("STEP 6: MAKE PREDICTIONS")
print("=" * 70)
print(f"prediction using np.dot() and sgdr.predict match: {(y_pred == y_pred_sgd).all()}")
print(f"Prediction on training set:\n{y_pred[:4]}")
print(f"Target values:\n{y_train[:4]}")


# ======================================================================
# STEP 7: PLOT RESULTS -> PREDICTIONS VS. TARGETS
# ======================================================================
# Same diagnostic plot style as before: each panel is one original
# (un-normalized, human-readable) feature on the x-axis, price on the
# y-axis, target vs. predicted overlaid.
print("\n" + "=" * 70)
print("STEP 7: PLOT PREDICTIONS VS. TARGETS")
print("=" * 70)
fig, ax = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X_train[:, i], y_train, label='target')
    ax[i].set_xlabel(X_features[i])
    ax[i].scatter(X_train[:, i], y_pred, color='#FF9300', label='predict')
ax[0].set_ylabel("Price")
ax[0].legend()
fig.suptitle("Step 7: target versus prediction using z-score normalized model")
plt.show()
