# Chapter 2: Demand Prediction

**Course:** Advanced Learning Algorithms · **Week 1** · **Chapter 2** · Neural Networks
**Source:** Coursera lecture by Andrew Ng (DeepLearning.AI / Stanford Online)

> 📌 **Convention:** Sections marked **➕ Additional note** are my own extra explanations, not part of the original lecture.

---

## 1. Topic Overview

This lecture explains **how a neural network works** using one running example: **demand prediction**. Given a T-shirt, will it be a **top seller or not?**

Retailers use this kind of model to plan inventory levels and marketing campaigns. If you know what is likely to be a top seller, you can buy more of that stock in advance.

The lecture builds up in steps:

1. One input → one neuron (this is just logistic regression).
2. Four inputs → a **layer** of neurons → an **output** neuron.
3. Simplifying the wiring: every neuron sees every input.
4. Networks with **multiple hidden layers** and the idea of **architecture**.

## 2. Learning Objectives

After this lecture you should be able to:

- Explain why a single logistic regression unit can be viewed as one artificial neuron.
- Define **activation**, **layer**, **input layer**, **hidden layer** and **output layer**.
- Describe how a layer turns a vector of numbers into another vector of numbers.
- Explain why the middle layer is called "hidden".
- Explain how a neural network *learns its own features* instead of needing manual feature engineering.
- Describe what the **architecture** of a neural network means.

---

## 3. A Single Neuron: Logistic Regression

You sell T-shirts at different prices and you know which ones became top sellers.

- **Input feature:** `x` = price of the T-shirt.
- **Target:** top seller? yes (1) / no (0).

![Demand prediction with a single neuron](images/demand-prediction-single-neuron.png)

*Figure 1: Fitting a sigmoid to top-seller data, and viewing the sigmoid as one neuron.*

**What to observe:**

- The data points (red ×) sit at "yes" for low prices and "no" for high prices.
- Logistic regression fits a **sigmoid** curve to this data:

$$f(x) = \frac{1}{1 + e^{-(wx + b)}}$$

- To prepare for neural networks, the output is renamed from $f(x)$ to **$a$**:

$$a = f(x) = \frac{1}{1 + e^{-(wx + b)}}$$

- **$a$ stands for activation.** It is a term from neuroscience that describes how strongly a neuron sends a high output to the neurons downstream from it.

### The neuron view

```
 price x ──►  ( neuron )  ──►  a = probability of being a top seller
```

- This little logistic regression unit is a **very simplified model of one brain neuron**.
- It takes in the price `x`, computes the formula, and outputs `a`.
- Another way to think of it: **a tiny computer whose only job is to take in one or a few numbers and output one or a few numbers.**
- A real biological neuron is far more complex. This is why an artificial neural network is a vastly oversimplified model of the brain, yet deep learning works very well in practice.

> **Building a neural network = taking many of these neurons and wiring them together.**

---

## 4. A Bigger Example: Four Features

Now predict "top seller?" using **four** input features:

| Feature | Meaning |
|---|---|
| **Price** | Price of the T-shirt |
| **Shipping cost** | Cost of shipping |
| **Marketing** | Amount of marketing for this T-shirt |
| **Material** | Material quality (thick high-quality cotton vs lower quality) |

Whether a T-shirt becomes a top seller probably depends on a few **underlying factors**:

| Factor | Mainly depends on | Why |
|---|---|---|
| **Affordability** | Price + shipping cost | Total amount paid is roughly price + shipping |
| **Awareness** | Marketing | How many potential buyers know about the T-shirt |
| **Perceived quality** | Price + material | A high price can make people *assume* high quality |

So we build **one small neuron (logistic regression unit) for each factor**, then feed their outputs into a final neuron.

![Demand prediction with layers](images/demand-prediction-layers.png)

*Figure 2: Input layer (4 numbers) → hidden layer (3 neurons) → output layer (1 neuron).*

### Data flow

```
 price ─────────┐
 shipping cost ─┤      ┌─ affordability ──┐
 marketing ─────┼────► ├─ awareness ──────┼────► ( output neuron ) ──► probability of
 material ──────┘      └─ perceived       ┘                            being a top seller
                          quality
  INPUT LAYER          HIDDEN LAYER             OUTPUT LAYER
   4 numbers             3 numbers                 1 number
```

### Key terminology from this example

| Term | Meaning in this example |
|---|---|
| **Layer** | A grouping of neurons that take the same or similar inputs and together output a few numbers. |
| **Hidden layer** | The middle layer of 3 neurons (affordability, awareness, perceived quality). |
| **Output layer** | The single final neuron whose output is the predicted probability. |
| **Input layer** | The list of 4 input numbers (the feature vector $\vec{x}$). |
| **Activations** | The outputs of neurons. Affordability, awareness and perceived quality are the activations of the 3 hidden neurons. The final probability is the activation of the output neuron. |
| **Activation values** | The actual numbers those neurons output. |

A layer can have **multiple neurons** (the hidden layer has 3) or **a single neuron** (the output layer has 1).

### What the network computes

1. It takes in **4 numbers**.
2. The hidden layer uses them to compute **3 new numbers** (activation values).
3. The output layer uses those 3 numbers to compute **1 number**, the probability of being a top seller.

---

## 5. Simplification: Every Neuron Sees Every Input

So far we decided by hand which inputs each neuron takes (affordability only uses price and shipping, and so on). For a large network that would be far too much manual work.

**In practice, every neuron in a layer has access to every value from the previous layer.**

- Each hidden neuron receives **all 4 features** (arrows from every input to every hidden neuron).
- The neuron *learns* to ignore the irrelevant ones by setting its parameters appropriately. For example, the "affordability" neuron can learn to give near-zero weight to marketing and material.

### Vector notation

- The four input features are written as one vector $\vec{x}$.
- The hidden layer takes $\vec{x}$ and outputs a **vector of activations** $\vec{a}$ (3 numbers).
- The output layer takes $\vec{a}$ and outputs the final prediction (1 number).

> **That's all a neural network is:** a few layers, where each layer takes in a vector and outputs another vector of numbers.

```
   x⃗ (4 numbers)  ──► [ hidden layer ] ──► a⃗ (3 numbers) ──► [ output layer ] ──► a (1 number)
```

### Why is it called a "hidden" layer?

- In a training set you observe both $\vec{x}$ and $y$. The data tells you the correct inputs and the correct outputs.
- But the data does **not** tell you the correct values for affordability, awareness and perceived quality.
- Those values are **hidden**: you don't see them in the training set. Hence "hidden layer".
- The name is not the most intuitive, but it is the standard term.

### ➕ Additional note: what happens inside one hidden neuron

Each hidden neuron is just a logistic regression unit with its **own** parameters:

$$a_j = g(\vec{w}_j \cdot \vec{x} + b_j), \qquad g(z) = \frac{1}{1+e^{-z}}$$

For the 3-neuron hidden layer, $j = 1, 2, 3$, so there are 3 weight vectors and 3 biases, giving three outputs $a_1, a_2, a_3$ that together form $\vec{a}$. The output neuron then does the same with $\vec{a}$ as its input.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 4 inputs: price, shipping, marketing, material (made-up scaled values)
x = np.array([0.3, 0.1, 0.8, 0.9])

# Hidden layer: 3 neurons, each with 4 weights and a bias (made-up numbers)
W1 = np.array([[-2.0, -1.5,  0.0,  0.0],   # "affordability"
               [ 0.0,  0.0,  2.0,  0.0],   # "awareness"
               [ 1.0,  0.0,  0.0,  2.0]])  # "perceived quality"
b1 = np.array([1.0, -0.5, -0.5])

a1 = sigmoid(W1 @ x + b1)       # 3 activation values

# Output layer: 1 neuron with 3 weights and a bias
W2 = np.array([1.5, 1.0, 1.0])
b2 = -2.0
a2 = sigmoid(W2 @ a1 + b2)      # probability of top seller

print("hidden activations:", np.round(a1, 2))
print("P(top seller):", round(float(a2), 2))
```

The weights above are invented only to show the data flow. In a real network they are **learned from data**.

---

## 6. Neural Network as "Logistic Regression with Learned Features"

Cover the left half of Figure 2. What remains is a **logistic regression unit** that takes affordability, awareness and perceived quality and predicts the top-seller probability.

- The difference is that it does **not** use the raw features (price, shipping, marketing, material).
- It uses a **better set of features** that are hopefully more predictive.

> A neural network is like logistic regression that can **learn its own features**, which makes accurate predictions easier.

### Link to feature engineering (previous course)

In the housing example, we predicted price by manually creating a new feature:

$$x_1 \text{ (frontage)} \times x_2 \text{ (depth)} = \text{lot size}$$

That was **manual feature engineering**: you looked at $x_1$ and $x_2$ and decided by hand how to combine them.

**A neural network does this automatically.** It learns useful features by itself, so you don't have to engineer them. This is one reason neural networks are among the most powerful learning algorithms today.

### Important note

Although we *described* the hidden layer as computing affordability, awareness and perceived quality, you do **not** tell the network to compute those. When trained from data, the network figures out by itself which features to compute in the hidden layer. Those three names are just a human-friendly interpretation.

---

## 7. Multiple Hidden Layers

A network can have more than one hidden layer.

![Multiple hidden layers](images/multiple-hidden-layers.png)

*Figure 3: Two example architectures. Left: 2 hidden layers (3 then 2 neurons). Right: 3 hidden layers (4, then 5, then 3 neurons).*

**Left network:**

```
 x⃗ ──► [1st hidden: 3 neurons] ──a⃗──► [2nd hidden: 2 neurons] ──a⃗──► [output: 1 neuron] ──► prediction
```

- The input vector $\vec{x}$ feeds the 1st hidden layer, which outputs 3 activation values.
- Those 3 numbers feed the 2nd hidden layer (2 logistic units), which outputs 2 activation values.
- Those 2 numbers feed the output layer, which gives the final prediction.

**Right network:** the same idea with 3 hidden layers (4 → 5 → 3 neurons), then the output layer.

### Architecture

> The number of **hidden layers** and the number of **neurons per hidden layer** together make up the **architecture** of the neural network.

- This is a design decision you must make when building your own network.
- The choice affects the performance of the learning algorithm.
- Later in the course you will learn tips for choosing a good architecture.

### Multilayer perceptron

In some literature, a neural network with multiple layers like this is called a **multilayer perceptron (MLP)**. It refers to the same kind of network shown in Figure 3.

---

## 8. Common Mistakes and Misconceptions

| Misconception | Reality |
|---|---|
| "I must decide what each hidden neuron computes (affordability and so on)." | No. The network learns its own features from data. The names are only an interpretation. |
| "Each hidden neuron only sees a few chosen inputs." | In practice every neuron sees **all** outputs of the previous layer and learns which to ignore. |
| "Hidden means secret or unknowable." | It just means the values are **not given in the training set** (only $\vec{x}$ and $y$ are). |
| "The input layer is a layer of neurons that compute things." | The input layer is just the list of input numbers (the feature vector $\vec{x}$). |
| "A neuron is as complex as a real brain cell." | It is a vastly simplified model (logistic regression). |
| "More layers always means a better model." | Architecture matters, and the best choice depends on the problem and the data. |

---

## 9. Key Takeaways

- One logistic regression unit = **one artificial neuron**. Its output is called the **activation** $a$.
- A **layer** is a group of neurons that take the same inputs and output several numbers together.
- Network structure: **input layer → hidden layer(s) → output layer**.
- Each layer takes in a **vector** and outputs another **vector**.
- Every neuron receives **all** outputs of the previous layer and learns which ones matter.
- A neural network is logistic regression with **automatically learned features**, replacing manual feature engineering.
- **Architecture** = number of hidden layers + number of neurons per layer.
- A neural network with multiple layers is also called a **multilayer perceptron**.

## 10. Summary and Revision Notes

1. Demand prediction example: input T-shirt features, output the probability of being a top seller.
2. A single neuron is logistic regression: $a = \frac{1}{1+e^{-(wx+b)}}$.
3. 4 inputs → hidden layer (3 neurons) → output layer (1 neuron): 4 numbers → 3 numbers → 1 number.
4. Hidden layer outputs are called activations (affordability, awareness, perceived quality in the example).
5. Hidden layer values are not in the training data, hence "hidden".
6. The network learns its own features, so no manual feature engineering is needed.
7. You choose the architecture (how many hidden layers and neurons).

## 11. Key Terminology

| Term | Definition |
|---|---|
| **Activation ($a$)** | The output of a neuron. Comes from neuroscience (how strongly a neuron "fires"). |
| **Neuron** | A small unit (logistic regression) that takes in numbers and outputs a number. |
| **Layer** | A group of neurons that take the same or similar inputs and output a few numbers together. |
| **Input layer** | The feature vector $\vec{x}$ fed into the network. |
| **Hidden layer** | A layer between input and output whose correct values are not in the training set. |
| **Output layer** | The final layer that produces the network's prediction. |
| **Activation vector ($\vec{a}$)** | The vector of outputs from a layer. |
| **Feature engineering** | Manually designing new features from raw ones. Neural networks learn this automatically. |
| **Architecture** | The number of hidden layers and the number of neurons in each. |
| **Multilayer perceptron (MLP)** | Another name for a neural network with multiple layers. |

## 12. Practice Questions

1. What does the letter $a$ stand for, and where does the term come from?
2. Why can a single logistic regression unit be viewed as a neuron?
3. In the 4-feature T-shirt example, how many numbers go into the hidden layer, and how many come out?
4. Why is the middle layer called a "hidden" layer?
5. In practice, which inputs does each hidden neuron receive?
6. How does a neural network differ from manual feature engineering?
7. What two decisions define a neural network's architecture?
8. What is another name for a neural network with multiple layers?
9. *(Challenge)* A network has 5 input features, a hidden layer of 4 neurons, a second hidden layer of 3 neurons, and 1 output neuron. How many weights (excluding biases) are there in total? *(Answer: $5\times4 + 4\times3 + 3\times1 = 20 + 12 + 3 = 35$)*

---

**Previous:** [Chapter 1: Neurons and the Brain](Chapter-1-Neurons-and-the-Brain.md)
**Next:** applying these ideas to other applications, specifically computer vision (face recognition).
