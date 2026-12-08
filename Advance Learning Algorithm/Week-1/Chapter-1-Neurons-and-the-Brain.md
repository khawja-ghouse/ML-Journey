# Chapter 1: Neurons and the Brain

**Course:** Advanced Learning Algorithms · **Week 1** · **Chapter 1** · Neural Networks
**Source:** Coursera lecture by Andrew Ng (DeepLearning.AI / Stanford Online)

> 📌 **Convention:** Sections marked **➕ Additional note** are my own extra explanations, not part of the original lecture.

---

## 1. Topic Overview

Neural networks (also called **artificial neural networks**) were first invented decades ago with one goal: *write software that mimics how the biological brain learns and thinks*.

Today's neural networks are very different from the real brain, but some of the biological vocabulary and intuition survived. This lecture covers:

1. A short history of neural networks.
2. How a biological neuron works.
3. How that is simplified into an artificial neuron.
4. A big caveat: artificial neurons are *not* brains.
5. Why neural networks took off only in the last ~15 years ("Why now?").

## 2. Learning Objectives

After this lecture you should be able to:

- Explain the original motivation behind neural networks.
- Describe the parts of a biological neuron (dendrites, cell body, axon).
- Describe an artificial neuron as "numbers in → computation → number out".
- Explain why neural networks are only loosely related to the brain.
- Explain why deep learning took off now, using the performance-vs-data plot.

---

## 3. A Short History

| Period | What happened |
|---|---|
| **1950s** | Early work on neural networks begins. |
| **Late 1950s–1980s** | Falls out of favour. |
| **1980s – early 1990s** | Popular again. Strong results in **handwritten digit recognition**, used to read postal codes on mail and dollar amounts on handwritten cheques. |
| **Late 1990s** | Falls out of favour again. |
| **~2005 onward** | Resurgence, **re-branded as "deep learning"**. |
| **After 2005** | Speech recognition → computer vision (the "ImageNet moment", 2012) → natural language processing → many other fields. |

**Why the rebrand matters:** "neural networks" and "deep learning" mean very similar things. "Deep learning" simply sounds better, and that brand stuck.

### Where neural networks are used today

Speech recognition, computer vision, natural language processing, medical imaging, climate change research, online advertising, product recommendations, and many more areas of machine learning.

---

## 4. The Biological Neuron

All human thought comes from neurons in the brain sending **electrical impulses** to each other, and sometimes forming new connections.

### 4.1 Neurons in the brain

![Neurons in the brain](images/neurons-in-the-brain.png)

*Figure 1 – Neurons in the brain (credit: US National Institutes of Health, National Institute on Aging).*

**What to observe:**

- The top neuron has branches on the left side that **receive** electrical impulses from other neurons (**dendrites**).
- A long cable (the **axon**) carries the neuron's output away as electrical impulses.
- The axon of one neuron connects to the dendrites of the next neuron. The **synapse** (zoomed-in box) is the tiny gap where the two meet. Chemical **neurotransmitter molecules** cross it and bind to **receptors** on the next neuron.
- The output of one neuron becomes the **input** of the neuron below it. That neuron combines inputs from many neurons and sends its own output onward.

### 4.2 Parts of a neuron

| Part | Role | Artificial equivalent |
|---|---|---|
| **Dendrites** | Input wires that receive impulses from other neurons | Input numbers |
| **Cell body** (contains the nucleus) | Does the computation | The computation inside the neuron |
| **Axon** | Output wire that sends impulses to other neurons | Output number |

> You do **not** need to memorise these biological terms to build artificial neural networks.

---

## 5. From Biological to Artificial Neuron

![Biological neuron vs simplified mathematical model](images/biological-vs-artificial-neuron.png)

*Figure 2 – Left: a biological neuron. Right: its simplified mathematical model.*

**What to observe:**

- **Left (biological):** inputs enter through the dendrites, the cell body processes them, and the axon sends the output to another neuron.
- **Right (artificial):** the neuron is drawn as a simple circle. It takes **numbers** as input (here `2`), does some computation, and outputs **a number** (here `0.7`). That output can be the input to another neuron.
- The slide also shows a *group* of three circles. Real networks put many neurons together in one **layer**.

### The artificial neuron in one line

> **A neuron takes one or more numbers as input, does some computation, and outputs another number.**

```
 inputs (numbers)  ──►  [ neuron: some computation ]  ──►  output (a number)
        2                                                        0.7
```

### Many neurons together

Instead of building one neuron at a time, we simulate **many neurons at once**. Collectively they take in a few numbers, compute, and output a few numbers.

```
            ┌───────┐
            │  ( )  │
 inputs ──► │  ( )  │ ──► outputs
            │  ( )  │
            └───────┘
          a group of neurons
```

### ➕ Additional note: what "some computation" will turn out to be

The lecture doesn't define the computation yet (that comes in the next videos). As a preview, you already know it from logistic regression. A single artificial neuron computes:

$$a = g(\vec{w} \cdot \vec{x} + b)$$

| Symbol | Meaning |
|---|---|
| $\vec{x}$ | The input numbers |
| $\vec{w}$ | Weights, one per input (the "importance" of each input) |
| $b$ | Bias, a constant offset |
| $g$ | Activation function, for example the sigmoid |
| $a$ | The output ("activation") of the neuron |

**Tiny numerical example** (sigmoid activation, $g(z) = \frac{1}{1+e^{-z}}$):

- Input $x = 2$, weight $w = 0.5$, bias $b = 0.3$
- $z = w \cdot x + b = 0.5 \times 2 + 0.3 = 1.3$
- $a = g(1.3) = \frac{1}{1+e^{-1.3}} \approx 0.79$

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x, w, b = 2, 0.5, 0.3
z = w * x + b
a = sigmoid(z)
print(f"z = {z:.2f}, a = {a:.2f}")
```

Expected output:

```
z = 1.30, a = 0.79
```

So the neuron in Figure 2 (input `2` → output `0.7`) is just this kind of calculation, with different weights. The output `0.7` here is a value from the lecture's illustration. It is not derived from specific weights.

---

## 6. Big Caveat: Artificial Neurons Are Not Brains

- The analogy between biological and artificial neurons is **loose**.
- We have **almost no idea** how the human brain really works. Neuroscientists make fundamental discoveries every few years.
- Blindly copying what we know of the brain (which is very little) will probably **not** lead to real intelligence.
- Even so, these extremely **simplified** neuron models are enough to build very powerful deep learning algorithms.
- Modern deep learning researchers have largely moved away from biological motivation. They use **engineering principles** to design algorithms that work better.

**Takeaway:** the biology is the *origin story*. Don't take it too seriously when learning how neural networks work.

---

## 7. Why Now? Why Did Neural Networks Take Off?

The ideas have existed for decades. Why only in the last handful of years?

![Why Now? Performance vs amount of data](images/why-now-performance-vs-data.png)

*Figure 3 – Performance versus amount of data for traditional AI and neural networks of different sizes.*

**What to observe:**

- **x-axis:** the amount of data available for a problem.
- **y-axis:** the performance (for example accuracy) of the learning algorithm.
- **Traditional AI** (red, for example linear or logistic regression) improves at first and then **flattens**. More data stops helping.
- A **small** neural network (light purple) does somewhat better.
- A **medium** neural network (dark purple) does better still.
- A **large** neural network (green) keeps **improving as data increases**.

### The three forces behind the boom

| Force | Explanation |
|---|---|
| **1. More data** | The internet, mobile phones, and digitalisation mean paper records (orders, health records) are now digital. The "amount of data" axis has marched steadily to the right. |
| **2. Models that scale** | Traditional algorithms could not take advantage of all this data. Large neural networks can, so a big network plus big data gives performance earlier methods could not reach (speech, images, language). |
| **3. Faster hardware** | **GPUs** (graphics processing units) were designed for computer graphics but turned out to be excellent for the heavy arithmetic in deep learning. |

### ➕ Additional note: reading the graph

- "Bigger network" means **more neurons** (and therefore more parameters).
- A bigger network only pays off when you have **enough data**. With little data (the far left of the plot), all the curves are close together. Neural networks are not automatically better on small datasets.

---

## 8. Common Mistakes and Misconceptions

| Misconception | Reality |
|---|---|
| "Neural networks work like the human brain." | They were *inspired* by the brain but are simplified maths. We barely understand the brain. |
| "Neural networks are a new invention." | The ideas date from the 1950s. What changed is data and compute. |
| "Deep learning and neural networks are different things." | Nearly the same. "Deep learning" is mostly a rebrand. |
| "A bigger neural network is always better." | Only when you have enough data (and compute) to train it. |
| "I must memorise dendrite, axon, etc." | Not needed for building artificial neural networks. |

---

## 9. Key Takeaways

- Neural networks started as an attempt to **mimic the brain**, but are now driven by **engineering**, not biology.
- An artificial neuron: **numbers in → computation → number out**.
- A neural network is many neurons working together, with outputs of some neurons feeding the inputs of others.
- Traditional algorithms **plateau** as data grows. **Large neural networks keep improving.**
- The boom came from **big data + large neural networks + GPUs**.

## 10. Summary and Revision Notes

1. Neural networks → began in the 1950s, were popular in the 1980s–90s (digit recognition), and boomed after ~2005 as "deep learning".
2. Biological neuron: dendrites (inputs) → cell body (compute) → axon (output).
3. Artificial neuron: a simplified circle that takes numbers and outputs a number.
4. The brain analogy is loose. Don't rely on it.
5. Performance vs data: traditional AI plateaus, and bigger networks keep scaling.
6. GPUs made training large networks practical.

## 11. Key Terminology

| Term | Definition |
|---|---|
| **Artificial neural network** | A model made of many simple connected units (neurons) that learns from data. |
| **Deep learning** | Modern name for (large) neural networks. |
| **Neuron** | A unit that takes numbers in, computes, and outputs a number. |
| **Dendrite** | The input wire of a biological neuron. |
| **Axon** | The output wire of a biological neuron. |
| **Synapse** | The junction where one neuron passes a signal to the next. |
| **Layer** | A group of neurons that process the same inputs together. |
| **Big data** | Very large datasets that make large models worthwhile. |
| **GPU** | Graphics Processing Unit, hardware well suited to the parallel maths of deep learning. |
| **ImageNet moment (2012)** | The breakthrough when deep learning dramatically improved image recognition. |

## 12. Practice Questions

1. What was the original motivation for neural networks?
2. Name the biological counterpart of a neuron's input wire and output wire.
3. In one sentence, what does an artificial neuron do?
4. Why should we not take the brain analogy too seriously?
5. Why did logistic and linear regression stop improving as data grew, while large neural networks did not?
6. List the three factors that made deep learning take off.
7. *(Challenge)* A neuron has $w = 1.2$, $b = -1$, input $x = 3$, and sigmoid activation. Compute its output. *(Answer: $z = 2.6$, $a \approx 0.93$)*

---

**Next:** how a neural network actually works, layer by layer.
