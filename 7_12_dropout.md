
# ⭐ Weight Scaling Inference Rule in Dropout

When using dropout during training, each hidden unit is randomly **dropped (set to zero)** with probability $p$.
 But at **test time**, we want to use *all* units (no dropout) and approximate the **average prediction** of the huge ensemble of thinned networks.

The **weight scaling inference rule** is a simple method to do this.

### **Rule:**

At **test time**, multiply each weight (or equivalently, each activation) by $1 - p$.

### Said differently:

- **Training:** randomly zero out activations with probability $p$.
- **Test:** use the full network but **scale activations by the keep probability $q = 1 - p$**.

In most deep learning frameworks, this scaling is applied to the **activations** of the layer:

$$h_{\text{test}} = q \, h_{\text{train}}$$

---

## ⭐ Why Does This Work?

### **1. It preserves the expected activation.**

During training, with dropout:

$$h_{\text{train}} = \begin{cases} h & \text{with probability } q \\ 0 & \text{with probability } p \end{cases}$$

So the **expected activation** during training is:

$$\mathbb{E}[h_{\text{train}}] = qh.$$

At test time, if we do **not** scale, we would instead get:

$$h_{\text{test}} = h,$$

Which is bigger by a factor of $\frac{1}{q}$.

To match the expected (average) behavior of training-time submodels, we simply scale:

$$h_{\text{test}} = q h.$$

This makes the test-time activations match the mean of the stochastic training-time activations.

---

## ⭐ Why Is It Necessary?

### **Reason 1: To approximate ensemble averaging**

Dropout training is equivalent to training many “thinned” subnetworks (bagging-like).
 At test time, we want an approximation to the average prediction of **all** these subnetworks.

But the actual ensemble contains **2ⁿ** possible subnetworks—completely intractable.

**Scaling the weights/activations by $q$** is a cheap analytic approximation to that ensemble average.

---

### **Reason 2: To avoid exploding activations**

If we did not scale, then after removing dropout at test time:

- All units are active instead of a random subset.
- Effective “capacity” and activation magnitudes would suddenly jump.

This causes:

- much larger activations,
- inconsistent behavior between train/test,
- catastrophic degradation in accuracy.

The weight-scaling rule ensures **test-time activations remain in the same range** as training-time expected activations.

---

# Dropout as an Ensemble

**Dropout does not literally train many separate subnetworks.
 It trains one set of shared weights that must perform well under many *subnetwork configurations*.**

This causes the final network to implicitly represent (approximate) the **average prediction** of this enormous ensemble.

---

## ⭐ Why Dropout Corresponds to an Ensemble

During training:

- Each forward pass samples a **binary mask**.
- That mask defines a specific **subnetwork** (a thinned version of the full network).
- On the next minibatch, another mask is sampled → a *different* subnetwork.
- But **all subnetworks share the same weights**.

Over training:

- Every weight participates in many different subnetworks.
- Gradient updates push weights toward values that perform well across *many* masks.

This forces the final parameter set to approximate the solution that performs well for the **ensemble average** of all masks.

---

## ⭐ Why This Counts as Ensemble Learning

### **Analogy to Bagging (but with parameter sharing)**

Standard bagging:

- train many different models,
- average their predictions.

Dropout:

- implicitly trains **exponentially many models** (each mask = one model),
- but they **share parameters**, so training is efficient.

The final deterministic network with weight-scaling is an approximation of:

$$\mathbb{E}_{m}[p(y | x, m, W)]$$

where:

- $m$ = dropout mask
- $W$ = shared weights

This expected prediction is exactly the definition of a *bagged ensemble*.

---

## ⭐ Why "Updating Subnetworks" Doesn’t Destroy the Ensemble Interpretation

### You’re thinking:

> We apply a mask, update some weights, then apply a different mask and update different weights. How can these be separate subnetworks?

### The correct interpretation:

- Each pass trains **one member of the ensemble** (one mask).
- On the next pass, you train a **different member** of the ensemble.
- Because all members share weights, updates for one member affect them all.
- With enough mask samples, every weight experiences training in *many* contexts.

Thus dropout performs **stochastic optimization of the ensemble’s expected loss**:

$$\min_W \mathbb{E}_{m} \big[ L(f(x; W, m), y) \big]$$

That is exactly ensemble training:

- You minimize the loss of the *average ensemble model*,
- even though you never instantiate each submodel separately.

---

## ⭐ Summary

- Each mask = one sampled subnetwork.
- Dropout training repeatedly samples **different subnetworks**, but all share the same weights.
- SGD updates compute an *unbiased estimate* of the gradient of the ensemble loss.
- Final weights approximate the **ensemble average** behavior.
- At test time, weight scaling approximates the ensemble’s output.

Thus dropout implements **implicit bagging with parameter sharing**, even though you only store one set of weights.
