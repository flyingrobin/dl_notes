- [**Summary of SGD, Learning Rate Schedules, and Minibatch Training on GPUs**](#summary-of-sgd-learning-rate-schedules-and-minibatch-training-on-gpus)
  - [**1. Quick Summary of SGD**](#1-quick-summary-of-sgd)
  - [**2. Practical Advice for Learning Rates (from the textbook)**](#2-practical-advice-for-learning-rates-from-the-textbook)
  - [**3. How Minibatch SGD Works on Multiple GPUs**](#3-how-minibatch-sgd-works-on-multiple-gpus)
  - [**4. Practical Considerations for Minibatch Size**](#4-practical-considerations-for-minibatch-size)
    - [**Hardware Efficiency**](#hardware-efficiency)
    - [**Generalization vs. Optimization Stability**](#generalization-vs-optimization-stability)
    - [**Practical Sweet Spot**](#practical-sweet-spot)
    - [**Minimum Useful Batch Size**](#minimum-useful-batch-size)
  - [📌 **Overall Takeaways**](#-overall-takeaways)
- [Special Note: Parrallization in SGD with minibatch](#special-note-parrallization-in-sgd-with-minibatch)
  - [✅ **Multi-GPU SGD = Data Parallel Training**](#-multi-gpu-sgd--data-parallel-training)
  - [✔️ Step-by-step: what happens in one iteration](#️-step-by-step-what-happens-in-one-iteration)
    - [**1. Each GPU gets a different minibatch**](#1-each-gpu-gets-a-different-minibatch)
    - [**2. Each GPU computes gradients independently**](#2-each-gpu-computes-gradients-independently)
    - [**3. All GPUs synchronize gradients (all-reduce)**](#3-all-gpus-synchronize-gradients-all-reduce)
    - [**4. Each GPU updates its own local model**](#4-each-gpu-updates-its-own-local-model)
  - [🔥 **Why does this work?**](#-why-does-this-work)
  - [At each training step:](#at-each-training-step)
    - [**1. Each GPU processes *its own* minibatch**](#1-each-gpu-processes-its-own-minibatch)
    - [**2. GPUs synchronize gradients (AllReduce)**](#2-gpus-synchronize-gradients-allreduce)
    - [**3. Each GPU updates its parameters using the same global gradient**](#3-each-gpu-updates-its-parameters-using-the-same-global-gradient)
    - [**4. The updated parameters are implicitly “broadcast”**](#4-the-updated-parameters-are-implicitly-broadcast)
  - [🔍 **Key Insight**](#-key-insight)
  - [🚫 What *doesn't* happen](#-what-doesnt-happen)

# **Summary of SGD, Learning Rate Schedules, and Minibatch Training on GPUs**

## **1. Quick Summary of SGD**

- **Stochastic Gradient Descent (SGD)** optimizes a model by updating parameters using gradients computed on **random minibatches** rather than the full dataset.
- Each minibatch gradient is an **unbiased estimate** of the true gradient.
- This makes every update **O(batch_size)** rather than **O(dataset_size)**, so computation per update stays constant even for extremely large datasets.
- Because SGD uses noisy gradients, it can often **converge before seeing the entire dataset**, especially when the dataset is very large.

---

## **2. Practical Advice for Learning Rates (from the textbook)**

- The **learning rate ε** is crucial and must **decrease over time**.
- A common schedule is **linear decay** from ε₀ to ε_τ over the first τ iterations:   ε_k = (1 − α) ε₀ + α ε_τ, where α = k / τ
  - ε_k = (1 − α) ε₀ + α ε_τ, where α = k / τ
- Typical choices:   τ ≈ number of iterations for a few hundred passes over the data   ε_τ ≈ **1% of ε₀**
  - τ ≈ number of iterations for a few hundred passes over the data
  - ε_τ ≈ **1% of ε₀**
- How to choose ε₀:   Too large → violent oscillations in the cost   Too small → slow progress or getting stuck   Best ε₀ often **looks slightly too large** in the first ~100 iterations but leads to faster and better final convergence.   Gentle oscillations are acceptable, especially with noisy objectives (e.g., dropout).
  - Too large → violent oscillations in the cost
  - Too small → slow progress or getting stuck
  - Best ε₀ often **looks slightly too large** in the first ~100 iterations but leads to faster and better final convergence.
  - Gentle oscillations are acceptable, especially with noisy objectives (e.g., dropout).
- Learning rate tuning is more **art than science**—monitor learning curves.

---

## **3. How Minibatch SGD Works on Multiple GPUs**

**Synchronous data-parallel SGD** is the standard method:

1. **Each GPU** holds a **full copy of the model**.
2. Each GPU receives **its own minibatch**.
3. GPUs compute gradients independently (**forward + backward**).
4. Gradients are **averaged across GPUs** using **AllReduce**:   g_avg = (g₁ + g₂ + … + g_N) / N
  - g_avg = (g₁ + g₂ + … + g_N) / N
5. Every GPU applies the **same update**:   θ ← θ − η g_avg
 → All model replicas stay identical.
  - θ ← θ − η g_avg
 → All model replicas stay identical.

This is mathematically equivalent to running SGD with a **global batch size = local_batch × #GPUs**.

---

## **4. Practical Considerations for Minibatch Size**

### **Hardware Efficiency**

- Compute kernels (GEMM, convolution) need enough parallel work.
- Very small batches (e.g., 1–8) **do not speed up training** because overhead dominates.
- GPUs run fastest with **power-of-2 batch sizes** (16, 32, 64, 128, 256) due to:   warp alignment   memory tiling   coalesced reads   special fast paths
  - warp alignment
  - memory tiling
  - coalesced reads
  - special fast paths

### **Generalization vs. Optimization Stability**

- In theory: smaller batches → more gradient noise → better generalization.
- In practice:   Batch size = 1 is **too slow**, too noisy, and breaks BatchNorm.   Modern deep networks benefit more from stable gradients than extreme noise.
  - Batch size = 1 is **too slow**, too noisy, and breaks BatchNorm.
  - Modern deep networks benefit more from stable gradients than extreme noise.

### **Practical Sweet Spot**

- Typically **16–256** depending on:   GPU memory   architecture   optimizer   presence of BatchNorm
  - GPU memory
  - architecture
  - optimizer
  - presence of BatchNorm
- Very large batches (≥4k) require special optimizers (LARS, LAMB).

### **Minimum Useful Batch Size**

- Below some threshold (often 16), reducing batch size **does not reduce step time**, because:   GPU/CPU parallelism is underutilized   kernel launch overhead dominates
  - GPU/CPU parallelism is underutilized
  - kernel launch overhead dominates

Thus tiny batches provide **no speed benefit** while harming convergence.

---

## 📌 **Overall Takeaways**

- SGD provides **scalable**, **efficient**, **noise-regularized** optimization.
- Learning rate tuning is crucial; start somewhat aggressively and decay.
- On GPUs, minibatches must be large enough to utilize parallel hardware.
- Multi-GPU training works by **averaging gradients**, not by sequentially applying per-GPU updates.
- For very large datasets, SGD can converge **before the entire dataset is seen**, because minibatch gradients approximate the full gradient well.


# Special Note: Parrallization in SGD with minibatch

## ✅ **Multi-GPU SGD = Data Parallel Training**

Each GPU holds:

- A **full copy of the model parameters**
- A **different minibatch of data**

At every training step, all GPUs do **forward + backward** in parallel.

Then they must **combine their gradients** to apply *one synchronized update*.

---

## ✔️ Step-by-step: what happens in one iteration

Assume you have **N GPUs**.

### **1. Each GPU gets a different minibatch**

GPU 0 → batch B₀
 GPU 1 → batch B₁
 …
 GPU N-1 → batch Bₙ₋₁

### **2. Each GPU computes gradients independently**

Each GPU runs:

```
forward()
backward()

```

This produces local gradients:

GPU 0 → g₀
 GPU 1 → g₁
 …
 GPU N-1 → gₙ₋₁

### **3. All GPUs synchronize gradients (all-reduce)**

This is the core step.

Using **NCCL AllReduce**, **MPI AllReduce**, or PyTorch Distributed**, all GPUs perform:

```
ḡ = (g₀ + g₁ + ... + gₙ₋₁) / N
```

This is done in *one communication primitive* using a ring-based algorithm.

After all-reduce:

- Every GPU now has the **same averaged gradient ḡ**.

### **4. Each GPU updates its own local model**

Each GPU does:

```
θ := θ − η * ḡ
```

Because they use the same gradient and start identical, all GPUs stay **perfectly in sync**.

---

## 🔥 **Why does this work?**

Because **averaging gradients from N independent minibatches** is exactly the same as computing the gradient on a **single larger batch of size = N × (local batch)**.

This is synchronous data-parallel SGD.

---
## At each training step:

### **1. Each GPU processes *its own* minibatch**

Each GPU has a full copy of the model and computes:

- forward on its minibatch
- backward on its minibatch
- produces local gradient [[MI::g_i]]

### **2. GPUs synchronize gradients (AllReduce)**

All GPUs share their gradients and compute:

$$\bar{g} = \frac{1}{N} \sum_{i=1}^{N} g_i$$

This averaged gradient represents the gradient of a **larger synthetic batch** of size:

$$\text{global batch} = (\text{local batch}) \times N$$

### **3. Each GPU updates its parameters using the same global gradient**

Each GPU applies:

$$\theta \leftarrow \theta - \eta \cdot \bar{g}$$

Because all GPUs:

- start with the same parameters
- use the same averaged gradient
- apply the same update

➡️ all GPUs stay **identical**.

### **4. The updated parameters are implicitly “broadcast”**

In practice, because every GPU updates itself identically, no explicit “broadcast” is needed — they simply remain synced.

Then the next iteration begins.

---

## 🔍 **Key Insight**

You do **NOT** update parameters using a single GPU’s minibatch.
 You update them using the **combined gradient** of *all GPUs*.

This is why:

- 8 GPUs each with batch size 32 = equivalent to a single GPU with batch size **256**
- Training dynamics match large-batch SGD
- Convergence is stable and predictable

---

## 🚫 What *doesn't* happen

You do **not**:

- update on GPU 0
- then send weights to others
- then let GPU 1 update
- etc.

That would cause desynchronization and poor convergence.
