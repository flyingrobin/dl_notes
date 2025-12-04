# 🌱 How Batch Normalization Works (Deep Networks Edition)

Imagine each layer in your deep net is a musician in a very large orchestra. Without coordination, each musician may gradually drift—too loud, too soft, too bright, too muted. BatchNorm acts like an on-the-fly sound engineer.

## **1. Compute statistics over the minibatch**

For each feature (each channel/unit) at some layer, you have activations

$$H_{i,:} \in \mathbb{R}^d$$

for samples $i = 1..m$.

BatchNorm computes:

- **Mean**: $\mu = \frac{1}{m} \sum_i H_{i,:}$
- **Variance**: $\sigma^2 = \frac{1}{m} \sum_i (H_{i,:} - \mu)^2$

## **2. Normalize the activations**

$$\hat{H}_{i,:} = \frac{H_{i,:} - \mu}{\sqrt{\sigma^2 + \delta}}$$

Now every feature has mean 0 and variance 1 over the minibatch, like tuning everyone to the same reference pitch.

## **3. Learnable re-scaling and shifting**

BatchNorm doesn’t *force* the standardized representation—it merely uses it as a stable origin. It then gives the model learnable parameters:

- scale $\gamma$
- shift $\beta$

so the final output is:

$$Y_{i,:} = \gamma \hat{H}_{i,:} + \beta.$$

These ensure BatchNorm doesn’t restrict the model’s expressive power.

## **4. At test time**

We can’t rely on minibatch statistics (there might be just one sample), so we use **running estimates** accumulated during training.

## 5. Why this is a major innovation
We don’t treat normalization as an external housekeeping step.
 We treat mean and variance as functions of the layer's own outputs, with gradients flowing through them.

This means:

 ✨ **The network *knows* that normalization will undo extreme scaling or shifting.**

If some weight update tries to make activations:

- bigger (increase σ)
- more biased (increase µ)

BatchNorm simply re-centers and re-scales them back to zero-mean, unit-variance.

The gradient sees this and says:

> “No point pumping energy into shifting mean or variance—BatchNorm resets that anyway.”

So the optimizer *stops proposing* such unproductive moves.

This is the heart of the innovation.

---

# 🧩 Deep dive on BatchNor, operations
## 🧩 1. What H is in BatchNorm

For a layer with:

- minibatch size = m
- number of neurons = d

We form the activation matrix:

$$H \in \mathbb{R}^{m \times d}$$

Each row is one sample.
 Each column is one neuron’s activations across the batch.

So indexing:

- $i = 1..m$: sample index
- $j = 1..d$: neuron index

$$H = \begin{bmatrix} H_{1,1} & H_{1,2} & \cdots & H_{1,d} \\ H_{2,1} & H_{2,2} & \cdots & H_{2,d} \\ \vdots & \vdots & & \vdots \\ H_{m,1} & H_{m,2} & \cdots & H_{m,d} \\ \end{bmatrix}$$

---

## 🧠 2. BatchNorm normalizes **each neuron independently**

For neuron j, BatchNorm computes:

$$\mu_j = \frac{1}{m} \sum_{i=1}^m H_{i,j}$$

$$\sigma_j^2 = \frac{1}{m}\sum_{i=1}^m (H_{i,j} - \mu_j)^2$$

These use **rows** of the matrix—across samples—NOT across neurons.

The normalization for each neuron j is:

$$\hat{H}_{i,j} = \frac{H_{i,j} - \mu_j}{\sigma_j}$$

This is done **for each j separately**.

---

## 🌿 3. What BatchNorm *does NOT* do

BatchNorm **does NOT** compute mean across neurons.
 It does NOT treat all nodes in a layer as a single pool.
 It does NOT compute mean of “the whole layer activation.“

If that were the case, every node would get identical mean/variance statistics — which would destroy expressive power.

---

## 🧠 4. BatchNorm operates on each layer independenly, but it can be misleading:

What “operate on each layer” means is:

> BatchNorm is applied *after each affine transformation in each layer*.

It does **not** mean "normalize across the entire layer."

It means:

- each layer has its **own** BatchNorm module
- that module normalizes **each neuron independently**
- using minibatch statistics
- but does not mix statistics across neurons

Think of it as a row-wise operation but applied column-by-column.

---

# Modifications on the BarchNorm operation

## 🌿 1. Remove the Bias Term b

This is another subtle but elegant fact.

### Before BN:

$$Z = XW + b$$

### After BN:

$$\hat{Z} = \frac{Z - \mu}{\sigma}$$

then

$$Y = \gamma \hat{Z} + \beta$$

Now observe:

$$Z = XW + b \qquad \Rightarrow \qquad \hat{Z} = \frac{(XW + b) - \mu}{\sigma}$$

But the subtraction of µ **completely cancels out** the bias b.

So b becomes pointless.

More directly:

- β *already* plays the role of the bias.
- The layer’s own bias is redundant.

Thus deep learning libraries often remove b for BN layers.

---

## 🌿 2. Rescale the output to maintain the expressive power of the netowrk

### **Old parameterization**

The mean of $H$ depended on:

$$H = W x + b$$

Thus:

- the mean depended on **weights of all units in the previous layer**
- gradients had to backprop through every lower layer to control the mean
 → slow
 → unstable
 → high variance

### **New parameterization (with BN)**

The mean of the final output is:

$$\text{mean}(\gamma H' + \beta) = \beta$$

This is *entirely controlled* by a **single scalar parameter** β per feature.

This reparametrization gives gradient descent:

- a simpler landscape
- more direct control
- easier optimization
- no wasted effort adjusting W just to shift means or variances

**We haven’t changed what the network *can* represent.
 We’ve changed how easy it is to learn it.**

This is the profound “expressive power vs. optimization geometry” distinction in BatchNorm.

## Special note on β

### 🌿 After BatchNorm, the mean of each node is controlled by its own β

For a given layer with $d_{\text{out}}$ neurons:

- BatchNorm computes a normalized activation $H'_{:,j}$ for each neuron $j$: $H'_{ij} = \frac{H_{ij} - \mu_j}{\sigma_j}$
- Then applies learnable parameters: $Y_{ij} = \gamma_j H'_{ij} + \beta_j$

Here:

- $\beta_j \in \mathbb{R}$ is unique **per neuron**
- $\gamma_j \in \mathbb{R}$ is also unique **per neuron**

Thus the output mean of neuron $j$ is:

$$\mathbb{E}[Y_{:,j}] = \beta_j$$

Each neuron has its **own learned mean**.

No two neurons must share β unless the model designer forces it (which is not typical).

---

# BatchNorm vs LayerNorm

Here’s the clean, sharp distinction:

-  🌿 **BatchNorm normalizes across samples (the batch).**
- 🌿 **LayerNorm normalizes across features (the neurons).**

Let’s make this totally unambiguous with shapes, pictures, and math.

---

## 🧩 1. Recall BatchNorm axes

Given activations

$$H \in \mathbb{R}^{m \times d}$$

with
 • $i = 1..m$ (samples)
 • $j = 1..d$ (neurons/features)

BatchNorm computes:

- mean across **i** (samples)
- var across **i**

for each feature j.

$$\mu_j^{BN} = \frac{1}{m}\sum_i H_{i,j}$$

Normalization:

$$\hat{H}_{i,j} = \frac{H_{i,j} - \mu_j}{\sigma_j}$$

**BN: normalize each column separately.**
 (feature-wise normalization)

---

## 🌿 2. LayerNorm axes

LayerNorm works on *each sample individually*.

Given the same H:

$$H \in \mathbb{R}^{m \times d}$$

For each sample i, LN computes:

- mean across **j** (neurons)
- variance across **j**

$$\mu_i^{LN} = \frac{1}{d}\sum_j H_{i,j}$$

$$\sigma_i^{LN} = \sqrt{\frac{1}{d}\sum_j (H_{i,j}-\mu_i)^2}$$

Normalize:

$$\hat{H}_{i,j} = \frac{H_{i,j} - \mu_i}{\sigma_i}$$

**LN: normalize each row separately.**
 (sample-wise normalization)

So yes — LayerNorm normalizes **across neurons/features**.

Exactly the axis you originally imagined.

---

## 🌱 3. Clean mental picture

### BatchNorm = normalize *down columns*

Each neuron gets its own mean/variance across the batch.

```
sample1   →  ●  ●  ●  ●
sample2   →  ●  ●  ●  ●
sample3   →  ●  ●  ●  ●
            |  |  |  |
           μ1 μ2 μ3 μ4   (column means)

```

### LayerNorm = normalize *across rows*

Each sample gets its own mean/variance across neurons.

```
sample1   →  ●  ●  ●  ●  → mean over this row
sample2   →  ●  ●  ●  ●  → mean over this row
sample3   →  ●  ●  ●  ●  → mean over this row

```

You can almost feel the axes being swapped.

![](https://miro.medium.com/v2/resize:fit:1400/format:webp/0*K45DoPRbhC5-dqq1 "Visual comparison of BatchNorm and LayerNorm")

---

## 🌿 4. Why Transformers use LayerNorm

### 🌪️ Reason 1 — Variable Sequence Length Breaks BN

In transformers:

- each input example is a **sequence** (length varies)
- attention layers operate token-by-token

BatchNorm would need to compute statistics:

- per token?
- across tokens?
- across batches?

Each choice is problematic.

Example:

If you normalize across the batch dimension for each token position, then:

- tokens in the same position (e.g., all “CLS” positions) get Gaussianized together
- tokens in other positions (mid-sentence words) have different distributions
- random padding tokens distort the statistics

This leads to inconsistent or meaningless normalization.

LayerNorm avoids this by normalizing **within each token**, across its hidden features.

---

### 🌪️ Reason 2 — Self-Attention Is Extremely Sensitive to Inconsistent Scaling

In attention:

$$\text{softmax}(QK^\top/\sqrt{d})$$

The scale of **Q and K** matters enormously.
 BatchNorm would inject minibatch-dependent fluctuations into Q and K, causing:

- unstable attention weights
- large variance in gradients
- catastrophic divergence in training (observed empirically)

LayerNorm normalizes *within each token*, keeping Q/K magnitudes consistent and stable.

---

### 🌪️ Reason 3 — BatchNorm Depends on Batch Size (Transformers Often Use Small Effective Batches)

BN works best when batch size ≳ 32–128.

But in transformers:

- batches often contain many tokens per sequence
- effective batch size is smaller
- distributed training splits batches across devices
- microbatching reduces per-device batch further

This causes:

- noisy BN statistics
- instability
- significant performance degradation

LayerNorm has **no dependence on batch size**.

---

### 🌪️ Reason 4 — Transformers Often Require Autoregressive Inference (BatchNorm Fails Here)

In generation tasks (GPT, LLMs):

- at inference we feed **one token at a time**
- BatchNorm would need:   minibatch statistics **from a single token**   OR running averages collected during training
  - minibatch statistics **from a single token**
  - OR running averages collected during training

Both are disastrous:

- single-token BN → meaningless variance estimate
- running-average BN → mismatched statistics → degraded generation
- autoregressive decoding would introduce stateful inconsistency

LayerNorm works perfectly with a single token.

---

### 🌪️ Reason 5 — LayerNorm Is Position-Invariant, Which Suits Sequence Models

BN imposes normalization *across examples*, but Transformers need invariances:

- token order matters
- per-token statistics vary
- each position should be normalized independently

LN normalizes:

$$h_i' = \frac{h_i - \mu_i}{\sigma_i}$$

Where μ and σ are computed over the *hidden dimension* of a single token.

This keeps each token’s representation tidy and interpretable.

---
### In summary
Transformers need normalization that is:

- independent of minibatch size
- independent of sequence length
- stable under autoregressive single-sample inference
- appropriate for variable token statistics

LayerNorm checks all boxes.
 BatchNorm checks none.

| Property                             | BatchNorm      | LayerNorm          |
| ------------------------------------ | -------------- | ------------------ |
| Uses statistics from                 | minibatch      | each token (local) |
| Works with variable sequence lengths | ❌ No           | ✅ Yes              |
| Works with small batch sizes         | ❌ No           | ✅ Yes              |
| Works with autoregressive inference  | ❌ No           | ✅ Yes              |
| Stable for Q/K in attention          | ❌ No           | ✅ Excellent        |
| Popular in Transformers              | ❌ Almost never | ✅ Standard         |
