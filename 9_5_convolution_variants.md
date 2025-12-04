# Variations in convolution
<table class="full-width-table">

| Variant                     | Core Implementation Concept                                                           | Parameter Sharing                                                | Memory Efficiency                                                                | Computational Cost                                         | When Useful                                                                                       | Popularity in Modern Practice      |
| --------------------------- | ------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ---------------------------------- |
| **Traditional Convolution** | Apply *one kernel set everywhere* across spatial positions                            | **Full sharing** across all spatial locations                    | **Very high efficiency** (same weights reused everywhere)                        | **Low** (best FLOPs/param ratio)                           | Translation equivariance; general vision tasks                                                    | ⭐⭐⭐⭐⭐ **Dominant / Standard**      |
| **Locally Connected Layer** | Each spatial position has its *own* kernel; same connectivity as conv but no sharing  | **No sharing** across locations (each location = unique weights) | **Very low efficiency** (parameters scale with spatial size)                     | **High** (much more multiplications & memory movement)     | When position-specific features matter; rare niches (fixed anatomy regions, small patches)        | ⭐☆☆☆☆ **Rare / Mostly obsolete**   |
| **Tiled Convolution**       | Use *t different kernels* and cycle them across spatial positions (e.g., mod pattern) | **Partial sharing**: sharing only within periodic tile regions   | **Medium–low** (t× parameters of standard conv; far less than locally connected) | **Medium–high** (depends on t)                             | Modeling local variability while controlling params (historical idea pre-2012)                    | ⭐☆☆☆☆ **Essentially unused today** |
| **Grouped Convolution**     | Split input channels into groups; each group convolved independently                  | **Sharing within each group**, but **no cross-group mixing**     | **High efficiency** (reduces parameters by factor = groups)                      | **Low** (more efficient than full conv for large channels) | Efficient architectures (ResNeXt, MobileNet’s depthwise conv = extreme case with groups=channels) | ⭐⭐⭐⭐☆ **Very common**              |

</table>

## Key Takeaways (super condensed)

- Traditional conv → best general-purpose, translation-equivariant, most efficient → remains dominant.

- Locally connected → too many parameters → almost never used today.

- Tiled conv → historical idea → replaced by better methods like group/sep conv.

- Grouped conv → very common in modern architectures for scaling width efficiently.

---

# ⭐ Which convolution variants are most frequently used today?

## ✅ **Most common: Standard convolution**

This includes:

- **Regular Conv2D / Conv1D / Conv3D**
- **Stride > 1 conv** (for downsampling)
- **Padding="same"** conv
- **Depthwise separable conv** (pointwise + depthwise)
- **Grouped convolution** (MobileNet, ResNeXt, EfficientNet)

These dominate modern practice in CV and are used also in audio, time-series, and even some NLP models.

---

## ⭐ 2. Less common but still used: Transposed convolution (ConvTranspose)

Used in:

- **Generative models (GANs)**   for upsampling / decoder
  - for upsampling / decoder
- **Autoencoders**
- **Segmentation models (UNet)**
- **Super-resolution**

Pros: learnable upsampling
 Cons: can create checkerboard artifacts; many use **upsample + conv** instead.

---

## ⭐ 3. Rarely used today: Locally connected layers

Locally connected layers **do not share weights**, so they:

- Have **very many parameters**
- Lose translation invariance (usually undesirable)
- Require fixed input sizes

Modern CNNs almost **never** use them except:

- Small niche tasks where global translation invariance is wrong
 e.g., recognizing features in **specific spatial zones** (medical imaging with fixed organ positions)

But even there, positional encodings or attention models usually outperform them.

---

## ⭐ 4. Tiled convolution = almost extinct

Tiled convolution (periodically repeating kernels) was proposed ~2010 before the deep learning explosion.
 But today it is almost **never used** because:

- It increases complexity
- It gives only marginal benefit
- Better alternatives exist (group conv, depthwise conv, attention)

---

## ⭐ 5. Summary: Popularity ranking today

| Variant                      | Popularity | Where Used                              |
| ---------------------------- | ---------- | --------------------------------------- |
| **Standard conv (1D/2D/3D)** | ★★★★★      | CV, audio, genomics, time series        |
| **Strided conv**             | ★★★★★      | Downsampling, almost everywhere         |
| **Depthwise separable conv** | ★★★★☆      | Mobile models (MobileNet, EfficientNet) |
| **Grouped conv**             | ★★★★☆      | ResNeXt, some efficient architectures   |
| **ConvTranspose**            | ★★★☆☆      | Generative models, autoencoders         |
| **Locally connected**        | ★☆☆☆☆      | Rare niche use                          |
| **Tiled convolution**        | ★☆☆☆☆      | Basically historical                    |

---

# ⭐ Outside image processing: What is used?

Convolution is used across many fields—often **1D**, not 2D.

---

## **A. NLP (before Transformers dominated)**

Convolutions were used in:

- **Text classification (Kim CNN)**
- **Byte-level models (Char-CNN)**
- **WaveNet-style autoregressive models**

But after Transformers took over:

- CNN use in NLP is now **minimal**
- Only used in specialized models (e.g., ByteCNN, fast text classification)

**Most common: 1D convolutions with stride or dilation.**

---

## **B. Audio and speech**

Widely used:

- **Conv1D**
- **Dilated convolution** (WaveNet, wav2vec)
- **Depthwise conv for temporal modeling**
- **ConvTranspose1D** for synthesis

Because convolution handles:

- Long sequences
- Multi-channel temporal signals
- Local patterns

---

## **C. Genomics and proteomics (your area!)**

Convolutions are very important:

### DNA sequence models

- **1D Conv1D** for motif detection (like scanning for TF-binding sites)
- Dilated Conv1D for long-range dependencies (e.g., Basenji, Enformer)

### Single-cell data?

- Far less common
- Graph convolutions are more common than spatial convolutions

### Protein models

- Earlier models (before Transformers) used Conv1D
- Now mostly replaced by attention (ESM, EvoFormer)

---

## **D. Recommender systems / tabular**

Convolution is used in:

- Session-based recommender models
- Temporal user behavior modeling
- Feature interaction networks (1D conv over embedding sequences)

But MLPs and Transformers dominate now.

---

## **E. Medical imaging**

Still heavily convolution-based:

- Radiology (CT, MRI)
- Pathology (WSI with patch-based ConvNets)
- Ultrasound

ConvNet backbones: ResNet, EfficientNet, ConvNeXt.

---

# ⭐ 7. Most important modern trends

## ⚡ **Trend 1: Depthwise + pointwise conv dominate mobile/efficient networks**

Used in:

- **MobileNet V1–V3**
- **EfficientNet**
- **MixConv**
- **ConvNeXt**

Benefits:

- Drastically fewer parameters
- Better statistical efficiency
- Similar accuracy

---

## ⚡ **Trend 2: Grouped convolution is used for expanding model width cheaply**

ResNeXt uses grouped conv to increase capacity with limited computation.

---

## ⚡ **Trend 3: Attention replacing convolution**

Transformers + Rotary embeddings + FNet + ConvNeXt show:

- ConvNets remain competitive in vision
- But attention dominates most other domains (language, protein, multimodal)

---

# ⭐ Final Answer: Most common variants today

### **In practice, the only convolution variants widely used are:**

1. **Standard convolution**
2. **Strided convolution**
3. **Same-padding convolution**
4. **Group convolution**
5. **Depthwise-separable convolution**
6. **Transposed convolution** (for decoding)
7. **Dilated convolution** (in audio/genomics)

### **Rare:**

- Locally connected layers
- Tiled convolution
- Full convolution mode

### **Outside images:**

- **Conv1D and dilated Conv1D** dominate in audio, speech, genomics, recommender systems
- **Transformers** have replaced convs in NLP and protein modeling

---

# ⭐ What is Grouped Convolution?

Grouped convolution is a variant of convolution where **channels are split into independent groups**, and convolution is performed **separately inside each group**, without cross-group mixing.

---

## 1. **How Grouped Convolution Works**

### Example

Suppose:

- Input has **C_in = 64** channels
- Output wants **C_out = 128** channels
- Kernel size = 3×3
- Groups = **4**

### Step-by-step:

1. Split the input channels into 4 groups (each 16 channels):

```
Group 1: channels 0–15
Group 2: channels 16–31
Group 3: channels 32–47
Group 4: channels 48–63
```

2. Split output channels similarly (each group produces 32 output channels):

```
Output group 1 → 32 channels
Output group 2 → 32 channels
...
Output group 4 → 32 channels
```

3. Apply convolution **inside each group independently**:

```
Group 1 input → Conv → Group 1 output
Group 2 input → Conv → Group 2 output
Group 3 input → Conv → Group 3 output
Group 4 input → Conv → Group 4 output
```

4. Concatenate the resulting outputs along the channel dimension.

---

## 2. **Mathematically**

For groups = G:

- Input: $X \in \mathbb{R}^{B \times C_\text{in} \times H \times W}$ *(batch, channel, height, width)*
- Split into **G chunks**, each of size $C_\text{in}/G$

The kernel is also split:

- Each group has kernel tensor of shape
 $(C_\text{out}/G, \; C_\text{in}/G, \; kH, \; kW)$

Total parameters:

$$\text{Params} = \frac{C_\text{in} C_\text{out} k^2}{G}$$

So group conv **reduces parameters by a factor of G**.


    ⭐ Extreme Case: Depthwise Convolution

    If `groups = C_in`, each input channel is convolved independently.
    This is **depthwise convolution** (used in MobileNet & EfficientNet).

---

## 3. **Why Grouped Convolution Is Popular Now**

Grouped convolution has surged in popularity because modern models need **high capacity** but also **high efficiency** for mobile, real-time, or large-scale training.

Here’s **why grouped convolution is a great tradeoff**:

---

### (A) ✔ **Reduces parameters dramatically**

Instead of connecting every input channel to every output channel, groups shrink the kernel tensor.

Example:

- Regular conv: 64 → 128 channels, kernel 3×3
 Params = 64 * 128 * 3 * 3 = **73,728**
- Grouped conv with 4 groups:
 Params = 73,728 / 4 = **18,432**

Much cheaper but still expressive.

---

###  (B) ✔ **Reduces FLOPs → faster inference**

Fewer parameters → fewer multiplications → lower compute.
 Critical for:

- Mobile inference
- Edge devices
- Low-latency models
- Large models where linear scaling is expensive

---

### (C) ✔ **Increases model width without huge compute cost**

Research shows that **width** (number of channels) can help representational power.
 Grouped conv lets networks be **wider** but **not more expensive**.

This idea drives **ResNeXt**:

- A "cardinality" dimension (number of groups)
- Increasing cardinality improves accuracy more than depth or width alone

---

### (D) ✔ **Core building block in efficient architectures**

Modern networks use grouped convolution heavily:

#### **ResNeXt (Facebook AI)**

- Introduced "cardinality" = number of groups
- Achieved SOTA efficiency & accuracy

#### **MobileNet / EfficientNet**

- Depthwise convolution = grouped convolution with max grouping
- Massive reduction in compute
- Dominates mobile and embedded AI

#### **ConvNeXt**

- Uses depthwise conv as part of a modernized ResNet

---

### (E) ✔ **Works well with parallel hardware**

Grouped convolution maps naturally to:

- GPU thread blocks
- Tensor cores
- Multi-core CPU partitions

It tends to **parallelize better** than giant dense kernels.

---

### (F) ✔ **Empirically good inductive bias**

Grouped conv implicitly encourages:

- **Channel specialization**
- **Sparse channel interactions**
- More modular representations

This mirrors biological and signal-processing systems with modular pathways.

---

## 4. **Why Not Use Locally Connected or Tiled Convolution?**

VariantWhy not used now?Locally connectedWay too many parameters; lacks weight sharing; fragile trainingTiled convolutionComplicated; partial weight sharing is inferior to grouping; superseded by depthwise/group conv

Grouped conv gives **all the benefits of better efficiency** without these drawbacks.

---

## 5. **PyTorch Example (so you can see the mechanics)**

```python
# 64 input channels → 128 output channels, 4 groups
conv = nn.Conv2d(
    in_channels=64,
    out_channels=128,
    kernel_size=3,
    padding=1,
    groups=4
)

print(conv.weight.shape)
# torch.Size([128, 64/4, 3, 3])

```

PyTorch automatically handles splitting and stitching groups.

---

## ⭐ Final Summary

### ✔ How it works:

- Split channels into **G groups**
- Perform convolution within each group independently
- Concatenate outputs

### ✔ Why it’s popular:

- Huge reduction in parameters & FLOPs
- Allows very wide networks at low cost
- Forms the basis of efficient architectures (ResNeXt, MobileNet, ConvNeXt)
- Great hardware parallelization
- Strong empirical performance

### ✔ Where used:

- Vision (dominant in modern CNNs)
- Edge/mobile models
- Large-scale networks where efficiency matters

---