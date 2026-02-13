# Serpent-SSM Technical Documentation

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Mathematical Foundation](#mathematical-foundation)
3. [Implementation Details](#implementation-details)
4. [Usage Guide](#usage-guide)
5. [Performance Optimization](#performance-optimization)
6. [Research Background](#research-background)

## Architecture Overview

Serpent-SSM implements a selective state space model architecture that provides:

- **Linear Time Complexity**: O(L) scaling with sequence length
- **Constant Memory**: O(1) during inference (vs O(L²) for attention)
- **Content-Aware**: Selective mechanisms based on input

### High-Level Architecture

```
Input Sequence
     ↓
Embedding Layer
     ↓
┌─────────────────┐
│  Serpent Block  │ ← Repeated N times
└─────────────────┘
     ↓
  RMS Norm
     ↓
 LM Head
     ↓
 Logits
```

### Serpent Block Detail

```
Input (B, L, D)
     ↓
  RMSNorm
     ↓
 Linear Proj → [x, z] split
     ↓         ↓
  Conv1D     Gate
     ↓         ↓
   SiLU       ↓
     ↓         ↓
  SSM ←───────┘ (multiply)
     ↓
 Linear Proj
     ↓
Residual Add
     ↓
Output (B, L, D)
```

## Mathematical Foundation

### State Space Models

Traditional SSMs model sequences as continuous-time systems:

```
h'(t) = Ah(t) + Bx(t)
y(t) = Ch(t) + Dx(t)
```

Where:
- `h(t)`: Hidden state (N-dimensional)
- `x(t)`: Input signal
- `y(t)`: Output signal
- `A`: State transition matrix (N × N)
- `B`: Input matrix (N × 1)
- `C`: Output matrix (1 × N)
- `D`: Skip connection (scalar)

### Discretization

To work with discrete sequences, we discretize using step size Δ:

```
h_t = Ā h_{t-1} + B̄ x_t
y_t = C h_t

where:
Ā = exp(ΔA)
B̄ = (Ā - I)A⁻¹B ≈ ΔB  (for small Δ)
```

### Selective Mechanism

The key innovation is making parameters **input-dependent**:

```python
Δ_t = softplus(Linear_Δ(x_t))  # Step size
B_t = Linear_B(x_t)             # Input projection  
C_t = Linear_C(x_t)             # Output projection

# A is still fixed (learned), but Δ makes it selective
Ā_t = exp(Δ_t ⊙ A)
```

This allows the model to:
- Focus on relevant parts of input
- Filter irrelevant information
- Adapt processing per timestep

### Parallel Scan

The recurrence can be parallelized using associative scan:

```
h_0 = 0
h_1 = Ā_1 h_0 + B̄_1 x_1 = B̄_1 x_1
h_2 = Ā_2 h_1 + B̄_2 x_2 = Ā_2 B̄_1 x_1 + B̄_2 x_2
h_3 = Ā_3 h_2 + B̄_3 x_3 = Ā_3 Ā_2 B̄_1 x_1 + Ā_3 B̄_2 x_2 + B̄_3 x_3
```

This can be computed in O(log L) parallel steps using associative operations.

## Implementation Details

### Key Components

#### 1. SerpentBlock

```python
class SerpentBlock(nn.Module):
    def __init__(
        self,
        d_model: int,      # Model dimension
        d_state: int = 16, # SSM state size
        d_conv: int = 4,   # Convolution kernel
        expand: int = 2,   # Expansion factor
    ):
```

**Parameters:**
- `d_model`: Primary working dimension (e.g., 768)
- `d_state`: Size of SSM hidden state (typically 16)
- `d_conv`: Causal convolution kernel size
- `expand`: Inner dimension = expand × d_model

**Flow:**
1. Project input to 2 × d_inner (for x and gate z)
2. Apply causal 1D convolution to x
3. Compute selective SSM
4. Gate with z using SiLU
5. Project back to d_model

#### 2. Selective Parameters

```python
# Compute Δ, B, C from input
x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*d_state)
delta, B, C = torch.split(x_dbl, [...], dim=-1)

# Project delta to d_inner
delta = F.softplus(self.dt_proj(delta))
```

**Why softplus?** Ensures Δ > 0 for stable discretization.

#### 3. A Matrix Initialization

```python
# A is parameterized in log-space
A = repeat(
    torch.arange(1, d_state + 1),
    "n -> d n",
    d=d_inner
)
self.A_log = nn.Parameter(torch.log(A))

# During forward: A = -exp(A_log)
```

**Why negative?** Ensures stable eigenvalues for the dynamical system.

### Training Tips

1. **Learning Rate**: Start with 1e-4, use cosine decay
2. **Warmup**: 1000-5000 steps recommended
3. **Gradient Clipping**: Clip at 1.0 to prevent instability
4. **Batch Size**: Larger is better (8-32 depending on GPU)
5. **Sequence Length**: Start at 512, gradually increase

### Memory Usage

For sequence length L and model dimension D:

- **Attention**: O(L² + LD) 
- **Serpent-SSM**: O(LD + DN) where N is d_state

Typical savings: 10-100× for long sequences (L > 2048)

## Usage Guide

### Basic Usage

```python
from serpent_ssm import SerpentLM

# Create model
model = SerpentLM(
    vocab_size=50257,
    d_model=768,
    n_layer=12,
    d_state=16,
)

# Forward pass
input_ids = torch.randint(0, 50257, (2, 512))
logits = model(input_ids)  # (2, 512, 50257)

# Generate text
output = model.generate(
    input_ids[:, :10],
    max_length=100,
    temperature=0.8,
    top_k=40,
)
```

### Advanced Configuration

```python
model = SerpentLM(
    vocab_size=50257,
    d_model=1024,           # Larger model
    n_layer=24,             # Deeper
    d_state=32,             # More state capacity
    d_conv=8,               # Larger receptive field
    expand=3,               # More parameters
    dt_rank=64,             # Higher rank for Δ projection
    dt_min=0.001,           # Minimum step size
    dt_max=0.1,             # Maximum step size
)
```

### Custom Training Loop

```python
from torch.utils.data import DataLoader
from serpent_ssm import SerpentLM

model = SerpentLM(...)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    betas=(0.9, 0.95),
    weight_decay=0.1,
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_training_steps,
)

for epoch in range(num_epochs):
    for batch in dataloader:
        # Forward
        logits = model(batch["input_ids"][:, :-1])
        
        # Loss
        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            batch["input_ids"][:, 1:].reshape(-1),
        )
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
```

## Performance Optimization

### 1. Use Mixed Precision

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in dataloader:
    with autocast():
        logits = model(batch)
        loss = compute_loss(logits, targets)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### 2. Gradient Accumulation

```python
accumulation_steps = 4

for i, batch in enumerate(dataloader):
    logits = model(batch)
    loss = compute_loss(logits, targets) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 3. Compile Model (PyTorch 2.0+)

```python
model = torch.compile(model)
```

### 4. Use Custom CUDA Kernels

```python
from serpent_ssm.cuda_kernels import selective_scan_cuda

# Automatically uses optimized kernels if available
```

## Research Background

### Why State Space Models?

**Problem with Transformers:**
- O(L²) attention complexity
- Cannot process very long sequences
- High memory usage

**SSM Advantages:**
- O(L) time complexity
- O(1) memory during inference
- Naturally handles long-range dependencies

### Selective Mechanism

Traditional SSMs use **time-invariant** parameters (A, B, C constant).

Problem: Cannot selectively focus on relevant information.

Solution: Make parameters **input-dependent** (selective):
- Model decides what to remember/forget
- Content-aware filtering
- Better performance on complex reasoning

### Comparison with Other Models

| Model | Time | Memory | Long Context |
|-------|------|--------|--------------|
| Transformer | O(L²) | O(L²) | ❌ |
| Linear Attention | O(L) | O(L) | ⚠️ |
| RWKV | O(L) | O(1) | ✓ |
| **Serpent-SSM** | O(L) | O(1) | ✓✓ |

### Related Work

- **S4** (Gu et al., 2021): Structured state spaces
- **H3** (Fu et al., 2022): Hybrid models with SSMs
- **Mamba** (Gu & Dao, 2023): Selective SSMs (original)
- **Serpent-SSM**: Our clean re-implementation

## Citation

```bibtex
@software{serpent_ssm2024,
  title={Serpent-SSM: Selective State Space Models},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/serpent-ssm}
}
```

## References

1. Gu et al. "Efficiently Modeling Long Sequences with Structured State Spaces" (2021)
2. Fu et al. "Hungry Hungry Hippos: Towards Language Modeling with State Space Models" (2022)
3. Gu & Dao. "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" (2023)

---

For questions or issues, please open a GitHub issue or discussion.
