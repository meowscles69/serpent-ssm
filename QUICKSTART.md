# 🐍 Serpent-SSM Quick Start Guide

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/serpent-ssm.git
cd serpent-ssm

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

## 5-Minute Tutorial

### 1. Create a Simple Model

```python
from serpent_ssm import SerpentLM
import torch

# Create a small model
model = SerpentLM(
    vocab_size=50257,  # GPT-2 vocabulary
    d_model=512,       # Model dimension
    n_layer=6,         # Number of layers
    d_state=16,        # SSM state size
)

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
```

### 2. Forward Pass

```python
# Create dummy input (batch=2, length=128)
input_ids = torch.randint(0, 50257, (2, 128))

# Forward pass
logits = model(input_ids)

print(f"Output shape: {logits.shape}")  # (2, 128, 50257)
```

### 3. Text Generation

```python
from transformers import AutoTokenizer

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Encode prompt
prompt = "The future of AI is"
input_ids = tokenizer.encode(prompt, return_tensors="pt")

# Generate
model.eval()
with torch.no_grad():
    output_ids = model.generate(
        input_ids,
        max_length=50,
        temperature=0.8,
        top_k=40
    )

# Decode
generated_text = tokenizer.decode(output_ids[0])
print(generated_text)
```

### 4. Training

```python
import torch.nn.functional as F

# Setup
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Training step
model.train()
for batch in dataloader:
    # Forward
    logits = model(batch["input_ids"][:, :-1])
    
    # Loss
    loss = F.cross_entropy(
        logits.reshape(-1, 50257),
        batch["input_ids"][:, 1:].reshape(-1)
    )
    
    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Loss: {loss.item():.4f}")
```

## Running Examples

### Train a Language Model

```bash
python examples/train_language_model.py
```

This will:
- Create a small Serpent model
- Train on sample data
- Save checkpoint to `serpent_model.pt`
- Generate sample text

### Run Inference

```bash
python examples/inference.py
```

Interactive text generation with your trained model.

### Benchmark Performance

```bash
python examples/benchmark.py
```

Compare Serpent-SSM vs Transformer on:
- Forward pass speed
- Training speed
- Memory usage

## Next Steps

1. **Read Documentation**: Check `DOCS.md` for technical details
2. **Run Tests**: `pytest tests/ -v`
3. **Customize**: Modify model architecture in `serpent_ssm/model.py`
4. **Optimize**: Use CUDA kernels in `serpent_ssm/cuda_kernels.py`

## Common Issues

**Out of Memory?**
- Reduce batch size
- Reduce sequence length
- Use gradient accumulation

**Slow Training?**
- Enable mixed precision (AMP)
- Use `torch.compile()` (PyTorch 2.0+)
- Implement CUDA kernels

**NaN Loss?**
- Lower learning rate
- Enable gradient clipping
- Check data preprocessing

## Help & Support

- GitHub Issues: [Report bugs](https://github.com/yourusername/serpent-ssm/issues)
- Discussions: [Ask questions](https://github.com/yourusername/serpent-ssm/discussions)
- Documentation: `DOCS.md`

---

Happy coding! 🐍✨
