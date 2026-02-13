"""
Example: Train a language model using Serpent-SSM

This script demonstrates how to train a small language model on a text dataset.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serpent_ssm import SerpentLM


class TextDataset(Dataset):
    """Simple text dataset for language modeling"""
    
    def __init__(self, texts, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        for text in texts:
            tokens = tokenizer.encode(text, truncation=True, max_length=max_length)
            if len(tokens) > 10:  # Skip very short sequences
                self.examples.append(tokens)
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        tokens = self.examples[idx]
        # Pad to max length
        if len(tokens) < self.max_length:
            tokens = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        return torch.tensor(tokens[:self.max_length])


def train_step(model, batch, optimizer, device):
    """Single training step"""
    model.train()
    
    # Move to device
    input_ids = batch.to(device)
    
    # Forward pass
    logits = model(input_ids[:, :-1])  # Predict next token
    
    # Compute loss
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        input_ids[:, 1:].reshape(-1),
        ignore_index=0  # Ignore padding
    )
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    return loss.item()


def main():
    # Configuration
    config = {
        "vocab_size": 50257,  # GPT-2 vocab
        "d_model": 512,
        "n_layer": 6,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
        "batch_size": 8,
        "learning_rate": 1e-4,
        "num_epochs": 3,
        "max_length": 256,
    }
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Model
    model = SerpentLM(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_layer=config["n_layer"],
        d_state=config["d_state"],
        d_conv=config["d_conv"],
        expand=config["expand"],
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Dummy dataset (replace with real data)
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is transforming the world.",
        "State space models are efficient for long sequences.",
        "Deep learning requires lots of data and compute.",
    ] * 100  # Repeat for more training data
    
    dataset = TextDataset(sample_texts, tokenizer, max_length=config["max_length"])
    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        betas=(0.9, 0.95),
        weight_decay=0.1
    )
    
    # Training loop
    print("\nStarting training...")
    global_step = 0
    
    for epoch in range(config["num_epochs"]):
        epoch_loss = 0
        num_batches = 0
        
        for batch in dataloader:
            loss = train_step(model, batch, optimizer, device)
            epoch_loss += loss
            num_batches += 1
            global_step += 1
            
            if global_step % 10 == 0:
                print(f"Step {global_step}, Loss: {loss:.4f}")
        
        avg_loss = epoch_loss / num_batches
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}, Average Loss: {avg_loss:.4f}")
    
    # Save model
    save_path = "serpent_model.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
    }, save_path)
    print(f"\nModel saved to {save_path}")
    
    # Generate sample text
    print("\nGenerating sample text...")
    model.eval()
    
    prompt = "Artificial intelligence"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=50,
            temperature=0.8,
            top_k=40
        )
    
    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")


if __name__ == "__main__":
    main()
