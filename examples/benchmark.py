"""
Benchmark: Compare Serpent-SSM with Transformer

This script benchmarks Serpent against standard Transformer for:
- Training speed
- Inference speed
- Memory usage
- Perplexity
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Config
import time
import sys
import os
from typing import Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serpent_ssm import SerpentLM


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_forward(model, batch_size, seq_length, device, num_iterations=100):
    """Benchmark forward pass speed"""
    model.eval()
    
    # Warmup
    dummy_input = torch.randint(0, 1000, (batch_size, seq_length)).to(device)
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)
    
    # Benchmark
    torch.cuda.synchronize() if device.type == "cuda" else None
    start_time = time.time()
    
    for _ in range(num_iterations):
        with torch.no_grad():
            _ = model(dummy_input)
    
    torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed = time.time() - start_time
    
    return elapsed / num_iterations


def benchmark_training(model, batch_size, seq_length, device, num_iterations=100):
    """Benchmark training step speed"""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Warmup
    dummy_input = torch.randint(0, 1000, (batch_size, seq_length)).to(device)
    for _ in range(10):
        logits = model(dummy_input[:, :-1])
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            dummy_input[:, 1:].reshape(-1)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Benchmark
    torch.cuda.synchronize() if device.type == "cuda" else None
    start_time = time.time()
    
    for _ in range(num_iterations):
        logits = model(dummy_input[:, :-1])
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            dummy_input[:, 1:].reshape(-1)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed = time.time() - start_time
    
    return elapsed / num_iterations


def measure_memory(model, batch_size, seq_length, device):
    """Measure peak memory usage"""
    if device.type != "cuda":
        return 0
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    dummy_input = torch.randint(0, 1000, (batch_size, seq_length)).to(device)
    
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Forward and backward
    logits = model(dummy_input[:, :-1])
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        dummy_input[:, 1:].reshape(-1)
    )
    loss.backward()
    
    peak_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
    return peak_memory


def run_benchmark(config: Dict, device):
    """Run full benchmark suite"""
    print("\n" + "=" * 80)
    print("SERPENT-SSM vs TRANSFORMER BENCHMARK")
    print("=" * 80)
    
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Create Serpent model
    print("\nCreating Serpent-SSM model...")
    serpent = SerpentLM(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_layer=config["n_layer"],
        d_state=config["d_state"],
    ).to(device)
    
    serpent_params = count_parameters(serpent)
    print(f"  Parameters: {serpent_params:,}")
    
    # Create Transformer model
    print("\nCreating Transformer model...")
    gpt_config = GPT2Config(
        vocab_size=config["vocab_size"],
        n_positions=config["max_seq_length"],
        n_embd=config["d_model"],
        n_layer=config["n_layer"],
        n_head=config["n_head"],
    )
    transformer = GPT2LMHeadModel(gpt_config).to(device)
    
    transformer_params = count_parameters(transformer)
    print(f"  Parameters: {transformer_params:,}")
    
    # Results table
    results = {
        "Model": ["Serpent-SSM", "Transformer"],
        "Parameters": [f"{serpent_params:,}", f"{transformer_params:,}"],
    }
    
    # Benchmark different sequence lengths
    seq_lengths = [128, 512, 1024, 2048]
    
    for seq_len in seq_lengths:
        if seq_len > config["max_seq_length"]:
            continue
        
        print(f"\n{'='*80}")
        print(f"Sequence Length: {seq_len}")
        print(f"{'='*80}")
        
        try:
            # Forward pass
            print("\nBenchmarking forward pass...")
            serpent_forward = benchmark_forward(
                serpent,
                config["batch_size"],
                seq_len,
                device,
                num_iterations=50
            )
            print(f"  Serpent: {serpent_forward*1000:.2f} ms/batch")
            
            transformer_forward = benchmark_forward(
                transformer,
                config["batch_size"],
                seq_len,
                device,
                num_iterations=50
            )
            print(f"  Transformer: {transformer_forward*1000:.2f} ms/batch")
            print(f"  Speedup: {transformer_forward/serpent_forward:.2f}x")
            
            # Training step
            print("\nBenchmarking training step...")
            serpent_train = benchmark_training(
                serpent,
                config["batch_size"],
                seq_len,
                device,
                num_iterations=20
            )
            print(f"  Serpent: {serpent_train*1000:.2f} ms/step")
            
            transformer_train = benchmark_training(
                transformer,
                config["batch_size"],
                seq_len,
                device,
                num_iterations=20
            )
            print(f"  Transformer: {transformer_train*1000:.2f} ms/step")
            print(f"  Speedup: {transformer_train/serpent_train:.2f}x")
            
            # Memory
            if device.type == "cuda":
                print("\nMeasuring memory usage...")
                serpent_mem = measure_memory(
                    serpent,
                    config["batch_size"],
                    seq_len,
                    device
                )
                print(f"  Serpent: {serpent_mem:.0f} MB")
                
                transformer_mem = measure_memory(
                    transformer,
                    config["batch_size"],
                    seq_len,
                    device
                )
                print(f"  Transformer: {transformer_mem:.0f} MB")
                print(f"  Reduction: {(1 - serpent_mem/transformer_mem)*100:.1f}%")
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"  ⚠️  Out of memory at sequence length {seq_len}")
            else:
                raise e
    
    print("\n" + "=" * 80)
    print("Benchmark Complete!")
    print("=" * 80)


def main():
    # Configuration
    config = {
        "vocab_size": 50257,
        "d_model": 768,
        "n_layer": 12,
        "d_state": 16,
        "n_head": 12,
        "batch_size": 4,
        "max_seq_length": 2048,
    }
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("Running on CPU (results will be slower)")
    
    # Run benchmark
    run_benchmark(config, device)


if __name__ == "__main__":
    main()
