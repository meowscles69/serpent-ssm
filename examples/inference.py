"""
Example: Text generation with Serpent-SSM

This script demonstrates how to use a trained Serpent model for inference.
"""

import torch
from transformers import AutoTokenizer
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serpent_ssm import SerpentLM


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_length: int = 100,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    num_samples: int = 3,
    device: str = "cuda"
):
    """
    Generate text from a prompt.
    
    Args:
        model: Trained Serpent model
        tokenizer: Tokenizer
        prompt: Starting text
        max_length: Maximum generation length
        temperature: Sampling temperature (higher = more random)
        top_k: Top-k sampling parameter
        top_p: Nucleus sampling parameter
        num_samples: Number of samples to generate
        device: Device to run on
    """
    model.eval()
    model.to(device)
    
    print(f"Prompt: {prompt}\n")
    print("=" * 80)
    
    for i in range(num_samples):
        # Encode prompt
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        
        # Generate
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
        
        # Decode
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        print(f"\nSample {i+1}:")
        print(generated_text)
        print("-" * 80)


def interactive_generation(model, tokenizer, device="cuda"):
    """Interactive text generation loop"""
    model.eval()
    model.to(device)
    
    print("\n🐍 Serpent-SSM Interactive Generation")
    print("=" * 80)
    print("Enter a prompt to generate text (or 'quit' to exit)")
    print("=" * 80)
    
    while True:
        prompt = input("\nPrompt: ").strip()
        
        if prompt.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        
        if not prompt:
            continue
        
        # Get parameters
        try:
            max_length = int(input("Max length (default 100): ") or "100")
            temperature = float(input("Temperature (default 0.8): ") or "0.8")
            top_k = int(input("Top-k (default 40): ") or "40")
        except ValueError:
            print("Invalid input, using defaults")
            max_length = 100
            temperature = 0.8
            top_k = 40
        
        # Generate
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        
        print("\nGenerating...")
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
            )
        
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        print("\n" + "=" * 80)
        print(generated_text)
        print("=" * 80)


def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create model (you can also load from checkpoint)
    print("Creating model...")
    model = SerpentLM(
        vocab_size=50257,
        d_model=512,
        n_layer=6,
        d_state=16,
        d_conv=4,
        expand=2,
    )
    
    # Try to load checkpoint
    checkpoint_path = "serpent_model.pt"
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Checkpoint loaded!")
    else:
        print("No checkpoint found, using random initialization")
        print("(Train the model first with train_language_model.py)")
    
    # Example prompts
    example_prompts = [
        "The future of artificial intelligence",
        "Once upon a time",
        "To be or not to be",
        "In a world where",
    ]
    
    # Generate from example prompts
    print("\n" + "=" * 80)
    print("Example Generations")
    print("=" * 80)
    
    for prompt in example_prompts[:2]:  # Just 2 examples
        generate_text(
            model,
            tokenizer,
            prompt,
            max_length=80,
            temperature=0.8,
            top_k=40,
            num_samples=1,
            device=device
        )
    
    # Interactive mode
    response = input("\nWould you like to try interactive generation? (y/n): ")
    if response.lower() in ["y", "yes"]:
        interactive_generation(model, tokenizer, device)


if __name__ == "__main__":
    main()
