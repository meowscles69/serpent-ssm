"""
Tests for Serpent-SSM model components
"""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serpent_ssm import SerpentBlock, SerpentLayer, SerpentLM, RMSNorm


class TestSerpentBlock:
    """Test SerpentBlock functionality"""
    
    def test_forward_shape(self):
        """Test that forward pass produces correct output shape"""
        batch_size = 2
        seq_len = 64
        d_model = 128
        
        block = SerpentBlock(d_model=d_model, d_state=16, d_conv=4, expand=2)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = block(x)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_different_dimensions(self):
        """Test with different model dimensions"""
        configs = [
            {"d_model": 64, "d_state": 8, "d_conv": 2},
            {"d_model": 256, "d_state": 16, "d_conv": 4},
            {"d_model": 512, "d_state": 32, "d_conv": 8},
        ]
        
        for config in configs:
            block = SerpentBlock(**config, expand=2)
            x = torch.randn(1, 32, config["d_model"])
            output = block(x)
            assert output.shape == x.shape
    
    def test_gradient_flow(self):
        """Test that gradients flow properly"""
        block = SerpentBlock(d_model=128, d_state=16)
        x = torch.randn(2, 32, 128, requires_grad=True)
        
        output = block(x)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestRMSNorm:
    """Test RMSNorm layer"""
    
    def test_normalization(self):
        """Test that RMSNorm normalizes correctly"""
        d_model = 128
        norm = RMSNorm(d_model)
        
        x = torch.randn(2, 64, d_model)
        output = norm(x)
        
        # Check output shape
        assert output.shape == x.shape
        
        # Check that RMS is approximately 1
        rms = torch.sqrt((output ** 2).mean(dim=-1))
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.1)


class TestSerpentLayer:
    """Test full Serpent layer with residual"""
    
    def test_residual_connection(self):
        """Test that residual connection works"""
        d_model = 128
        layer = SerpentLayer(d_model=d_model, d_state=16)
        
        x = torch.randn(2, 32, d_model)
        output = layer(x)
        
        # Output should be different from input due to transformation
        assert not torch.allclose(output, x)
        
        # But shape should be preserved
        assert output.shape == x.shape


class TestSerpentLM:
    """Test full language model"""
    
    def test_forward_pass(self):
        """Test forward pass of language model"""
        vocab_size = 1000
        d_model = 128
        n_layer = 4
        batch_size = 2
        seq_len = 32
        
        model = SerpentLM(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layer=n_layer,
            d_state=16,
        )
        
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        logits = model(input_ids)
        
        # Check output shape
        assert logits.shape == (batch_size, seq_len, vocab_size)
    
    def test_parameter_count(self):
        """Test that parameter count is reasonable"""
        model = SerpentLM(
            vocab_size=1000,
            d_model=128,
            n_layer=4,
            d_state=16,
        )
        
        num_params = sum(p.numel() for p in model.parameters())
        
        # Should have parameters (not zero)
        assert num_params > 0
        
        # Reasonable size (not exploding)
        assert num_params < 10_000_000
    
    def test_generation(self):
        """Test text generation"""
        model = SerpentLM(
            vocab_size=1000,
            d_model=128,
            n_layer=2,
            d_state=16,
        )
        
        # Starting tokens
        input_ids = torch.randint(0, 1000, (1, 5))
        
        # Generate
        output_ids = model.generate(
            input_ids,
            max_length=20,
            temperature=1.0,
        )
        
        # Check output
        assert output_ids.shape[0] == 1
        assert output_ids.shape[1] == 20
        assert (output_ids >= 0).all()
        assert (output_ids < 1000).all()
    
    def test_different_configs(self):
        """Test various model configurations"""
        configs = [
            {"d_model": 64, "n_layer": 2, "d_state": 8},
            {"d_model": 128, "n_layer": 4, "d_state": 16},
            {"d_model": 256, "n_layer": 6, "d_state": 16},
        ]
        
        for config in configs:
            model = SerpentLM(vocab_size=1000, **config)
            input_ids = torch.randint(0, 1000, (1, 16))
            output = model(input_ids)
            assert output.shape == (1, 16, 1000)
    
    def test_training_step(self):
        """Test a complete training step"""
        model = SerpentLM(
            vocab_size=1000,
            d_model=128,
            n_layer=2,
            d_state=16,
        )
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        
        # Create batch
        input_ids = torch.randint(0, 1000, (2, 32))
        
        # Forward pass
        logits = model(input_ids[:, :-1])
        
        # Compute loss
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 1000),
            input_ids[:, 1:].reshape(-1)
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Check that loss is finite
        assert torch.isfinite(loss)


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_single_token_sequence(self):
        """Test with sequence length of 1"""
        model = SerpentLM(vocab_size=1000, d_model=128, n_layer=2)
        input_ids = torch.randint(0, 1000, (1, 1))
        output = model(input_ids)
        assert output.shape == (1, 1, 1000)
    
    def test_long_sequence(self):
        """Test with very long sequence"""
        model = SerpentLM(vocab_size=1000, d_model=64, n_layer=2)
        input_ids = torch.randint(0, 1000, (1, 1024))
        output = model(input_ids)
        assert output.shape == (1, 1024, 1000)
    
    def test_batch_size_one(self):
        """Test with batch size of 1"""
        model = SerpentLM(vocab_size=1000, d_model=128, n_layer=2)
        input_ids = torch.randint(0, 1000, (1, 32))
        output = model(input_ids)
        assert output.shape == (1, 32, 1000)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
