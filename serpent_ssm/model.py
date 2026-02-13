"""
Serpent-SSM: Core selective state space model implementation

This module implements the main Serpent block with selective SSM mechanisms.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from einops import rearrange, repeat


class SerpentBlock(nn.Module):
    """
    Single Serpent block combining selective SSM with efficient convolutions.
    
    Architecture:
        Input → LayerNorm → [Conv → SSM → Gate] → Output
                    ↓
                Residual Connection
    
    Args:
        d_model: Model dimension (input/output)
        d_state: SSM state dimension (typically 16)
        d_conv: Convolution kernel size (typically 4)
        expand: Expansion factor for inner dimension (typically 2)
        dt_rank: Rank of delta projection (auto if None)
        dt_min: Minimum delta value
        dt_max: Maximum delta value
        dt_init: Delta initialization scheme
        dt_scale: Delta scaling factor
        bias: Whether to use bias in projections
        conv_bias: Whether to use bias in convolution
    """
    
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Optional[int] = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        bias: bool = False,
        conv_bias: bool = True,
        **kwargs
    ):
        super().__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = dt_rank or math.ceil(self.d_model / 16)
        
        # Input projection (expanded for gating)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        
        # Convolution (for local context)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=conv_bias
        )
        
        # SSM parameters
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        # Initialize dt projection
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        
        # Initialize dt bias for stable training
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_min)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        
        # A parameter (state transition matrix)
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32),
            "n -> d n",
            d=self.d_inner
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        
        # D parameter (skip connection)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True
        
        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass of Serpent block.
        
        Args:
            x: Input tensor of shape (B, L, D)
            
        Returns:
            Output tensor of shape (B, L, D)
        """
        batch, seqlen, dim = x.shape
        
        # Input projection and split for gating
        xz = self.in_proj(x)  # (B, L, 2*D_inner)
        x, z = xz.chunk(2, dim=-1)  # Each (B, L, D_inner)
        
        # Convolution (with causal padding removal)
        x = rearrange(x, "b l d -> b d l")
        x = self.conv1d(x)[:, :, :seqlen]
        x = rearrange(x, "b d l -> b l d")
        
        # Activation
        x = F.silu(x)
        
        # SSM operation
        y = self.selective_scan(x)
        
        # Gating
        y = y * F.silu(z)
        
        # Output projection
        output = self.out_proj(y)
        
        return output
    
    def selective_scan(self, x: torch.Tensor) -> torch.Tensor:
        """
        Selective scan operation (core SSM).
        
        Args:
            x: Input tensor (B, L, D_inner)
            
        Returns:
            Output tensor (B, L, D_inner)
        """
        batch, seqlen, dim = x.shape
        
        # Compute selective parameters (delta, B, C)
        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*d_state)
        delta, B, C = torch.split(
            x_dbl, 
            [self.dt_rank, self.d_state, self.d_state], 
            dim=-1
        )
        
        # Delta projection and activation
        delta = F.softplus(self.dt_proj(delta))  # (B, L, D_inner)
        
        # Get A matrix
        A = -torch.exp(self.A_log.float())  # (D_inner, d_state)
        
        # Discretization (continuous to discrete)
        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, D_inner, d_state)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)  # (B, L, D_inner, d_state)
        
        # Selective scan (simplified parallel implementation)
        # For production, use optimized CUDA kernel
        y = self._selective_scan_ref(x, deltaA, deltaB, C)
        
        # Skip connection (D parameter)
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)
        
        return y
    
    def _selective_scan_ref(
        self,
        x: torch.Tensor,
        deltaA: torch.Tensor,
        deltaB: torch.Tensor,
        C: torch.Tensor
    ) -> torch.Tensor:
        """
        Reference implementation of selective scan (not optimized).
        For production, replace with efficient CUDA kernel.
        
        Args:
            x: Input (B, L, D)
            deltaA: Discretized A (B, L, D, N)
            deltaB: Discretized B (B, L, D, N)
            C: Output matrix (B, L, N)
            
        Returns:
            Output (B, L, D)
        """
        batch, seqlen, dim = x.shape
        n_state = deltaA.shape[-1]
        
        # Initialize state
        h = torch.zeros(batch, dim, n_state, device=x.device, dtype=x.dtype)
        
        ys = []
        for i in range(seqlen):
            # Update state: h = A * h + B * x
            h = deltaA[:, i] * h + deltaB[:, i] * x[:, i].unsqueeze(-1)
            
            # Output: y = C * h
            y = (h * C[:, i].unsqueeze(1)).sum(dim=-1)
            ys.append(y)
        
        y = torch.stack(ys, dim=1)  # (B, L, D)
        return y


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight


class SerpentLayer(nn.Module):
    """
    Full Serpent layer with normalization and residual connection.
    """
    
    def __init__(self, d_model: int, **block_kwargs):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.serpent = SerpentBlock(d_model, **block_kwargs)
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            x: Input (B, L, D)
        Returns:
            Output (B, L, D)
        """
        return x + self.serpent(self.norm(x), **kwargs)


class SerpentLM(nn.Module):
    """
    Full language model using Serpent blocks.
    
    Args:
        vocab_size: Vocabulary size
        d_model: Model dimension
        n_layer: Number of Serpent layers
        d_state: SSM state dimension
        d_conv: Convolution kernel size
        expand: Expansion factor
        pad_vocab_size_multiple: Pad vocab to multiple of this (for efficiency)
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        n_layer: int = 24,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        pad_vocab_size_multiple: int = 8,
        **kwargs
    ):
        super().__init__()
        
        # Pad vocabulary to multiple for efficiency
        if vocab_size % pad_vocab_size_multiple != 0:
            vocab_size += pad_vocab_size_multiple - (vocab_size % pad_vocab_size_multiple)
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        # Embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Serpent layers
        self.layers = nn.ModuleList([
            SerpentLayer(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                **kwargs
            )
            for _ in range(n_layer)
        ])
        
        # Output
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Tie weights
        self.lm_head.weight = self.embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        return_hidden: bool = False
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_ids: Input token IDs (B, L)
            return_hidden: Whether to return hidden states
            
        Returns:
            logits: Output logits (B, L, vocab_size)
            hidden_states: Hidden states if return_hidden=True
        """
        # Embedding
        x = self.embedding(input_ids)
        
        # Serpent layers
        hidden_states = []
        for layer in self.layers:
            x = layer(x)
            if return_hidden:
                hidden_states.append(x)
        
        # Output
        x = self.norm_f(x)
        logits = self.lm_head(x)
        
        if return_hidden:
            return logits, hidden_states
        return logits
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_length: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.
        
        Args:
            input_ids: Starting tokens (B, L)
            max_length: Maximum sequence length
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling
            
        Returns:
            Generated token IDs (B, max_length)
        """
        for _ in range(max_length - input_ids.shape[1]):
            # Get logits for last position
            logits = self(input_ids)[:, -1, :]
            
            # Temperature scaling
            logits = logits / temperature
            
            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Top-p (nucleus) sampling
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('Inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids
