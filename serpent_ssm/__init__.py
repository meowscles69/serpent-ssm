"""
Serpent-SSM: Selective State Space Models for Efficient Sequence Modeling
"""

from .model import (
    SerpentBlock,
    SerpentLayer,
    SerpentLM,
    RMSNorm,
)

__version__ = "0.1.0"

__all__ = [
    "SerpentBlock",
    "SerpentLayer", 
    "SerpentLM",
    "RMSNorm",
]
