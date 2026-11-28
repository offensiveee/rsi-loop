"""Local recursive self-improvement loop for small causal language models.

The model writes its own math and coding problems, checks candidate
solutions without an external teacher, and fine-tunes on the ones that
survive. A checkpoint is kept only when held-out accuracy rises.
"""

__version__ = "0.1.0"
