"""Retention and interference in continually trained LoRA adapters.

Modules that need PyTorch (model, train, evaluate, runner) import it lazily,
so the data, config, retrieval and analysis code runs and is testable without
a GPU or a PyTorch install.
"""

__version__ = "0.1.0"
