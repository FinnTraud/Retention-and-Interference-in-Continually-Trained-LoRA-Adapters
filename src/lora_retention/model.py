"""Loading the frozen base model and attaching LoRA adapters.

The base model weights never change. Every condition trains only LoRA
parameters: one adapter ("main") for the single-adapter condition, one
adapter per topic for the topic-adapter condition.
"""

from __future__ import annotations

from .config import LoraSettings, ModelConfig

DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}


def resolve_device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_base_model(cfg: ModelConfig):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(cfg.device)
    dtype = getattr(torch, cfg.dtype)
    tokenizer = AutoTokenizer.from_pretrained(cfg.name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.name, torch_dtype=dtype)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer, device


def _peft_config(settings: LoraSettings):
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=list(settings.target_modules),
    )


def attach_adapters(model, settings: LoraSettings, names: list[str]):
    """Wrap the base model with one or more freshly initialised LoRA adapters."""
    from peft import get_peft_model

    if not names:
        raise ValueError("At least one adapter name is required")
    peft_model = get_peft_model(model, _peft_config(settings), adapter_name=names[0])
    for name in names[1:]:
        peft_model.add_adapter(name, _peft_config(settings))
    peft_model.set_adapter(names[0])
    return peft_model


def activate(peft_model, name: str) -> list:
    """Switch to one adapter and return exactly its trainable parameters."""
    peft_model.set_adapter(name)
    params = []
    for pname, p in peft_model.named_parameters():
        trainable = "lora_" in pname and f".{name}." in pname
        p.requires_grad_(trainable)
        if trainable:
            params.append(p)
    if not params:
        raise RuntimeError(f"No trainable parameters found for adapter '{name}'")
    return params


def _adapter_params(peft_model, name: str):
    return [p for pname, p in peft_model.named_parameters() if "lora_" in pname and f".{name}." in pname]


def adapter_parameter_count(peft_model, name: str) -> int:
    return sum(p.numel() for p in _adapter_params(peft_model, name))


def adapter_bytes(peft_model, name: str) -> int:
    """Storage one adapter needs, using the real dtype of its parameters."""
    return sum(p.numel() * p.element_size() for p in _adapter_params(peft_model, name))
