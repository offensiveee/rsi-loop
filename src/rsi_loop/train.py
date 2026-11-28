"""LoRA supervised update on verified self-generated solutions."""

from __future__ import annotations

from pathlib import Path

from rsi_loop.filter import Example


def select_target_modules(model) -> list[str]:
    """Prefer attention projections; fall back to every linear suffix."""
    import torch.nn as nn

    suffixes: set[str] = set()
    for name, module in model.named_modules():
        # GPT-2 uses Conv1D for the same projections that later models
        # implement as nn.Linear. Both are valid LoRA targets.
        if isinstance(module, nn.Linear) or module.__class__.__name__ == "Conv1D":
            suffixes.add(name.split(".")[-1])
    if "q_proj" in suffixes or "v_proj" in suffixes:
        return [name for name in ("q_proj", "v_proj") if name in suffixes]
    if "query_key_value" in suffixes:
        return ["query_key_value"]
    if "Wqkv" in suffixes:
        return ["Wqkv"]
    if "c_attn" in suffixes:
        chosen = ["c_attn"]
        if "c_proj" in suffixes:
            chosen.append("c_proj")
        return chosen
    rest = sorted(name for name in suffixes if name not in {"lm_head"})
    if not rest:
        raise RuntimeError("the model has no Linear modules to adapt")
    return rest


def lora_checksum(model) -> float:
    import torch

    total = torch.zeros((), dtype=torch.float64)
    found = False
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" not in name:
                continue
            found = True
            total = total + param.detach().float().abs().sum().to(torch.float64)
    if not found:
        return 0.0
    return float(total.item())


def _has_chat_template(tokenizer) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


def render_pair(tokenizer, user: str, assistant: str) -> tuple[str, str]:
    """Return (prompt_text, full_text) for loss masking."""
    if _has_chat_template(tokenizer):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
        return prompt, full
    prompt = "User:\n" + user.strip() + "\nAssistant:\n"
    return prompt, prompt + assistant.strip()


def encode_pair(tokenizer, user: str, assistant: str, max_length: int) -> dict | None:
    prompt, full = render_pair(tokenizer, user, assistant)
    special = not _has_chat_template(tokenizer)
    prompt_ids = list(tokenizer(prompt, add_special_tokens=special, truncation=False)["input_ids"])
    encoded = tokenizer(
        full,
        add_special_tokens=special,
        truncation=True,
        max_length=max_length,
    )
    input_ids = list(encoded["input_ids"])
    # BPE can merge across the prompt/completion boundary. Mask the prompt
    # only when its ids are a true prefix; otherwise train on the full text.
    if input_ids[: len(prompt_ids)] == prompt_ids:
        if len(prompt_ids) >= len(input_ids):
            return None
        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]
    else:
        labels = list(input_ids)
    if all(label == -100 for label in labels):
        return None
    return {"input_ids": input_ids, "labels": labels}


def attach_lora(model, *, r: int, alpha: int, dropout: float):
    from peft import LoraConfig, TaskType, get_peft_model

    conv1d = any(module.__class__.__name__ == "Conv1D" for module in model.modules())
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=select_target_modules(model),
        bias="none",
        # GPT-2 stores those projections as Conv1D, which peft treats as
        # fan-in/fan-out transposed.
        fan_in_fan_out=conv1d,
    )
    adapted = get_peft_model(model, config)
    if hasattr(adapted, "enable_input_require_grads"):
        adapted.enable_input_require_grads()
    return adapted


def is_peft_model(model) -> bool:
    return hasattr(model, "peft_config")


def finetune_lora(
    model,
    tokenizer,
    examples: list[Example],
    *,
    out_dir: Path,
    lr: float,
    max_steps: int,
    batch_size: int,
    max_seq_length: int,
    seed: int,
) -> dict:
    """Train the adapter in place and save it under out_dir.

    Base weights stay frozen. The returned dict records the loss and a
    checksum of the LoRA matrices before and after the steps.
    """
    import torch

    if not examples:
        raise ValueError("finetune_lora requires at least one example")
    if not is_peft_model(model):
        raise RuntimeError("finetune_lora expects a PeftModel; attach LoRA first")

    encoded: list[dict] = []
    for example in examples:
        pair = encode_pair(tokenizer, example.prompt, example.completion, max_seq_length)
        if pair is not None:
            encoded.append(pair)
    if not encoded:
        raise ValueError("every example was truncated away; raise max_seq_length")

    torch.manual_seed(seed)
    device = next(model.parameters()).device
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA attached no trainable parameters")
    before = lora_checksum(model)
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    use_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = False
    model.train()
    losses: list[float] = []
    cursor = 0
    try:
        for _step in range(max_steps):
            batch = []
            for _ in range(batch_size):
                batch.append(encoded[cursor % len(encoded)])
                cursor += 1
            padded = _pad_batch(batch, tokenizer.pad_token_id, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**padded)
            loss = outputs.loss
            if torch.isnan(loss):
                raise RuntimeError("training loss became NaN")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    finally:
        if use_cache is not None:
            model.config.use_cache = use_cache
        model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    # peft writes a blank model card. It is not part of this run's record.
    card = out_dir / "README.md"
    if card.exists():
        card.unlink()
    after = lora_checksum(model)
    summary = {
        "steps": len(losses),
        "examples": len(encoded),
        "mean_loss": sum(losses) / len(losses),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "trainable_params": sum(param.numel() for param in trainable),
        "lora_checksum_before": before,
        "lora_checksum_after": after,
        "step_losses": losses,
    }
    return summary


def _pad_batch(rows: list[dict], pad_id: int, device):
    import torch

    width = max(len(row["input_ids"]) for row in rows)
    input_ids = []
    labels = []
    attention = []
    for row in rows:
        gap = width - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [pad_id] * gap)
        labels.append(row["labels"] + [-100] * gap)
        attention.append([1] * len(row["input_ids"]) + [0] * gap)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
    }
