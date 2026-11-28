"""Build a randomly initialized GPT-2 small enough to train on CPU."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def write_tiny_model(directory: Path) -> Path:
    tokenizer = Tokenizer(BPE(unk_token="<pad>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=256, special_tokens=["<pad>", "<eos>"])
    corpus = [
        "User:\nSolve the arithmetic problem.\nAssistant:\nFINAL: 13\n",
        "def twice(n):\n    return n * 2\n",
        "PROBLEM: What is 3 + 4?\nFINAL: 7\n",
        "def negate(n):\n    return -n\n",
    ] * 30
    tokenizer.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<eos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<pad>",
    )
    config = GPT2Config(
        vocab_size=len(fast),
        n_positions=512,
        n_ctx=512,
        n_embd=32,
        n_layer=2,
        n_head=4,
        bos_token_id=fast.eos_token_id,
        eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id,
    )
    model = GPT2LMHeadModel(config)
    model.resize_token_embeddings(len(fast))
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    fast.save_pretrained(directory)
    return directory
