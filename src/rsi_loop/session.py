"""Model session: sample, LoRA-tune, and reload the last accepted adapter."""

from __future__ import annotations

import gc
import logging
from pathlib import Path

from rsi_loop.config import RunConfig, resolve_dtype
from rsi_loop.filter import Example
from rsi_loop.train import attach_lora, finetune_lora, is_peft_model

logger = logging.getLogger(__name__)


def _load_causal_lm(model_id: str, *, dtype, trust_remote_code: bool, prefer_eager: bool):
    """Load a causal LM across the torch_dtype/dtype rename in transformers."""
    from transformers import AutoModelForCausalLM

    attempts: list[dict] = []
    base = {"trust_remote_code": trust_remote_code, "low_cpu_mem_usage": True}
    if prefer_eager:
        attempts.append({**base, "dtype": dtype, "attn_implementation": "eager"})
        attempts.append({**base, "torch_dtype": dtype, "attn_implementation": "eager"})
    attempts.append({**base, "dtype": dtype})
    attempts.append({**base, "torch_dtype": dtype})
    last_error: TypeError | None = None
    for kwargs in attempts:
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except TypeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"could not load {model_id}")


class HFSession:
    """Hugging Face causal LM, with an optional vLLM sampler."""

    def __init__(self, config: RunConfig, device: str) -> None:
        self.config = config
        self.device = device
        self.dtype = resolve_dtype(config.dtype, device)
        self.model = None
        self.tokenizer = None
        self.accepted_dir: Path | None = None
        self._llm = None
        self._vllm_adapter: str | None = None

    def generate(
        self,
        prompt: str,
        *,
        n: int,
        temperature: float,
        max_new_tokens: int,
        seed: int,
        kind: str,
    ) -> list[str]:
        if n < 1:
            raise ValueError("n must be positive")
        if self.config.backend == "vllm" and not kind.startswith("eval"):
            self._free_hf()
            return self._vllm_generate(prompt, n, temperature, max_new_tokens, seed)
        self._stop_vllm()
        self._ensure_hf()
        return self._hf_generate(prompt, n, temperature, max_new_tokens, seed)

    def finetune(self, examples: list[Example], out_dir: Path) -> dict:
        self._stop_vllm()
        self._ensure_hf()
        if not is_peft_model(self.model):
            self.model = attach_lora(
                self.model,
                r=self.config.lora_r,
                alpha=self.config.lora_alpha,
                dropout=self.config.lora_dropout,
            )
            logger.info("attached a fresh LoRA adapter")
        else:
            enabled = 0
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
                    enabled += 1
            logger.info("continued training %s LoRA tensors", enabled)
        summary = finetune_lora(
            self.model,
            self.tokenizer,
            examples,
            out_dir=out_dir,
            lr=self.config.train_lr,
            max_steps=self.config.train_max_steps,
            batch_size=self.config.train_batch_size,
            max_seq_length=self.config.max_seq_length,
            seed=self.config.seed,
        )
        logger.info(
            "trained %s steps, mean loss %.4f, checksum %.4f -> %.4f",
            summary["steps"],
            summary["mean_loss"],
            summary["lora_checksum_before"],
            summary["lora_checksum_after"],
        )
        return summary

    def commit(self, path: Path) -> None:
        self.accepted_dir = Path(path)
        logger.info("accepted checkpoint %s", self.accepted_dir)

    def rollback(self) -> None:
        logger.info("reloading accepted checkpoint %s", self.accepted_dir)
        self._free_hf()
        self._load_hf(self.accepted_dir)

    def _ensure_hf(self) -> None:
        if self.model is None or self.tokenizer is None:
            self._load_hf(self.accepted_dir)

    def _load_hf(self, adapter: Path | None) -> None:
        import torch
        from transformers import AutoTokenizer

        logger.info("loading %s on %s (%s)", self.config.model_id, self.device, self.dtype)
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            trust_remote_code=self.config.trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = _load_causal_lm(
            self.config.model_id,
            dtype=self.dtype,
            trust_remote_code=self.config.trust_remote_code,
            prefer_eager=self.device == "cpu",
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.to(self.device)
        if adapter is not None:
            from peft import PeftModel

            logger.info("loading adapter %s", adapter)
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        self.model = model
        self.tokenizer = tokenizer

    def _prepare_prompt(self, prompt: str) -> str:
        tokenizer = self.tokenizer
        template = getattr(tokenizer, "chat_template", None)
        if not template:
            return prompt
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            logger.warning("chat template failed; using the raw prompt", exc_info=True)
            return prompt

    def _hf_generate(
        self,
        prompt: str,
        n: int,
        temperature: float,
        max_new_tokens: int,
        seed: int,
    ) -> list[str]:
        import torch

        self.model.eval()
        rendered = self._prepare_prompt(prompt)
        encoded = self.tokenizer(rendered, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        prompt_len = encoded["input_ids"].shape[1]
        texts: list[str] = []
        for index in range(n):
            torch.manual_seed(seed + index)
            kwargs = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "do_sample": temperature > 0,
            }
            if temperature > 0:
                kwargs["temperature"] = float(temperature)
                kwargs["top_p"] = float(self.config.top_p)
            with torch.inference_mode():
                output = self.model.generate(**encoded, **kwargs)
            texts.append(
                self.tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True)
            )
        return texts

    def _vllm_generate(
        self,
        prompt: str,
        n: int,
        temperature: float,
        max_new_tokens: int,
        seed: int,
    ) -> list[str]:
        llm = self._ensure_vllm()
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=float(temperature) if temperature > 0 else 0.0,
            top_p=float(self.config.top_p),
            max_tokens=max_new_tokens,
            n=n,
            seed=seed,
        )
        lora_request = None
        if self.accepted_dir is not None:
            from vllm.lora.request import LoRARequest

            lora_request = LoRARequest("accepted", 1, str(self.accepted_dir))
        outputs = llm.generate([prompt], params, lora_request=lora_request)
        return [item.text for item in outputs[0].outputs]

    def _ensure_vllm(self):
        try:
            from vllm import LLM
        except ImportError as exc:
            raise SystemExit(
                "the vLLM backend is not installed; pip install 'rsi-loop[vllm]' or use --backend hf"
            ) from exc
        adapter_key = str(self.accepted_dir) if self.accepted_dir else ""
        if self._llm is not None and self._vllm_adapter == adapter_key:
            return self._llm
        self._stop_vllm()
        logger.info("starting vLLM for %s", self.config.model_id)
        kwargs = {
            "model": self.config.model_id,
            "trust_remote_code": self.config.trust_remote_code,
            "gpu_memory_utilization": self.config.vllm_gpu_memory_utilization,
            "seed": self.config.seed,
        }
        if self.accepted_dir is not None:
            kwargs["enable_lora"] = True
        self._llm = LLM(**kwargs)
        self._vllm_adapter = adapter_key
        return self._llm

    def _stop_vllm(self) -> None:
        if self._llm is None:
            return
        logger.info("stopping vLLM")
        self._llm = None
        self._vllm_adapter = None
        gc.collect()
        self._empty_cache()

    def _free_hf(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        self._empty_cache()

    @staticmethod
    def _empty_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            return
