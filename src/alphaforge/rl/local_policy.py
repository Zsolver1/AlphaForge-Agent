"""Single-GPU local Qwen2.5-3B LoRA policy with exact action-token logprobs and zero-extra-VRAM ref KL."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # pragma: no cover - older transformers
    AutoModelForImageTextToText = None  # type: ignore[assignment]


class LocalQwenPolicy:
    """HF/PEFT local policy supporting Qwen3.5/Qwen3/Qwen2.5, native rollout token capture, and `disable_adapter()` ref."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda:0",
        adapter_path: Optional[str] = None,
        trainable: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        max_new_tokens: int = 384,
        default_temperature: float = 0.0,
    ) -> None:
        self.model_id = model_path
        self.device = torch.device(device)
        self.max_new_tokens = int(max_new_tokens)
        self.default_temperature = float(default_temperature)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
        archs = list(getattr(cfg, "architectures", None) or [])
        is_cond_gen = any("ConditionalGeneration" in a for a in archs)
        loader = (
            AutoModelForImageTextToText
            if (is_cond_gen and AutoModelForImageTextToText is not None)
            else AutoModelForCausalLM
        )
        load_kwargs: Dict[str, Any] = {
            "dtype": torch.bfloat16,
            "local_files_only": True,
            "attn_implementation": "sdpa",
            "use_kernels": False,
        }
        try:
            base = loader.from_pretrained(model_path, **load_kwargs)
        except TypeError:
            load_kwargs.pop("use_kernels", None)
            try:
                base = loader.from_pretrained(model_path, **load_kwargs)
            except TypeError:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                base = loader.from_pretrained(model_path, **load_kwargs)
        if hasattr(base, "set_use_kernels"):
            try:
                base.set_use_kernels(False)
            except Exception:
                pass
        # Freeze vision tower if present (text-only Agentic RL on Qwen3.5 native VLM).
        for attr in ("visual", "vision_tower", "vision_model"):
            sub = getattr(base, attr, None)
            if sub is not None:
                sub.requires_grad_(False)
        if hasattr(base, "model"):
            for attr in ("visual", "vision_tower", "vision_model"):
                sub = getattr(base.model, attr, None)
                if sub is not None:
                    sub.requires_grad_(False)

        if adapter_path:
            model = PeftModel.from_pretrained(base, adapter_path, is_trainable=trainable)
        elif trainable:
            lora_cfg = LoraConfig(
                task_type="CAUSAL_LM",
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=0.0,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            )
            model = get_peft_model(base, lora_cfg)
        else:
            model = base

        self.model = model.to(self.device)
        self.has_adapter = isinstance(self.model, PeftModel)
        if not trainable:
            self.model.requires_grad_(False)
            self.model.eval()
        else:
            self.model.eval()

    def build_prompt_ids(self, messages: Sequence[Dict[str, str]]) -> List[int]:
        try:
            ids = self.tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            ids = self.tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=True,
            )
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    @torch.no_grad()
    def generate(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Tuple[str, Dict[str, Any]]:
        """Generate one assistant turn and return exact native prompt_ids, action_ids, and behavior logprobs."""
        self.model.eval()
        temperature = float(kwargs.get("temperature", self.default_temperature))
        max_new = int(kwargs.get("max_new_tokens", self.max_new_tokens))
        capture_logps = bool(kwargs.get("capture_logps", True))

        prompt_ids = self.build_prompt_ids(messages)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attn_mask = torch.ones_like(input_ids)

        do_sample = temperature > 1e-5
        gen_cfg: Dict[str, Any] = {
            "max_new_tokens": max_new,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if do_sample:
            gen_cfg["temperature"] = temperature
            gen_cfg["top_p"] = float(kwargs.get("top_p", 0.92))

        out_ids = self.model.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_cfg)
        action_ids = [int(x) for x in out_ids[0, len(prompt_ids) :].tolist()]
        text = self.tokenizer.decode(action_ids, skip_special_tokens=True).strip()

        meta: Dict[str, Any] = {
            "prompt_ids": prompt_ids,
            "action_ids": action_ids,
        }
        if capture_logps and len(action_ids) > 0:
            lp = self.action_logps(prompt_ids, action_ids, use_reference=False)
            meta["behavior_logps"] = [float(x) for x in lp.detach().cpu().tolist()]
        return text, meta

    def action_logps(
        self,
        prompt_ids: Sequence[int],
        action_ids: Sequence[int],
        *,
        use_reference: bool = False,
    ) -> torch.Tensor:
        """Compute exact per-token log-probabilities strictly over `action_ids` (Action-Only Masking)."""
        if not action_ids:
            return torch.zeros(0, dtype=torch.float32, device=self.device)

        full_ids = torch.tensor(
            [list(prompt_ids) + list(action_ids)],
            dtype=torch.long,
            device=self.device,
        )
        n_act = len(action_ids)
        target = full_ids[0, -n_act:]

        def _forward() -> torch.Tensor:
            # Prefer logits_to_keep when supported to minimize activation memory on single 24GB GPU.
            try:
                out = self.model(input_ids=full_ids, use_cache=False, logits_to_keep=n_act + 1)
                logits = out.logits[0, -n_act - 1 : -1, :].float()
            except TypeError:
                out = self.model(input_ids=full_ids, use_cache=False)
                logits = out.logits[0, -n_act - 1 : -1, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            return log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)

        if use_reference and self.has_adapter:
            with torch.no_grad(), self.model.disable_adapter():
                return _forward()
        return _forward()

    def sft_step_loss(self, prompt_ids: Sequence[int], action_ids: Sequence[int]) -> torch.Tensor:
        """Action-only negative log-likelihood loss (all prompt & tool observation tokens masked out)."""
        lp = self.action_logps(prompt_ids, action_ids, use_reference=False)
        if lp.numel() == 0:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        return -lp.mean()

    def enable_gradient_checkpointing(self) -> None:
        self.model.config.use_cache = False
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()

    def save_adapter(self, out_dir: str) -> None:
        self.model.save_pretrained(out_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(out_dir)


def check_logprob_alignment(
    policy: LocalQwenPolicy,
    steps: Sequence[Dict[str, Any]],
    *,
    clip_lo: float = 0.80,
    clip_hi: float = 1.28,
) -> Dict[str, float]:
    """Audit pre-update behavior vs current logprob drift (guarantees zero tokenization drift)."""
    max_delta = 0.0
    abs_sum = 0.0
    clips = 0
    total = 0
    lo_log = math.log(clip_lo)
    hi_log = math.log(clip_hi)
    with torch.no_grad():
        for st in steps:
            p_ids = st["prompt_ids"]
            a_ids = st["action_ids"]
            old_list = st.get("behavior_logps")
            if not a_ids or not old_list:
                continue
            cur = policy.action_logps(p_ids, a_ids, use_reference=False)
            old = torch.tensor(old_list, dtype=torch.float32, device=policy.device)
            delta = cur - old
            max_delta = max(max_delta, float(delta.abs().max()))
            abs_sum += float(delta.abs().sum())
            clips += int(((delta < lo_log) | (delta > hi_log)).sum())
            total += len(a_ids)
    return {
        "tokens": float(total),
        "max_logprob_delta": max_delta,
        "mean_abs_delta": abs_sum / max(total, 1),
        "initial_clip_fraction": clips / max(total, 1),
    }
