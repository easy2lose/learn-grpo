from __future__ import annotations

import copy
import json
import os
import random
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
MINIMIND_DIR = ROOT_DIR / "minimind"

if str(MINIMIND_DIR) not in sys.path:
    sys.path.append(str(MINIMIND_DIR))

from dataset.lm_dataset import pre_processing_chat  # noqa: E402
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402
from trainer.rollout_engine import compute_per_token_logps  # noqa: E402
from trainer.trainer_utils import LMForRewardModel  # noqa: E402

DATASET_PATH = MINIMIND_DIR / "dataset" / "rlaif.jsonl"
REAL_TOKENIZER_PATH = MINIMIND_DIR / "minimind-3"
REWARD_MODEL_PATH = ROOT_DIR / "internlm2-1_8b-reward"
PREFERRED_WEIGHT_PATHS = [
    ROOT_DIR / "minimind_pretrained" / "minimind-3-pytorch" / "full_sft_768.pth",
    MINIMIND_DIR / "out" / "full_sft_768.pth",
]


@dataclass(frozen=True)
class TutorialPaths:
    dataset_path: Path
    tokenizer_path: Path
    reward_model_path: Path
    preferred_weight_paths: tuple[Path, ...]


@dataclass(frozen=True)
class LessonSettings:
    model_init: str = "pretrained"
    dataset_max_length: int | None = None
    prompt_max_length: int | None = None
    max_new_tokens: int = 64
    temperature: float = 0.8
    thinking_ratio: float = 0.0


@dataclass
class LessonAssets:
    tokenizer: object
    model: MiniMindForCausalLM
    prompts: list[str]
    settings: LessonSettings
    paths: TutorialPaths
    weight_path: Path | None


@dataclass
class RewardOutputs:
    total_rewards: torch.Tensor
    rule_rewards: torch.Tensor
    model_rewards: torch.Tensor


DEFAULT_LESSON_SETTINGS = LessonSettings()
TRAINING_LESSON_SETTINGS = LessonSettings(max_new_tokens=32, temperature=0.8)
DEMO_SAMPLE_INDEX = 0
DEMO_SAMPLE_COUNT = 2
ROLLOUT_DEMO_SETTINGS = LessonSettings(
    model_init="pretrained",
    max_new_tokens=64,
    temperature=0.8,
    thinking_ratio=0.0,
)


def summarize_length(value: int | None) -> str:
    return "full" if value is None else str(value)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def auto_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def print_title(title: str) -> None:
    line = "=" * 80
    print(line)
    print(title)
    print(line)


def safe_console_text(text: str, limit: int | None = None) -> str:
    if limit is not None:
        text = text[:limit]
    return text.encode("gbk", errors="replace").decode("gbk")


def get_tutorial_paths() -> TutorialPaths:
    dataset_path = Path(os.environ.get("MINIMIND_RLAIF_PATH", str(DATASET_PATH)))
    tokenizer_path = Path(os.environ.get("MINIMIND_TOKENIZER_PATH", str(REAL_TOKENIZER_PATH)))
    reward_model_path = Path(os.environ.get("MINIMIND_REWARD_MODEL_PATH", str(REWARD_MODEL_PATH)))
    weight_override = os.environ.get("MINIMIND_WEIGHT_PATH")
    preferred = []
    if weight_override:
        preferred.append(Path(weight_override))
    preferred.extend(PREFERRED_WEIGHT_PATHS)
    return TutorialPaths(
        dataset_path=dataset_path,
        tokenizer_path=tokenizer_path,
        reward_model_path=reward_model_path,
        preferred_weight_paths=tuple(preferred),
    )


def lesson_settings(**overrides) -> LessonSettings:
    return replace(DEFAULT_LESSON_SETTINGS, **overrides)


class TokenizerOutput(dict):
    def __getattr__(self, key):
        return self[key]


class SimpleChatTokenizer:
    def __init__(self, vocab: dict[str, int], special_tokens: list[str]) -> None:
        self.token_to_id = vocab
        self.id_to_token = {v: k for k, v in vocab.items()}
        self.special_tokens = sorted(special_tokens, key=len, reverse=True)
        self.pad_token = "<|pad|>"
        self.bos_token = "<|im_start|>"
        self.eos_token = "<|im_end|>"
        self.unk_token = "<|unk|>"
        self.pad_token_id = self.token_to_id[self.pad_token]
        self.bos_token_id = self.token_to_id[self.bos_token]
        self.eos_token_id = self.token_to_id[self.eos_token]
        self.unk_token_id = self.token_to_id[self.unk_token]
        self.padding_side = "left"
        self.model_max_length = 4096

    def __len__(self) -> int:
        return len(self.token_to_id)

    def _encode_text(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for token in self.special_tokens:
                if text.startswith(token, i):
                    ids.append(self.token_to_id[token])
                    i += len(token)
                    matched = True
                    break
            if matched:
                continue
            ids.append(self.token_to_id.get(text[i], self.unk_token_id))
            i += 1
        return ids

    def _decode_ids(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        pieces: list[str] = []
        for idx in ids:
            token = self.id_to_token.get(int(idx), self.unk_token)
            if skip_special_tokens and token in {
                self.pad_token,
                self.bos_token,
                self.eos_token,
                self.unk_token,
            }:
                continue
            pieces.append(token)
        return "".join(pieces)

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        open_thinking: bool = False,
        add_generation_prompt: bool = False,
        tools=None,
    ):
        if tools:
            raise NotImplementedError("This teaching tokenizer does not support tools.")

        chunks: list[str] = []
        for message in messages:
            role = message["role"]
            content = message.get("content", "")
            if role == "assistant":
                reasoning_content = message.get("reasoning_content", "")
                if "</think>" in content:
                    think_part, answer_part = content.split("</think>", 1)
                    reasoning_content = think_part.split("<think>")[-1].strip()
                    content = answer_part.strip()
                chunks.append(
                    f"{self.bos_token}{role}\n<think>\n{reasoning_content}\n</think>\n\n{content}{self.eos_token}\n"
                )
            else:
                chunks.append(f"{self.bos_token}{role}\n{content}{self.eos_token}\n")

        if add_generation_prompt:
            chunks.append(f"{self.bos_token}assistant\n")
            if open_thinking:
                chunks.append("<think>\n")
            else:
                chunks.append("<think>\n\n</think>\n\n")

        text = "".join(chunks)
        if tokenize:
            return self(text, add_special_tokens=False).input_ids
        return text

    def __call__(
        self,
        text,
        return_tensors: str | None = None,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_token_type_ids: bool = False,
        add_special_tokens: bool = False,
        padding_side: str | None = None,
    ):
        del return_token_type_ids, add_special_tokens
        texts = text if isinstance(text, list) else [text]
        encoded = [self._encode_text(t) for t in texts]

        if truncation and max_length is not None:
            encoded = [ids[-max_length:] if self.padding_side == "left" else ids[:max_length] for ids in encoded]

        should_pad = bool(padding)
        if padding == "max_length":
            should_pad = True
            if max_length is None:
                raise ValueError("padding='max_length' requires max_length")

        if should_pad:
            pad_to = max(len(ids) for ids in encoded) if max_length is None else max_length
            side = padding_side or self.padding_side
            input_ids = []
            attention_mask = []
            for ids in encoded:
                trimmed = ids[-pad_to:] if len(ids) > pad_to else ids
                pad_len = pad_to - len(trimmed)
                if side == "left":
                    row = [self.pad_token_id] * pad_len + trimmed
                    mask = [0] * pad_len + [1] * len(trimmed)
                else:
                    row = trimmed + [self.pad_token_id] * pad_len
                    mask = [1] * len(trimmed) + [0] * pad_len
                input_ids.append(row)
                attention_mask.append(mask)
        else:
            input_ids = encoded
            attention_mask = [[1] * len(ids) for ids in encoded]

        if return_tensors == "pt":
            return TokenizerOutput(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                }
            )

        if isinstance(text, list):
            return TokenizerOutput({"input_ids": input_ids, "attention_mask": attention_mask})
        return TokenizerOutput({"input_ids": input_ids[0], "attention_mask": attention_mask[0]})

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        return self._decode_ids(ids, skip_special_tokens=skip_special_tokens)

    def batch_decode(self, batch_ids, skip_special_tokens: bool = False) -> list[str]:
        return [self._decode_ids(ids, skip_special_tokens=skip_special_tokens) for ids in batch_ids]


_TOKENIZER_CACHE = None
_REWARD_MODEL_CACHE = {}


def build_fallback_tokenizer() -> SimpleChatTokenizer:
    special_tokens = [
        "<|pad|>",
        "<|unk|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    ]
    template_chars = set("assistantsystemuser\n :,.!?，。！？-_/\\()[]{}<>|")
    dataset_chars = set()
    with get_tutorial_paths().dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            for turn in sample["conversations"]:
                dataset_chars.update(turn.get("content", ""))
                dataset_chars.update(turn.get("role", ""))

    vocab: dict[str, int] = {}
    for token in special_tokens:
        vocab[token] = len(vocab)
    for ch in sorted(dataset_chars | template_chars):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return SimpleChatTokenizer(vocab=vocab, special_tokens=special_tokens)


def load_tokenizer():
    global _TOKENIZER_CACHE
    if _TOKENIZER_CACHE is not None:
        return _TOKENIZER_CACHE

    paths = get_tutorial_paths()
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(paths.tokenizer_path), trust_remote_code=True)
        tokenizer.padding_side = "left"
        _TOKENIZER_CACHE = tokenizer
    except Exception:
        _TOKENIZER_CACHE = build_fallback_tokenizer()
    return _TOKENIZER_CACHE


def resolve_pretrained_weight_path(paths: TutorialPaths | None = None) -> Path | None:
    paths = paths or get_tutorial_paths()
    for path in paths.preferred_weight_paths:
        if path.exists():
            return path
    return None


def pretrained_download_message(paths: TutorialPaths | None = None) -> str:
    paths = paths or get_tutorial_paths()
    default_target = paths.preferred_weight_paths[0]
    default_dir = default_target.parent
    return (
        "未找到可用的 MiniMind 预训练权重。\n"
        f"期望路径之一：{', '.join(str(p) for p in paths.preferred_weight_paths)}\n"
        "请先下载 `full_sft_768.pth`，例如执行：\n"
        f"modelscope download --model gongjy/minimind-3-pytorch --local_dir \"{default_dir}\"\n"
        "或者使用 ModelScope/HuggingFace 手动下载 `full_sft_768.pth` 后放到上述路径。"
    )


def reward_model_download_message(paths: TutorialPaths | None = None) -> str:
    paths = paths or get_tutorial_paths()
    return (
        "未找到可用的奖励模型目录。\n"
        f"当前路径：{paths.reward_model_path}\n"
        "请先下载 `internlm2-1_8b-reward`，或者设置环境变量 `MINIMIND_REWARD_MODEL_PATH` 指向已下载目录。"
    )


def load_raw_samples(limit: int = 3) -> list[dict]:
    samples: list[dict] = []
    with get_tutorial_paths().dataset_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            samples.append(json.loads(line))
    return samples


class SimpleRLAIFDataset:
    def __init__(self, jsonl_path: str | Path, tokenizer, max_length: int | None = None, thinking_ratio: float = 0.0):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio
        self.samples: list[dict] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def create_chat_prompt(self, conversations: list[dict]) -> str:
        conversations = pre_processing_chat(conversations)
        use_thinking = random.random() < self.thinking_ratio
        prompt = self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            add_generation_prompt=True,
        )
        if self.max_length is None:
            return prompt
        token_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(token_ids) <= self.max_length:
            return prompt
        trimmed_ids = token_ids[-self.max_length :]
        return self.tokenizer.decode(trimmed_ids, skip_special_tokens=False)

    def __getitem__(self, index: int) -> dict[str, str]:
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample["conversations"])
        return {"prompt": prompt, "answer": ""}


def load_rlaif_dataset(tokenizer, max_length: int | None = None, thinking_ratio: float = 0.0) -> SimpleRLAIFDataset:
    return SimpleRLAIFDataset(
        str(get_tutorial_paths().dataset_path),
        tokenizer,
        max_length=max_length,
        thinking_ratio=thinking_ratio,
    )


def get_prompt_batch(
    tokenizer,
    batch_size: int = 2,
    start_index: int = 0,
    max_length: int | None = None,
    thinking_ratio: float = 0.0,
) -> list[str]:
    dataset = load_rlaif_dataset(tokenizer, max_length=max_length, thinking_ratio=thinking_ratio)
    prompts = []
    for idx in range(start_index, start_index + batch_size):
        prompts.append(dataset[idx % len(dataset)]["prompt"])
    return prompts


def tokenize_prompts(
    tokenizer,
    prompts: list[str],
    device: str,
    max_prompt_len: int | None = None,
) -> dict[str, torch.Tensor]:
    tokenizer_kwargs = dict(
        text=prompts,
        return_tensors="pt",
        padding=True,
        truncation=max_prompt_len is not None,
        return_token_type_ids=False,
        add_special_tokens=False,
    )
    if max_prompt_len is not None:
        tokenizer_kwargs["max_length"] = max_prompt_len
    encoded = tokenizer(**tokenizer_kwargs)
    return {k: v.to(device) for k, v in encoded.items()}


def build_tiny_model(
    tokenizer,
    device: str,
    hidden_size: int = 128,
    num_hidden_layers: int = 2,
    max_seq_len: int = 256,
) -> MiniMindForCausalLM:
    config = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        max_position_embeddings=max_seq_len,
        flash_attn=False,
        dropout=0.0,
    )
    return MiniMindForCausalLM(config).to(device)


def build_pretrained_model(tokenizer, device: str, weight_path: str | Path | None = None) -> MiniMindForCausalLM:
    weight_path = Path(weight_path) if weight_path else resolve_pretrained_weight_path()
    if weight_path is None or not weight_path.exists():
        raise FileNotFoundError(pretrained_download_message())

    config = MiniMindConfig(
        hidden_size=768,
        num_hidden_layers=8,
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=96,
        max_position_embeddings=32768,
        flash_attn=False,
        dropout=0.0,
    )
    model = MiniMindForCausalLM(config).to(device)
    state_dict = torch.load(str(weight_path), map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def load_policy_model(
    tokenizer,
    device: str,
    settings: LessonSettings | None = None,
    hidden_size: int = 128,
    num_hidden_layers: int = 2,
) -> tuple[MiniMindForCausalLM, Path | None]:
    settings = settings or DEFAULT_LESSON_SETTINGS
    if settings.model_init != "pretrained":
        raise ValueError("教程已移除随机初始化模型，请先下载预训练权重后运行。")
    weight_path = resolve_pretrained_weight_path()
    model = build_pretrained_model(tokenizer, device=device, weight_path=weight_path)
    return model, weight_path


def load_reward_model(device: str | None = None):
    device = device or auto_device()
    paths = get_tutorial_paths()
    reward_model_path = paths.reward_model_path
    if not reward_model_path.exists():
        raise FileNotFoundError(reward_model_download_message(paths))

    cache_key = (str(reward_model_path), device)
    if cache_key in _REWARD_MODEL_CACHE:
        return _REWARD_MODEL_CACHE[cache_key]

    dtype = torch.float16 if "cuda" in device else torch.float32
    reward_model = LMForRewardModel(str(reward_model_path), device=device, dtype=dtype)
    _REWARD_MODEL_CACHE[cache_key] = reward_model
    return reward_model


def load_lesson_assets(
    batch_size: int = 1,
    start_index: int = 0,
    device: str | None = None,
    settings: LessonSettings | None = None,
    hidden_size: int = 128,
    num_hidden_layers: int = 2,
) -> LessonAssets:
    settings = settings or DEFAULT_LESSON_SETTINGS
    device = device or auto_device()
    paths = get_tutorial_paths()
    tokenizer = load_tokenizer()
    model, weight_path = load_policy_model(
        tokenizer,
        device=device,
        settings=settings,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
    )
    prompts = get_prompt_batch(
        tokenizer,
        batch_size=batch_size,
        start_index=start_index,
        max_length=settings.dataset_max_length,
        thinking_ratio=settings.thinking_ratio,
    )
    return LessonAssets(
        tokenizer=tokenizer,
        model=model,
        prompts=prompts,
        settings=settings,
        paths=paths,
        weight_path=weight_path,
    )


@dataclass
class RolloutBatch:
    output_ids: torch.Tensor
    completion_ids: torch.Tensor
    completions: list[str]
    old_per_token_logps: torch.Tensor
    prompt_count: int
    num_generations: int


def rollout_batch(
    model: MiniMindForCausalLM,
    tokenizer,
    prompts: list[str],
    num_generations: int = 4,
    max_prompt_len: int | None = None,
    max_new_tokens: int = 32,
    temperature: float = 0.9,
    device: str | None = None,
) -> RolloutBatch:
    if device is None:
        device = next(model.parameters()).device.type
    prompt_inputs = tokenize_prompts(tokenizer, prompts, device=device, max_prompt_len=max_prompt_len)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=prompt_inputs["input_ids"],
            attention_mask=prompt_inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            num_return_sequences=num_generations,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        output_ids = output_ids.clone()
        prompt_len = prompt_inputs["input_ids"].shape[1]
        completion_ids = output_ids[:, prompt_len:].clone()
        old_per_token_logps = compute_per_token_logps(model, output_ids, completion_ids.shape[1]).detach()
    completions = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
    return RolloutBatch(
        output_ids=output_ids,
        completion_ids=completion_ids,
        completions=completions,
        old_per_token_logps=old_per_token_logps,
        prompt_count=len(prompts),
        num_generations=num_generations,
    )


def rep_penalty(text: str, n: int = 3, cap: float = 0.5) -> float:
    toks = re.findall(r"\w+|[^\w\s]", text.lower())
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams))


def simple_reward(prompt: str, response: str) -> float:
    reward = 0.0
    stripped = response.strip()
    reward += 0.4 if 16 <= len(stripped) <= 160 else -0.4
    reward += 0.2 if any(ch in stripped for ch in ["。", "！", "？", ".", "!", "?"]) else -0.1
    if stripped:
        unique_ratio = len(set(stripped)) / len(stripped)
        reward += 0.4 * (unique_ratio - 0.3)
        control_count = sum(1 for ch in stripped if ord(ch) < 32 and ch not in "\n\t")
        reward -= min(0.3, 0.1 * control_count)
    if "</think>" in response:
        think_part, answer_part = response.split("</think>", 1)
        reward += 0.3 if 8 <= len(think_part.strip()) <= 120 else -0.2
        reward += 0.2 if len(answer_part.strip()) >= 8 else -0.2
        reward += 0.1 if response.count("</think>") == 1 else -0.2
    reward -= rep_penalty(stripped)
    if "<|im_start|>" in response or "<|im_end|>" in response:
        reward -= 0.5
    if "请回答这个问题" in prompt and len(stripped) > 0:
        reward += 0.1
    return reward


def reward_batch(prompts: list[str], completions: list[str], num_generations: int) -> torch.Tensor:
    rewards = []
    for prompt_idx, prompt in enumerate(prompts):
        for gen_idx in range(num_generations):
            item_idx = prompt_idx * num_generations + gen_idx
            rewards.append(simple_reward(prompt, completions[item_idx]))
    return torch.tensor(rewards, dtype=torch.float32)


def parse_prompt_messages(prompt: str) -> list[dict[str, str]]:
    pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
    matches = re.findall(pattern, prompt, re.DOTALL)
    messages = [{"role": role, "content": content.strip()} for role, content in matches]
    return messages


def reward_batch_with_model(
    prompts: list[str],
    completions: list[str],
    num_generations: int,
    reward_model,
) -> torch.Tensor:
    rewards = []
    with torch.no_grad():
        for prompt_idx, prompt in enumerate(prompts):
            messages = parse_prompt_messages(prompt)
            for gen_idx in range(num_generations):
                item_idx = prompt_idx * num_generations + gen_idx
                response = completions[item_idx]
                rewards.append(float(reward_model.get_score(messages, response)))
    return torch.tensor(rewards, dtype=torch.float32)


def calculate_rewards(
    prompts: list[str],
    completions: list[str],
    num_generations: int,
    reward_model=None,
    device: str | None = None,
) -> RewardOutputs:
    reward_model = reward_model or load_reward_model(device=device)
    rule_rewards = reward_batch(prompts, completions, num_generations)
    model_rewards = reward_batch_with_model(prompts, completions, num_generations, reward_model=reward_model)
    total_rewards = rule_rewards + model_rewards
    return RewardOutputs(
        total_rewards=total_rewards,
        rule_rewards=rule_rewards,
        model_rewards=model_rewards,
    )


def group_advantages(rewards: torch.Tensor, num_generations: int, eps: float = 1e-4) -> torch.Tensor:
    grouped = rewards.view(-1, num_generations)
    means = grouped.mean(dim=1, keepdim=True)
    stds = grouped.std(dim=1, keepdim=True)
    return ((grouped - means) / (stds + eps)).reshape(-1)


def completion_mask(completion_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    is_eos = completion_ids == eos_token_id
    eos_idx = torch.full(
        (completion_ids.size(0),),
        completion_ids.size(1),
        dtype=torch.long,
        device=completion_ids.device,
    )
    has_eos = is_eos.any(dim=1)
    eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
    positions = torch.arange(completion_ids.size(1), device=completion_ids.device).unsqueeze(0)
    return (positions <= eos_idx.unsqueeze(1)).to(torch.float32)


def compute_policy_logps(model, output_ids: torch.Tensor, completion_len: int) -> torch.Tensor:
    logits = model(output_ids).logits[:, :-1, :]
    return F.log_softmax(logits, dim=-1).gather(2, output_ids[:, 1:].unsqueeze(-1)).squeeze(-1)[:, -completion_len:]


def compute_reference_logps(ref_model, output_ids: torch.Tensor, completion_len: int) -> torch.Tensor:
    with torch.no_grad():
        return compute_per_token_logps(ref_model, output_ids, completion_len)


def clone_reference_model(model: MiniMindForCausalLM) -> MiniMindForCausalLM:
    ref_model = copy.deepcopy(model).eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)
    return ref_model


def pretty_print_generations(
    prompts: list[str],
    completions: Iterable[str],
    rewards: torch.Tensor | None = None,
    num_generations: int = 4,
    prompt_char_limit: int | None = None,
) -> None:
    completions = list(completions)
    for prompt_idx, prompt in enumerate(prompts):
        print(f"\n[PROMPT {prompt_idx}]")
        prompt_text = prompt.replace("\n", "\\n")
        if prompt_char_limit is not None:
            prompt_text = prompt_text[:prompt_char_limit]
        print(safe_console_text(prompt_text))
        for gen_idx in range(num_generations):
            item_idx = prompt_idx * num_generations + gen_idx
            suffix = ""
            if rewards is not None:
                suffix = f" | reward={float(rewards[item_idx]):+.3f}"
            content = safe_console_text(repr(completions[item_idx][:140]))
            print(f"  - gen[{gen_idx}]{suffix}: {content}")
