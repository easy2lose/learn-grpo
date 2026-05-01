from __future__ import annotations

import argparse
import math
import re
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

from common import (
    ROOT_DIR,
    SimpleRLAIFDataset,
    auto_device,
    get_tutorial_paths,
    parse_prompt_messages,
    pretrained_download_message,
    print_title,
    resolve_pretrained_weight_path,
    reward_model_download_message,
)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.rollout_engine import compute_per_token_logps, create_rollout_engine
from trainer.trainer_utils import (
    LMForRewardModel,
    Logger,
    SkipBatchSampler,
    init_distributed_mode,
    is_main_process,
    lm_checkpoint,
    setup_seed,
)

warnings.filterwarnings("ignore")


@dataclass
class RewardBreakdown:
    total_rewards: torch.Tensor
    rule_rewards: torch.Tensor
    model_rewards: torch.Tensor


def rep_penalty(text: str, n: int = 3, cap: float = 0.5) -> float:
    toks = re.findall(r"\w+|[^\w\s]", text.lower())
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams))


def calculate_train_grpo_rewards(
    prompts: list[str],
    responses: list[str],
    num_generations: int,
    reward_model,
    device: str,
) -> RewardBreakdown:
    rule_rewards = torch.zeros(len(responses), device=device)
    reward_model_scores: list[float] = []

    with torch.no_grad():
        for prompt_idx, prompt in enumerate(prompts):
            messages = parse_prompt_messages(prompt)
            for gen_idx in range(num_generations):
                response_idx = prompt_idx * num_generations + gen_idx
                response = responses[response_idx]
                answer = response

                rule_rewards[response_idx] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
                if "</think>" in response:
                    thinking_content, answer_content = response.split("</think>", 1)
                    rule_rewards[response_idx] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5
                    rule_rewards[response_idx] += 0.25 if response.count("</think>") == 1 else -0.25
                    answer = answer_content.strip()
                rule_rewards[response_idx] -= rep_penalty(answer)

                reward_model_scores.append(float(reward_model.get_score(messages, answer)))

    model_rewards = torch.tensor(reward_model_scores, device=device, dtype=torch.float32)
    total_rewards = rule_rewards + model_rewards
    return RewardBreakdown(
        total_rewards=total_rewards,
        rule_rewards=rule_rewards,
        model_rewards=model_rewards,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_tutorial_paths()
    parser = argparse.ArgumentParser(description="GRPO tutorial 08 full train_grpo flow")
    parser.add_argument("--save_dir", type=str, default=str(ROOT_DIR / "out"), help="模型保存目录")
    parser.add_argument("--checkpoint_dir", type=str, default=str(ROOT_DIR / "checkpoints"), help="断点续训目录")
    parser.add_argument("--save_weight", type=str, default="grpo", help="保存权重前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="初始学习率")
    parser.add_argument("--device", type=str, default=auto_device(), help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"], help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=10, help="模型保存间隔")
    parser.add_argument("--hidden_size", type=int, default=768, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", type=int, default=8, help="隐藏层数量")
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1], help="是否使用 MoE 架构")
    parser.add_argument("--max_seq_len", type=int, default=768, help="Prompt 最大长度")
    parser.add_argument("--max_gen_len", type=int, default=1024, help="生成最大长度")
    parser.add_argument("--data_path", type=str, default=str(paths.dataset_path), help="RLAIF 数据路径")
    parser.add_argument("--tokenizer_path", type=str, default=str(paths.tokenizer_path), help="Tokenizer 路径")
    parser.add_argument("--num_generations", type=int, default=6, help="每个 prompt 的采样数")
    parser.add_argument("--beta", type=float, default=0.1, help="KL 惩罚系数")
    parser.add_argument("--loss_type", type=str, default="cispo", choices=["grpo", "cispo"], help="loss 类型")
    parser.add_argument("--epsilon", type=float, default=0.2, help="GRPO 的 PPO clip epsilon")
    parser.add_argument("--epsilon_high", type=float, default=5.0, help="CISPO ratio 上界")
    parser.add_argument("--from_weight", type=str, default="full_sft", help="基于哪个权重训练")
    parser.add_argument("--weight_path", type=str, default="", help="显式指定初始权重路径")
    parser.add_argument("--reward_model_path", type=str, default=str(paths.reward_model_path), help="Reward 模型路径")
    parser.add_argument("--from_resume", type=int, default=0, choices=[0, 1], help="是否自动检测并续训")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用 swanlab 记录")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-GRPO", help="实验项目名")
    parser.add_argument("--use_compile", type=int, default=0, choices=[0, 1], help="是否使用 torch.compile")
    parser.add_argument("--debug_mode", action="store_true", help="是否打印调试采样")
    parser.add_argument("--debug_interval", type=int, default=20, help="调试打印间隔")
    parser.add_argument("--trace_updates", action="store_true", help="每次参数更新时打印 rollout、奖励分解和 loss")
    parser.add_argument("--thinking_ratio", type=float, default=0.9, help="按概率开启 thinking")
    parser.add_argument("--rollout_engine", type=str, default="torch", choices=["torch", "sglang"], help="rollout 引擎")
    parser.add_argument("--sglang_base_url", type=str, default="http://localhost:8996", help="SGLang 服务地址")
    parser.add_argument("--sglang_model_path", type=str, default=str(paths.tokenizer_path), help="SGLang tokenizer 路径")
    parser.add_argument("--sglang_shared_path", type=str, default=str(ROOT_DIR / "sglang_ckpt_grpo"), help="SGLang 共享目录")
    return parser


def resolve_initial_weight_path(args: argparse.Namespace) -> Path:
    if args.weight_path:
        path = Path(args.weight_path)
    elif args.from_weight == "full_sft":
        path = resolve_pretrained_weight_path(get_tutorial_paths())
        if path is None:
            raise FileNotFoundError(pretrained_download_message())
    else:
        moe_suffix = "_moe" if args.use_moe else ""
        path = Path(args.save_dir) / f"{args.from_weight}_{args.hidden_size}{moe_suffix}.pth"
    if not path.exists():
        raise FileNotFoundError(f"未找到初始权重：{path}")
    return path


def build_lm_config(args: argparse.Namespace, tokenizer) -> MiniMindConfig:
    max_seq_len = args.max_seq_len + args.max_gen_len
    return MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_seq_len=max_seq_len,
        max_position_embeddings=max_seq_len,
        flash_attn=False,
        dropout=0.0,
    )


def load_model_from_weight(
    config: MiniMindConfig,
    weight_path: Path,
    device: str,
) -> MiniMindForCausalLM:
    model = MiniMindForCausalLM(config).to(device)
    state_dict = torch.load(str(weight_path), map_location=device)
    model.load_state_dict(state_dict, strict=False)
    return model


def build_autocast_context(device: str, dtype_name: str):
    if "cuda" not in device:
        return nullcontext()
    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    return torch.cuda.amp.autocast(dtype=dtype)


def log_debug_samples(
    step: int,
    prompts: list[str],
    completions: list[str],
    reward_outputs: RewardBreakdown,
    num_generations: int,
) -> None:
    for prompt_idx, prompt in enumerate(prompts):
        Logger(f"[DEBUG] step={step}, sample[{prompt_idx}]")
        Logger("-" * 100)
        Logger(f"{'=' * 30} [DEBUG] sample[{prompt_idx}] CONTEXT_BEGIN {'=' * 30}")
        Logger(prompt)
        Logger(f"{'=' * 31} [DEBUG] sample[{prompt_idx}] CONTEXT_END {'=' * 31}")
        for gen_idx in range(num_generations):
            idx = prompt_idx * num_generations + gen_idx
            Logger(f"{'=' * 28} [DEBUG] gen[{gen_idx}] RESPONSE_BEGIN {'=' * 28}")
            Logger(completions[idx])
            Logger(f"{'=' * 29} [DEBUG] gen[{gen_idx}] RESPONSE_END {'=' * 29}")
            Logger(
                f"[DEBUG] gen[{gen_idx}] "
                f"rule_reward={float(reward_outputs.rule_rewards[idx]):+.4f} "
                f"model_reward={float(reward_outputs.model_rewards[idx]):+.4f} "
                f"total_reward={float(reward_outputs.total_rewards[idx]):+.4f}"
            )
        Logger("=" * 100)


def log_update_trace(
    *,
    step: int,
    epoch: int,
    prompts: list[str],
    completions: list[str],
    reward_outputs: RewardBreakdown,
    num_generations: int,
    policy_loss: float,
    loss: float,
) -> None:
    Logger(f"[TRACE] epoch={epoch + 1} step={step} policy_loss={policy_loss:+.6f} loss={loss:+.6f}")
    for prompt_idx, prompt in enumerate(prompts):
        Logger(f"[TRACE] prompt[{prompt_idx}]")
        Logger(prompt)
        for gen_idx in range(num_generations):
            idx = prompt_idx * num_generations + gen_idx
            Logger(f"[TRACE] prompt[{prompt_idx}] gen[{gen_idx}] completion:")
            Logger(completions[idx])
            Logger(
                f"[TRACE] prompt[{prompt_idx}] gen[{gen_idx}] "
                f"rule_reward={float(reward_outputs.rule_rewards[idx]):+.4f} "
                f"model_reward={float(reward_outputs.model_rewards[idx]):+.4f} "
                f"total_reward={float(reward_outputs.total_rewards[idx]):+.4f}"
            )
        Logger("-" * 100)


def save_training_state(
    model,
    optimizer,
    scheduler,
    lm_config: MiniMindConfig,
    args: argparse.Namespace,
    epoch: int,
    step: int,
    wandb,
) -> None:
    model.eval()
    moe_suffix = "_moe" if lm_config.use_moe else ""
    save_path = Path(args.save_dir) / f"{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    raw_model = getattr(raw_model, "_orig_mod", raw_model)
    state_dict = raw_model.state_dict()
    torch.save({k: v.half().cpu() for k, v in state_dict.items()}, save_path)
    lm_checkpoint(
        lm_config,
        weight=args.save_weight,
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        step=step,
        wandb=wandb,
        save_dir=str(Path(args.checkpoint_dir)),
        scheduler=scheduler,
    )
    model.train()


def grpo_train_epoch(
    *,
    args: argparse.Namespace,
    epoch: int,
    loader,
    total_steps: int,
    tokenizer,
    model,
    optimizer,
    scheduler,
    ref_model,
    reward_model,
    rollout_engine,
    autocast_ctx,
    lm_config: MiniMindConfig,
    start_step: int = 0,
    wandb=None,
) -> None:
    step = start_step
    for step, batch in enumerate(loader, start=start_step + 1):
        prompts = batch["prompt"]
        prompt_inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
            padding_side="left",
            add_special_tokens=False,
        ).to(args.device)
        if args.max_seq_len:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -args.max_seq_len :]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -args.max_seq_len :]

        rollout_result = rollout_engine.rollout(
            prompt_ids=prompt_inputs["input_ids"],
            attention_mask=prompt_inputs["attention_mask"],
            num_generations=args.num_generations,
            max_new_tokens=args.max_gen_len,
            temperature=0.8,
        )
        outputs = rollout_result.output_ids
        completion_ids = rollout_result.completion_ids
        completions = rollout_result.completions
        old_per_token_logps = rollout_result.per_token_logps.to(args.device)

        model_unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
        with autocast_ctx:
            if args.rollout_engine == "sglang" or lm_config.use_moe:
                result = model_unwrapped(outputs)
                aux_loss = result.aux_loss if lm_config.use_moe else torch.tensor(0.0, device=args.device)
                logits = result.logits[:, :-1, :]
                per_token_logps = F.log_softmax(logits, dim=-1).gather(
                    2, outputs[:, 1:].unsqueeze(-1)
                ).squeeze(-1)[:, -completion_ids.size(1) :]
            else:
                aux_loss = torch.tensor(0.0, device=args.device)
                per_token_logps = rollout_result.per_token_logps.to(args.device)

        with torch.no_grad():
            ref_per_token_logps = compute_per_token_logps(ref_model, outputs, completion_ids.size(1))
        reward_outputs = calculate_train_grpo_rewards(
            prompts,
            completions,
            num_generations=args.num_generations,
            reward_model=reward_model,
            device=args.device,
        )
        rewards = reward_outputs.total_rewards

        if args.debug_mode and is_main_process() and step % args.debug_interval == 0:
            log_debug_samples(step, prompts, completions, reward_outputs, args.num_generations)

        grouped_rewards = rewards.view(-1, args.num_generations)
        mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
        std_r = grouped_rewards.std(dim=1).repeat_interleave(args.num_generations)
        advantages = (rewards - mean_r) / (std_r + 1e-4)

        is_eos = completion_ids == tokenizer.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=args.device)
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
        completion_mask = (
            torch.arange(is_eos.size(1), device=args.device).expand(is_eos.size(0), -1) <= eos_idx.unsqueeze(1)
        ).int()

        kl_div = ref_per_token_logps - per_token_logps
        per_token_kl = torch.exp(kl_div) - kl_div - 1
        ratio = torch.exp(per_token_logps - old_per_token_logps)
        if args.loss_type == "cispo":
            clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()
            per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - args.beta * per_token_kl)
        else:
            clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
            per_token_loss1 = ratio * advantages.unsqueeze(1)
            per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
            per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl)
        policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        loss = (policy_loss + aux_loss) / args.accumulation_steps
        loss.backward()

        if step % args.accumulation_steps == 0:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if args.trace_updates and is_main_process():
                log_update_trace(
                    step=step,
                    epoch=epoch,
                    prompts=prompts,
                    completions=completions,
                    reward_outputs=reward_outputs,
                    num_generations=args.num_generations,
                    policy_loss=float(policy_loss.detach()),
                    loss=float(loss.detach() * args.accumulation_steps),
                )
            if is_main_process() and step % args.save_interval == 0:
                rollout_engine.update_policy(model)

        if step % args.log_interval == 0 or step == total_steps:
            policy_loss_val = float(loss.item() * args.accumulation_steps)
            avg_reward_val = float(rewards.mean().item())
            avg_len_val = float(completion_mask.sum(dim=1).float().mean().item())
            kl_ref_val = float(
                ((ref_per_token_logps - per_token_logps) * completion_mask).sum().item() / completion_mask.sum().item()
            )
            advantages_mean_val = float(advantages.mean().item())
            advantages_std_val = float(advantages.std().item())
            current_lr = float(optimizer.param_groups[0]["lr"])

            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{total_steps}), "
                f"Reward: {avg_reward_val:.4f}, KL_ref: {kl_ref_val:.4f}, "
                f"Adv Std: {advantages_std_val:.4f}, Adv Mean: {advantages_mean_val:.4f}, "
                f"Actor Loss: {policy_loss_val:.4f}, Avg Response Len: {avg_len_val:.2f}, Learning Rate: {current_lr:.8f}"
            )

            if wandb and is_main_process():
                wandb.log(
                    {
                        "reward": avg_reward_val,
                        "kl_ref": kl_ref_val,
                        "advantages_std": advantages_std_val,
                        "advantages_mean": advantages_mean_val,
                        "policy_loss": policy_loss_val,
                        "avg_response_len": avg_len_val,
                        "learning_rate": current_lr,
                    }
                )

        if (step % args.save_interval == 0 or step == total_steps) and is_main_process():
            save_training_state(model, optimizer, scheduler, lm_config, args, epoch, step, wandb)

    if step > start_step and step % args.accumulation_steps != 0:
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if args.trace_updates and is_main_process():
            log_update_trace(
                step=step,
                epoch=epoch,
                prompts=prompts,
                completions=completions,
                reward_outputs=reward_outputs,
                num_generations=args.num_generations,
                policy_loss=float(policy_loss.detach()),
                loss=float(loss.detach() * args.accumulation_steps),
            )
        if is_main_process() and step % args.save_interval == 0:
            rollout_engine.update_policy(model)


def main() -> None:
    args = build_arg_parser().parse_args()
    print_title("GRPO 教程 08 | 按当前风格完整复现 train_grpo.py")
    print(vars(args))

    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    rank = dist.get_rank() if dist.is_initialized() else 0
    setup_seed(42 + rank)

    save_dir = Path(args.save_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    tokenizer.padding_side = "left"

    weight_path = resolve_initial_weight_path(args)
    if not Path(args.reward_model_path).exists():
        raise FileNotFoundError(reward_model_download_message())

    lm_config = build_lm_config(args, tokenizer)
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir=str(checkpoint_dir)) if args.from_resume == 1 else None
    autocast_ctx = build_autocast_context(args.device, args.dtype)

    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb  # type: ignore

        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        resume = "must" if wandb_id else None
        run_name = f"MiniMind-GRPO-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=run_name, id=wandb_id, resume=resume)

    model = load_model_from_weight(lm_config, weight_path=weight_path, device=args.device)
    ref_model = load_model_from_weight(lm_config, weight_path=weight_path, device=args.device)
    ref_model = ref_model.eval().requires_grad_(False)

    reward_dtype = torch.float16 if "cuda" in args.device else torch.float32
    reward_model = LMForRewardModel(args.reward_model_path, device=args.device, dtype=reward_dtype)
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )

    train_ds = SimpleRLAIFDataset(
        args.data_path,
        tokenizer,
        max_length=args.max_seq_len,
        thinking_ratio=args.thinking_ratio,
    )
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
    iters = len(loader_for_count)
    total_optimizer_steps = math.ceil(iters / args.accumulation_steps) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)

    start_epoch = 0
    start_step = 0
    if ckp_data:
        model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        scheduler.load_state_dict(ckp_data["scheduler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    if args.use_compile == 1:
        model = torch.compile(model)
        Logger("torch.compile enabled")
        rollout_engine.update_policy(model)
    if dist.is_initialized():
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        model = DistributedDataParallel(model, device_ids=[local_rank])
    if is_main_process():
        rollout_engine.update_policy(model)

    print("weight_path =", weight_path)
    print("dataset_path =", args.data_path)
    print("reward_model_path =", args.reward_model_path)
    print("rollout_engine =", args.rollout_engine)

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0:
            Logger(f"Epoch [{epoch + 1}/{args.epochs}]: 跳过前 {start_step} 个 step，从 step {start_step + 1} 开始")
            total_steps = len(loader) + skip
        else:
            total_steps = len(loader)

        grpo_train_epoch(
            args=args,
            epoch=epoch,
            loader=loader,
            total_steps=total_steps,
            tokenizer=tokenizer,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            ref_model=ref_model,
            reward_model=reward_model,
            rollout_engine=rollout_engine,
            autocast_ctx=autocast_ctx,
            lm_config=lm_config,
            start_step=skip,
            wandb=wandb,
        )

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
