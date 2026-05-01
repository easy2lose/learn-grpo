from __future__ import annotations

import argparse
from pathlib import Path

import torch

from common import (
    auto_device,
    calculate_rewards,
    clone_reference_model,
    completion_mask,
    compute_policy_logps,
    compute_reference_logps,
    get_prompt_batch,
    group_advantages,
    lesson_settings,
    load_reward_model,
    load_tokenizer,
    load_policy_model,
    resolve_pretrained_weight_path,
    pretty_print_generations,
    print_title,
    rollout_batch,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tiny MiniMind GRPO training loop")
    parser.add_argument("--device", type=str, default=auto_device())
    parser.add_argument("--model_init", type=str, default="pretrained", choices=["pretrained"])
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_generations", type=int, default=3)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--dataset_max_length", type=int, default=None)
    parser.add_argument("--max_prompt_len", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--thinking_ratio", type=float, default=0.0)
    parser.add_argument("--save_path", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(42)
    print_title("GRPO 教程 07 | 微型完整训练循环")
    print(vars(args))

    settings = lesson_settings(
        model_init=args.model_init,
        dataset_max_length=args.dataset_max_length,
        prompt_max_length=args.max_prompt_len,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        thinking_ratio=args.thinking_ratio,
    )
    tokenizer = load_tokenizer()
    model, weight_path = load_policy_model(
        tokenizer,
        device=args.device,
        settings=settings,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
    )
    if args.model_init == "pretrained":
        print("weight_path =", weight_path or resolve_pretrained_weight_path())
    ref_model = clone_reference_model(model)
    reward_model = load_reward_model(device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        prompts = get_prompt_batch(
            tokenizer,
            batch_size=args.batch_size,
            start_index=(step - 1) * args.batch_size,
            max_length=settings.dataset_max_length,
            thinking_ratio=settings.thinking_ratio,
        )

        rollout = rollout_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            num_generations=args.num_generations,
            max_prompt_len=settings.prompt_max_length,
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
            device=args.device,
        )

        rewards = calculate_rewards(
            prompts,
            rollout.completions,
            num_generations=args.num_generations,
            reward_model=reward_model,
            device=args.device,
        ).total_rewards.to(args.device)
        advantages = group_advantages(rewards, num_generations=args.num_generations).to(args.device)

        per_token_logps = compute_policy_logps(model, rollout.output_ids, rollout.completion_ids.size(1))
        ref_per_token_logps = compute_reference_logps(ref_model, rollout.output_ids, rollout.completion_ids.size(1))
        mask = completion_mask(rollout.completion_ids, tokenizer.eos_token_id)

        ratio = torch.exp(per_token_logps - rollout.old_per_token_logps.to(args.device))
        clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
        kl_div = ref_per_token_logps - per_token_logps
        per_token_kl = kl_div.exp() - kl_div - 1.0

        per_token_loss1 = ratio * advantages.unsqueeze(1)
        per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
        per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl)
        loss = ((per_token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        avg_reward = float(rewards.mean())
        avg_adv = float(advantages.mean())
        avg_kl = float(((per_token_kl * mask).sum() / mask.sum().clamp_min(1.0)).detach())
        avg_len = float(mask.sum(dim=1).float().mean())

        print(
            f"step={step:02d} "
            f"reward={avg_reward:+.4f} "
            f"adv_mean={avg_adv:+.4f} "
            f"kl={avg_kl:.6f} "
            f"loss={float(loss.detach()):+.6f} "
            f"avg_len={avg_len:.2f}"
        )

        if step == 1 or step == args.steps:
            pretty_print_generations(
                prompts,
                rollout.completions,
                rewards=rewards.detach().cpu(),
                num_generations=args.num_generations,
                prompt_char_limit=None,
            )

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print("saved to:", save_path)

    print("\n训练结束。")
    print("这个脚本已经具备 `train_grpo.py` 的最核心骨架：")
    print("prompt -> rollout -> reward -> advantage -> old/new/ref logps -> KL -> loss -> backward")


if __name__ == "__main__":
    main()
