from __future__ import annotations

import torch

from common import (
    DEMO_SAMPLE_COUNT,
    DEMO_SAMPLE_INDEX,
    auto_device,
    calculate_rewards,
    clone_reference_model,
    completion_mask,
    compute_policy_logps,
    compute_reference_logps,
    group_advantages,
    lesson_settings,
    load_lesson_assets,
    load_reward_model,
    print_title,
    rollout_batch,
    set_seed,
)


def main() -> None:
    set_seed(42)
    device = auto_device()
    print_title("GRPO 教程 06 | 拼出 loss 并做一次反向传播")
    print("device =", device)
    print("sample_index =", DEMO_SAMPLE_INDEX)
    print("sample_count =", DEMO_SAMPLE_COUNT)

    assets = load_lesson_assets(
        batch_size=DEMO_SAMPLE_COUNT,
        start_index=DEMO_SAMPLE_INDEX,
        device=device,
        settings=lesson_settings(
            model_init="pretrained",
            max_new_tokens=32,
            temperature=0.8,
        ),
    )
    tokenizer = assets.tokenizer
    model = assets.model
    ref_model = clone_reference_model(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    prompts = assets.prompts
    reward_model = load_reward_model(device=device)

    rollout = rollout_batch(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        num_generations=3,
        max_prompt_len=assets.settings.prompt_max_length,
        max_new_tokens=assets.settings.max_new_tokens,
        temperature=assets.settings.temperature,
        device=device,
    )
    rewards = calculate_rewards(
        prompts,
        rollout.completions,
        num_generations=rollout.num_generations,
        reward_model=reward_model,
        device=device,
    ).total_rewards.to(device)
    advantages = group_advantages(rewards, num_generations=rollout.num_generations).to(device)

    per_token_logps = compute_policy_logps(model, rollout.output_ids, rollout.completion_ids.size(1))
    ref_per_token_logps = compute_reference_logps(ref_model, rollout.output_ids, rollout.completion_ids.size(1))
    mask = completion_mask(rollout.completion_ids, tokenizer.eos_token_id)

    beta = 0.02
    epsilon = 0.2

    ratio = torch.exp(per_token_logps - rollout.old_per_token_logps.to(device))
    clipped_ratio = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)
    kl_div = ref_per_token_logps - per_token_logps
    per_token_kl = kl_div.exp() - kl_div - 1.0

    per_token_loss1 = ratio * advantages.unsqueeze(1)
    per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
    per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - beta * per_token_kl)
    loss = ((per_token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).mean()

    optimizer.zero_grad()
    loss.backward()

    grad_norm_sq = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm_sq += float(param.grad.detach().float().pow(2).sum())
    grad_norm = grad_norm_sq ** 0.5
    optimizer.step()

    print("rewards:", [round(float(x), 4) for x in rewards])
    print("advantages:", [round(float(x), 4) for x in advantages])
    print("ratio mean:", float(ratio.mean().detach()))
    print("kl mean:", float(((per_token_kl * mask).sum() / mask.sum().clamp_min(1.0)).detach()))
    print("loss:", float(loss.detach()))
    print("grad_norm:", grad_norm)

    print("\n结论:")
    print("1. 到这一步，GRPO 的核心公式已经完整落地成可反传张量图。")
    print("2. 因为 `old_logps` 被 detach，虽然 ratio 初值常常接近 1，但梯度依然会流向 `new_logps`。")
    print("3. 真实训练脚本在这一层之上再加 DDP、保存、日志和更强的 reward。")


if __name__ == "__main__":
    main()
