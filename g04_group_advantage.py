from __future__ import annotations

from common import (
    DEMO_SAMPLE_COUNT,
    DEMO_SAMPLE_INDEX,
    auto_device,
    calculate_rewards,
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
    print_title("GRPO 教程 04 | 组内标准化 advantage")
    print("device =", device)
    print("sample_index =", DEMO_SAMPLE_INDEX)
    print("sample_count =", DEMO_SAMPLE_COUNT)

    assets = load_lesson_assets(
        batch_size=DEMO_SAMPLE_COUNT,
        start_index=DEMO_SAMPLE_INDEX,
        device=device,
        settings=lesson_settings(
            model_init="pretrained",
            max_new_tokens=64,
            temperature=0.8,
        ),
    )
    tokenizer = assets.tokenizer
    model = assets.model
    prompts = assets.prompts
    reward_model = load_reward_model(device=device)

    rollout = rollout_batch(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        num_generations=4,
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
    ).total_rewards
    advantages = group_advantages(rewards, num_generations=rollout.num_generations)

    grouped_rewards = rewards.view(len(prompts), rollout.num_generations)
    grouped_adv = advantages.view(len(prompts), rollout.num_generations)

    print("================ PER GROUP STAT ================")
    for i in range(len(prompts)):
        reward_row = [f"{float(x):+.3f}" for x in grouped_rewards[i]]
        adv_row = [f"{float(x):+.3f}" for x in grouped_adv[i]]
        print(f"prompt[{i}] rewards     = {reward_row}")
        print(f"prompt[{i}] advantages = {adv_row}")
        print(
            f"prompt[{i}] mean={float(grouped_rewards[i].mean()):+.3f} "
            f"std={float(grouped_rewards[i].std()):+.3f}"
        )
        print("-" * 72)

    print("整体 advantage mean =", float(advantages.mean()))
    print("整体 advantage std  =", float(advantages.std()))

    print("\n结论:")
    print("1. GRPO 不依赖 critic，而是直接在同组样本内部做基线。")
    print("2. reward 高于组均值的样本 advantage 为正，低于组均值的为负。")
    print("3. 这一步把“绝对奖励”变成了“相对排序信号”。")


if __name__ == "__main__":
    main()
