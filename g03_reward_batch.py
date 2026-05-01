from __future__ import annotations

from common import (
    DEMO_SAMPLE_COUNT,
    DEMO_SAMPLE_INDEX,
    auto_device,
    calculate_rewards,
    get_tutorial_paths,
    lesson_settings,
    load_lesson_assets,
    load_reward_model,
    pretty_print_generations,
    print_title,
    rollout_batch,
    set_seed,
)


def main() -> None:
    set_seed(42)
    device = auto_device()
    print_title("GRPO 教程 03 | 对同一 prompt 的多条回复逐条打分")
    print("device =", device)
    print("sample_index =", DEMO_SAMPLE_INDEX)
    print("sample_count =", DEMO_SAMPLE_COUNT)
    print("reward_model_path =", get_tutorial_paths().reward_model_path)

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
    reward_outputs = calculate_rewards(
        prompts,
        rollout.completions,
        num_generations=rollout.num_generations,
        reward_model=reward_model,
        device=device,
    )
    rewards = reward_outputs.total_rewards

    pretty_print_generations(
        prompts,
        rollout.completions,
        rewards=rewards,
        num_generations=rollout.num_generations,
        prompt_char_limit=None,
    )

    grouped = rewards.view(len(prompts), rollout.num_generations)
    grouped_rule = reward_outputs.rule_rewards.view(len(prompts), rollout.num_generations)
    grouped_model = reward_outputs.model_rewards.view(len(prompts), rollout.num_generations)
    print("\n================ GROUPED REWARD TABLE ================")
    for i in range(len(prompts)):
        total_row = [f"{float(x):+.3f}" for x in grouped[i]]
        rule_row = [f"{float(x):+.3f}" for x in grouped_rule[i]]
        model_row = [f"{float(x):+.3f}" for x in grouped_model[i]]
        print(f"prompt[{i}] rule_rewards :", rule_row)
        print(f"prompt[{i}] model_rewards: {model_row}")
        print(f"prompt[{i}] total_rewards: {total_row} | mean = {float(grouped[i].mean()):+.3f}")
        print("-" * 72)

    print("\n结论:")
    print("1. reward 一定是逐条 completion 计算的，而不是只看 prompt。")
    print("2. 这一节已经使用 `规则奖励 + reward model` 的组合打分。")
    print("3. 有了同组多条总分，下一步才能做 group-relative advantage。")


if __name__ == "__main__":
    main()
