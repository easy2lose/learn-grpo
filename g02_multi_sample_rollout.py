from __future__ import annotations

from common import (
    DEMO_SAMPLE_COUNT,
    DEMO_SAMPLE_INDEX,
    ROLLOUT_DEMO_SETTINGS,
    auto_device,
    load_lesson_assets,
    pretty_print_generations,
    print_title,
    rollout_batch,
    set_seed,
    summarize_length,
)


def main() -> None:
    set_seed(42)
    device = auto_device()
    print_title("GRPO 教程 02 | 同一个 prompt 采样多条回复")
    print("device =", device)

    assets = load_lesson_assets(
        batch_size=DEMO_SAMPLE_COUNT,
        start_index=DEMO_SAMPLE_INDEX,
        device=device,
        settings=ROLLOUT_DEMO_SETTINGS,
    )
    tokenizer = assets.tokenizer
    model = assets.model
    prompts = assets.prompts
    print("sample_index =", DEMO_SAMPLE_INDEX)
    print("sample_count =", DEMO_SAMPLE_COUNT)
    print("weight_path =", assets.weight_path)
    print("dataset_max_length =", summarize_length(assets.settings.dataset_max_length))
    print("prompt_max_length =", summarize_length(assets.settings.prompt_max_length))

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

    print("prompt 条数:", rollout.prompt_count)
    print("每个 prompt 的采样条数:", rollout.num_generations)
    print("output_ids shape:", tuple(rollout.output_ids.shape))
    print("completion_ids shape:", tuple(rollout.completion_ids.shape))
    print("old_per_token_logps shape:", tuple(rollout.old_per_token_logps.shape))

    pretty_print_generations(prompts, rollout.completions, num_generations=rollout.num_generations)

    print("\n结论:")
    print("1. GRPO 不是一条 prompt 只采一条回复，而是一组回复。")
    print("2. 一组回复共享同一个 prompt，后面才能做组内比较。")
    print("3. `old_per_token_logps` 是 rollout 时策略对这些 token 的旧概率。")


if __name__ == "__main__":
    main()
