from __future__ import annotations

from common import (
    DEMO_SAMPLE_COUNT,
    DEMO_SAMPLE_INDEX,
    auto_device,
    clone_reference_model,
    completion_mask,
    compute_policy_logps,
    compute_reference_logps,
    lesson_settings,
    load_lesson_assets,
    print_title,
    rollout_batch,
    set_seed,
)


def main() -> None:
    set_seed(42)
    device = auto_device()
    print_title("GRPO 教程 05 | old/new/ref logprob、completion mask 与 KL")
    print("device =", device)
    print("sample_index =", DEMO_SAMPLE_INDEX)
    print("sample_count =", DEMO_SAMPLE_COUNT)

    assets = load_lesson_assets(
        batch_size=DEMO_SAMPLE_COUNT,
        start_index=DEMO_SAMPLE_INDEX,
        device=device,
        settings=lesson_settings(
            model_init="pretrained",
            max_new_tokens=48,
            temperature=0.8,
        ),
    )
    tokenizer = assets.tokenizer
    model = assets.model
    ref_model = clone_reference_model(model)
    prompts = assets.prompts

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

    per_token_logps = compute_policy_logps(model, rollout.output_ids, rollout.completion_ids.size(1))
    ref_per_token_logps = compute_reference_logps(ref_model, rollout.output_ids, rollout.completion_ids.size(1))
    mask = completion_mask(rollout.completion_ids, tokenizer.eos_token_id)

    kl_div = ref_per_token_logps - per_token_logps
    per_token_kl = kl_div.exp() - kl_div - 1.0

    print("old_per_token_logps shape:", tuple(rollout.old_per_token_logps.shape))
    print("new_per_token_logps shape:", tuple(per_token_logps.shape))
    print("ref_per_token_logps shape:", tuple(ref_per_token_logps.shape))
    print("completion_mask shape:", tuple(mask.shape))
    print("per_token_kl shape:", tuple(per_token_kl.shape))

    sample_idx = 0
    print("\n================ SAMPLE 0 TOKEN VIEW ================")
    print("completion text:", repr(rollout.completions[sample_idx]))
    print("old logps first 8:", rollout.old_per_token_logps[sample_idx, :8].tolist())
    print("new logps first 8:", per_token_logps[sample_idx, :8].tolist())
    print("ref logps first 8:", ref_per_token_logps[sample_idx, :8].tolist())
    print("mask first 8     :", mask[sample_idx, :8].tolist())
    print("KL first 8       :", per_token_kl[sample_idx, :8].tolist())

    print("\n结论:")
    print("1. `old` 来自 rollout 当时的 policy；`new` 是当前带梯度的 policy；`ref` 是冻结参考策略。")
    print("2. completion mask 用来屏蔽 padding 和 eos 之后的位置。")
    print("3. KL 惩罚控制策略不要一下子偏离初始/SFT 策略太远。")


if __name__ == "__main__":
    main()
