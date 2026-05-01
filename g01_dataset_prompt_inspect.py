from __future__ import annotations

from common import (
    DEMO_SAMPLE_COUNT,       # 每次演示展示的样本数量
    DEMO_SAMPLE_INDEX,       # 当前演示使用的起始样本索引
    ROLLOUT_DEMO_SETTINGS,   # rollout 相关的配置信息（如 max_length 等）
    get_prompt_batch,        # 生成训练 prompt 的批量接口
    load_raw_samples,        # 加载原始 jsonl 数据样本的函数
    load_tokenizer,          # 加载模型 tokenizer 的函数
    print_title,             # 打印标题的格式化函数
    set_seed,                # 设置随机种子的函数
    summarize_length,        # 统计长度等的函数
)


def main() -> None:
    set_seed(42)
    print_title("GRPO 教程 01 | 先看懂 RLAIF 数据集和训练 prompt")

    raw_samples = load_raw_samples(limit=DEMO_SAMPLE_INDEX + DEMO_SAMPLE_COUNT)
    samples = raw_samples[DEMO_SAMPLE_INDEX : DEMO_SAMPLE_INDEX + DEMO_SAMPLE_COUNT]
    print("演示样本索引:", DEMO_SAMPLE_INDEX)
    print("一次展示样本数:", DEMO_SAMPLE_COUNT)
    print("dataset_max_length =", summarize_length(ROLLOUT_DEMO_SETTINGS.dataset_max_length))
    print("这些样本会在下一节 g02 中被直接送入模型做多次推理。")

    for sample_idx, sample in enumerate(samples, start=DEMO_SAMPLE_INDEX):
        print(f"\n================ RAW SAMPLE {sample_idx} ================")
        for turn_idx, turn in enumerate(sample["conversations"]):
            content = turn.get("content", "")
            print(f"[{turn_idx:02d}] role={turn['role']:<9} content={content[:120]!r}")

    tokenizer = load_tokenizer()
    prompts = get_prompt_batch(
        tokenizer,
        batch_size=DEMO_SAMPLE_COUNT,
        start_index=DEMO_SAMPLE_INDEX,
        max_length=ROLLOUT_DEMO_SETTINGS.dataset_max_length,
        thinking_ratio=ROLLOUT_DEMO_SETTINGS.thinking_ratio,
    )

    for prompt_idx, prompt in enumerate(prompts, start=DEMO_SAMPLE_INDEX):
        print(f"\n================ DATASET[{prompt_idx}] OUTPUT ================")
        print("返回字段:", ["prompt", "answer"])
        print("answer 字段当前值:", repr(""))

        print(f"\n================ TRAINING PROMPT {prompt_idx} ================")
        print(prompt)

        token_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        print(f"\n================ TOKEN STAT {prompt_idx} ================")
        print("token 数量:", len(token_ids))
        print("前 40 个 token id:", token_ids[:40])
        print("最后 40 个 token id:", token_ids[-40:])

    print("\n结论:")
    print("1. `rlaif.jsonl` 里存的是多轮 conversations。")
    print("2. `RLAIFDataset` 训练时不会把最后一个空 assistant 当监督标签。")
    print("3. 它会把 conversations[:-1] 渲染成一个可继续生成的 prompt。")
    print("4. 下一节 g02 会直接拿这些样本的 prompt 做多次 rollout。")


if __name__ == "__main__":
    main()
