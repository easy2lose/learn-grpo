# 第 02 节：同一个 Prompt 为什么要采样多条回复

## 本节目标

让学生第一次亲眼看到：

1. `g01` 里刚刚看到的那条样本，会在这里被真实模型直接推理。
2. 同一个 prompt 可以采出多条 completion。
3. GRPO 的一个“训练组”就是这些 completion。
4. rollout 阶段除了文本，还会产出后面算 loss 要用的 `old_per_token_logps`。

## 这一节比上一节多了什么

上一节只停留在“prompt 长什么样”。  
这一节第一次把 prompt 喂给一个 `MiniMindForCausalLM`，真正做采样。

新增内容有三项：

1. 从 `common.py` 统一入口加载 `MiniMind` 的 tokenizer、数据路径和 `full_sft_768.pth` 权重。
2. 调用 `generate()` 对同一个 prompt 采样 4 条回复。
3. 保存 rollout 时的旧策略 token logprob。

## 为什么要多采样

GRPO 的关键不是“单条答案好不好”，而是：

**同一题下，哪条答案相对更好。**

如果只采一条，就没有组内比较，也就很难做 group-relative advantage。

## 关键张量

### `output_ids`

完整序列，等于：

`prompt_ids + completion_ids`

### `completion_ids`

只保留模型新生成的那一段 token。  
后面的 reward、logprob、KL、mask，基本都围绕它展开。

### `old_per_token_logps`

这是 rollout 当下那一版策略对已生成 token 的旧概率。  
之后做更新时，我们会重新前向一次得到 `new_per_token_logps`，再算 ratio：

`exp(new_logp - old_logp)`

## 这一节现在默认加载真实权重

当前代码会优先加载本地可用的 `full_sft_768.pth`，这样学生看到的是一个真实 SFT 模型对同一 prompt 的多次采样，而不是随机初始化模型的乱码输出。

这样做有两个好处：

- 更容易观察“同一 prompt 的多样性”
- 更贴近真实 `train_grpo.py` 中 policy rollout 的行为

如果本地没有权重，脚本会直接报错并提示学生先下载 `full_sft_768.pth`，不再回退到随机初始化模型。

## 运行方式

```bash
python learn_grpo_modern_zh/g02_multi_sample_rollout.py
```

## 你应该重点观察

1. `prompt_count=1` 但 `completion_ids` 的 batch 维却是 4。
2. 同一个 prompt 下的 4 条 completion 并不完全相同。
3. `old_per_token_logps` 的形状和 `completion_ids` 对齐。

## 与真实 `train_grpo.py` 的对应关系

本节对应：

- `rollout_engine.rollout(...)`
- `outputs`
- `completion_ids`
- `completions`
- `old_per_token_logps`

也就是主训练循环里 rollout 的整块逻辑。

## 一句话总结

GRPO 不是“出一道题，答一次”，而是“出一道题，同策略答一组，再在组内比较谁更好”。
