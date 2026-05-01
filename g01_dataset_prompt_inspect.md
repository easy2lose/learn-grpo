# 第 01 节：先看懂 RLAIF 数据集和训练 Prompt

## 本节目标

在学 GRPO 之前，先搞清楚训练样本到底长什么样。  
如果连数据格式都没看懂，后面的“同一输入采多条回复”“组内奖励比较”“loss 反传”都会像空中楼阁。

本节只做三件事：

1. 读取 `minimind/dataset/rlaif.jsonl` 的原始样本。
2. 打印 `RLAIFDataset` 处理后的训练 prompt。
3. 确认下一节 `g02` 会拿哪一条样本做真实推理。

## 你会看到什么

- 原始 `jsonl` 一条样本里包含一个 `conversations` 列表。
- 最后一个 `assistant` 往往是空字符串，因为 RL 阶段不是拿“标准答案”做 teacher forcing，而是要让当前 policy 自己生成。
- `RLAIFDataset` 会把 `conversations[:-1]` 转成 chat template，并保留一个可继续生成的 assistant 开头。
- 当前脚本会固定展示一个演示样本，下一节 `g02` 会直接对这同一条样本做多次 rollout。

## 这一节比“零基础”多了什么

你第一次建立了下面这个映射：

`jsonl -> conversations -> chat template prompt -> tokenizer -> rollout 输入`

这一步是后面所有 GRPO 代码的真正起点。

## 关键理解

### 1. 为什么最后一条 assistant 是空的

因为 RL 阶段不再直接喂“正确答案”让模型模仿，而是：

1. 给出 prompt。
2. 让模型采样多条 completion。
3. 对 completion 打分。
4. 用奖励训练策略。

所以这里的数据集主要提供的是“起始上下文”，不是最终监督标签。

### 2. `RLAIFDataset` 负责什么

它不是做 reward，也不是做 loss。  
它只负责把原始对话组织成模型可以继续生成的 prompt。

### 3. 为什么这里就已经和 SFT 不一样了

SFT 常常会把完整 answer 也编码进输入，再通过 label mask 只训练 assistant 的 token。  
GRPO 这里不是这么干的。它只提供 prompt，然后把“回答”这件事交给 rollout 阶段。

## 和下一节的衔接

既然现在已经知道 prompt 从哪里来，下一节就该直接拿这条样本去问：

**同一个 prompt，为什么要一次生成多条回复？**

答案就是：GRPO 需要“组内比较”。

## 运行方式

```bash
python learn_grpo_modern_zh/g01_dataset_prompt_inspect.py
```

## 你应该重点观察

1. 原始样本里的角色顺序。
2. `TRAINING PROMPT` 打印结果中 `<|im_start|>` / `<|im_end|>` 的组织方式。
3. prompt 的最后是否停在 assistant 位置，准备继续生成。

## 与真实 `train_grpo.py` 的对应关系

这一节对应真实脚本里的这条主线：

- `RLAIFDataset(args.data_path, tokenizer, ...)`
- `batch['prompt']`
- `tokenizer(prompts, ...)`

也就是说，你现在看到的是完整训练脚本最前面的数据入口。

## 一句话总结

GRPO 训练的第一步不是“拿答案算 loss”，而是“把对话整理成一个等待模型继续作答的 prompt”。
