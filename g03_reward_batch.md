# 第 03 节：对多条 Completion 计算 Reward

## 本节目标

现在我们已经能对同一个 prompt 采样多条回复，下一步自然就是：

**怎么给这些回复打分？**

本节直接切到组合奖励：

- 规则奖励
- `internlm2-1_8b-reward`

## 这一节比上一节多了什么

上一节只停留在“我能采样多条回复”。  
这一节第一次把 completion 变成 reward 标量。

也就是说，数据流从：

`prompt -> completion`

推进成了：

`prompt -> completion -> reward`

## 为什么奖励是逐条 completion 计算

因为 GRPO 的优化目标本质上是：

“提升高奖励 completion 的概率，压低低奖励 completion 的概率”。

所以 reward 的基本粒度就是每一条生成结果，而不是整个 batch 只给一个总分。

## 为什么这里直接接 reward model

因为你已经把 `internlm2-1_8b-reward` 下载好了，所以这一节可以直接展示真实奖励模型如何参与打分。

当前教程里：

1. `common.py` 统一维护奖励模型路径。
2. `g03` 先计算规则奖励。
3. 再调用 reward model 打分。
4. 最后把两部分相加得到总 reward。

这和真实训练脚本已经非常接近了。

## 你会看到什么

脚本会打印：

- 同一个 prompt 的多条生成
- 每条生成对应的规则分、reward model 分、总分
- 每组 reward 的均值

这时你就已经能肉眼看出“哪些样本被偏好，哪些样本被压制”。

## 运行方式

```bash
python learn_grpo_modern_zh/g03_reward_batch.py
```

## 你应该重点观察

1. reward 是一维张量，但长度等于 `batch_size * num_generations`。
2. 同一组 completion 的 reward 会不同。
3. 有些 completion 即使表面相近，reward model 也会给出不同偏好分数；再叠加规则奖励后得到最终总分。

## 与下一节的衔接

只有 reward 还不够。  
GRPO 真正用来更新策略的不是原始 reward，而是：

**同组内标准化后的 advantage**。

## 与真实 `train_grpo.py` 的对应关系

本节对应真实脚本里的：

- `calculate_rewards(prompts, completions, reward_model)`

这一节已经和真实脚本的主思路一致：规则奖励与 reward model 分数相加。

## 一句话总结

reward 让模型知道“哪条 completion 更值得保留”，而 GRPO 的下一步会把这个绝对分数变成组内相对信号。
