# 第 05 节：old/new/ref logprob、Completion Mask 与 KL 惩罚

## 本节目标

前面我们已经有了：

- completion
- reward
- advantage

但还差一大块：  
**策略更新到底依据什么概率量？**

这一节专门拆开三个最容易让初学者混淆的对象：

1. `old_per_token_logps`
2. `new_per_token_logps`
3. `ref_per_token_logps`

同时解释：

- 为什么需要 `completion_mask`
- 为什么要加 KL 惩罚

## 这一节比上一节多了什么

上一节只有标量奖励和 advantage。  
这一节第一次把“概率空间”接回来。

新增内容：

1. 当前策略重新前向，得到 `new logps`
2. 冻结参考策略前向，得到 `ref logps`
3. 基于 eos 位置构造 `completion mask`
4. 计算每个 token 的 KL 项

## 三种 logprob 分别是什么

### `old logps`

rollout 当时采样这些 token 时，旧策略给它们的 log probability。  
它在 ratio 里作为分母对应的旧策略项。

### `new logps`

当前这次带梯度前向算出来的 log probability。  
它会参与反向传播。

### `ref logps`

冻结参考模型给同样 token 的 log probability。  
它主要用来衡量“当前策略有没有偏离参考分布太远”。

## 为什么是 per-token 而不是整句一个分数

因为 LLM 是按 token 自回归生成的。  
真实训练中，loss 往往也是逐 token 计算后再沿 completion 区间平均。

## 为什么要有 completion mask

completion 张量通常会因为 batch 对齐而 padding。  
有些样本会提前遇到 eos，有些不会。

如果不做 mask：

- padding 会污染 loss
- eos 之后的无效位置也会被错误计入 KL 和策略损失

## 为什么要加 KL

没有 KL 时，策略可能非常快地偏离初始/SFT 策略，训练容易不稳定。  
KL 的作用更像一个“橡皮筋”：

- reward 想把模型往某个方向拉
- ref policy 想把模型拉回一个相对安全的分布附近

## 运行方式

```bash
python learn_grpo_modern_zh/g05_logprob_and_kl.py
```

## 你应该重点观察

1. `old/new/ref` 三者形状一致。
2. `completion_mask` 形状与 `completion_ids` 对齐。
3. `per_token_kl` 是逐 token 的，不是整句一个标量。

## 与真实 `train_grpo.py` 的对应关系

本节对应真实脚本里的：

- `per_token_logps`
- `ref_per_token_logps`
- `completion_mask`
- `kl_div`
- `per_token_kl`

这部分正是把“奖励学习”变成“受约束策略优化”的关键桥梁。

## 一句话总结

reward 负责告诉模型“往哪儿去”，KL 负责告诉模型“别跑太猛”，而三套 logprob 就是把这两股力量落成可微分公式的基础。
