# 第 06 节：把 GRPO Loss 拼出来并反传一步

## 本节目标

这一节是整套教程最关键的一步。  
前面各个零件现在要正式合体：

- rollout 得到 completion 与 old logps
- 组合 reward 变成 advantage
- 当前 policy 得到 new logps
- reference policy 提供 KL 约束
- completion mask 屏蔽无效 token
- 最后组成 GRPO loss 并 `backward()`

## 这一节比上一节多了什么

上一节还处在“看张量”的阶段。  
这一节第一次真正进行参数更新。

新增内容：

1. 计算 ratio = `exp(new - old)`
2. 引入 clip
3. 引入 KL 惩罚项
4. 聚合成每 token loss、每样本 loss、最终 batch loss
5. 反向传播并执行一次优化器更新

## 公式直觉

本节用的是更接近 PPO/GRPO 教学版的形式：

`loss = - (min(ratio * A, clip(ratio) * A) - beta * KL)`

它的含义可以直观理解成：

1. `ratio * A`：高 advantage 的样本，想把概率往上推；低 advantage 的样本，想把概率往下压。
2. `clip(ratio)`：限制单次更新不要太激进。
3. `beta * KL`：惩罚偏离参考策略太远。

## 为什么 ratio 初始通常接近 1，但仍然有梯度

这是很多人第一次看 PPO/GRPO 代码时最困惑的点。

因为 rollout 往往就是用当前 policy 采的，所以数值上：

`new_logps ≈ old_logps`

于是：

`ratio ≈ 1`

但 `old_logps` 是 detach 的常量，`new_logps` 是带梯度的变量。  
所以虽然前向值接近 1，反向时梯度仍然会沿着 `new_logps` 回传。

## 为什么最后要按 completion 长度做平均

如果直接对所有 token 求和，长 completion 会天然比短 completion 贡献更大的 loss。  
很多实现会先在每个样本内部除以有效 completion 长度，再对 batch 求平均，这样更公平。

## 运行方式

```bash
python learn_grpo_modern_zh/g06_grpo_step.py
```

## 你应该重点观察

1. `rewards` 与 `advantages` 已经都准备好了。
2. `ratio mean` 一般会靠近 1。
3. `loss` 是一个标量，可以正常 `backward()`。
4. `grad_norm` 不为 0，说明梯度真的流进模型参数了。

## 与真实 `train_grpo.py` 的对应关系

本节基本对应真实脚本中最核心的一段：

- `ratio`
- `clipped_ratio`
- `per_token_kl`
- `per_token_loss`
- `policy_loss`
- `loss.backward()`

也就是说，到这里你已经真正读懂了 `train_grpo.py` 的数学心脏。

## 一句话总结

GRPO 的训练本质上就是：用组内相对优势推动好样本概率上升，同时用 clip 和 KL 把更新限制在稳定范围内。
