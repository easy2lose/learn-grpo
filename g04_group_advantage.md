# 第 04 节：把 Reward 变成 Group-Relative Advantage

## 本节目标

理解 GRPO 和普通策略梯度的一个核心区别：

它不一定依赖 critic，而是可以直接在**同一 prompt 的多条回复内部**做相对比较。

最常见的形式就是：

`A_i = (r_i - mean(group)) / (std(group) + eps)`

## 这一节比上一节多了什么

上一节的终点是组合 reward。  
这一节新增的关键步骤是：

1. 按 prompt 分组。
2. 每组单独算均值和标准差。
3. 把 reward 标准化成 advantage。

于是数据流从：

`prompt -> completion -> combined reward`

变成：

`prompt -> completion -> reward -> advantage`

## 为什么要做组内标准化

### 1. 去掉题目难度差异

有些 prompt 天生更容易拿高分，有些更难。  
如果直接用绝对 reward，模型可能更偏向“做简单题”，而不是在每道题内部学会偏好更好的回答。

### 2. 降低方差

把每组 reward 做中心化和缩放后，训练更稳定。

### 3. 不需要单独训练一个 value 网络

这正是很多 GRPO 变体受到欢迎的原因之一：实现更简单，尤其适合 LLM 场景。

## 脚本会展示什么

你会看到每个 prompt 对应一组：

- rewards
- advantages
- group mean
- group std

一般来说：

- 高于组均值的样本 advantage 为正
- 低于组均值的样本 advantage 为负

## 运行方式

```bash
python learn_grpo_modern_zh/g04_group_advantage.py
```

## 你应该重点观察

1. 每个组的 advantage 均值都接近 0。
2. 总 reward 排名高的 completion，其 advantage 一般也更大。
3. advantage 的符号已经足够决定“概率该升还是该降”。

## 与真实 `train_grpo.py` 的对应关系

本节对应真实脚本里的：

- `grouped_rewards = rewards.view(-1, args.num_generations)`
- `mean_r`
- `std_r`
- `advantages`

也就是 GRPO 名字里最核心的那个 “Group Relative”。

## 一句话总结

GRPO 真正拿来优化的不是原始 reward，而是“同一题里谁比同组其他答案更好”的相对优势。
