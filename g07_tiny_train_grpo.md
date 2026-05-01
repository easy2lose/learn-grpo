# 第 07 节：一个接近 `train_grpo.py` 的微型完整训练循环

## 本节目标

前面六节已经把 GRPO 主链路拆开。  
这一节要做的，是再把它们拼回“一个完整但足够小”的训练脚本。

它具备下面这些核心部件：

1. 从 `RLAIFDataset` 取 prompt
2. policy rollout 多条 completion
3. 规则奖励 + reward model 组合分数
4. group-relative advantage
5. old/new/ref logprob
6. per-token KL
7. clip + loss + backward + optimizer step

## 这一节比上一节多了什么

上一节只做了“一次更新”。  
这一节新增的是：

1. 命令行参数
2. 多 step 循环
3. 批量 prompt 迭代
4. 日志打印
5. 可选保存权重

也就是说，它已经不再是“公式演示脚本”，而是一个真正的最小训练器。

当前版本默认会从 `common.py` 统一入口加载：

- tokenizer
- `rlaif.jsonl`
- `full_sft_768.pth` 初始权重

如果本地没有权重，脚本会直接提示先下载模型，而不是回退到随机初始化版本。

## 为什么叫“微型完整训练循环”

因为它和真实 `minimind/trainer/train_grpo.py` 的核心骨架已经一致，但主动删掉了大项目级复杂度：

- 没有 DDP
- 没有外部 rollout server
- 没有 reward model 路径依赖
- 没有 checkpoint resume
- 没有 wandb/swanlab

这样学生可以先把 RL 主链路看懂，再回头理解工业级增强模块。

## 建议运行方式

最简单：

```bash
python learn_grpo_modern_zh/g07_tiny_train_grpo.py
```

更显式一些：

```bash
python learn_grpo_modern_zh/g07_tiny_train_grpo.py --steps 4 --batch_size 2 --num_generations 3
```

如果想保存权重：

```bash
python learn_grpo_modern_zh/g07_tiny_train_grpo.py --save_path out/tiny_grpo_demo.pt
```

## 你应该重点观察

1. 每个 step 都会重复同一条主链：
   `prompt -> rollout -> reward -> advantage -> loss -> step`
2. 日志里的 `reward / kl / loss / avg_len` 是最核心的四类监控指标。
3. 第 1 步和最后一步都会打印生成样本，方便你把文本现象和张量指标对应起来。

## 它和真实 `train_grpo.py` 还差哪些工程能力

### 1. Reward model

真实脚本里：

- 会加载 `LMForRewardModel`
- 规则奖励与 reward model 分数相加

当前教程已经切到这条组合奖励主线，但仍然保留了极简实现，便于学生理解。

### 2. Rollout engine

真实脚本把 rollout 抽象成：

- `torch` 本地推理
- `sglang` 远程推理

本教程只保留本地最小版本。

### 3. 分布式与断点续训

真实脚本有：

- DDP
- scheduler
- checkpoint/resume
- 日志系统

这些都属于“训练系统工程”，不是 GRPO 数学本体。

## 学完这一节后如何阅读真实脚本

推荐顺序：

1. 先在 `train_grpo.py` 里定位 `RLAIFDataset`
2. 再看 `rollout_engine.rollout`
3. 再看 `calculate_rewards`
4. 再看 `advantages`
5. 最后看 `ratio / KL / loss.backward()`

你会发现真实文件虽然更长，但主干已经完全熟悉。

## 一句话总结

到这一节，你已经不是“看懂 GRPO 公式”，而是已经拥有了一份能实际跑起来的、接近真实工程结构的 GRPO 微型训练器。
