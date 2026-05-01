# 第 08 节：按当前教程风格完整复现 `train_grpo.py`

## 本节目标

前面的 `g07` 已经有了一个能跑通主链路的微型训练器。  
这一节继续向前走一步：

**把 `minimind/trainer/train_grpo.py` 的完整训练流程，尽量按教程风格重新落一份。**

这里保留的不再只是数学主干，而是连训练系统里的关键流程也一起带上：

1. `RLAIFDataset + DataLoader`
2. `rollout_engine` 抽象
3. reward model 打分
4. group advantage
5. `grpo / cispo` 两种 loss 分支
6. gradient accumulation
7. scheduler
8. checkpoint / resume
9. `torch.compile`
10. `DistributedSampler / DDP`

## 这一节比上一节多了什么

`g07` 的定位是“接近真实脚本的最小训练器”。  
`g08` 则是：

**把真实 `train_grpo.py` 的工程主流程基本原样搬进教程目录。**

新增内容主要是：

1. `CosineAnnealingLR`
2. `SkipBatchSampler`
3. `from_resume` 断点续训
4. `save_interval` 周期保存
5. `rollout_engine = torch / sglang`
6. `cispo` 分支
7. 可选 `swanlab`
8. 可选 `torch.compile`
9. 分布式初始化与 `DistributedSampler`

## 为什么还要单独加一个 g08

因为 `g07` 更适合教学入门。  
而真正读 `train_grpo.py` 时，学生还会遇到很多“不是公式，但真实脚本一定会有”的部分：

- 为什么要 scheduler
- 为什么要 accumulation
- 为什么要 resume
- 为什么 rollout 要做成可插拔引擎
- 为什么保存和日志逻辑会穿插在训练循环里

`g08` 的作用，就是把这些工程骨架也补齐。

## 它和真实 `train_grpo.py` 的关系

这一节不是只说“思想一致”，而是更进一步做到：

- 参数名尽量对齐
- epoch / loader / step 结构对齐
- reward 计算形式对齐
- `advantages / completion_mask / KL / ratio / policy_loss` 结构对齐
- `optimizer.step() / scheduler.step() / zero_grad()` 顺序对齐
- `save_interval / from_resume / SkipBatchSampler` 逻辑对齐

和真实脚本相比，教程版仍然只做了两类收口：

1. 默认路径从 `common.py` 的统一配置出发，而不是直接写相对路径。
2. 默认 `rollout_engine` 设成 `torch`，方便本地直接理解；如果你已经有 `sglang` 服务，也可以切回去。

## 运行方式

最简单：

```bash
python learn_grpo_modern_zh/g08_full_train_grpo.py
```

更接近真实训练：

```bash
python learn_grpo_modern_zh/g08_full_train_grpo.py --epochs 1 --batch_size 2 --num_generations 6 --loss_type cispo
```

如果想显式保存：

```bash
python learn_grpo_modern_zh/g08_full_train_grpo.py --save_dir out --save_weight grpo_demo
```

如果想启用断点续训：

```bash
python learn_grpo_modern_zh/g08_full_train_grpo.py --from_resume 1
```

如果你本地已经起了 `sglang`：

```bash
python learn_grpo_modern_zh/g08_full_train_grpo.py --rollout_engine sglang
```

## 你应该重点观察

1. `g07` 关注的是 RL 主链；`g08` 关注的是“真实训练器怎么把主链装进工程框架”。
2. `Adv Std / Adv Mean / KL_ref / policy_loss / learning_rate` 这些日志，已经很接近真实训练监控面板。
3. `from_resume` 不是简单“重新 load 一下权重”，而是连 optimizer / scheduler / step 都一起接上。
4. `SkipBatchSampler` 的意义是恢复训练时能从中途 step 继续，而不是整轮重跑。

## 和前面章节怎么衔接

推荐这样理解：

1. `g01` 到 `g06` 负责拆公式。
2. `g07` 负责把公式拼成一个最小训练器。
3. `g08` 负责把最小训练器提升成“结构上真正像 `train_grpo.py` 的教程版”。

所以 `g08` 更像是：

**从“能理解”走向“能对照真实工程读源码”。**

## 一句话总结

`g07` 让你看懂 GRPO 主链，`g08` 让你看懂真实 `train_grpo.py` 为什么会长成现在这个样子。
