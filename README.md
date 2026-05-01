# MiniMind GRPO 现代强化学习渐进式教程

这是一套参考 `learn-claude-code` 结构写出的 GRPO 教程，但主题换成了 `MiniMind + RLAIFDataset + train_grpo.py`。

它遵循三条原则：

1. 从最小可运行核心开始，不一上来就把完整训练脚本砸给学生。
2. 每一节都配一个说明文档，明确写出“这一节比上一节多了什么”。
3. 每一节代码都可以直接运行，至少做到打印数据、推理采样、单步训练或小规模训练。

## 学习路径

| 节次 | 代码 | 文档 | 本节新增 |
|---|---|---|---|
| 01 | `g01_dataset_prompt_inspect.py` | `g01_dataset_prompt_inspect.md` | 读懂 `rlaif.jsonl` 与 `RLAIFDataset` 生成的 prompt |
| 02 | `g02_multi_sample_rollout.py` | `g02_multi_sample_rollout.md` | 同一个 prompt 采样多条回复 |
| 03 | `g03_reward_batch.py` | `g03_reward_batch.md` | 对多条回复逐条打分 |
| 04 | `g04_group_advantage.py` | `g04_group_advantage.md` | 按组计算 mean/std/advantage |
| 05 | `g05_logprob_and_kl.py` | `g05_logprob_and_kl.md` | 计算 old/new/ref logprob、mask、KL |
| 06 | `g06_grpo_step.py` | `g06_grpo_step.md` | 把 GRPO loss 拼出来并反传一步 |
| 07 | `g07_tiny_train_grpo.py` | `g07_tiny_train_grpo.md` | 一个接近 `train_grpo.py` 的微型完整训练循环 |
| 08 | `g08_full_train_grpo.py` | `g08_full_train_grpo.md` | 按当前教程风格完整复现 `train_grpo.py` 的训练流程 |

## 这套教程和 `minimind/trainer/train_grpo.py` 的关系

这套教程不是照抄原文件，而是把原文件拆成了学生更容易吸收的八步：

1. 先理解数据集到底长什么样。
2. 再理解“同一个 prompt 为什么要生成多条回复”。
3. 再理解“奖励从哪里来”。
4. 再理解“为什么 advantage 是组内标准化”。
5. 再理解“为什么还要 old policy、ref policy、KL 和 completion mask”。
6. 最后再把 loss 和训练循环拼回去。
7. 一个完整训练循环的最小实现
8. 完整复现 minimind/trainer/train_grpo.py

## 依赖

建议直接沿用 `minimind` 环境：

```bash
pip install -r minimind/requirements.txt
```

如果只想跑本教程的最小依赖：

```bash
pip install torch transformers datasets
```

## 运行方式

在仓库根目录下执行：

```bash
python learn_grpo_modern_zh/g01_dataset_prompt_inspect.py
python learn_grpo_modern_zh/g02_multi_sample_rollout.py
python learn_grpo_modern_zh/g03_reward_batch.py
python learn_grpo_modern_zh/g04_group_advantage.py
python learn_grpo_modern_zh/g05_logprob_and_kl.py
python learn_grpo_modern_zh/g06_grpo_step.py
python learn_grpo_modern_zh/g07_tiny_train_grpo.py
python learn_grpo_modern_zh/g08_full_train_grpo.py
```

## 重要说明

- 本教程默认直接加载真实 `full_sft_768.pth` 权重；
- 本教程使用 `MiniMind` 模型类和真实 `rlaif.jsonl` 数据集；同时把路径、tokenizer、权重查找逻辑统一收口到了 `common.py`。
- 本教程默认不对演示 prompt 做隐式截断；只有你显式传入长度限制时，才会在 `common.py` 中统一裁剪。
- 如果后续你换了本地模型或数据位置，优先改 `common.py`，或者设置环境变量 `MINIMIND_RLAIF_PATH`、`MINIMIND_TOKENIZER_PATH`、`MINIMIND_WEIGHT_PATH`。
- 教程里的 reward 先用“启发式奖励”代替真实 reward model，这样可以保证每节代码都能独立运行。
- 第 07 节先给出一个最小完整训练器，第 08 节再把真实 `train_grpo.py` 里的 reward model、rollout engine、DDP、scheduler、resume 和 checkpoint 主流程补齐。

## 推荐学习顺序

1. 先跑第 01 节和第 02 节，只观察数据与张量形状。
2. 再跑第 03 至第 05 节，确认 reward/advantage/logprob/KL 各自是什么。
3. 先跑第 06、07 节，把公式和代码一一对应起来。
4. 最后看第 08 节，对照真实 `train_grpo.py` 的完整工程流程。
