# Openai_gym

使用 [dezero](https://github.com/oreilly-japan/deep-learning-from-scratch-3) 与 `gym` 在 `CartPole-v0` 环境中从零实现 **DQN（Deep Q-Network）**，包含经验回放（Experience Replay）与目标网络同步机制，并在训练完成后以图形窗口演示学习到的策略。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `1.py` | `CartPole-v0` 环境随机动作测试脚本，用于验证窗口渲染与环境交互 |
| `replaybuffer.py` | 经验回放缓冲区 `ReplayBuffer`（基于 `collections.deque`），支持随机采样小批量训练数据；直接运行可测试采样输出维度 |
| `dqn.py` | DQN 完整训练与演示脚本：定义三层全连接 `QNet`（128 → 128 → `action_size`）与 `DQNAgent`，训练 300 回合后使用贪心策略（`epsilon=0`）可视化演示一局 |

## 核心实现（`dqn.py`）

- **网络结构**：`QNet` 为 3 层全连接网络（两层 128 维 ReLU 隐藏层 + 动作价值输出层）。
- **双网络同步**：维护主网络 `qnet` 与目标网络 `qnet_target`，每 `20` 个回合通过深拷贝同步一次权重。
- **经验回放**：缓冲区容量 `10000`，批大小 `32`，达到批大小后每步采样更新。
- **超参数**：折扣因子 `gamma = 0.98`，学习率 `lr = 0.0005`（Adam），探索率 `epsilon = 0.1`，默认训练 `300` 回合。

## 运行

```bash
uv sync
uv run dqn.py
```

如需单独测试环境渲染或经验回放缓冲区：

```bash
uv run 1.py
uv run replaybuffer.py
```

## 环境依赖

| 依赖 | 版本 |
| --- | --- |
| Python | >= 3.13 |
| dezero | >= 0.0.13 |
| gym | >= 0.26.2 |
| numpy | >= 2.5.5 |
| matplotlib | >= 3.11.2 |
| pygame | >= 2.6.1 |

## 兼容性说明

脚本开头包含针对 NumPy 2.x 的兼容补丁（`np.bool8 = np.bool_`、`np.int = int`），用于解决 `gym 0.26.2` 与 `dezero` 在 NumPy 2.0+ 下引用已移除别名导致的 `AttributeError`。
