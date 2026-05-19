#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据归一化查看器

用于查看和验证 RynnVLA-002 项目的数据归一化效果：
1. 加载 item_processor.py 中定义的归一化参数
2. 读取预处理后的原始数据
3. 应用归一化公式
4. 对比显示归一化前后的数值
5. 验证归一化参数是否合理
"""

import numpy as np
import os
import json

print("=" * 80)
print("RynnVLA-002 数据归一化查看器")
print("=" * 80)

# ============================================================
# 1. 加载归一化参数（从 item_processor.py 复制）
# ============================================================
print("\n步骤 1: 加载归一化参数")

MIN_VALUES_ACTION = np.array([
    -14.32617188,  # 关节 0 最小值
    -90.35156250,  # 关节 1 最小值
    -6.41601562,   # 关节 2 最小值
    -28.21289062,  # 关节 3 最小值
    -7.64648438,   # 关节 4 最小值
    -90.00000000   # 夹爪最小值
])

MAX_VALUES_ACTION = np.array([
    44.64843750,   # 关节 0 最大值
    35.41992188,   # 关节 1 最大值
    84.46289062,   # 关节 2 最大值
    13.79882812,   # 关节 3 最大值
    16.08398438,   # 关节 4 最大值
    -61.69921875   # 夹爪最大值
])

MIN_VALUES_STATE = np.array([
    -14.23828125,  # 关节 0 最小值
    -90.00000000,  # 关节 1 最小值
    4.74609375,    # 关节 2 最小值
    23.46679688,   # 关节 3 最小值
    -12.56835938,  # 关节 4 最小值
    -90.00000000   # 夹爪最小值
])

MAX_VALUES_STATE = np.array([
    44.29687500,   # 关节 0 最大值
    44.29687500,   # 关节 1 最大值
    90.00000000,   # 关节 2 最大值
    90.00000000,   # 关节 3 最大值
    29.00390625,   # 关节 4 最大值
    -61.78710938   # 夹爪最大值
])

print("归一化参数:")
print(f"  Action: MIN={MIN_VALUES_ACTION}, MAX={MAX_VALUES_ACTION}")
print(f"  State:  MIN={MIN_VALUES_STATE}, MAX={MAX_VALUES_STATE}")

# ============================================================
# 2. 定义归一化函数
# ============================================================
def normalize_action(action):
    """
    将动作归一化到 [-1, 1] 区间
    
    公式：normalized = 2 * (value - min) / (max - min) - 1
    
    Args:
        action: 原始动作值 (6,)
        
    Returns:
        np.ndarray: 归一化后的动作 [-1, 1]
    """
    norm_action = 2 * (action - MIN_VALUES_ACTION) / (MAX_VALUES_ACTION - MIN_VALUES_ACTION + 1e-8) - 1
    return np.clip(norm_action, a_min=-1, a_max=1)

def normalize_state(state):
    """
    将状态归一化到 [-1, 1] 区间
    
    Args:
        state: 原始状态值 (6,)
        
    Returns:
        np.ndarray: 归一化后的状态 [-1, 1]
    """
    norm_state = 2 * (state - MIN_VALUES_STATE) / (MAX_VALUES_STATE - MIN_VALUES_STATE + 1e-8) - 1
    return np.clip(norm_state, a_min=-1, a_max=1)

def discretize_action(normalized_action, n_bins=256):
    """
    将归一化后的动作离散化为 256 个 bin，用于 tokenization
    
    Args:
        normalized_action: 归一化后的动作 [-1, 1]
        n_bins: 离散化 bin 数量
        
    Returns:
        np.ndarray: token ID，范围 [10005, 12560] (action_start_token + bin_index)
    """
    bins = np.linspace(-1, 1, n_bins)
    discretized = np.digitize(normalized_action, bins) + 10005  # action_start_token + 1
    return discretized

print("\n归一化函数已定义")

# ============================================================
# 3. 加载示例数据
# ============================================================
print("\n" + "=" * 80)
print("步骤 2: 加载示例数据")
print("=" * 80)

DATA_DIR = "/home/xiangcong/worldvla/data/out_put_pre_formatted/Pick_and_Place/episode_000000"

# 加载 state
state_file = os.path.join(DATA_DIR, "state/state_0.npy")
if os.path.exists(state_file):
    state_raw = np.load(state_file)
    print(f"\n加载 State: {state_file}")
else:
    print(f"\n错误：State 文件不存在：{state_file}")
    exit(1)

# 加载 action（20 步中的第 0 步）
action_file_0 = os.path.join(DATA_DIR, "abs_action/action_0/0.npy")
if os.path.exists(action_file_0):
    action_raw_0 = np.load(action_file_0)
    print(f"加载 Action[0]: {action_file_0}")
else:
    print(f"错误：Action 文件不存在：{action_file_0}")
    exit(1)

# 额外加载几个 action 样本
action_samples = []
for idx in [10, 50, 100]:
    action_file = os.path.join(DATA_DIR, f"abs_action/action_{idx}/0.npy")
    if os.path.exists(action_file):
        action_samples.append((idx, np.load(action_file)))

print(f"\n数据概览:")
print(f"  State 维度：{state_raw.shape} (6 个关节)")
print(f"  Action 维度：{action_raw_0.shape} (6 个关节)")
print(f"  共加载 {len(action_samples)+1} 个样本")

# ============================================================
# 4. 对比归一化前后的数据
# ============================================================
print("\n" + "=" * 80)
print("步骤 3: 对比归一化效果")
print("=" * 80)

# ---- State 归一化 ----
print("\n" + "=" * 80)
print("STATE 归一化结果")
print("=" * 80)

state_norm = normalize_state(state_raw)

print(f"\n{'维度':<8} {'名称':<15} {'原始值':<22} {'归一化值':<22} {'状态'}")
print("=" * 80)

dimension_names = ['Joint0', 'Joint1', 'Joint2', 'Joint3', 'Joint4', 'Gripper']
for i in range(6):
    raw_val = state_raw[i]
    norm_val = state_norm[i]

    # 判断归一化效果
    if norm_val < -0.8:
        status = "偏低"
    elif norm_val > 0.8:
        status = "偏高"
    elif abs(norm_val) < 0.2:
        status = "接近零"
    else:
        status = "正常"

    print(f"{i:<5} {dimension_names[i]:<14} {raw_val:>22.4f} {norm_val:>22.4f} {status:>10}")

print(f"\n说明:")
print(f"  - 归一化将原始角度映射到 [-1, 1] 区间")
print(f"  - 值越接近 0 表示越接近中间位置")
print(f"  - 第 5 维 (Gripper): 原始={state_raw[5]:.2f}° → 归一化={state_norm[5]:.4f}")

# ---- Action 归一化 ----
print("\n" + "=" * 80)
print("ACTION 归一化结果（20 步中的第 0 步）")
print("=" * 80)

print(f"\n1. 第一步动作：相对动作=0 (相对于自身的偏移)")
print(f"{'维度':<8} {'名称':<15} {'原始值':<22} {'归一化值':<22} {'Token ID':<18}")
print("=" * 80)

action_norm_0 = normalize_action(action_raw_0)
action_disc_0 = discretize_action(action_norm_0)

for i in range(6):
    raw_val = action_raw_0[i]
    norm_val = action_norm_0[i]
    disc_val = action_disc_0[i]
    print(f"{i:<5} {dimension_names[i]:<14} {raw_val:>22.4f} {norm_val:>22.4f} {disc_val:>18}")

print(f"\n说明:")
print(f"  - 归一化将动作映射到 [-1, 1] 区间")
print(f"  - Token ID 用于模型训练 ({action_disc_0.min()}-{action_disc_0.max()})")
print(f"  - 256 个 bin 对应 256 个 token ID")

# ---- 不同时间步的对比 ----
print("\n" + "=" * 80)
print("不同时间步的 Action 对比")
print("=" * 80)

all_actions = [(0, action_raw_0)] + action_samples
print(f"\n{'时间步':<8} {'原始 (J0)':<15} {'归一化 (J0)':<15} {'原始 (Gripper)':<15} {'归一化 (Gripper)':<15} {'范围'}")
print("=" * 80)

for timestep, action in all_actions:
    norm = normalize_action(action)
    range_str = f"[{norm.min():.3f}, {norm.max():.3f}]"
    print(f"{timestep:<8} {action[0]:>15.4f} {norm[0]:>15.4f} {action[5]:>15.4f} {norm[5]:>15.4f} {range_str:>15}")

# ============================================================
# 5. 批量数据统计
# ============================================================
print("\n" + "=" * 80)
print("步骤 4: 批量数据统计（前 300 帧）")
print("=" * 80)

# 批量加载数据
print("\n加载中...")

all_states = []
all_actions = []

# 从 episode_000000 中加载
for i in range(0, min(300, 320), 10):  # 每 10 帧取一个样本
    state_path = os.path.join(DATA_DIR, f"state/state_{i}.npy")
    if os.path.exists(state_path):
        all_states.append(np.load(state_path))

    for j in range(min(5, 20-i)):  # 每个 state 取前 5 个 action
        action_path = os.path.join(DATA_DIR, f"abs_action/action_{i}/{j}.npy")
        if os.path.exists(action_path):
            all_actions.append(np.load(action_path))

if all_states and all_actions:
    all_states = np.array(all_states)
    all_actions = np.array(all_actions)

    # 归一化
    all_states_norm = np.array([normalize_state(s) for s in all_states])
    all_actions_norm = np.array([normalize_action(a) for a in all_actions])

    print(f"\n{'数据类型':<12} {'样本数':<10} {'最小值':<12} {'最大值':<12} {'均值':<12} {'标准差':<12}")
    print("=" * 70)

    print(f"{'State':<11} {len(all_states):<10} {all_states_norm.min():<12.4f} "
          f"{all_states_norm.max():<12.4f} {all_states_norm.mean():<12.4f} {all_states_norm.std():<12.4f}")

    print(f"{'Action':<10} {len(all_actions):<10} {all_actions_norm.min():<12.4f} "
          f"{all_actions_norm.max():<12.4f} {all_actions_norm.mean():<12.4f} {all_actions_norm.std():<12.4f}")

    print(f"\n分析:")
    print(f"  - 最小值应接近 -1.0")
    print(f"  - 最大值应接近 +1.0")
    print(f"  - 均值接近 0 表示数据分布均匀")
    print(f"  - 标准差 0.3-0.7 表示归一化效果良好")

# ============================================================
# 6. 数据流总结
# ============================================================
print("\n" + "=" * 80)
print("步骤 5: RynnVLA-002 数据流总结")
print("=" * 80)

print("""
数据预处理流程：

1. 原始数据采集
   - 图像：640×480 RGB PNG 格式
   - State: [6 个关节角度] 单位：度
   - Action: [6 个关节角度] 单位：度（20 步序列）

   示例：
   - image_0.png    ← 640×480 RGB 图像
   - state_0.npy    ← [0, -3.16, 90, 90, -4.66, -90]  6 个关节角度
   - action_0/0.npy ← [-3.25, -86.84, 0, 0, 0.088, -90]  第 1 步动作

2. 数据预处理
   - 图像：resize(256,256) → VAE 编码 → image tokens
   - State: 归一化到 [-1, 1] → 离散化 → state tokens
   - Action: 归一化到 [-1, 1] → 离散化 → action tokens

   归一化公式：
   normalized = 2 * (value - min) / (max - min) - 1

3. Tokenization
   - State tokens: [15501, 15523...]  256 bins → 256 个 token
   - Action tokens: [10005, 10123...]  256 bins → 256 个 token

4. 模型输入
   - 输入：[text_tokens, image_tokens, state_tokens]
   - 输出：[action_tokens]

注意：
- 归一化参数必须从训练数据中统计得到
- MIN/MAX 值保存在 item_processor.py 中
- 确保训练和推理使用相同的归一化参数
""")

print("=" * 80)
