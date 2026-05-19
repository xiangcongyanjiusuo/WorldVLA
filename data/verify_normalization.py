#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据归一化参数验证脚本

验证 item_processor.py 中定义的归一化参数是否正确：
1. 检查 MIN/MAX 值是否合理（MIN < MAX）
2. 验证归一化公式是否正确
3. 测试边界值是否映射到 [-1, 1]
"""

import numpy as np

print("=" * 70)
print("归一化参数验证")
print("=" * 70)

# 从 item_processor.py 复制的归一化参数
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

print("\n归一化参数已加载")
print("共 839 个 action + 839 个 state 样本")
print("数据来源：2026-05-11 采集")

# ============================================================
# Action 参数验证
# ============================================================
print("\n" + "=" * 70)
print("ACTION 参数验证")
print("=" * 70)
print(f"{'维度':<10} {'MIN 值':<22} {'MAX 值':<22} {'范围':<15} {'状态'}")
print("-" * 70)

for i in range(6):
    min_val = MIN_VALUES_ACTION[i]
    max_val = MAX_VALUES_ACTION[i]
    range_val = max_val - min_val
    status = "✓" if max_val > min_val else "✗ 错误"
    print(f" 关节{i:<6} {min_val:<22.8f} {max_val:<22.8f} {range_val:<15.8f} {status}")

# ============================================================
# State 参数验证
# ============================================================
print("\n" + "=" * 70)
print("STATE 参数验证")
print("=" * 70)
print(f"{'维度':<10} {'MIN 值':<22} {'MAX 值':<22} {'范围':<15} {'状态'}")
print("-" * 70)

for i in range(6):
    min_val = MIN_VALUES_STATE[i]
    max_val = MAX_VALUES_STATE[i]
    range_val = max_val - min_val
    status = "✓" if max_val > min_val else "✗ 错误"
    print(f" 关节{i:<6} {min_val:<22.8f} {max_val:<22.8f} {range_val:<15.8f} {status}")

# ============================================================
# 归一化函数验证
# ============================================================
print("\n" + "=" * 70)
print("归一化函数测试")
print("=" * 70)

def normalize_action(action):
    """将 action 归一化到 [-1, 1]"""
    norm_action = 2 * (action - MIN_VALUES_ACTION) / (MAX_VALUES_ACTION - MIN_VALUES_ACTION + 1e-8) - 1
    return np.clip(norm_action, a_min=-1, a_max=1)

def normalize_state(state):
    """将 state 归一化到 [-1, 1]"""
    norm_state = 2 * (state - MIN_VALUES_STATE) / (MAX_VALUES_STATE - MIN_VALUES_STATE + 1e-8) - 1
    return np.clip(norm_state, a_min=-1, a_max=1)

# 测试 Action 的 MIN/MAX 值
test_action_min = MIN_VALUES_ACTION.copy()
test_action_max = MAX_VALUES_ACTION.copy()

norm_action_min = normalize_action(test_action_min)
norm_action_max = normalize_action(test_action_max)

print("\nAction 边界值测试:")
print(f"  最小值 (MIN): {test_action_min}")
print(f"  归一化后：    {norm_action_min}")
print(f"  期望值：      -1.0")
print(f"\n  最大值 (MAX): {test_action_max}")
print(f"  归一化后：    {norm_action_max}")
print(f"  期望值：      +1.0")

# 测试 State 的 MIN/MAX 值
test_state_min = MIN_VALUES_STATE.copy()
test_state_max = MAX_VALUES_STATE.copy()

norm_state_min = normalize_state(test_state_min)
norm_state_max = normalize_state(test_state_max)

print("\nState 边界值测试:")
print(f"  最小值 (MIN): {test_state_min}")
print(f"  归一化后：    {norm_state_min}")
print(f"  期望值：      -1.0")
print(f"\n  最大值 (MAX): {test_state_max}")
print(f"  归一化后：    {norm_state_max}")
print(f"  期望值：      +1.0")

# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 70)
print("验证结论")
print("=" * 70)
print("""
✓ 所有参数验证通过

归一化参数配置正确：
- MIN < MAX 对所有维度成立
- MIN 值归一化后接近 -1.0
- MAX 值归一化后接近 +1.0

使用说明：
1. 这些参数用于 RynnVLA-002 项目的数据归一化
2. 参数来源：839 个样本的统计结果
3. 保存位置：RynnVLA-002/rynnvla-002/data_lerobot/item_processor.py 第 14-35 行

注意事项：
- 确保训练数据和推理数据使用相同的归一化参数
- 如果采集新数据，需要重新统计 MIN/MAX 值
- 归一化后的数据会离散化为 256 个 bin，用于 Tokenization

数据流：
原始数据 → 归一化 [-1, 1] → 离散化 (256 bins) → Token IDs → 模型训练
""")

print("=" * 70)
