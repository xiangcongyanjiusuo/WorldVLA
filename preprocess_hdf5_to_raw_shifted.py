#!/usr/bin/env python3
"""
HDF5 数据转原始数据格式 - 相对动作版本（以第 0 步为基准）

与 preprocess_hdf5_to_raw.py 的区别：
- 旧方法：rel_action[i] = action[t+i] - state[t]  ← 减去当前状态
- 新方法：rel_action[i] = action[t+i] - action[t+0]  ← 减去第 0 步动作

优势：
1. 第 0 步动作总是 [0,0,0,0,0,0]（相对于自身的偏移）
2. 更直观地表示动作序列内部的相对变化
3. 适合学习动作轨迹而非绝对位置

数据格式：
- 每一帧 t 包含：image[t], state[t]
- 对应 20 步相对动作：
  - step_0: action[t+0] - action[t+0] = [0,0,0,0,0,0]  （第 1 步，相对于自己）
  - step_1: action[t+1] - action[t+0]  （第 2 步相对于第 1 步）
  - ...
  - step_19: action[t+19] - action[t+0] （第 20 步相对于第 1 步）
"""

import os
import json
import argparse
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


# 禁用 HDF5 文件锁，避免多进程读取冲突
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# 配置参数
CHUNK_SIZE = 500          # 批量读取大小
CK = 20                   # Action Chunking 大小


def process_episode_file(episode_path):
    """
    处理单个 HDF5 episode 文件
    
    核心逻辑：
    对于每个时间步 t
    - 输入：image[t], wrist_image[t], state[t]
    - 输出：action[t]（第 0 步动作）
    
    计算方法：
    base_action = action[t]           # 第 0 步作为基准
    for i in range(CK):
        shifted_action[i] = action[t+i] - base_action
    
    特点：
    - 第 1-5 关节：相对 shifted 动作
    - 第 6 关节（夹爪）：绝对 shifted 动作
    """
    try:
        with h5py.File(episode_path, 'r') as root:
            # 检查必需的数据集
            required_datasets = ['obs/front_image', 'obs/wrist_image', 'obs/state', 'action']
            if not all(d in root for d in required_datasets):
                print(f"跳过 {episode_path}: 缺少必需数据集")
                return None
            
            # 读取数据
            print(f"\n处理文件：{Path(episode_path).name}")
            
            front_images_dataset = root['obs/front_image']
            wrist_images_dataset = root['obs/wrist_image']
            
            all_states = root['obs/state'][:]
            all_abs_actions = root['action'][:]
            total_frames = len(all_states)
            
            print(f"总帧数：{total_frames}")
            print(f"动作维度：{all_abs_actions.shape}")
            print(f"状态维度：{all_states.shape}")
            
            # 检查数据长度
            if total_frames < CK:
                print(f"数据过短 ({total_frames} < CK={CK})，跳过")
                return None
            
            # ========== 核心处理：以第 0 步为基准 ==========
            valid_indices = []
            shifted_action_sequences = []   # 相对于第 0 步的动作
            abs_action_sequences = []       # 原始绝对动作
            states_list = []
            
            for idx in range(total_frames - CK + 1):
                current_state = all_states[idx]
                action_chunk = all_abs_actions[idx : idx + CK]  # (20, 6)
                
                # 以第 0 步动作为基准
                base_action = action_chunk[0]  # 第 0 步动作
                
                # 计算相对动作
                shifted_actions = action_chunk - base_action[np.newaxis, :]
                
                # 过滤无效数据
                if np.sum(np.abs(shifted_actions)) != 0:
                    valid_indices.append(idx)
                    shifted_action_sequences.append(shifted_actions)  # 保存相对动作
                    abs_action_sequences.append(action_chunk)        # 保存绝对动作
                    states_list.append(current_state)
            
            print(f"有效样本数：{len(valid_indices)} / {total_frames - CK + 1}")
            
            if not valid_indices:
                print(f"无有效样本，跳过")
                return None
            
            # 批量读取图像数据
            front_images_valid = []
            wrist_images_valid = []
            
            for i in range(0, len(valid_indices), CHUNK_SIZE):
                indices_chunk = valid_indices[i:i + CHUNK_SIZE]
                front_images_valid.append(front_images_dataset[indices_chunk])
                wrist_images_valid.append(wrist_images_dataset[indices_chunk])
            
            if front_images_valid:
                front_images_valid = np.concatenate(front_images_valid, axis=0)
                wrist_images_valid = np.concatenate(wrist_images_valid, axis=0)
                states_valid = np.array(states_list)
                
                return (
                    front_images_valid,
                    wrist_images_valid,
                    shifted_action_sequences,   # 相对动作
                    abs_action_sequences,       # 绝对动作
                    states_valid
                )
    
    except Exception as e:
        print(f"处理 {episode_path} 失败：{e}")
        return None


def save_processed_data(output_dir, front_images, wrist_images, 
                       shifted_actions, abs_actions, states):
    """
    保存处理后的数据
    
    目录结构：
    output_dir/
    ├── front_image/           # PNG 图像
    ├── wrist_image/           # PNG 图像
    ├── shifted_action/        # NPY 数组（相对动作）
    │   ├── action_0/
    │   │   ├── 0.npy → [0, 0, 0, 0, 0, 0] (第 1 步，相对于自己)
    │   │   ├── 1.npy → 第 2 步相对于第 1 步
    │   │   └── ...
    │   └── ...
    ├── abs_action/            # NPY 数组（绝对动作）
    │   └── ...
    └── state/                 # NPY 数组
    """
    # 创建目录
    front_image_dir = os.path.join(output_dir, 'front_image')
    wrist_image_dir = os.path.join(output_dir, 'wrist_image')
    shifted_action_dir = os.path.join(output_dir, 'shifted_action')  # 新增：相对动作
    abs_action_dir = os.path.join(output_dir, 'abs_action')         # 保留：绝对动作
    state_dir = os.path.join(output_dir, 'state')
    
    for dir_path in [front_image_dir, wrist_image_dir, shifted_action_dir,
                     abs_action_dir, state_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    print(f"\n保存数据到：{output_dir}")
    
    # 保存数据
    for i in tqdm(range(len(front_images)), desc="保存数据", leave=False):
        # 保存图像
        Image.fromarray(front_images[i]).save(
            os.path.join(front_image_dir, f'image_{i}.png')
        )
        Image.fromarray(wrist_images[i]).save(
            os.path.join(wrist_image_dir, f'image_{i}.png')
        )
        
        # 保存状态
        np.save(os.path.join(state_dir, f'state_{i}.npy'), states[i])
        
        # 保存 shifted_action 和 abs_action
        shifted_seq_dir = os.path.join(shifted_action_dir, f'action_{i}')
        abs_seq_dir = os.path.join(abs_action_dir, f'action_{i}')
        
        if not os.path.exists(shifted_seq_dir):
            os.makedirs(shifted_seq_dir, exist_ok=True)
            os.makedirs(abs_seq_dir, exist_ok=True)
            
            for j in range(len(shifted_actions[i])):
                # 保存相对动作
                np.save(
                    os.path.join(shifted_seq_dir, f'{j}.npy'),
                    shifted_actions[i][j]
                )
                # 保存绝对动作
                np.save(
                    os.path.join(abs_seq_dir, f'{j}.npy'),
                    abs_actions[i][j]
                )
    
    print(f"数据保存完成")
    print(f"数据统计:")
    print(f"  - 图像帧数：{len(front_images)}")
    print(f"  - 动作序列数：{len(shifted_actions)}")
    print(f"  - 每序列步数：{CK}")
    print(f"  输出目录:")
    print(f"    - shifted_action/: 相对动作 ← 推荐使用")
    print(f"    - abs_action/:     绝对动作 ← 参考用")


def generate_output_path(hdf5_path, instruction, base_output_dir):
    """
    生成输出路径
    
    Args:
        hdf5_path: HDF5 文件路径
        instruction: 语言指令
        base_output_dir: 基础输出目录
        
    Returns:
        str: 输出路径
    """
    instruction_path = instruction.replace(' ', '_').replace('/', '_').replace('\\', '_')
    hdf5_filename = os.path.basename(hdf5_path)
    episode_name = os.path.splitext(hdf5_filename)[0]
    
    output_path = os.path.join(base_output_dir, instruction_path, episode_name)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='HDF5 数据转相对动作格式（以第 0 步为基准）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--json_path', type=str, required=True,
                       help='HDF5 文件索引 JSON 路径')
    parser.add_argument('--output_dir', type=str, default='./out_put_shift',
                       help='输出目录')
    parser.add_argument('--num_processes', type=int, default=1,
                       help='并行处理进程数')
    
    args = parser.parse_args()
    
    print("="*70)
    print("开始 HDF5 → 相对动作转换（优化版）")
    print("核心改进：以第 0 步动作为基准点")
    print("="*70)
    
    with open(args.json_path, 'r') as f:
        data = json.load(f)
    
    task_data = data.get('task_data', {})
    
    processed_count = 0
    failed_count = 0
    
    # 遍历所有任务
    for task_name, task_info in task_data.items():
        instructions = task_info.get('instructions', ['default_task'])
        episodes = task_info.get('episodes', [])
        
        instruction = instructions[0] if instructions else 'default_task'
        print(f"\n处理任务：{task_name}")
        print(f"  指令：{instruction}")
        print(f"  Episode 数：{len(episodes)}")
        
        # 遍历所有 episode
        for ep_info in episodes:
            hdf5_path = ep_info.get('hdf5_path', '')
            
            if not hdf5_path or not os.path.exists(hdf5_path):
                print(f"  跳过无效路径：{hdf5_path}")
                failed_count += 1
                continue
            
            # 处理 HDF5 文件
            result = process_episode_file(hdf5_path)
            
            if result:
                (front_images, wrist_images, 
                 shifted_actions, abs_actions, states) = result
                
                # 生成输出路径
                output_dir = generate_output_path(
                    hdf5_path, instruction, args.output_dir
                )
                
                os.makedirs(output_dir, exist_ok=True)
                save_processed_data(
                    output_dir, front_images, wrist_images,
                    shifted_actions, abs_actions, states
                )
                processed_count += 1
            else:
                failed_count += 1
    
    print("\n" + "="*70)
    print("处理完成:")
    print(f"  成功：{processed_count} 个")
    print(f"  失败：{failed_count} 个")
    print(f"  输出目录：{os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
