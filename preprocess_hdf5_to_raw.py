#!/usr/bin/env python3
"""
HDF5 数据转原始数据格式 - 相对动作版本

参考 RynnVLA-002 的 extract_all_data.py 逻辑，适配本地数据格式。

处理流程：
1. 读取 HDF5 格式的遥操作数据
2. 计算相对动作（未来 20 步动作 - 当前状态）
3. 过滤无效数据
4. 保存为 PNG 图像 + NPY 数组格式

数据格式：
- 每一帧 t 包含：image[t], state[t]
- 对应 20 步动作：action[t], action[t+1], ..., action[t+19]
- 相对动作：rel_action[i] = abs_action[t+i] - state[t]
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
CHUNK_SIZE = 500          # 批量读取大小，避免内存溢出
CK = 20                   # Action Chunking 大小（预测未来 20 步）


def process_episode_file(episode_path):
    """
    处理单个 HDF5 episode 文件
    
    核心逻辑：
    - 对于每个时间步 t (0 ≤ t < total_frames - CK)
      * 输入：image[t], state[t]
      * 输出：action[t] ~ action[t+19] 共 20 步动作
      * 计算相对动作：rel_action = abs_action[t:t+20] - state[t]
    
    Args:
        episode_path: HDF5 文件路径
        
    Returns:
        tuple: (front_images, wrist_images, abs_actions, rel_actions, states)
        - front_images: 前视图像 (N, 480, 640, 3)
        - wrist_images: 腕部图像 (N, 480, 640, 3)
        - abs_actions: 绝对动作序列 (N, 20, 6)
        - rel_actions: 相对动作序列 (N, 20, 6)
        - states: 状态序列 (N, 6)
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
            
            # 图像数据（延迟读取）
            front_images_dataset = root['obs/front_image']
            wrist_images_dataset = root['obs/wrist_image']
            
            all_states = root['obs/state'][:]       # (T, 6)
            all_abs_actions = root['action'][:]     # (T, 6)
            total_frames = len(all_states)
            
            print(f"总帧数：{total_frames}")
            print(f"动作维度：{all_abs_actions.shape}")
            print(f"状态维度：{all_states.shape}")
            
            # 检查数据长度
            if total_frames < CK:
                print(f"数据过短 ({total_frames} < CK={CK})，跳过")
                return None
            
            # ========== 核心处理逻辑 ==========
            valid_indices = []
            abs_action_sequences = []
            rel_action_sequences = []
            states_list = []
            
            for idx in range(total_frames - CK + 1):
                current_state = all_states[idx]                    # 当前状态 (6,)
                action_targets = all_abs_actions[idx : idx + CK]   # 未来 20 步 (20, 6)
                
                # 计算相对动作
                rel_actions = action_targets - current_state[np.newaxis, :]
                
                # 特殊处理：最后一个维度使用绝对值
                rel_actions_special = rel_actions.copy()
                rel_actions_special[:, -1] = action_targets[:, -1]
                
                # 过滤无效数据（全 0 序列）
                if np.sum(np.abs(rel_actions_special)) != 0:
                    valid_indices.append(idx)
                    abs_action_sequences.append(rel_actions_special)  # 保存特殊处理后的动作
                    rel_action_sequences.append(rel_actions)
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
                    abs_action_sequences,
                    rel_action_sequences,
                    states_valid
                )
    
    except Exception as e:
        print(f"处理 {episode_path} 失败：{e}")
        return None


def save_processed_data(output_dir, front_images, wrist_images, 
                       abs_action_sequences, rel_action_sequences, states):
    """
    保存处理后的数据
    
    目录结构：
    output_dir/
    ├── front_image/           # PNG 图像
    │   ├── image_0.png
    │   ├── image_1.png
    │   └── ...
    ├── wrist_image/           # PNG 图像
    │   ├── image_0.png
    │   └── ...
    ├── abs_action/            # NPY 数组
    │   ├── action_0/
    │   │   ├── 0.npy
    │   │   ├── 1.npy
    │   │   └── ... (20 个文件)
    │   └── action_1/
    │       └── ...
    ├── rel_action/            # NPY 数组（相对动作）
    │   └── ...
    └── state/                 # NPY 数组
        ├── state_0.npy
        └── ...
    """
    # 创建目录
    front_image_dir = os.path.join(output_dir, 'front_image')
    wrist_image_dir = os.path.join(output_dir, 'wrist_image')
    abs_action_dir = os.path.join(output_dir, 'abs_action')
    rel_action_dir = os.path.join(output_dir, 'rel_action')
    state_dir = os.path.join(output_dir, 'state')
    
    for dir_path in [front_image_dir, wrist_image_dir, abs_action_dir, 
                     rel_action_dir, state_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    print(f"\n保存数据到：{output_dir}")
    
    # 保存数据
    for i in tqdm(range(len(front_images)), desc="保存数据", leave=False):
        # 保存图像为 PNG
        Image.fromarray(front_images[i]).save(
            os.path.join(front_image_dir, f'image_{i}.png')
        )
        Image.fromarray(wrist_images[i]).save(
            os.path.join(wrist_image_dir, f'image_{i}.png')
        )
        
        # 保存状态
        np.save(os.path.join(state_dir, f'state_{i}.npy'), states[i])
        
        # 保存 20 步动作序列为 npy 文件
        abs_action_seq_dir = os.path.join(abs_action_dir, f'action_{i}')
        rel_action_seq_dir = os.path.join(rel_action_dir, f'action_{i}')
        
        if not os.path.exists(abs_action_seq_dir):
            os.makedirs(abs_action_seq_dir, exist_ok=True)
            os.makedirs(rel_action_seq_dir, exist_ok=True)
            
            for j in range(len(abs_action_sequences[i])):
                # 每个 j 对应一步动作 (shape: (6,))
                np.save(
                    os.path.join(abs_action_seq_dir, f'{j}.npy'),
                    abs_action_sequences[i][j]
                )
                np.save(
                    os.path.join(rel_action_seq_dir, f'{j}.npy'),
                    rel_action_sequences[i][j]
                )
    
    print(f"数据保存完成")
    print(f"数据统计:")
    print(f"  - 图像帧数：{len(front_images)}")
    print(f"  - 动作序列数：{len(abs_action_sequences)}")
    print(f"  - 每序列步数：{CK}")


def generate_output_path(hdf5_path, instruction, base_output_dir):
    """
    生成输出路径
    
    格式：base_output_dir/instruction/episode_name
    示例：out_put/pick_up_the_object_and_place_it_in_the_target_location/episode_000000
    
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
        description='HDF5 数据转 RynnVLA 原始数据格式',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--json_path', type=str, required=True,
                       help='HDF5 文件索引 JSON 路径')
    parser.add_argument('--output_dir', type=str, default='./out_put',
                       help='输出目录')
    parser.add_argument('--num_processes', type=int, default=1,
                       help='并行处理进程数')
    
    args = parser.parse_args()
    
    # 读取 JSON 索引
    print("="*60)
    print("开始 HDF5 → 原始数据转换")
    print("="*60)
    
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
                 abs_actions, rel_actions, states) = result
                
                # 生成输出路径
                output_dir = generate_output_path(
                    hdf5_path, instruction, args.output_dir
                )
                
                os.makedirs(output_dir, exist_ok=True)
                save_processed_data(
                    output_dir, front_images, wrist_images,
                    abs_actions, rel_actions, states
                )
                processed_count += 1
            else:
                failed_count += 1
    
    print("\n" + "="*60)
    print("处理完成:")
    print(f"  成功：{processed_count} 个")
    print(f"  失败：{failed_count} 个")
    print(f"  输出目录：{os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
