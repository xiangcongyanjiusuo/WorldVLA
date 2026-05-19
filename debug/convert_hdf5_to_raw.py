#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HDF5 → 原始数据 自动转换脚本 v2.0

功能特点：
✅ 自动扫描指定目录下的所有HDF5文件
✅ 智能检测输出目录（自动递增命名）
✅ 修正目录命名（直接使用episode名称）
✅ 优化的进度条显示
✅ 多进程并行加速
✅ 完整的错误处理和日志记录

使用方法：
    python convert_hdf5_to_raw.py --input_dir /path/to/hdf5/files --output_base_dir /path/to/output
    
示例：
    python convert_hdf5_to_raw.py --input_dir /home/xiangcong/worldvla/data --output_base_dir /home/xiangcong/worldvla/data
    (会自动生成 /home/xiangcong/worldvla/data/out_put_pre 或 out_put_pre_2 等)
"""

import os
import json
import argparse
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

CHUNK_SIZE = 500
CK = 20


def find_next_available_output_dir(base_dir, base_name="out_put_pre"):
    """
    智能查找下一个可用的输出目录名
    
    规则：
    - 如果 out_put_pre 不存在 → 使用 out_put_pre
    - 如果 out_put_pre 已存在 → 使用 out_put_pre_2
    - 如果 out_put_pre_2 已存在 → 使用 out_put_pre_3
    - 以此类推...
    
    Args:
        base_dir: 基础目录路径
        base_name: 基础名称（默认 out_put_pre）
    
    Returns:
        可用的完整输出目录路径
    """
    if not os.path.exists(os.path.join(base_dir, base_name)):
        return os.path.join(base_dir, base_name)
    
    pattern = re.compile(rf'^{re.escape(base_name)}_(\d+)$')
    max_num = 1
    
    for item in os.listdir(base_dir):
        match = pattern.match(item)
        if match:
            num = int(match.group(1))
            if num > max_num:
                max_num = num
    
    next_name = f"{base_name}_{max_num + 1}"
    return os.path.join(base_dir, next_name)


def scan_hdf5_files(input_dir):
    """
    扫描目录下所有的HDF5文件
    
    Args:
        input_dir: 要扫描的目录路径
    
    Returns:
        排序后的HDF5文件列表
    """
    hdf5_files = []
    
    for filename in os.listdir(input_dir):
        if filename.lower().endswith('.hdf5') or filename.lower().endswith('.h5'):
            full_path = os.path.join(input_dir, filename)
            if os.path.isfile(full_path):
                hdf5_files.append(full_path)
    
    hdf5_files.sort()
    return hdf5_files


def process_episode_file(episode_path):
    """
    处理单个HDF5 episode文件
    
    功能：
    - 读取front/wrist图像、状态数据、绝对动作
    - 计算相对动作序列（未来CK步）
    - 过滤静态动作
    - 返回有效数据
    
    Args:
        episode_path: HDF5文件路径
    
    Returns:
        tuple: (front_images, wrist_images, abs_actions, rel_actions, states) 或 None
    """
    try:
        with h5py.File(episode_path, 'r') as root:
            required_datasets = ['obs/front_image', 'obs/wrist_image', 'obs/state', 'action']
            if not all(d in root for d in required_datasets):
                print(f"⚠️  跳过无效文件 {episode_path}: 缺少必需的数据集")
                return None

            front_images_dataset = root['obs/front_image']
            wrist_images_dataset = root['obs/wrist_image']
            
            all_states = root['obs/state'][:]
            all_abs_actions = root['action'][:]
            total_frames = len(all_states)

            if total_frames < CK:
                print(f"⚠️  跳过文件 {os.path.basename(episode_path)}: 帧数不足 ({total_frames} < {CK})")
                return None

            valid_indices = []
            abs_action_sequences_for_valid_indices = []
            rel_action_sequences_for_valid_indices = []
            states_for_valid_indices = []

            for idx in range(total_frames - CK + 1):
                current_state = all_states[idx]
                action_targets = all_abs_actions[idx : idx + CK]

                rel_actions_sequence = action_targets - current_state[np.newaxis, :]
                rel_actions_sequence_2 = action_targets - current_state[np.newaxis, :]
                rel_actions_sequence_2[:, -1] = action_targets[:, -1]

                if np.sum(np.abs(rel_actions_sequence_2)) != 0:
                    valid_indices.append(idx)
                    abs_action_sequences_for_valid_indices.append(rel_actions_sequence_2)
                    rel_action_sequences_for_valid_indices.append(rel_actions_sequence)
                    states_for_valid_indices.append(current_state)

            if not valid_indices:
                print(f"⚠️  文件中无有效动态动作: {os.path.basename(episode_path)}")
                return None

            front_images_valid = []
            wrist_images_valid = []

            for i in range(0, len(valid_indices), CHUNK_SIZE):
                indices_chunk = valid_indices[i:i + CHUNK_SIZE]
                front_images_valid.append(front_images_dataset[indices_chunk])
                wrist_images_valid.append(wrist_images_dataset[indices_chunk])

            if front_images_valid:
                front_images_valid = np.concatenate(front_images_valid, axis=0)
                wrist_images_valid = np.concatenate(wrist_images_valid, axis=0)
                states_valid = np.array(states_for_valid_indices)
                
                return {
                    'front_images': front_images_valid,
                    'wrist_images': wrist_images_valid,
                    'abs_actions': abs_action_sequences_for_valid_indices,
                    'rel_actions': rel_action_sequences_for_valid_indices,
                    'states': states_valid,
                    'filename': os.path.basename(episode_path),
                    'total_frames': total_frames,
                    'valid_samples': len(valid_indices)
                }

    except Exception as e:
        print(f"❌ 处理文件出错 {episode_path}: {e}")
        return None


def save_processed_data(output_dir, data_dict):
    """
    保存处理后的数据到磁盘
    
    目录结构（修正版）：
    output_dir/
    └── episode_000000/          ← 直接使用HDF5文件名（去掉后缀）
        ├── front_image/         ← 第三视角图像
        ├── wrist_image/         ← 手腕相机图像
        ├── state/               ← 状态数据
        ├── abs_action/          ← 绝对动作序列
        └── rel_action/          ← 相对动作序列
    
    Args:
        output_dir: 输出根目录
        data_dict: 包含所有数据的字典
    """
    episode_name = os.path.splitext(data_dict['filename'])[0]
    episode_dir = os.path.join(output_dir, episode_name)
    
    os.makedirs(episode_dir, exist_ok=True)
    
    front_image_dir = os.path.join(episode_dir, 'front_image')
    wrist_image_dir = os.path.join(episode_dir, 'wrist_image')
    abs_action_dir = os.path.join(episode_dir, 'abs_action')
    rel_action_dir = os.path.join(episode_dir, 'rel_action')
    state_dir = os.path.join(episode_dir, 'state')

    os.makedirs(front_image_dir, exist_ok=True)
    os.makedirs(wrist_image_dir, exist_ok=True)
    os.makedirs(abs_action_dir, exist_ok=True)
    os.makedirs(rel_action_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)

    front_images = data_dict['front_images']
    wrist_images = data_dict['wrist_images']
    abs_actions = data_dict['abs_actions']
    rel_actions = data_dict['rel_actions']
    states = data_dict['states']
    
    total_samples = len(front_images)
    
    for i in range(total_samples):
        abs_action_sequence_dir = os.path.join(abs_action_dir, f"action_{i}")
        rel_action_sequence_dir = os.path.join(rel_action_dir, f"action_{i}")

        if os.path.exists(abs_action_sequence_dir):
            continue

        Image.fromarray(front_images[i]).save(os.path.join(front_image_dir, f"image_{i}.png"))
        Image.fromarray(wrist_images[i]).save(os.path.join(wrist_image_dir, f"image_{i}.png"))
        np.save(os.path.join(state_dir, f"state_{i}.npy"), states[i])

        os.makedirs(abs_action_sequence_dir, exist_ok=True)
        for j in range(len(abs_actions[i])):
            np.save(os.path.join(abs_action_sequence_dir, f"{j}.npy"), abs_actions[i][j])
        
        os.makedirs(rel_action_sequence_dir, exist_ok=True)
        for j in range(len(rel_actions[i])):
            np.save(os.path.join(rel_action_sequence_dir, f"{j}.npy"), rel_actions[i][j])
    
    return total_samples


def process_single_file(hdf5_path, output_dir):
    """
    处理单个文件的包装函数（用于多进程）
    
    Args:
        hdf5_path: HDF5文件路径
        output_dir: 输出目录
    
    Returns:
        dict: 处理结果信息
    """
    result = process_episode_file(hdf5_path)
    
    if result:
        total_samples = save_processed_data(output_dir, result)
        
        return {
            'success': True,
            'filename': result['filename'],
            'total_frames': result['total_frames'],
            'valid_samples': result['valid_samples'],
            'saved_samples': total_samples,
            'message': f"✅ {result['filename']} ({result['total_frames']}帧 → {total_samples}样本)"
        }
    else:
        return {
            'success': False,
            'filename': os.path.basename(hdf5_path),
            'message': f"❌ {os.path.basename(hdf5_path)} 处理失败"
        }


def generate_json_config(hdf5_files, output_json_path, instruction="Teleoperation data"):
    """
    自动生成JSON配置文件（供RynnVLA-002训练流程使用）
    
    Args:
        hdf5_files: HDF5文件路径列表
        output_json_path: JSON输出路径
        instruction: 指令文本
    """
    task_data = {}
    
    for i, hdf5_path in enumerate(hdf5_files, 1):
        episode_name = os.path.splitext(os.path.basename(hdf5_path))[0]
        task_key = f"task_{i:03d}_{episode_name}"
        
        task_data[task_key] = {
            "instructions": [instruction],
            "data_path": [hdf5_path]
        }
    
    config = {
        "task_data": task_data,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_files": len(hdf5_files),
        "description": "Auto-generated by convert_hdf5_to_raw.py"
    }
    
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    
    print(f"\n📝 JSON配置文件已生成: {output_json_path}")
    print(f"   包含 {len(hdf5_files)} 个任务配置")


def main(args):
    """主函数"""
    print("\n" + "="*80)
    print("  🔄 HDF5 → 原始数据 转换工具 v2.0")
    print("="*80)
    
    input_dir = args.input_dir
    output_base_dir = args.output_base_dir or input_dir
    num_processes = args.num_processes
    
    print(f"\n📂 输入目录: {input_dir}")
    print(f"📂 输出基础目录: {output_base_dir}")
    print(f"⚡ 并行进程数: {num_processes}")
    
    if not os.path.exists(input_dir):
        print(f"\n❌ 错误: 输入目录不存在 - {input_dir}")
        return
    
    print(f"\n🔍 正在扫描HDF5文件...")
    hdf5_files = scan_hdf5_files(input_dir)
    
    if not hdf5_files:
        print(f"\n❌ 错误: 未找到任何HDF5文件在目录 {input_dir}")
        return
    
    print(f"✅ 找到 {len(hdf5_files)} 个HDF5文件:")
    for i, f in enumerate(hdf5_files, 1):
        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f"   {i:2d}. {os.path.basename(f):40s} ({size_mb:.1f} MB)")
    
    output_dir = find_next_available_output_dir(output_base_dir, args.output_dir_name)
    
    print(f"\n📁 输出目录: {output_dir}")
    print(f"   （自动检测并避免覆盖已有数据）")
    
    if args.generate_json:
        json_output_path = os.path.join(output_base_dir, "auto_generated_hdf5_config.json")
        generate_json_config(hdf5_files, json_output_path, args.instruction)
    
    print(f"\n🚀 开始转换处理...")
    print(f"{'='*80}\n")
    
    start_time = datetime.now()
    success_count = 0
    fail_count = 0
    total_samples_saved = 0
    results_list = []
    
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = {
            executor.submit(process_single_file, hdf5_file, output_dir): hdf5_file 
            for hdf5_file in hdf5_files
        }
        
        with tqdm(
            total=len(futures), 
            desc="📦 转换进度", 
            unit="file",
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
            ncols=100,
            colour='green'
        ) as pbar:
            
            for future in as_completed(futures):
                result = future.result()
                results_list.append(result)
                
                if result['success']:
                    success_count += 1
                    total_samples_saved += result['saved_samples']
                    pbar.set_postfix_str(f'✅ {result["filename"][:30]}')
                else:
                    fail_count += 1
                    pbar.set_postfix_str(f'❌ 失败')
                
                pbar.update(1)
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print(f"\n{'='*80}")
    print(f"  📊 转换完成总结")
    print(f"{'='*80}")
    print(f"\n✅ 成功: {success_count}/{len(hdf5_files)} 个文件")
    print(f"❌ 失败: {fail_count}/{len(hdf5_files)} 个文件")
    print(f"📈 总样本数: {total_samples_saved:,} 个有效训练样本")
    print(f"⏱️  总耗时: {duration:.1f} 秒")
    print(f"📁 输出位置: {output_dir}")
    
    if success_count > 0:
        avg_speed = total_samples_saved / duration if duration > 0 else 0
        print(f"⚡ 平均速度: {avg_speed:.0f} 样本/秒")
    
    print(f"\n📋 详细结果:")
    print(f"{'-'*80}")
    for result in results_list:
        print(f"   {result['message']}")
    
    print(f"\n📂 输出目录结构:")
    print(f"   {output_dir}/")
    for hdf5_file in hdf5_files[:3]:
        episode_name = os.path.splitext(os.path.basename(hdf5_file))[0]
        print(f"   └── {episode_name}/")
        print(f"       ├── front_image/     (第三视角图像 PNG)")
        print(f"       ├── wrist_image/     (手腕相机图像 PNG)")
        print(f"       ├── state/           (状态数据 .npy)")
        print(f"       ├── abs_action/      (绝对动作序列)")
        print(f"       └── rel_action/      (相对动作序列)")
    
    if len(hdf5_files) > 3:
        print(f"   ... 还有 {len(hdf5_files)-3} 个episode")
    
    print(f"\n💡 下一步:")
    print(f"   1. 查看数据: python3 view_npy_data.py '{output_dir}/<episode_name>/rel_action/action_0'")
    print(f"   2. 继续训练: 进入 RynnVLA-002 的 Step 3 生成对话文件")
    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HDF5 → 原始数据 自动转换工具 v2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  
  # 基本用法（自动扫描data目录下的所有HDF5文件）
  python convert_hdf5_to_raw.py --input_dir ./data
  
  # 指定输出基础目录
  python convert_hdf5_to_raw.py --input_dir ./data --output_base_dir ./output
  
  # 自定义输出目录名称
  python convert_hdf5_to_raw.py --input_dir ./data --output_dir_name my_raw_data
  
  # 使用单进程（调试时推荐）
  python convert_hdf5_to_raw.py --input_dir ./data --num_processes 1
  
  # 自动生成JSON配置文件
  python convert_hdf5_to_raw.py --input_dir ./data --generate_json
        """
    )
    
    parser.add_argument(
        '--input_dir', 
        type=str, 
        required=True,
        help='包含HDF5文件的输入目录'
    )
    
    parser.add_argument(
        '--output_base_dir', 
        type=str, 
        default=None,
        help='输出基础目录（默认与input_dir相同）'
    )
    
    parser.add_argument(
        '--output_dir_name', 
        type=str, 
        default='out_put_pre',
        help='输出目录名称（默认: out_put_pre），如果已存在会自动递增为 _2, _3 等'
    )
    
    parser.add_argument(
        '--num_processes', 
        type=int, 
        default=4,
        help='并行进程数（默认: 4），建议根据CPU核心数调整'
    )
    
    parser.add_argument(
        '--generate_json', 
        action='store_true',
        help='是否自动生成JSON配置文件（供RynnVLA-002训练使用）'
    )
    
    parser.add_argument(
        '--instruction', 
        type=str, 
        default='Teleoperation data collection',
        help='生成JSON时的指令文本（默认: Teleoperation data collection）'
    )
    
    args = parser.parse_args()
    main(args)
