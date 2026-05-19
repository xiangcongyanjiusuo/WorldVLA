#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HDF5 to RynnVLA-002 格式转换器

将 LeRobot 标准的 HDF5 数据集转换为 RynnVLA-002 训练所需的格式：
1. VLA 模型对话文件 (用于动作预测训练)
2. 世界模型对话文件 (用于图像预测训练)
3. 归一化处理和统计信息

使用方法：
    python hdf5_to_rynnvla.py \\
        --input-dir data/my_dataset \\
        --output-dir processed_data \\
        --task-name my_task \\
        --generate-vla \\
        --generate-world-model
"""
import os
import sys
import json
import argparse
import h5py
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime


# RynnVLA-002 的归一化参数
MIN_VALUES_ACTION = np.array([
    -27.33398438, -27.24609375, -56.60156250,
    -51.50390625, -70.13671875, -9.07504368
])

MAX_VALUES_ACTION = np.array([
    31.20117188, 29.44335938, 34.89257812,
    45.87890625, 62.31445312, 74.56647491
])

MIN_VALUES_STATE = np.array([
    -88.68164062, 24.16992188, -8.70117188,
    -59.06250000, -161.01562500, -2.15053773
])

MAX_VALUES_STATE = np.array([
    73.47656250, 193.27148438, 182.46093750,
    101.60156250, 172.61718750, 68.23027802
])


class Hdf5ToRynnVlaConverter:
    """
    HDF5 → RynnVLA-002 转换器
    
    输入：LeRobot HDF5 格式数据集
        ├── episode_000000.hdf5
        │   ├── obs/front_image (N, H, W, C)
        │   ├── obs/wrist_image (N, H, W, C)
        │   ├── obs/state (N, 6)
        │   ├── action (N, 6)
        │   └── timestamp (N,)
    
    输出：RynnVLA-002 对话格式
        ├── convs/
        │   ├── {task}_vla_*.json
        │   └── {task}_worldmodel_*.json
    """
    
    def __init__(self,
                 input_dir: str,
                 output_dir: str,
                 task_name: str = "robot_task",
                 his: int = 1,
                 len_action: int = 20):
        
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.task_name = task_name
        self.his = his
        self.len_action = len_action
        
        # 创建输出目录
        (self.output_dir / "convs").mkdir(parents=True, exist_ok=True)
        
        print(f"[Converter] Input dir:  {self.input_dir}")
        print(f"[Converter] Output dir: {self.output_dir}")
        print(f"[Converter] Task name:  {self.task_name}")
        print(f"[Converter] History:   {self.his} frames")
        print(f"[Converter] Action seq: {self.len_action} steps")
    
    def find_hdf5_files(self) -> List[Path]:
        """查找所有 HDF5 文件"""
        hdf5_files = sorted(list(self.input_dir.glob("episode_*.hdf5")))
        print(f"\n[Converter] Found {len(hdf5_files)} episodes")
        return hdf5_files
    
    def read_episode(self, hdf5_path: Path) -> Optional[Dict[str, np.ndarray]]:
        """读取单个 HDF5 文件"""
        try:
            with h5py.File(hdf5_path, 'r') as f:
                data = {}
                
                # 读取观测数据
                if 'obs' in f:
                    obs_group = f['obs']
                    
                    if 'front_image' in obs_group:
                        data['front_images'] = obs_group['front_image'][:]
                    
                    if 'wrist_image' in obs_group:
                        data['wrist_images'] = obs_group['wrist_image'][:]
                    
                    if 'state' in obs_group:
                        data['states'] = obs_group['state'][:]
                
                # 读取动作
                if 'action' in f:
                    data['actions'] = f['action'][:]
                
                # 读取时间戳
                if 'timestamp' in f:
                    data['timestamps'] = f['timestamp'][:]
                
                # 读取元数据
                data['task_index'] = f.attrs.get('task_index', 0)
                data['instruction'] = f.attrs.get('language_instruction', '')
                
                return data
                
        except Exception as e:
            print(f"[Error] Failed to read {hdf5_path}: {e}")
            return None
    
    def generate_vla_conversations(self,
                                   hdf5_files: List[Path],
                                   task_description: str = None) -> str:
        """
        生成 VLA 模型对话数据
        
        格式：
        {
          "conversations": [
            {"from": "human", "value": "...<|state|><\|image\|>..."},
            {"from": "gpt", "value": "<|action|>..."}
          ],
          "image": [image_paths],
          "action": [action_paths],
          "state": [state_array]
        }
        """
        if task_description is None:
            task_description = f"Complete the {self.task_name} task"
        
        vla_conversations = []
        total_samples = 0
        
        for ep_idx, hdf5_path in enumerate(hdf5_files):
            print(f"\nProcessing episode {ep_idx+1}/{len(hdf5_files)}: {hdf5_path.name}")
            
            data = self.read_episode(hdf5_path)
            if data is None:
                continue
            
            num_frames = len(data.get('actions', []))
            
            if num_frames < self.his + self.len_action:
                print(f"  Skipping: too short ({num_frames} frames)")
                continue
            
            # 为每个时间步生成样本
            for t in range(self.his, num_frames - self.len_action + 1):
                conv = {
                    "conversations": [
                        {
                            "from": "human",
                            "value": (
                                f"What action should the robot take to "
                                f"{task_description}?"
                                f"<|state|>"
                                f"<\|image\|>" * ((self.his + 1) * 2)  # 双相机 x (历史+当前)
                            )
                        },
                        {
                            "from": "gpt",
                            "value": "<|action|>" * self.len_action
                        }
                    ],
                    "image": [],
                    "action": [],
                    "state": []
                }
                
                # 收集历史帧和当前帧的图像
                has_images = 'front_images' in data and 'wrist_images' in data
                
                for h in range(self.his + 1):
                    frame_idx = t - self.his + h
                    
                    if has_images and frame_idx < len(data['front_images']):
                        # 前视图像路径
                        front_img_path = hdf5_path.parent / "extracted_images" / \
                                        hdf5_path.stem / "front" / f"frame_{frame_idx}.png"
                        conv["image"].append(str(front_img_path))
                        
                        # 手腕图像路径
                        wrist_img_path = hdf5_path.parent / "extracted_images" / \
                                        hdf5_path.stem / "wrist" / f"frame_{frame_idx}.png"
                        conv["image"].append(str(wrist_img_path))
                
                # 当前状态
                if 'states' in data and t < len(data['states']):
                    state_data = data['states'][t]
                    conv["state"] = state_data.tolist()
                
                # 未来动作序列
                for a in range(self.len_action):
                    action_idx = t + a
                    if 'actions' in data and action_idx < len(data['actions']):
                        action_data = data['actions'][action_idx]
                        action_save_path = hdf5_path.parent / "extracted_actions" / \
                                          hdf5_path.stem / f"action_{action_idx}.npy"
                        conv["action"].append(str(action_save_path))
                
                vla_conversations.append(conv)
                total_samples += 1
            
            print(f"  Generated samples so far: {total_samples}")
        
        # 保存对话文件
        output_file = (self.output_dir / "convs" /
                      f"{self.task_name}_vla_his_{self.his}_lenact_{self.len_action}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(vla_conversations, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Saved {total_samples} VLA conversations")
        print(f"  Output: {output_file}")
        
        return str(output_file)
    
    def generate_world_model_conversations(self,
                                           hdf5_files: List[Path],
                                           camera_type: str = "front") -> str:
        """
        生成世界模型对话数据
        
        格式：
        {
          "conversations": [
            {"from": "human", "value": "...<\|image\|>...<|action|>"},
            {"from": "gpt", "value": "<\|image\|>"}
          ],
          "image": [current_image_paths, next_image_path],
          "action": [current_action_path]
        }
        """
        wm_conversations = []
        total_samples = 0
        
        img_key = 'front_images' if camera_type == 'front' else 'wrist_images'
        
        for ep_idx, hdf5_path in enumerate(hdf5_files):
            print(f"\nProcessing episode {ep_idx+1}/{len(hdf5_files)} ({camera_type}): "
                  f"{hdf5_path.name}")
            
            data = self.read_episode(hdf5_path)
            if data is None or img_key not in data:
                continue
            
            num_frames = len(data[img_key])
            
            if num_frames < self.his + 2:
                print(f"  Skipping: too short ({num_frames} frames)")
                continue
            
            # 为每个时间步生成样本
            for t in range(self.his, num_frames - 1):
                conv = {
                    "conversations": [
                        {
                            "from": "human",
                            "value": (
                                "Generate the next image based on the provided sequence "
                                "of historical images and corresponding actions."
                                f"<\|image\|>" * (self.his + 1) +
                                "<|action|>"
                            )
                        },
                        {
                            "from": "gpt",
                            "value": "<\|image\|>"
                        }
                    ],
                    "image": [],
                    "action": []
                }
                
                # 收集历史图像
                for h in range(self.his + 1):
                    frame_idx = t - self.his + h
                    
                    if frame_idx < len(data[img_key]):
                        img_path = hdf5_path.parent / "extracted_images" / \
                                  hdf5_path.stem / camera_type / f"frame_{frame_idx}.png"
                        conv["image"].append(str(img_path))
                
                # 当前动作
                if 'actions' in data and t < len(data['actions']):
                    action_path = hdf5_path.parent / "extracted_actions" / \
                                   hdf5_path.stem / f"action_{t}.npy"
                    conv["action"].append(str(action_path))
                
                # 下一帧图像（目标）
                if t + 1 < len(data[img_key]):
                    next_img_path = hdf5_path.parent / "extracted_images" / \
                                     hdf5_path.stem / camera_type / f"frame_{t+1}.png"
                    conv["image"].append(str(next_img_path))
                
                wm_conversations.append(conv)
                total_samples += 1
            
            print(f"  Generated samples so far: {total_samples}")
        
        # 保存对话文件
        output_file = (self.output_dir / "convs" /
                      f"{self.task_name}_worldmodel_his_{self.his}_{camera_type}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(wm_conversations, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Saved {total_samples} World Model conversations ({camera_type})")
        print(f"  Output: {output_file}")
        
        return str(output_file)
    
    def extract_raw_data(self, hdf5_files: List[Path]) -> Dict[str, int]:
        """
        提取原始数据（图像、动作）到单独的文件
        用于后续 tokenization
        """
        print("\n" + "="*60)
        print("EXTRACTING RAW DATA FROM HDF5")
        print("="*60)
        
        stats = {'images': 0, 'actions': 0, 'states': 0}
        
        for ep_idx, hdf5_path in enumerate(hdf5_files):
            print(f"\n[{ep_idx+1}/{len(hdf5_files)}] Extracting: {hdf5_path.name}")
            
            data = self.read_episode(hdf5_path)
            if data is None:
                continue
            
            ep_stem = hdf5_path.stem
            
            # 提取前视图像
            if 'front_images' in data:
                from PIL import Image
                out_dir = hdf5_path.parent / "extracted_images" / ep_stem / "front"
                out_dir.mkdir(parents=True, exist_ok=True)
                
                for i, img in enumerate(data['front_images']):
                    img_pil = Image.fromarray(img.astype(np.uint8))
                    img_pil.save(out_dir / f"frame_{i}.png")
                    stats['images'] += 1
            
            # 提取手腕图像
            if 'wrist_images' in data:
                from PIL import Image
                out_dir = hdf5_path.parent / "extracted_images" / ep_stem / "wrist"
                out_dir.mkdir(parents=True, exist_ok=True)
                
                for i, img in enumerate(data['wrist_images']):
                    img_pil = Image.fromarray(img.astype(np.uint8))
                    img_pil.save(out_dir / f"frame_{i}.png")
                    stats['images'] += 1
            
            # 提取动作
            if 'actions' in data:
                out_dir = hdf5_path.parent / "extracted_actions" / ep_stem
                out_dir.mkdir(parents=True, exist_ok=True)
                
                for i, action in enumerate(data['actions']):
                    np.save(out_dir / f"action_{i}.npy", action)
                    stats['actions'] += 1
            
            # 提取状态
            if 'states' in data:
                out_dir = hdf5_path.parent / "extracted_states" / ep_stem
                out_dir.mkdir(parents=True, exist_ok=True)
                
                for i, state in enumerate(data['states']):
                    np.save(out_dir / f"state_{i}.npy", state)
                    stats['states'] += 1
            
            print(f"  Extracted: {len(data.get('front_images', []))} front images, "
                  f"{len(data.get('wrist_images', []))} wrist images, "
                  f"{len(data.get('actions', []))} actions, "
                  f"{len(data.get('states', []))} states")
        
        print(f"\n✓ Extraction complete!")
        print(f"  Total images: {stats['images']:,}")
        print(f"  Total actions: {stats['actions']:,}")
        print(f"  Total states:  {stats['states']:,}")
        
        return stats
    
    def calculate_statistics(self, hdf5_files: List[Path]) -> Dict:
        """计算数据集统计信息"""
        print("\n" + "="*60)
        print("CALCULATING DATASET STATISTICS")
        print("="*60)
        
        all_actions = []
        all_states = []
        
        for hdf5_path in hdf5_files:
            data = self.read_episode(hdf5_path)
            if data is None:
                continue
            
            if 'actions' in data:
                all_actions.extend(data['actions'].tolist())
            
            if 'states' in data:
                all_states.extend(data['states'].tolist())
        
        if not all_actions:
            print("No data found!")
            return {}
        
        all_actions = np.array(all_actions)
        all_states = np.array(all_states)
        
        stats = {
            'total_samples': len(all_actions),
            'action': {
                'min': all_actions.min(axis=0).tolist(),
                'max': all_actions.max(axis=0).tolist(),
                'mean': all_actions.mean(axis=0).tolist(),
                'std': all_actions.std(axis=0).tolist(),
            },
            'state': {
                'min': all_states.min(axis=0).tolist(),
                'max': all_states.max(axis=0).tolist(),
                'mean': all_states.mean(axis=0).tolist(),
                'std': all_states.std(axis=0).tolist(),
            },
            'normalization_params': {
                'action_min': MIN_VALUES_ACTION.tolist(),
                'action_max': MAX_VALUES_ACTION.tolist(),
                'state_min': MIN_VALUES_STATE.tolist(),
                'state_max': MAX_VALUES_STATE.tolist()
            }
        }
        
        # 保存统计信息
        stats_file = self.output_dir / "convs" / f"{self.task_name}_statistics.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"\nDataset Statistics:")
        print(f"  Total samples: {stats['total_samples']:,}")
        print(f"\nAction ranges (your data):")
        for i in range(6):
            print(f"    Joint {i+1}: [{stats['action']['min'][i]:7.2f}, "
                  f"{stats['action']['max'][i]:7.2f}]")
        print(f"\nState ranges (your data):")
        for i in range(6):
            print(f"    Joint {i+1}: [{stats['state']['min'][i]:7.2f}, "
                  f"{stats['state']['max'][i]:7.2f}]")
        
        print(f"\n✓ Statistics saved to: {stats_file}")
        
        return stats


def main():
    parser = argparse.ArgumentParser(
        description='Convert LeRobot HDF5 data to RynnVLA-002 format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert with VLA and world model generation
  python hdf5_to_rynnvla.py \\
    --input-dir data/my_robot/pick_place \\
    --output-dir processed_data \\
    --task-name pick_place \\
    --extract-raw \\
    --generate-vla \\
    --generate-world-model

  # Quick conversion (VLA only)
  python hdf5_to_rynnvla.py \\
    --input-dir ./data/my_dataset \\
    --output-dir ./processed \\
    --generate-vla
        """
    )
    
    parser.add_argument('--input-dir', type=str, required=True,
                       help='Input directory containing HDF5 files')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='Output directory for converted data')
    parser.add_argument('--task-name', type=str, required=True,
                       help='Task name')
    parser.add_argument('--his', type=int, default=1,
                       help='Number of history frames')
    parser.add_argument('--len-action', type=int, default=20,
                       help='Action sequence length')
    
    parser.add_argument('--extract-raw', action='store_true',
                       help='Extract raw images and actions to files')
    parser.add_argument('--generate-vla', action='store_true',
                       help='Generate VLA model conversation files')
    parser.add_argument('--generate-world-model', action='store_true',
                       help='Generate world model conversation files')
    parser.add_argument('--calculate-stats', action='store_true',
                       help='Calculate dataset statistics')
    
    args = parser.parse_args()
    
    converter = Hdf5ToRynnVlaConverter(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        task_name=args.task_name,
        his=args.his,
        len_action=args.len_action
    )
    
    # 查找 HDF5 文件
    hdf5_files = converter.find_hdf5_files()
    
    if not hdf5_files:
        print("No HDF5 files found! Exiting.")
        return
    
    results = {}
    
    # 执行转换任务
    if args.extract_raw or args.generate_vla or args.generate_world_model:
        results['extraction'] = converter.extract_raw_data(hdf5_files)
    
    if args.calculate_stats or (not args.generate_vla and not args.generate_world_model):
        results['statistics'] = converter.calculate_statistics(hdf5_files)
    
    if args.generate_vla or (not args.extract_raw and not args.generate_world_model):
        results['vla'] = converter.generate_vla_conversations(
            hdf5_files,
            task_description=f"Complete the {args.task_name} task"
        )
    
    if args.generate_world-model:
        results['wm_front'] = converter.generate_world_model_conversations(
            hdf5_files, camera_type="front"
        )
        results['wm_wrist'] = converter.generate_world_model_conversations(
            hdf5_files, camera_type="wrist"
        )
    
    print("\n" + "="*70)
    print("CONVERSION COMPLETE!")
    print("="*70)
    print(f"\nOutput directory: {args.output_dir}/convs/")
    print("\nGenerated files:")
    for name, path in results.items():
        if isinstance(path, str):
            print(f"  ✓ {name}: {path}")
        elif isinstance(path, dict):
            print(f"  ✓ {name}: statistics calculated")
    
    print("\n🎯 Next Steps for RynnVLA-002 Training:")
    print("1. Tokenize the conversation files:")
    print("   cd rynnvla-002/data_lerobot")
    print(f"   python pretoken_lerobot_state.py \\")
    print(f"     --input-file {args.output_dir}/convs/{args.task_name}_vla_*.json \\")
    print(f"     --output-dir tokens/ \\")
    print(f"     --tokenizer-path ../ckpts/...")
    print("\n2. Configure training YAML files")
    print("3. Start training")


if __name__ == '__main__':
    main()
