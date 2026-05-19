#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据处理脚本
将采集的原始数据转换为 RynnVLA-002 格式：
1. 生成 VLA 模型对话文件（用于动作预测训练）
2. 生成世界模型对话文件（用于图像预测训练）
3. 归一化状态和动作数据
"""
import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime


# RynnVLA-002 的归一化参数（来自 item_processor.py）
MIN_VALUES_ACTION = np.array([
    -27.33398438,
    -27.24609375,
    -56.60156250,
    -51.50390625,
    -70.13671875,
    -9.07504368
])

MAX_VALUES_ACTION = np.array([
    31.20117188,
    29.44335938,
    34.89257812,
    45.87890625,
    62.31445312,
    74.56647491
])

MIN_VALUES_STATE = np.array([
    -88.68164062,
    24.16992188,
    -8.70117188,
    -59.06250000,
    -161.01562500,
    -2.15053773
])

MAX_VALUES_STATE = np.array([
    73.47656250,
    193.27148438,
    182.46093750,
    101.60156250,
    172.61718750,
    68.23027802
])


def normalize_action(action: np.ndarray) -> np.ndarray:
    """归一化动作到 [-1, 1] 范围"""
    normalized = (action - MIN_VALUES_ACTION) / (MAX_VALUES_ACTION - MIN_VALUES_ACTION + 1e-8)
    return 2 * normalized - 1


def unnormalize_action(normalized_action: np.ndarray) -> np.ndarray:
    """反归一化动作"""
    action = (normalized_action + 1) / 2 * (MAX_VALUES_ACTION - MIN_VALUES_ACTION + 1e-8) + MIN_VALUES_ACTION
    return action


def normalize_state(state: np.ndarray) -> np.ndarray:
    """归一化状态到 [-1, 1] 范围"""
    normalized = (state - MIN_VALUES_STATE) / (MAX_VALUES_STATE - MIN_VALUES_STATE + 1e-8)
    return 2 * normalized - 1


def unnormalize_state(normalized_state: np.ndarray) -> np.ndarray:
    """反归一化状态"""
    state = (normalized_state + 1) / 2 * (MAX_VALUES_STATE - MIN_VALUES_STATE + 1e-8) + MIN_VALUES_STATE
    return state


class DataProcessor:
    """数据处理器"""
    
    def __init__(self, 
                 input_dir: str,
                 output_dir: str,
                 task_name: str = "robot_task",
                 his: int = 1,           # 历史帧数
                 len_action: int = 20,    # 动作序列长度
                 resolution: int = 256):  # 图像分辨率
        
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.task_name = task_name
        self.his = his
        self.len_action = len_action
        self.resolution = resolution
        
        # 创建输出目录
        (self.output_dir / "convs").mkdir(parents=True, exist_ok=True)
        
    def find_trajectories(self) -> List[Path]:
        """查找所有轨迹目录"""
        task_dir = self.input_dir / self.task_name
        if not task_dir.exists():
            print(f"[Error] Task directory not found: {task_dir}")
            return []
        
        trajectories = []
        for trj_dir in sorted(task_dir.glob("trj_*")):
            if trj_dir.is_dir() and (trj_dir / "action").exists():
                trajectories.append(trj_dir)
        
        print(f"Found {len(trajectories)} trajectories in {task_dir}")
        return trajectories
    
    def get_trajectory_length(self, trj_dir: Path) -> int:
        """获取轨迹长度"""
        action_dir = trj_dir / "action"
        if not action_dir.exists():
            return 0
        
        action_files = sorted(action_dir.glob("action_*.npy"))
        return len(action_files)
    
    def generate_vla_conversations(self, 
                                   trajectories: List[Path],
                                   task_description: str = None):
        """
        生成 VLA 模型的对话数据
        格式：text instruction + state + images -> actions
        """
        if task_description is None:
            task_description = f"Complete the {self.task_name} task"
        
        vla_conversations = []
        
        for trj_idx, trj_dir in enumerate(trajectories):
            print(f"\nProcessing trajectory {trj_idx+1}/{len(trajectories)}: {trj_dir.name}")
            
            traj_len = self.get_trajectory_length(trj_dir)
            
            if traj_len < self.his + self.len_action:
                print(f"  Skipping: trajectory too short ({traj_len} frames)")
                continue
            
            # 遍历轨迹中的每个时间步
            for t in range(self.his, traj_len - self.len_action + 1):
                conv = {
                    "conversations": [
                        {
                            "from": "human",
                            "value": f"What action should the robot take to {task_description}?" +
                                     "<|state|>" +
                                     "<\|image\|>" * (self.his + 1) * 2  # 双相机 x 历史帧+当前帧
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
                for h in range(self.his + 1):
                    frame_idx = t - self.his + h
                    
                    # 前视相机图像
                    front_img_path = trj_dir / "imgs_third_view" / f"image_{frame_idx}.png"
                    if front_img_path.exists():
                        conv["image"].append(str(front_img_path.absolute()))
                    
                    # 手腕相机图像
                    wrist_img_path = trj_dir / "imgs_wrist" / f"image_{frame_idx}.png"
                    if wrist_img_path.exists():
                        conv["image"].append(str(wrist_img_path.absolute()))
                
                # 收集当前状态（从臂角度）
                state_path = trj_dir / "eef_gripper_state" / f"eef_gripper_state_{t}.npy"
                if state_path.exists():
                    state_data = np.load(state_path)
                    conv["state"] = state_data.tolist()
                
                # 收集未来动作序列
                for a in range(self.len_action):
                    action_idx = t + a
                    action_path = trj_dir / "action" / f"action_{action_idx}.npy"
                    if action_path.exists():
                        action_data = np.load(action_path)
                        conv["action"].append(str(action_path.absolute()))
                
                vla_conversations.append(conv)
            
            print(f"  Generated {len(vla_conversations)} conversations so far")
        
        # 保存对话文件
        output_file = (self.output_dir / "convs" / 
                      f"{self.task_name}_vla_his_{self.his}_lenact_{self.len_action}_{self.resolution}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(vla_conversations, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Saved {len(vla_conversations)} VLA conversations to:")
        print(f"  {output_file}")
        
        return output_file
    
    def generate_world_model_conversations(self,
                                           trajectories: List[Path],
                                           camera_type: str = "front"):
        """
        生成世界模型的对话数据
        格式：historical images + action -> next image(s)
        """
        wm_conversations = []
        
        for trj_idx, trj_dir in enumerate(trajectories):
            print(f"\nProcessing trajectory {trj_idx+1}/{len(trajectories)}: {trj_dir.name}")
            
            traj_len = self.get_trajectory_length(trj_dir)
            
            if traj_len < self.his + 2:
                print(f"  Skipping: trajectory too short ({traj_len} frames)")
                continue
            
            # 确定使用哪个相机的图像
            if camera_type == "front":
                img_dir_name = "imgs_third_view"
            else:  # wrist
                img_dir_name = "imgs_wrist"
            
            # 遍历轨迹
            for t in range(self.his, traj_len - 1):
                conv = {
                    "conversations": [
                        {
                            "from": "human",
                            "value": "Generate the next image based on the provided sequence of historical images and corresponding actions." +
                                     "<\|image\|>" * (self.his + 1) +
                                     "<|action|>"
                        },
                        {
                            "from": "gpt",
                            "value": "<\|image\|>"
                        }
                    ],
                    "image": [],
                    "action": []
                }
                
                # 收集历史帧图像
                for h in range(self.his + 1):
                    frame_idx = t - self.his + h
                    img_path = trj_dir / img_dir_name / f"image_{frame_idx}.png"
                    if img_path.exists():
                        conv["image"].append(str(img_path.absolute()))
                
                # 当前动作
                action_path = trj_dir / "action" / f"action_{t}.npy"
                if action_path.exists():
                    conv["action"].append(str(action_path.absolute()))
                
                # 下一帧图像（目标）
                next_img_path = trj_dir / img_dir_name / f"image_{t+1}.png"
                if next_img_path.exists():
                    conv["image"].append(str(next_img_path.absolute()))
                
                wm_conversations.append(conv)
            
            print(f"  Generated {len(wm_conversations)} world model conversations so far")
        
        # 保存对话文件
        output_file = (self.output_dir / "convs" /
                      f"{self.task_name}_worldmodel_his_{self.his}_{camera_type}_{self.resolution}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(wm_conversations, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Saved {len(wm_conversations)} World Model conversations to:")
        print(f"  {output_file}")
        
        return output_file
    
    def calculate_statistics(self, trajectories: List[Path]):
        """计算数据集统计信息（用于验证归一化范围）"""
        all_actions = []
        all_states = []
        
        for trj_dir in trajectories:
            traj_len = self.get_trajectory_length(trj_dir)
            
            for t in range(traj_len):
                # 动作
                action_path = trj_dir / "action" / f"action_{t}.npy"
                if action_path.exists():
                    action = np.load(action_path)
                    all_actions.append(action)
                
                # 状态
                state_path = trj_dir / "eef_gripper_state" / f"eef_gripper_state_{t}.npy"
                if state_path.exists():
                    state = np.load(state_path)
                    all_states.append(state)
        
        if all_actions:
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
                }
            }
            
            # 保存统计信息
            stats_file = self.output_dir / "convs" / f"{self.task_name}_statistics.json"
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2)
            
            print("\n" + "="*60)
            print("Dataset Statistics")
            print("="*60)
            print(f"Total samples: {stats['total_samples']}")
            print("\nAction ranges:")
            print(f"  Min: {[f'{x:.2f}' for x in stats['action']['min']]}")
            print(f"  Max: {[f'{x:.2f}' for x in stats['action']['max']]}")
            print(f"  Mean: {[f'{x:.2f}' for x in stats['action']['mean']]}")
            print(f"  Std: {[f'{x:.2f}' for x in stats['action']['std']]}")
            print("\nState ranges:")
            print(f"  Min: {[f'{x:.2f}' for x in stats['state']['min']]}")
            print(f"  Max: {[f'{x:.2f}' for x in stats['state']['max']]}")
            print("="*60)
            
            return stats
        
        return None


def main():
    parser = argparse.ArgumentParser(description='Process collected robot data for RynnVLA-002')
    parser.add_argument('--input-dir', type=str, required=True,
                       help='Input directory containing collected data')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='Output directory for processed data')
    parser.add_argument('--task-name', type=str, required=True,
                       help='Task name (should match collection task name)')
    parser.add_argument('--his', type=int, default=1,
                       help='Number of history frames (default: 1)')
    parser.add_argument('--len-action', type=int, default=20,
                       help='Action sequence length (default: 20)')
    parser.add_argument('--resolution', type=int, default=256,
                       help='Image resolution (default: 256)')
    parser.add_argument('--task-description', type=str, default=None,
                       help='Task description for VLA model')
    parser.add_argument('--generate-vla', action='store_true',
                       help='Generate VLA model conversation files')
    parser.add_argument('--generate-world-model', action='store_true',
                       help='Generate world model conversation files')
    parser.add_argument('--calculate-stats', action='store_true',
                       help='Calculate and save dataset statistics')
    
    args = parser.parse_args()
    
    processor = DataProcessor(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        task_name=args.task_name,
        his=args.his,
        len_action=args.len_action,
        resolution=args.resolution
    )
    
    # 查找轨迹
    trajectories = processor.find_trajectories()
    
    if not trajectories:
        print("No trajectories found! Exiting.")
        return
    
    # 处理数据
    if args.calculate_stats:
        processor.calculate_statistics(trajectories)
    
    if args.generate_vla or (not args.generate_world_model and not args.calculate_stats):
        processor.generate_vla_conversations(
            trajectories,
            task_description=args.task_description
        )
    
    if args.generate_world_model:
        # 为前视相机生成
        processor.generate_world_model_conversations(
            trajectories,
            camera_type="front"
        )
        # 为手腕相机生成
        processor.generate_world_model_conversations(
            trajectories,
            camera_type="wrist"
        )
    
    print("\n" + "="*60)
    print("Data processing completed!")
    print("="*60)
    print(f"\nOutput directory: {args.output_dir}")
    print("Next steps:")
    print("1. Review the generated conversation files")
    print("2. Tokenize the data using pretoken_lerobot.py")
    print("3. Configure training configs")
    print("4. Start training")


if __name__ == '__main__':
    main()
