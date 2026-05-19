#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LeRobot 标准格式数据采集器
直接生成符合 LeRobot 规范的 HDF5 数据集

功能：
1. 遥操作模式：主臂控制从臂，同时录制数据
2. 自动生成 HDF5 文件（LeRobot 标准格式）
3. 支持多任务、多 episode 管理
4. 可直接用于 LeRobot 或转换为 RynnVLA-002 格式
"""
import os
import sys
import time
import json
import h5py
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from robot_hardware import RobotDataCollector


class LeRobotDataCollector:
    """
    LeRobot 标准数据采集器
    
    输出格式：
    - episode_000000.hdf5
      ├── obs/
      │   ├── front_image  (N, H, W, C) uint8
      │   ├── wrist_image  (N, H, W, C) uint8
      │   └── state        (N, 6) float32
      ├── action           (N, 6) float32
      ├── timestamp         (N,) float32
      └── attrs:
          ├── task_index: int
          └── language_instruction: str
    """
    
    def __init__(self,
                 output_dir: str,
                 repo_id: str = "robot_data",
                 fps: int = 30,
                 resolution: tuple = (256, 256),
                 tags: list = None):
        
        self.output_dir = Path(output_dir) / repo_id
        self.repo_id = repo_id
        self.fps = fps
        self.resolution = resolution
        self.tags = tags or []
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 当前 episode 数据缓冲区
        self.current_episode_data = {
            'front_images': [],
            'wrist_images': [],
            'states': [],
            'actions': [],
            'timestamps': []
        }
        
        self.episode_counter = 0
        self.frame_counter = 0
        self.is_recording = False
        self.episode_start_time = None
        
        print(f"[LeRobot Collector] Output dir: {self.output_dir}")
    
    def start_episode(self, 
                      task_index: int = 0,
                      instruction: str = "Complete the task"):
        """开始新的 episode 录制"""
        self.episode_start_time = time.time()
        self.frame_counter = 0
        
        # 重置数据缓冲区
        self.current_episode_data = {
            'front_images': [],
            'wrist_images': [],
            'states': [],
            'actions': [],
            'timestamps': []
        }
        
        self.is_recording = True
        print(f"\n[Episode {self.episode_counter:06d}] Started recording")
        print(f"  Task: {instruction}")
        print(f"  Tags: {self.tags}")
    
    def record_frame(self, state: Dict[str, Any]):
        """记录单帧数据"""
        if not self.is_recording:
            return
        
        try:
            # 前视图像 (HWC uint8)
            if state['front_image'] is not None:
                front_img = state['front_image']
                if front_img.dtype != np.uint8:
                    front_img = (front_img * 255).astype(np.uint8)
                self.current_episode_data['front_images'].append(front_img)
            
            # 手腕图像 (HWC uint8)
            if state['wrist_image'] is not None:
                wrist_img = state['wrist_image']
                if wrist_img.dtype != np.uint8:
                    wrist_img = (wrist_img * 255).astype(np.uint8)
                self.current_episode_data['wrist_images'].append(wrist_img)
            
            # 状态 (从臂当前角度，float32)
            state_data = state['student_angles'].astype(np.float32)
            self.current_episode_data['states'].append(state_data)
            
            # 动作 (主臂目标角度，float32)
            action_data = state['teacher_angles'].astype(np.float32)
            self.current_episode_data['actions'].append(action_data)
            
            # 时间戳
            timestamp = time.time() - self.episode_start_time
            self.current_episode_data['timestamps'].append(timestamp)
            
            self.frame_counter += 1
            
        except Exception as e:
            print(f"\n[Error] Failed to record frame: {e}")
    
    def stop_episode(self) -> Optional[Dict]:
        """停止并保存当前 episode"""
        if not self.is_recording:
            return None
        
        self.is_recording = False
        
        data = self.current_episode_data
        
        # 检查是否有有效数据
        if len(data['actions']) == 0:
            print(f"[Episode {self.episode_counter:06d}] Empty episode, skipping")
            return None
        
        # 保存为 HDF5
        hdf5_path = self._save_episode_to_hdf5(
            episode_index=self.episode_counter,
            data=data,
            metadata={
                'task_index': 0,
                'language_instruction': f"Task with tags: {', '.join(self.tags)}"
            }
        )
        
        episode_info = {
            'episode_id': self.episode_counter,
            'num_frames': self.frame_counter,
            'duration_s': self.current_episode_data['timestamps'][-1],
            'hdf5_path': str(hdf5_path),
            'tags': self.tags
        }
        
        self.episode_counter += 1
        
        print(f"\n[Episode {episode_info['episode_id']:06d}] Saved successfully!")
        print(f"  Frames: {episode_info['num_frames']}")
        print(f"  Duration: {episode_info['duration_s']:.2f}s")
        print(f"  File: {hdf5_path.name}")
        
        return episode_info
    
    def _save_episode_to_hdf5(self, 
                              episode_index: int,
                              data: Dict[str, List],
                              metadata: Dict[str, Any]) -> Path:
        """保存单个 episode 到 HDF5 文件"""
        hdf5_filename = f"episode_{episode_index:06d}.hdf5"
        hdf5_path = self.output_dir / hdf5_filename
        
        with h5py.File(hdf5_path, 'w') as f:
            # 创建观测组
            obs_group = f.create_group("obs")
            
            # 保存图像 (N, H, W, C) uint8
            if data['front_images']:
                obs_group.create_dataset(
                    "front_image",
                    data=np.stack(data['front_images']),
                    dtype='uint8',
                    compression="gzip"
                )
            
            if data['wrist_images']:
                obs_group.create_dataset(
                    "wrist_image",
                    data=np.stack(data['wrist_images']),
                    dtype='uint8',
                    compression="gzip"
                )
            
            # 保存状态 (N, 6) float32
            if data['states']:
                obs_group.create_dataset(
                    "state",
                    data=np.stack(data['states']),
                    dtype='float32'
                )
            
            # 保存动作 (N, 6) float32
            if data['actions']:
                f.create_dataset(
                    "action",
                    data=np.stack(data['actions']),
                    dtype='float32'
                )
            
            # 保存时间戳
            if data['timestamps']:
                f.create_dataset(
                    "timestamp",
                    data=np.stack(data['timestamps']),
                    dtype='float32'
                )
            
            # 保存元数据
            f.attrs["task_index"] = metadata.get('task_index', 0)
            f.attrs["language_instruction"] = metadata.get('language_instruction', "")
        
        return hdf5_path
    
    def get_dataset_info(self) -> Dict:
        """获取数据集统计信息"""
        episodes = sorted(list(self.output_dir.glob("episode_*.hdf5")))
        
        total_frames = 0
        total_duration = 0
        
        for ep in episodes:
            try:
                with h5py.File(ep, 'r') as f:
                    num_frames = f['action'].shape[0]
                    total_frames += num_frames
                    if 'timestamp' in f:
                        total_duration += f['timestamp'][-1]
            except Exception as e:
                print(f"Warning: Could not read {ep}: {e}")
        
        info = {
            'repo_id': self.repo_id,
            'total_episodes': len(episodes),
            'total_frames': total_frames,
            'total_duration_s': round(total_duration, 2),
            'output_dir': str(self.output_dir),
            'fps': self.fps,
            'resolution': self.resolution,
            'tags': self.tags,
            'created_at': datetime.now().isoformat()
        }
        
        return info


def run_teleop_record(collector: RobotDataCollector,
                       args: argparse.Namespace):
    """
    运行遥操作录制模式
    
    功能：
    1. 从臂实时跟随主臂
    2. 按空格键开始/暂停录制
    3. 按 s 键保存当前 episode 并开始新的
    4. 按 q 键退出
    """
    
    lerobot_collector = LeRobotDataCollector(
        output_dir=args.root,
        repo_id=args.repo_id,
        fps=args.fps,
        tags=args.tags.split(',') if args.tags else []
    )
    
    print("\n" + "="*70)
    print("  LE ROBOT DATA COLLECTION SYSTEM")
    print("="*70)
    print("\n📋 Controls:")
    print("  [SPACE]     Start/Pause recording")
    print("  [S]         Save current episode & start new one")
    print("  [Q]         Quit and exit")
    print("\n⚙️  Settings:")
    print(f"  FPS:              {args.fps}")
    print(f"  Episode length:  {args.episode_time_s}s (target)")
    print(f"  Reset time:      {args.reset_time_s}s")
    print(f"  Num episodes:     {args.num_episodes}")
    print(f"  Repo ID:          {args.repo_id}")
    print(f"  Tags:             {lerobot_collector.tags}")
    print("="*70 + "\n")
    
    is_recording = False
    episode_count = 0
    frame_in_episode = 0
    last_print_time = 0
    control_interval = 1.0 / args.fps
    
    # 初始化硬件状态
    print("[INIT] Reading initial positions...")
    init_state = collector.capture_state()
    print(f"[INIT] Teacher: {init_state['teacher_angles']}")
    print(f"[INIT] Student: {init_state['student_angles']}\n")
    
    try:
        while True:
            loop_start = time.time()
            
            # 获取传感器数据
            state = collector.capture_state()
            
            # 遥操作控制：从臂跟随主臂
            teacher_angles = state['teacher_angles']
            
            if np.any(teacher_angles != 0):  # 只有主臂有有效数据时才控制
                collector.execute_action(teacher_angles)
            
            # 如果正在录制，记录这一帧
            if is_recording:
                lerobot_collector.record_frame(state)
                frame_in_episode += 1
            
            # 显示状态（每秒更新一次）
            current_time = time.time()
            if current_time - last_print_time >= 1.0:
                status = "● REC" if is_recording else "○ READY"
                
                t_angles = state['teacher_angles']
                s_angles = state['student_angles']
                
                t_str = ", ".join([f"{a:6.1f}" for a in t_angles[:3]])
                s_str = ", ".join([f"{a:6.1f}" for a in s_angles[:3]])
                
                cam_status = ("✓" if state['front_image'] is not None else "✗") + \
                             "/" + \
                             ("✓" if state['wrist_image'] is not None else "✗")
                
                print(f"\r[{status}] Ep:{episode_count:03d} "
                      f"Frame:{frame_in_episode:05d} | "
                      f"T:[{t_str}...] S:[{s_str}...] "
                      f"Cam:{cam_status}",
                      end='', flush=True)
                
                last_print_time = current_time
                
                # 检查是否达到 episode 最大时长
                if is_recording and frame_in_episode >= args.episode_time_s * args.fps:
                    print(f"\n\n[AUTO] Episode {episode_count} reached max duration ({args.episode_time_s}s)")
                    result = lerobot_collector.stop_episode()
                    if result:
                        episode_count += 1
                    
                    frame_in_episode = 0
                    is_recording = False
                    
                    # 等待重置时间
                    if episode_count < args.num_episodes:
                        print(f"[RESET] Waiting {args.reset_time_s}s before next episode...")
                        time.sleep(args.reset_time_s)
                        
                        # 自动开始新 episode
                        lerobot_collector.start_episode(instruction=f"Episode {episode_count}")
                        is_recording = True
                        
                        print(f"\n[START] Auto-started episode {episode_count}")
                    
                    # 检查是否完成所有 episode
                    if episode_count >= args.num_episodes:
                        print(f"\n\n✓ Completed all {args.num_episodes} episodes!")
                        break
            
            # 控制帧率
            elapsed = time.time() - loop_start
            sleep_time = max(0, control_interval - elapsed)
            time.sleep(sleep_time)
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    
    finally:
        # 停止当前录制
        if is_recording:
            lerobot_collector.stop_episode()
        
        # 打印数据集信息
        dataset_info = lerobot_collector.get_dataset_info()
        
        print("\n" + "="*70)
        print("  COLLECTION SUMMARY")
        print("="*70)
        print(f"  Total Episodes: {dataset_info['total_episodes']}")
        print(f"  Total Frames:   {dataset_info['total_frames']:,}")
        print(f"  Total Duration: {dataset_info['total_duration_s']:.1f}s")
        print(f"  Output Dir:     {dataset_info['output_dir']}/{dataset_info['repo_id']}/")
        print("="*70)
        
        print("\n📦 Next Steps:")
        print("  1. Review collected data:")
        print(f"     ls -la {dataset_info['output_dir']}/{dataset_info['repo_id']}/")
        print("\n  2. Convert to RynnVLA-002 format:")
        print("     python hdf5_to_rynnvla.py \\")
        print(f"       --input-dir {dataset_info['output_dir']}/{dataset_info['repo_id']} \\")
        print("       --output-dir ./processed_data \\")
        print("       --generate-vla --generate-world-model")


def main():
    parser = argparse.ArgumentParser(
        description='LeRobot Standard Data Collection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (record 10 episodes of 30 seconds each)
  python collect_lerobot.py record \\
    --root data \\
    --repo-id my_robot/task_name \\
    --tags pick,place \\
    --fps 30 \\
    --episode-time-s 30 \\
    --reset-time-s 6 \\
    --num-episodes 50

  # Quick test (3 episodes of 10 seconds)
  python collect_lerobot.py record \\
    --root ./test_data \\
    --repo-id quick_test \\
    --fps 30 \\
    --episode-time-s 10 \\
    --num-episodes 3
        """
    )
    
    parser.add_argument('command', type=str, choices=['record'],
                       help='Command to execute')
    
    # Hardware settings
    parser.add_argument('--teacher-port', type=str, default='/dev/ttyUSB1',
                       help='Teacher arm serial port')
    parser.add_argument('--student-port', type=str, default='/dev/ttyUSB0',
                       help='Student arm serial port')
    parser.add_argument('--wrist-camera', type=int, default=0,
                       help='Wrist camera device ID')
    parser.add_argument('--front-camera', type=int, default=2,
                       help='Front camera device ID')
    
    # Data collection settings
    parser.add_argument('--root', type=str, default='./data',
                       help='Root directory for datasets')
    parser.add_argument('--repo-id', type=str, required=True,
                       help='Repository ID (e.g., user/dataset_name)')
    parser.add_argument('--tags', type=str, default='',
                       help='Comma-separated tags (e.g., pick,place,pour)')
    parser.add_argument('--fps', type=int, default=30,
                       help='Recording frames per second')
    parser.add_argument('--episode-time-s', type=float, default=30.0,
                       help='Target episode length in seconds')
    parser.add_argument('--reset-time-s', type=float, default=6.0,
                       help='Reset time between episodes in seconds')
    parser.add_argument('--num-episodes', type=int, default=50,
                       help='Number of episodes to record')
    parser.add_argument('--push-to-hub', type=int, default=0,
                       help='Push to hub after collection (not implemented)')
    
    args = parser.parse_args()
    
    # 初始化硬件
    collector = RobotDataCollector(
        teacher_port=args.teacher_port,
        student_port=args.student_port,
        wrist_camera_id=args.wrist_camera,
        front_camera_id=args.front_camera
    )
    
    try:
        if not collector.initialize():
            print("Failed to initialize hardware!")
            sys.exit(1)
        
        # 执行命令
        if args.command == 'record':
            run_teleop_record(collector, args)
            
    finally:
        collector.cleanup()


if __name__ == '__main__':
    main()
