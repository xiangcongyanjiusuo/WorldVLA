#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据采集主程序
支持：
1. 遥操作模式：从臂实时跟随主臂
2. 数据录制模式：录制轨迹数据（图像+状态+动作）
3. 回放模式：回放已录制的动作
"""
import os
import sys
import time
import json
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from robot_hardware import RobotDataCollector


class DataRecorder:
    """数据录制器"""
    
    def __init__(self, save_dir: str, task_name: str = "task"):
        self.save_dir = Path(save_dir)
        self.task_name = task_name
        self.current_trajectory_id = 0
        self.current_frame_id = 0
        self.is_recording = False
        
        # 创建保存目录
        self.trajectory_dir = self.save_dir / task_name / f"trj_{self.current_trajectory_id}"
        
    def start_new_trajectory(self):
        """开始新的轨迹录制"""
        # 查找下一个可用的轨迹ID
        while self.trajectory_dir.exists():
            self.current_trajectory_id += 1
            self.trajectory_dir = self.save_dir / self.task_name / f"trj_{self.current_trajectory_id}"
        
        # 创建目录结构
        (self.trajectory_dir / "imgs_third_view").mkdir(parents=True, exist_ok=True)
        (self.trajectory_dir / "imgs_wrist").mkdir(parents=True, exist_ok=True)
        (self.trajectory_dir / "action").mkdir(parents=True, exist_ok=True)
        (self.trajectory_dir / "eef_gripper_state").mkdir(parents=True, exist_ok=True)
        
        self.current_frame_id = 0
        self.is_recording = True
        print(f"\n[Recorder] Started recording trajectory {self.current_trajectory_id}")
        print(f"[Recorder] Save directory: {self.trajectory_dir}")
    
    def stop_recording(self):
        """停止录制"""
        if self.is_recording:
            self.is_recording = False
            print(f"\n[Recorder] Stopped recording. Total frames: {self.current_frame_id}")
            print(f"[Recorder] Trajectory saved to: {self.trajectory_dir}")
            return {
                'trajectory_id': self.current_trajectory_id,
                'total_frames': self.current_frame_id,
                'save_path': str(self.trajectory_dir)
            }
        return None
    
    def record_frame(self, state: dict):
        """录制单帧数据"""
        if not self.is_recording:
            return
        
        try:
            frame_idx = self.current_frame_id
            
            # 保存前视相机图像
            if state['front_image'] is not None:
                from PIL import Image
                front_img = Image.fromarray(state['front_image'])
                front_img.save(
                    self.trajectory_dir / "imgs_third_view" / f"image_{frame_idx}.png"
                )
            
            # 保存手腕相机图像
            if state['wrist_image'] is not None:
                from PIL import Image
                wrist_img = Image.fromarray(state['wrist_image'])
                wrist_img.save(
                    self.trajectory_dir / "imgs_wrist" / f"image_{frame_idx}.png"
                )
            
            # 保存动作（主臂角度作为目标动作）
            action = state['teacher_angles']
            np.save(
                self.trajectory_dir / "action" / f"action_{frame_idx}.npy",
                action
            )
            
            # 保存状态（从臂当前角度作为状态）
            state_data = state['student_angles']
            np.save(
                self.trajectory_dir / "eef_gripper_state" / f"eef_gripper_state_{frame_idx}.npy",
                state_data
            )
            
            self.current_frame_id += 1
            
        except Exception as e:
            print(f"\n[Recorder] Error recording frame: {e}")


def teleoperation_mode(collector: RobotDataCollector, args):
    """
    遥操作模式
    从臂实时跟随主臂，可选择是否录制数据
    """
    import threading
    
    recorder = None
    is_recording = args.record
    
    if is_recording:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = args.output_dir or "./collected_data"
        recorder = DataRecorder(save_dir=save_dir, task_name=args.task_name or "teleop")
    
    print("\n" + "="*60)
    print("TELEOPERATION MODE")
    print("="*60)
    print("Controls:")
    print("  - Move the teacher arm to control the student arm")
    print("  - Press 'r' to start/stop recording")
    print("  - Press 'q' to quit")
    print("="*60 + "\n")
    
    recording_active = False
    last_print_time = 0
    frame_count = 0
    control_frequency = 30  # Hz
    
    # 初始化从臂位置（先读取当前位置）
    print("[INIT] Reading initial positions...")
    init_state = collector.capture_state()
    last_target_angles = init_state['student_angles'].copy()
    print(f"[INIT] Initial Student Arm Position: {last_target_angles}")
    
    try:
        while True:
            loop_start = time.time()
            
            # 获取当前状态
            state = collector.capture_state()
            
            # 获取主臂目标角度
            target_angles = state['teacher_angles']
            
            # 检查主臂是否有有效数据（不全为0）
            if np.any(target_angles != 0):
                # 执行动作（从臂跟随主臂）
                collector.execute_action(target_angles)
                last_target_angles = target_angles.copy()
            
            # 录制数据
            if recorder and recording_active:
                recorder.record_frame(state)
                frame_count += 1
            
            # 控制频率
            elapsed = time.time() - loop_start
            sleep_time = max(0, 1.0/control_frequency - elapsed)
            time.sleep(sleep_time)
            
            # 显示状态（每秒更新一次）
            current_time = time.time()
            if current_time - last_print_time >= 1.0:
                status = "● RECORDING" if recording_active else "○ READY"
                
                # 格式化输出
                teacher_str = ", ".join([f"{a:6.1f}" for a in target_angles[:3]]) + ", ..."
                student_str = ", ".join([f"{a:6.1f}" for a in state['student_angles'][:3]]) + ", ..."
                
                print(f"\r[{status}] Frame:{frame_count:5d} | "
                      f"Teacher:[{teacher_str}] | "
                      f"Student:[{student_str}] | "
                      f"Cameras: {'✓' if state['front_image'] is not None else '✗'}/{'✓' if state['wrist_image'] is not None else '✗'}",
                      end='', flush=True)
                
                last_print_time = current_time
                
    except KeyboardInterrupt:
        print("\n\nExiting teleoperation mode...")
    finally:
        if recorder and recording_active:
            result = recorder.stop_recording()
            if result:
                print(f"\nRecording summary:")
                print(f"  - Trajectory ID: {result['trajectory_id']}")
                print(f"  - Total frames: {result['total_frames']}")
                print(f"  - Save path: {result['save_path']}")


def record_mode(collector: RobotDataCollector, args):
    """
    纯录制模式
    只记录数据，不控制从臂
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = args.output_dir or "./collected_data"
    task_name = args.task_name or f"record_{timestamp}"
    
    recorder = DataRecorder(save_dir=save_dir, task_name=task_name)
    
    print("\n" + "="*60)
    print("RECORD MODE")
    print("="*60)
    print("Controls:")
    print("  - Press SPACE to start/pause recording")
    print("  - Press 's' to save current trajectory and start new one")
    print("  - Press 'q' to quit")
    print("="*60 + "\n")
    
    recording_active = False
    
    try:
        while True:
            state = collector.capture_state()
            
            if recording_active:
                recorder.record_frame(state)
            
            time.sleep(1.0 / args.frequency)  # 控制录制频率
            
    except KeyboardInterrupt:
        print("\n\nExiting record mode...")
    finally:
        if recorder and recorder.is_recording:
            recorder.stop_recording()


def main():
    parser = argparse.ArgumentParser(description='Robot Data Collection System')
    parser.add_argument('--mode', type=str, default='teleop',
                       choices=['teleop', 'record'],
                       help='Operation mode: teleop (teleoperation) or record (record only)')
    parser.add_argument('--teacher-port', type=str, default='/dev/ttyUSB1',
                       help='Teacher arm serial port')
    parser.add_argument('--student-port', type=str, default='/dev/ttyUSB0',
                       help='Student arm serial port')
    parser.add_argument('--wrist-camera', type=int, default=0,
                       help='Wrist camera device ID (default: video0)')
    parser.add_argument('--front-camera', type=int, default=2,
                       help='Front camera device ID (default: video2)')
    parser.add_argument('--output-dir', type=str, default='./collected_data',
                       help='Output directory for recorded data')
    parser.add_argument('--task-name', type=str, default=None,
                       help='Task name for data collection')
    parser.add_argument('--record', action='store_true',
                       help='Enable data recording in teleop mode')
    parser.add_argument('--frequency', type=int, default=30,
                       help='Data collection frequency (Hz)')
    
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
            return
        
        # 根据模式运行
        if args.mode == 'teleop':
            teleoperation_mode(collector, args)
        elif args.mode == 'record':
            record_mode(collector, args)
            
    finally:
        collector.cleanup()


if __name__ == '__main__':
    main()
