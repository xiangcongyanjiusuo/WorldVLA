#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
遥操作数据采集脚本 v4.0 - 双线程架构

基于实际硬件代码重写：
- 教师臂：GBot 协议 (06_read_all_teacher_angles_linux.py)
- 学生臂：Dynamixel 协议 (07_read_write_all_student_angles_linux.py)
- 双摄像头显示

架构特点：
- 主线程：25 FPS 稳定显示 + HDF5 数据采集
- 控制线程：50 Hz 高频机械臂控制
- 线程安全的数据缓冲区，确保数据一致性
"""

import os

# 强制使用 X11 后端解决 Wayland 下按键问题
os.environ['QT_QPA_PLATFORM'] = 'xcb'
os.environ['GDK_BACKEND'] = 'x11'

import sys
import time
import h5py
import cv2
import numpy as np
from pathlib import Path
import threading
from typing import Optional, Dict


class ArmDataBuffer:
    """
    线程安全的机械臂数据缓冲区
    
    用于机械臂控制线程和主 UI 线程之间的数据共享，
    通过锁机制确保数据一致性。
    """
    
    def __init__(self):
        """初始化数据缓冲区"""
        self._lock = threading.Lock()
        self._teacher_angles = np.zeros(6)
        self._student_angles = np.zeros(6)
        self._is_running = False
    
    def update(self, teacher_angles: np.ndarray, student_angles: np.ndarray):
        """
        更新数据（由控制线程调用）
        
        Args:
            teacher_angles: 教师臂角度 (6,)
            student_angles: 学生臂角度 (6,)
        """
        with self._lock:
            self._teacher_angles = teacher_angles.copy()
            self._student_angles = student_angles.copy()
    
    def read(self) -> tuple:
        """
        读取数据（由主线程调用）
        
        Returns:
            tuple: (教师臂角度，学生臂角度)
        """
        with self._lock:
            return self._teacher_angles.copy(), self._student_angles.copy()
    
    def start(self):
        """启动数据缓冲"""
        self._is_running = True
    
    def stop(self):
        """停止数据缓冲"""
        self._is_running = False
    
    @property
    def is_running(self):
        """返回运行状态"""
        return self._is_running


class Camera:
    """摄像头管理类 - 支持双摄像头稳定采集"""
    
    def __init__(self, device_id: int, name: str = "Camera"):
        """
        初始化摄像头
        
        Args:
            device_id: 设备 ID (/dev/videoX 中的 X)
            name: 摄像头名称
        """
        self.device_id = device_id
        self.name = name
        self.cap = None
        self.is_opened = False
        self._last_frame = None
        
    def open(self) -> bool:
        """
        打开摄像头并配置参数
        
        Returns:
            bool: 是否成功打开
        """
        try:
            self.cap = cv2.VideoCapture(self.device_id)
            if self.cap.isOpened():
                # 配置摄像头参数
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # 预热摄像头
                for _ in range(10):
                    self.cap.read()
                
                self.is_opened = True
                print(f"[{self.name}] 成功打开 /dev/video{self.device_id}")
                return True
            else:
                print(f"[{self.name}] 无法打开 /dev/video{self.device_id}")
                return False
        except Exception as e:
            print(f"[{self.name}] 打开失败：{e}")
            return False
    
    def read(self) -> Optional[np.ndarray]:
        """
        读取一帧图像
        
        Returns:
            Optional[np.ndarray]: 图像帧，失败时返回 None 或最后一帧
        """
        if not self.is_opened or self.cap is None:
            return None
            
        try:
            ret, frame = self.cap.read()
            if ret:
                self._last_frame = frame
                return frame
            
            # 如果读取失败，返回最后一帧
            if self._last_frame is not None:
                return self._last_frame
            return None
        except Exception as e:
            return self._last_frame
    
    def close(self):
        """关闭摄像头"""
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
            self.is_opened = False


class TeacherArmController:
    """
    教师臂控制器 - GBot 协议
    
    基于 06_read_all_teacher_angles_linux.py 重写，
    用于读取教师臂的关节角度。
    
    串口配置：
    - 端口：/dev/ttyUSB1
    - 波特率：230400
    """
    
    FRAME_HEADER = 0xAA
    FRAME_TAIL = 0xBB
    FRAME_CMD_READ = 0x03
    
    def __init__(self, port: str = '/dev/ttyUSB1'):
        """
        初始化教师臂控制器
        
        Args:
            port: 串口端口
        """
        self.port = port
        self.serial = None
        self.is_connected = False
        
        # 舵机配置
        self.homing_offset = 2048
        self.resolution = 4096
        self.motor_ids = [1, 2, 3, 4, 5, 6]
        
    def connect(self) -> bool:
        """
        连接教师臂
        
        Returns:
            bool: 是否成功连接
        """
        from serial import Serial
        
        try:
            self.serial = Serial(
                port=self.port,
                baudrate=230400,
                bytesize=8,
                parity='N',
                stopbits=1,
                timeout=0.1
            )
            self.is_connected = True
            print(f"教师臂已连接：{self.port}")
            return True
        except Exception as e:
            print(f"教师臂连接失败：{e}")
            return False
    
    def read_all_angles(self) -> Optional[np.ndarray]:
        """
        读取所有舵机角度
        
        Returns:
            Optional[np.ndarray]: 6 个关节的角度数组
        """
        if not self.is_connected or self.serial is None:
            return None
        
        angles = np.zeros(6)
        
        for i, motor_id in enumerate(self.motor_ids):
            angle = self._read_single_motor_angle(motor_id)
            if angle is not None:
                angles[i] = angle
        
        return angles
    
    def _read_single_motor_angle(self, motor_id: int) -> Optional[float]:
        """
        读取单个舵机角度
        
        Args:
            motor_id: 舵机 ID
            
        Returns:
            Optional[float]: 角度值（0-360）
        """
        # 构建读取数据包
        packet = self._build_read_packet(motor_id, 56, 2)
        
        try:
            self.serial.write(packet)
            response = self.serial.read(8)
            
            if len(response) == 8:
                # 解析角度数据
                angle_raw = (response[5] << 8) | response[4]
                angle_deg = (angle_raw / self.resolution) * 360.0
                return angle_deg
        except Exception:
            pass
        
        return None
    
    def _build_read_packet(self, motor_id: int, address: int, length: int) -> bytes:
        """
        构建读取指令包
        
        Args:
            motor_id: 舵机 ID
            address: 寄存器地址
            length: 读取长度
            
        Returns:
            bytes: 指令包
        """
        packet = [
            self.FRAME_HEADER,
            motor_id,
            2,  # 长度
            self.FRAME_CMD_READ,
            address,
            length,
            self.FRAME_TAIL
        ]
        return bytes(packet)
    
    def disconnect(self):
        """断开连接"""
        if self.serial is not None and self.serial.is_open:
            self.serial.close()
        self.is_connected = False


# 主程序入口
if __name__ == "__main__":
    print("=" * 60)
    print("遥操作数据采集系统 v4.0")
    print("=" * 60)
    
    # 初始化摄像头
    front_camera = Camera(0, "前视")
    wrist_camera = Camera(2, "腕部")
    
    # 初始化教师臂
    teacher_arm = TeacherArmController()
    
    # 连接设备
    if not teacher_arm.connect():
        print("无法连接教师臂，退出程序")
        sys.exit(1)
    
    if not front_camera.open():
        print("无法打开前视摄像头，退出程序")
        sys.exit(1)
    
    if not wrist_camera.open():
        print("无法打开腕部摄像头，退出程序")
        sys.exit(1)
    
    print("\n系统初始化完成，按 Ctrl+C 退出")
    
    try:
        while True:
            # 读取教师臂角度
            angles = teacher_arm.read_all_angles()
            if angles is not None:
                print(f"\r教师臂角度：{angles}", end='', flush=True)
            
            # 读取图像
            front_img = front_camera.read()
            wrist_img = wrist_camera.read()
            
            time.sleep(0.04)  # 25 FPS
            
    except KeyboardInterrupt:
        print("\n\n正在退出...")
    finally:
        teacher_arm.disconnect()
        front_camera.close()
        wrist_camera.close()
        print("系统已关闭")
