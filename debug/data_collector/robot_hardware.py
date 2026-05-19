#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
机械臂硬件控制模块
整合双摄像头、主臂（教师）、从臂（学生）的统一接口
"""
import time
import struct
import enum
import cv2
import numpy as np
from serial import Serial
from typing import Optional, Tuple, List, Dict, Any


class TeacherArmController:
    """主臂（教师）控制器 - GBot 协议"""
    
    def __init__(self, port: str = '/dev/ttyUSB1'):
        self.port = port
        self._serial: Optional[Serial] = None
        self.is_connected = False
        # 舵机参数配置
        self.homing_offset = 2048  # 零位偏移
        self.resolution = 4096     # 分辨率
        
    def connect(self) -> bool:
        """连接到串口"""
        if self.is_connected:
            print(f"[Teacher] 已经连接到端口 {self.port}")
            return True
            
        try:
            self._serial = Serial(
                port=self.port,
                baudrate=230400,
                bytesize=8,
                parity='N',
                stopbits=1,
                timeout=0.5
            )
            self.is_connected = True
            print(f"[Teacher] 成功连接到端口 {self.port}")
            return True
        except Exception as e:
            print(f"[Teacher] 无法连接到端口 {self.port}: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        if self._serial and self._serial.is_open:
            self._serial.close()
            self.is_connected = False
            print("[Teacher] 已断开连接")
    
    def _bytes_to_short(self, data: bytes, signed: bool = False) -> int:
        """字节转短整型"""
        prefix = '<'
        format_char = 'h' if signed else 'H'
        return struct.unpack(f"{prefix}{format_char}", data)[0]
    
    class Address(enum.Enum):
        CURRENT_POSITION = (7, 2)
        
        @classmethod
        def get_address(cls, address: int):
            for addr in cls:
                if addr.value[0] == address:
                    return addr
            return None
    
    def _read_register(self, motor_id: int, address: 'Address') -> Optional[int]:
        """读取寄存器"""
        FRAME_HEADER = 0xAA
        FRAME_TAIL = 0xBB
        FRAME_CMD_READ = 0x03
        
        def checksum(id_val: int, cmd: int, data: list) -> int:
            return (id_val + cmd + len(data) + sum(data)) & 0xFF
        
        def frame_generator(id_val: int, cmd: int, data: list) -> bytearray:
            frame = bytearray()
            frame.append(FRAME_HEADER)
            frame.append(FRAME_HEADER)
            frame.append(id_val)
            frame.append(cmd)
            frame.append(len(data))
            for d in data:
                frame.append(d)
            frame.append(checksum(id_val, cmd, data))
            frame.append(FRAME_TAIL)
            return frame
        
        try:
            addr_data = [address.value[0], address.value[1]]
            frame = frame_generator(motor_id, FRAME_CMD_READ, addr_data)
            
            self._serial.reset_input_buffer()
            self._serial.write(frame)
            self._serial.flush()
            
            time.sleep(0.01)
            
            read_list = []
            start_time = time.time()
            while (time.time() - start_time) < 0.3:
                in_waiting = self._serial.in_waiting
                if in_waiting > 0:
                    read_list.extend(list(self._serial.read(in_waiting)))
                
                while len(read_list) >= 9:
                    if read_list[0] != FRAME_HEADER or read_list[1] != FRAME_HEADER:
                        read_list.pop(0)
                        continue
                    
                    data_length = read_list[4]
                    if len(read_list) < 9 + data_length:
                        break
                    
                    if read_list[8 + data_length] != FRAME_TAIL:
                        read_list.pop(0)
                        continue
                    
                    checksum_val = sum(read_list[2:7 + data_length]) & 0xFF
                    if checksum_val != read_list[7 + data_length]:
                        read_list.pop(0)
                        continue
                    
                    pos_addr = read_list[5]
                    if address.value[0] == pos_addr and address.value[1] == 2:
                        raw_pos = self._bytes_to_short(
                            bytearray(read_list[6:8])
                        )
                        return raw_pos
                    
                    read_list.pop(0)
                    
            return None
        except Exception as e:
            print(f"[Teacher] 读取失败: {e}")
            return None
    
    def read_all_joints(self, motor_ids: List[int] = None) -> np.ndarray:
        """读取所有关节角度（度）"""
        if motor_ids is None:
            motor_ids = [1, 2, 3, 4, 5, 6]
        
        angles = []
        for motor_id in motor_ids:
            raw_position = self._read_register(motor_id, self.Address.CURRENT_POSITION)
            if raw_position is not None:
                angle = ((raw_position - self.homing_offset) / self.resolution) * 360
                angles.append(angle)
            else:
                angles.append(0.0)
        
        return np.array(angles)


class StudentArmController:
    """从臂（学生）控制器 - Dynamixel 协议"""
    
    def __init__(self, port: str = '/dev/ttyUSB0'):
        self.port = port
        self.serial_port = None
        # Constants
        self.ADDR_PRESENT_POSITION = 56
        self.ADDR_GOAL_POSITION = 42
        self.ADDR_TORQUE_ENABLE = 40
        self.INST_READ = 2
        self.INST_WRITE = 3
        self.COMM_SUCCESS = 0
        self.COMM_RX_TIMEOUT = -6
        self.COMM_RX_CORRUPT = -7
        self.is_connected = False
        
    def connect(self) -> bool:
        """连接到串口"""
        import serial
        if self.is_connected:
            print(f"[Student] 已经连接到端口 {self.port}")
            return True
            
        try:
            self.serial_port = serial.Serial(
                port=self.port,
                baudrate=1000000,
                timeout=0.1
            )
            time.sleep(0.1)
            self.serial_port.reset_input_buffer()
            self.is_connected = True
            print(f"[Student] 成功连接到端口 {self.port}")
            return True
        except Exception as e:
            print(f"[Student] 无法连接到端口 {self.port}: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()
            self.is_connected = False
            print("[Student] 已断开连接")
    
    def _calculate_checksum(self, data):
        return (~sum(data)) & 0xFF
    
    def _send_packet(self, servo_id, instruction, parameters=None):
        if not self.serial_port or not self.serial_port.is_open:
            return False
        if parameters is None:
            parameters = []
        length = len(parameters) + 2
        packet_core = [servo_id, length, instruction] + parameters
        checksum = self._calculate_checksum(packet_core)
        packet = bytes([0xFF, 0xFF] + packet_core + [checksum])
        try:
            self.serial_port.reset_input_buffer()
            self.serial_port.write(packet)
            self.serial_port.flush()
            return True
        except Exception:
            return False
    
    def _read_packet(self):
        start_time = time.time()
        packet = []
        while (time.time() - start_time) < self.serial_port.timeout:
            if self.serial_port.in_waiting > 0:
                byte = self.serial_port.read(1)
                if not byte: continue
                byte = byte[0]

                if not packet and byte != 0xFF:
                    continue
                
                packet.append(byte)

                if len(packet) >= 2 and packet[-2:] == [0xFF, 0xFF]:
                    if len(packet) > 2:
                        packet = [0xFF, 0xFF]
                    continue

                if len(packet) > 4:
                    pkt_len = packet[3]
                    if len(packet) == pkt_len + 4:
                        core_data = packet[2:-1]
                        calculated_checksum = self._calculate_checksum(core_data)
                        if calculated_checksum == packet[-1]:
                            return self.COMM_SUCCESS, packet[4], packet[5:-1]
                        else:
                            return self.COMM_RX_CORRUPT, 0, []
        return self.COMM_RX_TIMEOUT, 0, []
    
    def enable_torque(self, servo_id):
        params = [self.ADDR_TORQUE_ENABLE, 1]
        return self._send_packet(servo_id, self.INST_WRITE, params)
    
    def enable_all_torque(self, servo_ids=None):
        """启用所有舵机的扭矩"""
        if servo_ids is None:
            servo_ids = list(range(1, 7))
        for servo_id in servo_ids:
            self.enable_torque(servo_id)
            time.sleep(0.02)
        print("[Student] 所有舵机扭矩已启用")
    
    def get_servo_angle(self, servo_id):
        """读取单个舵机角度（-90 到 90 度）"""
        if not self._send_packet(servo_id, self.INST_READ, [self.ADDR_PRESENT_POSITION, 2]):
            return None

        result, error, data = self._read_packet()

        if result != self.COMM_SUCCESS or error != 0:
            return None
        
        if data and len(data) >= 2:
            position = data[0] | (data[1] << 8)
            angle = ((position - 1024.0) / (3072.0 - 1024.0)) * 180.0 - 90.0
            angle = max(-90.0, min(90.0, angle))
            return angle
        
        return None
    
    def set_servo_angle(self, servo_id, angle):
        """设置舵机角度（-90 到 90 度）"""
        position = int(((angle + 90.0) / 180.0) * (3072.0 - 1024.0) + 1024.0)
        position = max(1024, min(3072, position))
        params = [self.ADDR_GOAL_POSITION, position & 0xFF, (position >> 8) & 0xFF]
        return self._send_packet(servo_id, self.INST_WRITE, params)
    
    def read_all_joints(self, servo_ids=None) -> np.ndarray:
        """读取所有关节角度（度）"""
        if servo_ids is None:
            servo_ids = list(range(1, 7))
        
        angles = []
        for servo_id in servo_ids:
            angle = self.get_servo_angle(servo_id)
            angles.append(angle if angle is not None else 0.0)
        
        return np.array(angles)
    
    def set_all_joints(self, angles: np.ndarray, servo_ids=None):
        """设置所有关节角度"""
        if servo_ids is None:
            servo_ids = list(range(1, 7))
        
        for i, servo_id in enumerate(servo_ids):
            if i < len(angles):
                self.set_servo_angle(servo_id, angles[i])


class DualCameraCapture:
    """双摄像头捕获类"""
    
    def __init__(self, 
                 wrist_camera_id: int = 0,   # 手腕相机 video0
                 front_camera_id: int = 2):   # 前视相机 video2
        self.wrist_camera_id = wrist_camera_id
        self.front_camera_id = front_camera_id
        self.wrist_cap = None
        self.front_cap = None
        self.wrist_connected = False
        self.front_connected = False
        
    def connect(self) -> bool:
        """连接摄像头"""
        wrist_ok = self._connect_camera('wrist', self.wrist_camera_id)
        front_ok = self._connect_camera('front', self.front_camera_id)
        
        return wrist_ok and front_ok
    
    def _connect_camera(self, name: str, camera_id: int) -> bool:
        """连接单个摄像头"""
        cap = cv2.VideoCapture(camera_id)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 256)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 256)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            if name == 'wrist':
                self.wrist_cap = cap
                self.wrist_connected = True
            else:
                self.front_cap = cap
                self.front_connected = True
                
            print(f"[Camera] {name.capitalize()} camera (video{camera_id}) connected")
            return True
        else:
            print(f"[Camera] Failed to connect {name} camera (video{camera_id})")
            return False
    
    def disconnect(self):
        """断开摄像头连接"""
        if self.wrist_cap and self.wrist_cap.isOpened():
            self.wrist_cap.release()
            self.wrist_connected = False
        if self.front_cap and self.front_cap.isOpened():
            self.front_cap.release()
            self.front_connected = False
        print("[Camera] Cameras disconnected")
    
    def capture_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """捕获双目图像"""
        wrist_img = None
        front_img = None
        
        if self.wrist_connected and self.wrist_cap.isOpened():
            ret, frame = self.wrist_cap.read()
            if ret:
                wrist_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if self.front_connected and self.front_cap.isOpened():
            ret, frame = self.front_cap.read()
            if ret:
                front_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        return wrist_img, front_img


class RobotDataCollector:
    """机器人数据采集器 - 整合所有硬件"""
    
    def __init__(self,
                 teacher_port: str = '/dev/ttyUSB1',
                 student_port: str = '/dev/ttyUSB0',
                 wrist_camera_id: int = 0,
                 front_camera_id: int = 2):
        
        self.teacher = TeacherArmController(port=teacher_port)
        self.student = StudentArmController(port=student_port)
        self.cameras = DualCameraCapture(
            wrist_camera_id=wrist_camera_id,
            front_camera_id=front_camera_id
        )
        
        self.is_initialized = False
        
    def initialize(self) -> bool:
        """初始化所有硬件"""
        print("\n" + "="*60)
        print("Initializing Robot Hardware...")
        print("="*60 + "\n")
        
        # 连接主臂
        teacher_ok = self.teacher.connect()
        
        # 连接从臂
        student_ok = self.student.connect()
        if student_ok:
            self.student.enable_all_torque()
        
        # 连接摄像头
        cameras_ok = self.cameras.connect()
        
        self.is_initialized = teacher_ok and student_ok and cameras_ok
        
        if self.is_initialized:
            print("\n" + "="*60)
            print("✓ All hardware initialized successfully!")
            print("="*60 + "\n")
        else:
            print("\n" + "="*60)
            print("✗ Some hardware failed to initialize!")
            print("="*60 + "\n")
        
        return self.is_initialized
    
    def cleanup(self):
        """清理资源"""
        print("\nCleaning up resources...")
        self.teacher.disconnect()
        self.student.disconnect()
        self.cameras.disconnect()
        print("Cleanup complete.\n")
    
    def capture_state(self) -> Dict[str, Any]:
        """
        捕获当前状态
        返回包含以下内容的字典：
        - wrist_image: 手腕相机图像 (numpy array)
        - front_image: 前视相机图像 (numpy array)
        - teacher_angles: 主臂关节角度 (numpy array, shape=(6,))
        - student_angles: 从臂当前关节角度 (numpy array, shape=(6,))
        - timestamp: 时间戳
        """
        timestamp = time.time()
        
        # 获取图像
        wrist_img, front_img = self.cameras.capture_frames()
        
        # 获取主臂角度（作为目标动作）
        teacher_angles = self.teacher.read_all_joints()
        
        # 获取从臂当前状态
        student_angles = self.student.read_all_joints()
        
        state = {
            'timestamp': timestamp,
            'wrist_image': wrist_img,
            'front_image': front_img,
            'teacher_angles': teacher_angles,  # 作为 action
            'student_angles': student_angles,  # 作为 state
        }
        
        return state
    
    def execute_action(self, target_angles: np.ndarray):
        """
        执行动作（控制从臂移动到目标位置）
        Args:
            target_angles: 目标关节角度数组 (6,)
        """
        self.student.set_all_joints(target_angles)


# 测试代码
if __name__ == '__main__':
    collector = RobotDataCollector()
    
    try:
        if collector.initialize():
            print("\nTesting data capture for 10 seconds...")
            start_time = time.time()
            
            while (time.time() - start_time) < 10:
                state = collector.capture_state()
                
                print(f"\rTime: {time.time()-start_time:.1f}s | "
                      f"Teacher: [{state['teacher_angles'][0]:.1f}, ...] | "
                      f"Student: [{state['student_angles'][0]:.1f}, ...] | "
                      f"Wrist: {'OK' if state['wrist_image'] is not None else 'FAIL'} | "
                      f"Front: {'OK' if state['front_image'] is not None else 'FAIL'}",
                      end='', flush=True)
                
                time.sleep(0.1)
            
            print("\n\nTest completed!")
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    finally:
        collector.cleanup()
