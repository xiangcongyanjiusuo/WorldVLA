#!/usr/bin/env python
# -*- coding: utf-8 -*-
import serial
import time
import sys

class ServoController:
    def __init__(self, port="/dev/ttyUSB0", baudrate=1000000, timeout=0.1):
        self.port_name = port
        self.serial_port = None
        self.ADDR_PRESENT_POSITION = 56
        self.ADDR_GOAL_POSITION = 42
        self.ADDR_TORQUE_ENABLE = 40
        self.INST_READ = 2
        self.INST_WRITE = 3
        self.COMM_SUCCESS = 0
        self.COMM_RX_TIMEOUT = -6
        self.COMM_RX_CORRUPT = -7
        
        try:
            self.serial_port = serial.Serial(port, baudrate=baudrate, timeout=timeout)
            time.sleep(0.1)
            self.serial_port.reset_input_buffer()
            print(f"Successfully opened port {port}.")
        except serial.SerialException as e:
            print(f"Fatal: Could not open port {port}: {e}")
            sys.exit(1)

    def close(self):
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()
            print(f"Port {self.port_name} closed.")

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

    def get_servo_angle(self, servo_id):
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

    def enable_torque(self, servo_id):
        params = [self.ADDR_TORQUE_ENABLE, 1]
        return self._send_packet(servo_id, self.INST_WRITE, params)

    def set_servo_angle(self, servo_id, angle):
        position = int(((angle + 90.0) / 180.0) * (3072.0 - 1024.0) + 1024.0)
        position = max(1024, min(3072, position))
        params = [self.ADDR_GOAL_POSITION, position & 0xFF, (position >> 8) & 0xFF]
        return self._send_packet(servo_id, self.INST_WRITE, params)

def main():
    STUDENT_PORT = "/dev/ttyUSB0"
    BAUDRATE = 1000000
    SERVO_IDS = list(range(1, 7))
    
    controller = None
    try:
        controller = ServoController(port=STUDENT_PORT, baudrate=BAUDRATE)
        
        print("Enabling torque for all servos...")
        for servo_id in SERVO_IDS:
            controller.enable_torque(servo_id)
            time.sleep(0.05)
        print("✓ Torque enabled for all servos.\n")

        print("测试模式选择：")
        print("1. 读取所有舵机当前角度")
        print("2. 设置所有舵机到指定角度")
        print("3. 连续读取并显示角度")
        choice = input("\n请选择 (1/2/3): ").strip()

        if choice == '1':
            print("\n读取所有舵机当前角度：")
            for servo_id in SERVO_IDS:
                angle = controller.get_servo_angle(servo_id)
                if angle is not None:
                    print(f"  Servo {servo_id}: {angle:.1f}°")
                else:
                    print(f"  Servo {servo_id}: 读取失败")

        elif choice == '2':
            try:
                target_angle = float(input("请输入目标角度 (-90 到 90): "))
                target_angle = max(-90, min(90, target_angle))
                print(f"\n设置所有舵机到 {target_angle:.1f}°...")
                for servo_id in SERVO_IDS:
                    if controller.set_servo_angle(servo_id, target_angle):
                        print(f"  ✓ Servo {servo_id} 设置成功")
                    else:
                        print(f"  ✗ Servo {servo_id} 设置失败")
                    time.sleep(0.05)
            except ValueError:
                print("无效的角度值！")

        elif choice == '3':
            print("\n开始连续读取，按 Ctrl+C 停止...")
            print("-" * 70)
            while True:
                angles = []
                for servo_id in SERVO_IDS:
                    angle = controller.get_servo_angle(servo_id)
                    angles.append(angle if angle is not None else 0)
                
                output = " | ".join([f"Servo {i}: {angles[i-1]:6.1f}°" for i in SERVO_IDS])
                print(f"\r{output}", end="", flush=True)
                time.sleep(0.2)

        else:
            print("无效的选择！")

    except KeyboardInterrupt:
        print("\n\n程序已停止。")
    except Exception as e:
        print(f"\n发生错误：{e}")
    finally:
        if controller:
            controller.close()
        print("程序结束。")

if __name__ == '__main__':
    main()
