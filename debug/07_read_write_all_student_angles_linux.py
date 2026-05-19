#!/usr/bin/env python
# -*- coding: utf-8 -*-
import serial
import time
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider

# --- ServoController Class ---

class ServoController:
    def __init__(self, port="/dev/ttyUSB0", baudrate=1000000, timeout=0.1):
        self.port_name = port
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
        
        try:
            self.serial_port = serial.Serial(port, baudrate=baudrate, timeout=timeout)
            time.sleep(0.1)
            self.serial_port.reset_input_buffer()
            print(f"Successfully opened port {port}.")
        except serial.SerialException as e:
            print(f"Fatal: Could not open port {port}: {e}")
            print("\n提示：如果连接失败，请检查：")
            print("1. 串口权限：sudo chmod 666 /dev/ttyUSB0")
            print("2. 确认串口设备：ls -l /dev/ttyUSB*")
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
        """读取舵机角度（-90 到 90 度）"""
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

    def _write_register(self, servo_id, address, value, size=2):
        params = [address]
        if size == 1:
            params.append(value & 0xFF)
        elif size == 2:
            params.extend([value & 0xFF, (value >> 8) & 0xFF])
        else:
            return False
        
        if not self._send_packet(servo_id, self.INST_WRITE, params):
            return False
        
        return True

    def enable_torque(self, servo_id):
        return self._write_register(servo_id, self.ADDR_TORQUE_ENABLE, 1, size=1)

    def set_servo_angle(self, servo_id, angle):
        """设置舵机角度（-90 到 90 度）"""
        position = int(((angle + 90.0) / 180.0) * (3072.0 - 1024.0) + 1024.0)
        position = max(1024, min(3072, position))
        
        return self._write_register(servo_id, self.ADDR_GOAL_POSITION, position, size=2)

# --- Main function with GUI and Real-time Display ---

def main():
    """主函数 - 读取并控制从机械臂舵机角度"""
    # 配置参数 - Linux 串口形式
    STUDENT_PORT = "/dev/ttyUSB0"  # 从机械臂使用 /dev/ttyUSB0
    BAUDRATE = 1000000
    SERVO_IDS = list(range(1, 7)) # 舵机 ID 1-6
    
    controller = None
    try:
        controller = ServoController(port=STUDENT_PORT, baudrate=BAUDRATE)
        
        # 启用所有舵机的扭矩
        print("Enabling torque for all servos...")
        for servo_id in SERVO_IDS:
            controller.enable_torque(servo_id)
            time.sleep(0.05)
        print("Torque enabled for all servos.")

        # 设置 matplotlib GUI
        fig, (ax_read, ax_control) = plt.subplots(2, 1, figsize=(10, 8))
        plt.subplots_adjust(left=0.25, bottom=0.1, top=0.9, right=0.95, hspace=0.4)
        fig.suptitle('Student Servo Angle - Read & Control (Linux)')

        # 上半部分：实时角度显示
        y_pos = np.arange(len(SERVO_IDS))
        bars = ax_read.barh(y_pos, [0] * len(SERVO_IDS), align='center')
        ax_read.set_yticks(y_pos, labels=[f'Servo {i}' for i in SERVO_IDS])
        ax_read.invert_yaxis()
        ax_read.set_xlabel('Angle (°)')
        ax_read.set_title('Real-time Joint Angles')
        ax_read.set_xlim(-100, 100)
        ax_read.grid(True, alpha=0.3)

        text_labels = [ax_read.text(0, i, '0.0°', va='center') for i in range(len(SERVO_IDS))]

        # 下半部分：控制滑块
        ax_control.set_axis_off()
        sliders = []
        for i, servo_id in enumerate(SERVO_IDS):
            ax_slider = plt.axes([0.25, 0.05 + i * 0.08, 0.65, 0.04])
            slider = Slider(
                ax=ax_slider,
                label=f'Servo {servo_id}',
                valmin=-90,
                valmax=90,
                valinit=0,
                valfmt='%0.1f°'
            )
            sliders.append(slider)

        def update_factory(servo_id):
            def update(val):
                angle = sliders[servo_id-1].val
                if not controller.set_servo_angle(servo_id, angle):
                    print(f"\rFailed to set angle for servo {servo_id}", end="")
                else:
                    print(f"\rServo {servo_id} angle set to {angle:.1f}°   ", end="")
            return update

        for i, servo_id in enumerate(SERVO_IDS):
            sliders[i].on_changed(update_factory(servo_id))

        def update_read(frame):
            """更新实时读取的角度显示"""
            angles = []
            for servo_id in SERVO_IDS:
                angle = controller.get_servo_angle(servo_id)
                angles.append(angle if angle is not None else 0)
            
            for i, (bar, angle_val) in enumerate(zip(bars, angles)):
                bar.set_width(angle_val)
                bar.set_color('steelblue' if angle_val >= 0 else 'lightcoral')
                
                text_labels[i].set_position((angle_val + 5 if angle_val >= 0 else angle_val - 5, i))
                text_labels[i].set_text(f"{angle_val:.1f}°")
                text_labels[i].set_ha('left' if angle_val >= 0 else 'right')

            return list(bars) + text_labels

        # 创建动画
        ani = animation.FuncAnimation(fig, update_read, blit=True, interval=50, cache_frame_data=False)

        print("\nGUI is ready.")
        print("- Upper panel: Real-time angle display")
        print("- Lower panel: Drag sliders to control servos")
        print("- Close the window to exit")
        plt.show()

    except KeyboardInterrupt:
        print("\nStopping program.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
    finally:
        if controller:
            controller.close()
        print("\nProgram finished.")

if __name__ == '__main__':
    main()
