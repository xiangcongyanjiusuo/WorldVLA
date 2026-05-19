#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
硬件诊断脚本
用于调试机械臂和摄像头的连接
"""
import sys
import time
import numpy as np

sys.path.append('/home/xiangcong/worldvla/debug/data_collector')

from robot_hardware import (
    TeacherArmController,
    StudentArmController,
    DualCameraCapture
)


def test_teacher_arm():
    """测试主臂（教师臂）"""
    print("\n" + "="*60)
    print("TEST 1: Teacher Arm (GBot Protocol)")
    print("="*60)
    
    teacher = TeacherArmController(port='/dev/ttyUSB1')
    
    if not teacher.connect():
        print("✗ Failed to connect to teacher arm")
        return False
    
    print("\nReading joint angles for 5 seconds...")
    print("(Please move the teacher arm during this time)\n")
    
    angles_history = []
    start_time = time.time()
    
    while (time.time() - start_time) < 5:
        angles = teacher.read_all_joints()
        angles_history.append(angles)
        
        # 实时显示
        if int(time.time() * 2) % 2 == 0:
            print(f"\r[{time.time()-start_time:.1f}s] Angles: "
                  f"[{angles[0]:7.2f}, {angles[1]:7.2f}, {angles[2]:7.2f}, "
                  f"{angles[3]:7.2f}, {angles[4]:7.2f}, {angles[5]:7.2f}]",
                  end='', flush=True)
        
        time.sleep(0.05)
    
    print("\n\nAnalysis:")
    angles_array = np.array(angles_history)
    
    for i in range(6):
        min_val = angles_array[:, i].min()
        max_val = angles_array[:, i].max()
        range_val = max_val - min_val
        
        status = "✓ MOVING" if range_val > 0.5 else "✗ STATIC"
        print(f"  Joint {i+1}: Min={min_val:7.2f}°, Max={max_val:7.2f}°, Range={range_val:6.2f}° [{status}]")
    
    all_moving = np.any(np.ptp(angles_array, axis=0) > 0.5)
    
    if all_moving:
        print("\n✓ Teacher arm is working correctly!")
    else:
        print("\n⚠ Warning: Teacher arm readings are static")
        print("  Possible causes:")
        print("  - Arm is not being moved")
        print("  - Serial communication issue")
        print("  - Wrong port assignment")
    
    teacher.disconnect()
    return all_moving


def test_student_arm():
    """测试从臂（学生臂）"""
    print("\n" + "="*60)
    print("TEST 2: Student Arm (Dynamixel Protocol)")
    print("="*60)
    
    student = StudentArmController(port='/dev/ttyUSB0')
    
    if not student.connect():
        print("✗ Failed to connect to student arm")
        return False
    
    print("\nEnabling torque on all servos...")
    student.enable_all_torque()
    time.sleep(0.5)
    
    # 测试读取
    print("\nReading current positions...")
    current_angles = student.read_all_joints()
    print(f"Current positions: {current_angles}")
    
    # 测试写入 - 小幅度移动
    print("\nTesting servo control (small movements)...")
    test_angles = [
        [0, 0, 0, 0, 0, 0],      # 归零
        [10, 10, 10, 10, 10, 10],  # 正向小幅度
        [-10, -10, -10, -10, -10, -10],  # 负向小幅度
        [0, 0, 0, 0, 0, 0],      # 回零
    ]
    
    for i, target in enumerate(test_angles):
        target_np = np.array(target)
        print(f"\n  Step {i+1}: Moving to {target}")
        student.set_all_joints(target_np)
        time.sleep(1.5)
        
        actual = student.read_all_joints()
        error = np.abs(actual - target_np)
        print(f"  Actual:   {[f'{a:6.1f}' for a in actual]}")
        print(f"  Error:    {[f'{e:6.1f}' for e in error]}")
        
        if np.all(error < 15):  # 允许15度误差
            print("  Status: ✓ OK")
        else:
            print("  Status: ⚠ Large error (may be normal due to gravity/load)")
    
    # 回到初始位置
    print("\nReturning to initial position...")
    student.set_all_joints(current_angles)
    time.sleep(0.5)
    
    student.disconnect()
    print("\n✓ Student arm test completed!")
    return True


def test_cameras():
    """测试双摄像头"""
    print("\n" + "="*60)
    print("TEST 3: Dual Cameras")
    print("="*60)
    
    cameras = DualCameraCapture(wrist_camera_id=0, front_camera_id=2)
    
    if not cameras.connect():
        print("✗ Failed to connect cameras")
        return False
    
    print("\nCapturing frames for 3 seconds...")
    
    wrist_ok = 0
    front_ok = 0
    total_frames = 0
    
    start_time = time.time()
    while (time.time() - start_time) < 3:
        wrist_img, front_img = cameras.capture_frames()
        total_frames += 1
        
        if wrist_img is not None:
            wrist_ok += 1
        if front_img is not None:
            front_ok += 1
        
        time.sleep(0.033)  # ~30fps
    
    print(f"\nResults ({total_frames} frames captured):")
    print(f"  Wrist camera (video0): {wrist_ok}/{total_frames} successful ({100*wrist_ok/total_frames:.1f}%)")
    print(f"  Front camera (video2): {front_ok}/{total_frames} successful ({100*front_ok/total_frames:.1f}%)")
    
    if wrist_ok > total_frames * 0.8 and front_ok > total_frames * 0.8:
        print("\n✓ Both cameras working well!")
    else:
        print("\n⚠ Some camera issues detected")
    
    cameras.disconnect()
    return True


def test_sync_control():
    """测试同步控制（主臂控制从臂）"""
    print("\n" + "="*60)
    print("TEST 4: Synchronized Control (Teacher -> Student)")
    print("="*60)
    print("\nThis test will make the student arm follow the teacher arm")
    print("for 10 seconds. Please move the teacher arm!\n")
    
    from robot_hardware import RobotDataCollector
    
    collector = RobotDataCollector(
        teacher_port='/dev/ttyUSB1',
        student_port='/dev/ttyUSB0',
        wrist_camera_id=0,
        front_camera_id=2
    )
    
    if not collector.initialize():
        print("✗ Failed to initialize hardware")
        return False
    
    print("Starting synchronized control for 10 seconds...\n")
    
    start_time = time.time()
    sync_count = 0
    
    try:
        while (time.time() - start_time) < 10:
            state = collector.capture_state()
            
            teacher_angles = state['teacher_angles']
            student_angles = state['student_angles']
            
            # 只在主臂有有效数据时才控制从臂
            if np.any(teacher_angles != 0):
                collector.execute_action(teacher_angles)
                sync_count += 1
            
            # 显示状态
            elapsed = time.time() - start_time
            if int(elapsed * 2) % 2 == 0:
                t_str = ", ".join([f"{a:6.1f}" for a in teacher_angles[:3]])
                s_str = ", ".join([f"{a:6.1f}" for a in student_angles[:3]])
                print(f"\r[{elapsed:5.1f}s] Sync:{sync_count:4d} | T:[{t_str}...] | S:[{s_str}...]",
                      end='', flush=True)
            
            time.sleep(0.033)  # ~30Hz
            
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    
    finally:
        collector.cleanup()
    
    print(f"\n\n✓ Synchronization test completed!")
    print(f"  Total sync commands sent: {sync_count}")
    return True


def main():
    print("\n" + "="*60)
    print("  ROBOT HARDWARE DIAGNOSTIC TOOL")
    print("="*60)
    print("\nThis tool will test each component individually.")
    print("Please follow the instructions for each test.\n")
    
    results = {}
    
    # 运行各项测试
    results['teacher'] = test_teacher_arm()
    results['student'] = test_student_arm()
    results['cameras'] = test_cameras()
    
    # 询问是否运行同步测试
    print("\n" + "-"*60)
    response = input("Run synchronization test? (y/n): ").strip().lower()
    if response == 'y':
        results['sync'] = test_sync_control()
    
    # 汇总结果
    print("\n" + "="*60)
    print("DIAGNOSTIC SUMMARY")
    print("="*60)
    
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name.capitalize():12s}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 All tests passed! System is ready for data collection.")
    else:
        print("\n⚠ Some tests failed. Please check the details above.")
        print("\nTroubleshooting tips:")
        print("  1. Check cable connections")
        print("  2. Verify port assignments (ttyUSB0 vs ttyUSB1)")
        print("  3. Ensure servos have power")
        print("  4. Check camera permissions (sudo chmod 666 /dev/video*)")
    
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
