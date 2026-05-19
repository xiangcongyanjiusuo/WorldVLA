#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
机械臂数据采集系统 - 主程序
完整的数据采集、处理和传输流程

使用示例：
1. 数据采集（遥操作模式）：
   python main.py collect --mode teleop --task-name pick_place --record

2. 数据处理：
   python main.py process --input-dir ./collected_data --task-name pick_place --generate-vla

3. 数据传输：
   python main.py transfer --mode scp --data-dir ./processed_data --server-address 192.168.1.100

4. 完整流程：
   python main.py full-pipeline --task-name demo_task
"""
import os
import sys
import argparse


def cmd_collect(args):
    """执行数据采集"""
    from data_collection import main as collection_main
    
    sys.argv = [
        'data_collection',
        '--mode', args.mode,
        '--teacher-port', args.teacher_port,
        '--student-port', args.student_port,
        '--wrist-camera', str(args.wrist_camera),
        '--front-camera', str(args.front_camera),
        '--output-dir', args.output_dir or './collected_data',
    ]
    
    if args.task_name:
        sys.argv.extend(['--task-name', args.task_name])
    
    if args.record:
        sys.argv.append('--record')
    
    if args.frequency:
        sys.argv.extend(['--frequency', str(args.frequency)])
    
    collection_main()


def cmd_process(args):
    """执行数据处理"""
    from data_processor import main as process_main
    
    sys.argv = [
        'data_processor',
        '--input-dir', args.input_dir,
        '--output-dir', args.output_dir or './processed_data',
        '--task-name', args.task_name,
        '--his', str(args.his),
        '--len-action', str(args.len_action),
        '--resolution', str(args.resolution),
    ]
    
    if args.task_description:
        sys.argv.extend(['--task-description', args.task_description])
    
    if args.generate_vla:
        sys.argv.append('--generate-vla')
    
    if args.generate_world_model:
        sys.argv.append('--generate-world-model')
    
    if args.calculate_stats:
        sys.argv.append('--calculate-stats')
    
    # 默认生成 VLA 对话文件
    if not args.generate_vla and not args.generate_world_model and not args.calculate_stats:
        sys.argv.append('--generate-vla')
    
    process_main()


def cmd_transfer(args):
    """执行数据传输"""
    from data_transmitter import main as transfer_main
    
    sys.argv = [
        'data_transmitter',
        '--mode', args.transfer_mode,
        '--data-dir', args.data_dir,
    ]
    
    if args.server_address:
        sys.argv.extend(['--server-address', args.server_address])
    
    if args.server_user:
        sys.argv.extend(['--server-user', args.server_user])
    
    if args.remote_dir:
        sys.argv.extend(['--remote-dir', args.remote_dir])
    
    if args.ssh_key:
        sys.argv.extend(['--ssh-key', args.ssh_key])
    
    transfer_main()


def main():
    parser = argparse.ArgumentParser(
        description='Robot Data Collection and Processing System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Collect data with teleoperation (recording enabled)
  python main.py collect --mode teleop --task-name pick_place --record
  
  # Process collected data for VLA model training
  python main.py process --input-dir ./collected_data --task-name pick_place --generate-vla
  
  # Compress data for transfer
  python main.py transfer --mode compress --data-dir ./processed_data
  
  # Transfer via SCP to server
  python main.py transfer --mode scp --data-dir ./processed_data.tar.gz --server-address 192.168.1.100
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # ===== 采集命令 =====
    collect_parser = subparsers.add_parser('collect', help='Collect robot data')
    collect_parser.add_argument('--mode', type=str, default='teleop',
                               choices=['teleop', 'record'],
                               help='Collection mode')
    collect_parser.add_argument('--teacher-port', type=str, default='/dev/ttyUSB1',
                               help='Teacher arm serial port')
    collect_parser.add_argument('--student-port', type=str, default='/dev/ttyUSB0',
                               help='Student arm serial port')
    collect_parser.add_argument('--wrist-camera', type=int, default=0,
                               help='Wrist camera device ID')
    collect_parser.add_argument('--front-camera', type=int, default=2,
                               help='Front camera device ID')
    collect_parser.add_argument('--output-dir', type=str, default='./collected_data',
                               help='Output directory for raw data')
    collect_parser.add_argument('--task-name', type=str, default=None,
                               help='Task name')
    collect_parser.add_argument('--record', action='store_true',
                               help='Enable recording in teleop mode')
    collect_parser.add_argument('--frequency', type=int, default=30,
                               help='Data collection frequency (Hz)')
    
    # ===== 处理命令 =====
    process_parser = subparsers.add_parser('process', help='Process collected data')
    process_parser.add_argument('--input-dir', type=str, required=True,
                              help='Input directory with collected data')
    process_parser.add_argument('--output-dir', type=str, default='./processed_data',
                              help='Output directory for processed data')
    process_parser.add_argument('--task-name', type=str, required=True,
                              help='Task name (must match collection task name)')
    process_parser.add_argument('--his', type=int, default=1,
                              help='Number of history frames')
    process_parser.add_argument('--len-action', type=int, default=20,
                              help='Action sequence length')
    process_parser.add_argument('--resolution', type=int, default=256,
                              help='Image resolution')
    process_parser.add_argument('--task-description', type=str, default=None,
                              help='Task description for VLA model')
    process_parser.add_argument('--generate-vla', action='store_true',
                              help='Generate VLA conversation files')
    process_parser.add_argument('--generate-world-model', action='store_true',
                              help='Generate world model conversation files')
    process_parser.add_argument('--calculate-stats', action='store_true',
                              help='Calculate dataset statistics')
    
    # ===== 传输命令 =====
    transfer_parser = subparsers.add_parser('transfer', help='Transfer data to server')
    transfer_parser.add_argument('--transfer-mode', type=str, required=True,
                                choices=['compress', 'scp', 'rsync', 'manifest'],
                                help='Transfer mode')
    transfer_parser.add_argument('--data-dir', type=str, required=True,
                                help='Data directory or file to transfer')
    transfer_parser.add_argument('--server-address', type=str, default=None,
                                help='Server IP address')
    transfer_parser.add_argument('--server-user', type=str, default=None,
                                help='SSH username')
    transfer_parser.add_argument('--remote-dir', type=str, default='/data/robot_data',
                                help='Remote directory on server')
    transfer_parser.add_argument('--ssh-key', type=str, default=None,
                                help='SSH private key path')
    
    args = parser.parse_args()
    
    if args.command == 'collect':
        cmd_collect(args)
    elif args.command == 'process':
        cmd_process(args)
    elif args.command == 'transfer':
        cmd_transfer(args)
    else:
        parser.print_help()
        print("\n" + "="*60)
        print("Quick Start Guide:")
        print("="*60)
        print("\nStep 1: Collect Data")
        print("  python main.py collect --mode teleop --task-name my_task --record")
        
        print("\nStep 2: Process Data")
        print("  python main.py process \\")
        print("    --input-dir ./collected_data \\")
        print("    --output-dir ./processed_data \\")
        print("    --task-name my_task \\")
        print("    --generate-vla \\")
        print("    --generate-world-model")
        
        print("\nStep 3: Transfer to Server")
        print("  python main.py transfer --mode compress --data-dir ./processed_data")
        print("  python main.py transfer --mode scp \\")
        print("    --data-dir ./processed_data.tar.gz \\")
        print("    --server-address YOUR_SERVER_IP")


if __name__ == '__main__':
    main()
