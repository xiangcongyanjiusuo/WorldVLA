#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
机械臂数据采集系统 - 主入口（LeRobot 标准版）

完全兼容 LeRobot 和 RynnVLA-002 的数据采集工具

使用示例：
    # 采集 50 个 episode，每个 30 秒
    python control_robot.py record \\
        --root data \\
        --repo-id pick/so100_test \\
        --tags pickbottle \\
        --fps 30 \\
        --episode-time-s 30 \\
        --reset-time-s 6 \\
        --num-episodes 50

    # 转换为 RynnVLA-002 格式
    python control_robot.py convert \\
        --input-dir data/pick/so100_test \\
        --output-dir processed_data \\
        --task-name pick_bottle

    # 完整流程：采集 + 转换
    python control_robot.py full-pipeline \\
        --repo-id my_task \\
        --num-episodes 10
"""
import os
import sys
import argparse


def cmd_record(args):
    """执行数据录制命令"""
    from collect_lerobot import main as collect_main
    
    sys.argv = [
        'collect_lerobot',
        'record',
        '--teacher-port', args.teacher_port,
        '--student-port', args.student_port,
        '--wrist-camera', str(args.wrist_camera),
        '--front-camera', str(args.front_camera),
        '--root', args.root,
        '--repo-id', args.repo_id,
        '--fps', str(args.fps),
        '--episode-time-s', str(args.episode_time_s),
        '--reset-time-s', str(args.reset_time_s),
        '--num-episodes', str(args.num_episodes),
        '--tags', args.tags or '',
        '--push-to-hub', str(args.push_to_hub)
    ]
    
    collect_main()


def cmd_convert(args):
    """执行数据转换命令"""
    from hdf5_to_rynnvla import main as convert_main
    
    sys.argv = [
        'hdf5_to_rynnvla',
        '--input-dir', args.input_dir,
        '--output-dir', args.output_dir or './processed_data',
        '--task-name', args.task_name,
        '--his', str(args.his or 1),
        '--len-action', str(args.len_action or 20)
    ]
    
    if args.extract_raw:
        sys.argv.append('--extract-raw')
    
    if args.generate_vla:
        sys.argv.append('--generate-vla')
    
    if args.generate_world_model:
        sys.argv.append('--generate-world-model')
    
    if args.calculate_stats:
        sys.argv.append('--calculate-stats')
    
    # 默认生成所有
    if not args.extract_raw and not args.generate_vla and \
       not args.generate_world_model and not args.calculate_stats:
        sys.argv.extend(['--extract-raw', '--generate-vla',
                        '--generate-world-model', '--calculate-stats'])
    
    convert_main()


def cmd_full_pipeline(args):
    """完整流程：采集 + 转换"""
    print("\n" + "="*70)
    print("  FULL PIPELINE: Data Collection + Conversion")
    print("="*70)
    
    # Step 1: 数据采集
    print("\n[Step 1/2] Starting data collection...")
    
    from collect_lerobot import main as collect_main
    
    repo_id = args.repo_id or "robot_data/full_pipeline"
    
    collect_argv = [
        'collect_lerobot',
        'record',
        '--teacher-port', args.teacher_port,
        '--student-port', args.student_port,
        '--wrist-camera', str(args.wrist_camera),
        '--front-camera', str(args.front_camera),
        '--root', args.root or './data',
        '--repo-id', repo_id,
        '--fps', str(args.fps or 30),
        '--episode-time-s', str(args.episode_time_s or 30),
        '--reset-time-s', str(args.reset_time_s or 6),
        '--num-episodes', str(args.num_episodes or 10),
        '--tags', args.tags or '',
    ]
    
    sys.argv = collect_argv
    collect_main()
    
    input_dir = os.path.join(args.root or './data', repo_id)
    
    # Step 2: 数据转换
    print("\n\n[Step 2/2] Converting to RynnVLA-002 format...")
    
    from hdf5_to_rynnvla import main as convert_main
    
    task_name = repo_id.replace('/', '_').replace('\\', '_')
    
    convert_argv = [
        'hdf5_to_rynnvla',
        '--input-dir', input_dir,
        '--output-dir', args.output_dir or './processed_data',
        '--task-name', task_name,
        '--extract-raw',
        '--generate-vla',
        '--generate-world-model',
        '--calculate-stats'
    ]
    
    sys.argv = convert_argv
    convert_main()
    
    print("\n" + "="*70)
    print("  ✓ FULL PIPELINE COMPLETED!")
    print("="*70)
    print(f"\nCollected data: {input_dir}")
    print(f"Processed data: {args.output_dir or './processed_data'}/convs/")
    print("\nReady for RynnVLA-002 training!")


def cmd_diagnose(args):
    """运行硬件诊断"""
    from diagnose_hardware import main as diagnose_main
    
    sys.argv = ['diagnose_hardware']
    diagnose_main()


def main():
    parser = argparse.ArgumentParser(
        prog='control_robot.py',
        description='Robot Data Collection System (LeRobot & RynnVLA compatible)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Record data (like original lerobot command)
  python control_robot.py record \\
      --root data \\
      --repo-id pick/so100_test \\
      --tags pickbottle \\
      --fps 30 \\
      --episode-time-s 30 \\
      --reset-time-s 6 \\
      --num-episodes 50

  # Convert to RynnVLA format
  python control_robot.py convert \\
      --input-dir data/pick/so100_test \\
      --task-name pick_bottle

  # Full pipeline (record + convert)
  python control_robot.py full-pipeline \\
      --repo-id my_experiment \\
      --num-episodes 10

  # Diagnose hardware
  python control_robot.py diagnose
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # ===== record 命令 =====
    record_parser = subparsers.add_parser('record', help='Record robot data in LeRobot HDF5 format')
    
    record_parser.add_argument('--teacher-port', type=str, default='/dev/ttyUSB1',
                              help='Teacher arm serial port')
    record_parser.add_argument('--student-port', type=str, default='/dev/ttyUSB0',
                              help='Student arm serial port')
    record_parser.add_argument('--wrist-camera', type=int, default=0,
                              help='Wrist camera device ID')
    record_parser.add_argument('--front-camera', type=int, default=2,
                              help='Front camera device ID')
    record_parser.add_argument('--root', type=str, default='./data',
                              help='Root directory for datasets')
    record_parser.add_argument('--repo-id', type=str, required=True,
                              help='Repository ID (e.g., user/dataset_name)')
    record_parser.add_argument('--tags', type=str, default='',
                              help='Comma-separated tags')
    record_parser.add_argument('--fps', type=int, default=30,
                              help='Recording FPS')
    record_parser.add_argument('--episode-time-s', type=float, default=30.0,
                              help='Episode duration in seconds')
    record_parser.add_argument('--reset-time-s', type=float, default=6.0,
                              help='Reset time between episodes')
    record_parser.add_argument('--num-episodes', type=int, default=50,
                              help='Number of episodes to record')
    record_parser.add_argument('--push-to-hub', type=int, default=0,
                              help='Push to hub (not implemented)')
    
    # ===== convert 命令 =====
    convert_parser = subparsers.add_parser('convert', 
                                          help='Convert HDF5 to RynnVLA-002 format')
    
    convert_parser.add_argument('--input-dir', type=str, required=True,
                               help='Input directory with HDF5 files')
    convert_parser.add_argument('--output-dir', type=str, default='./processed_data',
                               help='Output directory')
    convert_parser.add_argument('--task-name', type=str, required=True,
                               help='Task name')
    convert_parser.add_argument('--his', type=int, default=1,
                               help='History frames')
    convert_parser.add_argument('--len-action', type=int, default=20,
                               help='Action sequence length')
    convert_parser.add_argument('--extract-raw', action='store_true',
                               help='Extract raw images/actions')
    convert_parser.add_argument('--generate-vla', action='store_true',
                               help='Generate VLA conversations')
    convert_parser.add_argument('--generate-world-model', action='store_true',
                               help='Generate world model conversations')
    convert_parser.add_argument('--calculate-stats', action='store_true',
                               help='Calculate statistics')
    
    # ===== full-pipeline 命令 =====
    pipeline_parser = subparsers.add_parser('full-pipeline',
                                           help='Run complete collection + conversion pipeline')
    
    pipeline_parser.add_argument('--teacher-port', type=str, default='/dev/ttyUSB1')
    pipeline_parser.add_argument('--student-port', type=str, default='/dev/ttyUSB0')
    pipeline_parser.add_argument('--wrist-camera', type=int, default=0)
    pipeline_parser.add_argument('--front-camera', type=int, default=2)
    pipeline_parser.add_argument('--root', type=str, default='./data')
    pipeline_parser.add_argument('--repo-id', type=str, default=None,
                                help='Repository ID')
    pipeline_parser.add_argument('--tags', type=str, default='')
    pipeline_parser.add_argument('--fps', type=int, default=None)
    pipeline_parser.add_argument('--episode-time-s', type=float, default=None)
    pipeline_parser.add_argument('--reset-time-s', type=float, default=None)
    pipeline_parser.add_argument('--num-episodes', type=int, default=None)
    pipeline_parser.add_argument('--output-dir', type=str, default=None)
    
    # ===== diagnose 命令 =====
    subparsers.add_parser('diagnose', help='Diagnose hardware connections')
    
    args = parser.parse_args()
    
    if args.command == 'record':
        cmd_record(args)
    elif args.command == 'convert':
        cmd_convert(args)
    elif args.command == 'full-pipeline':
        cmd_full_pipeline(args)
    elif args.command == 'diagnose':
        cmd_diagnose(args)
    else:
        parser.print_help()
        
        print("\n" + "="*70)
        print("QUICK START")
        print("="*70)
        print("\n1. Test hardware:")
        print("   python control_robot.py diagnose")
        
        print("\n2. Record data (same as your previous command):")
        print("   python control_robot.py record \\")
        print("       --root data \\")
        print("       --repo-id pick/so100_test \\")
        print("       --tags pickbottle \\")
        print("       --fps 30 \\")
        print("       --episode-time-s 30 \\")
        print("       --reset-time-s 6 \\")
        print("       --num-episodes 50")
        
        print("\n3. Convert for RynnVLA-002 training:")
        print("   python control_robot.py convert \\")
        print("       --input-dir data/pick/so100_test \\")
        print("       --task-name pick_bottle")
        
        print("\n4. Or run everything at once:")
        print("   python control_robot.py full-pipeline \\")
        print("       --repo-id my_experiment \\")
        print("       --num-episodes 10")


if __name__ == '__main__':
    main()
