#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HDF5 数据验证脚本

验证采集的 HDF5 数据是否符合 RynnVLA-002 项目的要求，
检查数据集完整性、数据类型、数值范围等。
"""

import h5py
import numpy as np
from pathlib import Path


def validate_hdf5_file(file_path: str) -> dict:
    """
    验证单个 HDF5 文件
    
    Args:
        file_path: HDF5 文件路径
        
    Returns:
        dict: 验证结果，包含：
            - is_valid: 是否有效
            - errors: 错误列表
            - warnings: 警告列表
            - info: 文件信息
    """
    result = {
        'file_path': file_path,
        'is_valid': True,
        'errors': [],
        'warnings': [],
        'info': {}
    }
    
    try:
        with h5py.File(file_path, 'r') as f:
            # 获取文件大小
            result['info']['file_size_mb'] = round(Path(file_path).stat().st_size / (1024*1024), 2)
            
            # 检查必需的数据集
            required_datasets = [
                ('obs/front_image', None),
                ('obs/wrist_image', None),
                ('obs/state', (None, 6)),
                ('action', (None, 6)),
                ('timestamp', (None,))
            ]
            
            for dataset_path, expected_shape in required_datasets:
                if dataset_path not in f:
                    result['is_valid'] = False
                    result['errors'].append(f"缺少数据集：{dataset_path}")
                    continue
                
                ds = f[dataset_path]
                
                # 检查维度
                if expected_shape:
                    if len(ds.shape) != len(expected_shape):
                        result['warnings'].append(
                            f"{dataset_path}: 维度不匹配 ({len(expected_shape)}D, {len(ds.shape)}D)"
                        )
                    else:
                        for i, (exp, act) in enumerate(zip(expected_shape[1:], ds.shape[1:])):
                            if exp is not None and exp != act:
                                result['warnings'].append(
                                    f"{dataset_path}: 第{i+1}维不匹配 ({exp}, {act})"
                                )
                
                # 检查数据类型
                if 'image' in dataset_path:
                    if ds.dtype != 'uint8':
                        result['warnings'].append(
                            f"{dataset_path}: 数据类型应为 uint8, 实际为{ds.dtype}"
                        )
                elif dataset_path in ['obs/state', 'action', 'timestamp']:
                    if ds.dtype != 'float32':
                        result['warnings'].append(
                            f"{dataset_path}: 数据类型应为 float32, 实际为{ds.dtype}"
                        )
                
                # 记录数据集信息
                result['info'][dataset_path.replace('/', '_')] = {
                    'shape': ds.shape,
                    'dtype': str(ds.dtype)
                }
                
                # 检查动作范围
                if dataset_path == 'action':
                    result['info']['num_frames'] = ds.shape[0]
                    # 检查动作范围
                    data = ds[:]
                    min_val = data.min()
                    max_val = data.max()
                    result['info']['action_range'] = (round(min_val, 2), round(max_val, 2))
                    
                    if abs(min_val) > 90 or max_val > 90:
                        result['warnings'].append(
                            f"动作范围可能异常 (±90°): [{min_val:.1f}, {max_val:.1f}]"
                        )
                
                # 计算时长
                if dataset_path == 'timestamp' and ds.shape[0] > 0:
                    duration = ds[-1] - ds[0]
                    result['info']['duration_s'] = round(float(duration), 2)
            
            # 检查元数据
            if 'task_index' in f.attrs:
                result['info']['task_index'] = f.attrs['task_index']
            else:
                result['warnings'].append("缺少元数据：task_index")
            
            if 'language_instruction' in f.attrs:
                result['info']['language_instruction'] = f.attrs['language_instruction']
            else:
                result['warnings'].append("缺少元数据：language_instruction")
    
    except Exception as e:
        result['is_valid'] = False
        result['errors'].append(f"读取文件失败：{str(e)}")
    
    return result


def main():
    """主函数：批量验证 data 目录下的所有 HDF5 文件"""
    print("\n" + "="*70)
    print("开始验证 HDF5 数据文件")
    print("="*70 + "\n")
    
    data_dir = Path("/home/xiangcong/worldvla/data")
    
    if not data_dir.exists():
        print(f"错误：目录不存在：{data_dir}")
        return
    
    # 查找所有 HDF5 文件
    hdf5_files = sorted(data_dir.glob("*.hdf5"))
    
    if not hdf5_files:
        print(f"未找到 HDF5 文件：{data_dir}")
        return
    
    print(f"共找到 {len(hdf5_files)} 个 HDF5 文件\n")
    
    # 逐个验证
    all_results = []
    total_frames = 0
    total_duration = 0
    
    for i, hdf5_file in enumerate(hdf5_files, 1):
        print(f"{'='*50}")
        print(f"处理 {i}/{len(hdf5_files)}: {hdf5_file.name}")
        print(f"{'='*50}")
        
        result = validate_hdf5_file(str(hdf5_file))
        all_results.append(result)
        
        # 输出结果
        status = "✓" if result['is_valid'] else "✗"
        print(f"\n验证状态：{status}")
        print(f"文件大小：{result['info'].get('file_size_mb', 'N/A')} MB")
        
        if 'num_frames' in result['info']:
            frames = result['info']['num_frames']
            total_frames += frames
            print(f"帧数：{frames}")
        
        if 'duration_s' in result['info']:
            duration = result['info']['duration_s']
            total_duration += duration
            print(f"时长：{duration}s")
        
        if 'action_range' in result['info']:
            action_min, action_max = result['info']['action_range']
            print(f"动作范围：[{action_min}°, {action_max}°]")
        
        # 输出警告
        if result['warnings']:
            print(f"\n警告 ({len(result['warnings'])}):")
            for w in result['warnings']:
                print(f"   • {w}")
        
        # 输出错误
        if result['errors']:
            print(f"\n错误 ({len(result['errors'])}):")
            for e in result['errors']:
                print(f"   • {e}")
        
        print()
    
    # 汇总统计
    valid_count = sum(1 for r in all_results if r['is_valid'])
    
    print("="*70)
    print("验证结果汇总")
    print("="*70)
    print(f"有效文件数：{valid_count}/{len(hdf5_files)}")
    print(f"总帧数：{total_frames:,}")
    print(f"总时长：{total_duration:.1f}s")
    print(f"数据目录：{data_dir}/\n")
    
    # 检查与 RynnVLA-002 的兼容性
    print("="*70)
    print("RynnVLA-002 兼容性检查")
    print("="*70)
    
    compatibility_issues = []
    
    for result in all_results:
        if not result['is_valid']:
            compatibility_issues.append(f"• {Path(result['file_path']).name}: 文件无效")
            continue
        
        if 'action_range' in result['info']:
            action_min, action_max = result['info']['action_range']
            if abs(action_min) > 180 or action_max > 180:
                compatibility_issues.append(
                    f"• {Path(result['file_path']).name}: 动作范围超出±180°"
                )
        
        if 'num_frames' in result['info']:
            if result['info']['num_frames'] < 20:
                compatibility_issues.append(
                    f"• {Path(result['file_path']).name}: 帧数过少 (<20)"
                )
    
    if not compatibility_issues:
        print("所有文件均符合 RynnVLA-002 要求\n")
    else:
        print("发现以下兼容性问题:")
        for issue in compatibility_issues:
            print(f"   {issue}")
        print()
    
    # 输出后续步骤
    if valid_count > 0:
        print("="*70)
        print("后续处理步骤")
        print("="*70)
        print("""
1. 转换为 LeRobot 格式:
   cd /home/xiangcong/worldvla/RynnVLA-002/rynnvla-002/data_lerobot
   python lerobot_to_hdf5.py \\
       --lerobot_input_dir /home/xiangcong/worldvla/data \\
       --hdf5_output_dir ./converted_hdf5

2. 提取原始数据:
   python extract_all_data.py \\
       --json_path modified_data_final.json \\
       --output_dir ./raw_data

3. 计算归一化参数:
   python calculate_min_max_all_data_action.py ./raw_data
   python calculate_min_max_all_data_state.py ./raw_data

4. 更新 item_processor.py 中的 MIN/MAX 值

5. 开始训练！
""")


if __name__ == '__main__':
    main()
