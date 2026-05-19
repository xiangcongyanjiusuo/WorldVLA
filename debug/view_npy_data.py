#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import os
import sys

##python3 view_npy_data.py <action目录路径>
##python3 python3 view_npy_data.py '/home/xiangcong/worldvla/data/out_put_pre/Teleoperation_data_collection_-_Episode_1/episode_000000/rel_action/action_0'
def read_and_display_action(action_dir):
    if not os.path.exists(action_dir):
        print(f"错误: 目录不存在 - {action_dir}")
        return
    
    print(f"\n{'='*100}")
    print(f"读取目录: {action_dir}")
    print(f"{'='*100}\n")
    
    print(f"{'文件名':<12} | {'关节1':>12} | {'关节2':>12} | {'关节3':>12} | {'关节4':>12} | {'关节5':>12} | {'关节6':>12}")
    print("-" * 100)
    
    data_list = []
    
    for i in range(20):
        npy_file = os.path.join(action_dir, f"{i}.npy")
        
        if os.path.exists(npy_file):
            data = np.load(npy_file)
            data_list.append(data)
            
            row_str = f"{i}.npy".ljust(12)
            for val in data:
                row_str += f" | {val:>12.4f}"
            print(row_str)
        else:
            print(f"{i}.npy".ljust(12) + " | " + "文件不存在".center(70))
    
    print(f"\n{'='*100}")
    print(f"统计信息:")
    print(f"{'='*100}")
    
    if data_list:
        all_data = np.array(data_list)
        print(f"\n总文件数: {len(data_list)}")
        print(f"数据形状: {all_data.shape}")
        print(f"\n各关节统计:")
        print(f"{'关节':<8} | {'最小值':>12} | {'最大值':>12} | {'平均值':>12} | {'标准差':>12}")
        print("-" * 65)
        
        for j in range(6):
            col_data = all_data[:, j]
            print(f"关节{j+1}".ljust(8) + 
                  f" | {col_data.min():>12.4f}" +
                  f" | {col_data.max():>12.4f}" +
                  f" | {col_data.mean():>12.4f}" +
                  f" | {col_data.std():>12.4f}")

def main():
    if len(sys.argv) < 2:
        print("用法: python view_npy_data.py <action_directory>")
        print("示例: python view_npy_data.py /home/xiangcong/worldvla/data/out_put/pick_up_the_object_and_place_it_in_the_target_location/episode_000001/rel_action/action_0")
        return
    
    action_dir = sys.argv[1]
    read_and_display_action(action_dir)

if __name__ == "__main__":
    main()
