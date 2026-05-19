#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据传输模块
支持多种方式将数据传输到训练服务器：
1. SCP/SFTP 传输（推荐用于大文件）
2. rsync 同步
3. HTTP API 上传
4. 本地打包压缩后传输
"""
import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any


class DataTransmitter:
    """数据传输器"""
    
    def __init__(self,
                 server_address: str = None,
                 server_user: str = None,
                 remote_dir: str = None,
                 ssh_key_path: str = None):
        
        self.server_address = server_address
        self.server_user = server_user or "root"
        self.remote_dir = remote_dir or "/data/robot_data"
        self.ssh_key_path = ssh_key_path or "~/.ssh/id_rsa"
        
    def compress_data(self,
                      data_dir: str,
                      output_file: str = None) -> str:
        """
        压缩数据目录为 tar.gz 文件
        
        Args:
            data_dir: 要压缩的数据目录
            output_file: 输出文件路径（可选）
            
        Returns:
            压缩文件的路径
        """
        data_path = Path(data_dir)
        
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        # 生成默认输出文件名
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"{data_path.name}_{timestamp}.tar.gz"
        
        print(f"\nCompressing {data_dir}...")
        
        cmd = [
            "tar", "-czvf", output_file,
            "-C", str(data_path.parent),
            data_path.name
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                file_size = Path(output_file).stat().st_size / (1024 * 1024)
                print(f"✓ Compressed to: {output_file}")
                print(f"  File size: {file_size:.2f} MB")
                return output_file
            else:
                print(f"✗ Compression failed:")
                print(result.stderr)
                return None
                
        except Exception as e:
            print(f"✗ Error during compression: {e}")
            return None
    
    def transfer_via_scp(self,
                         local_file: str,
                         remote_path: Optional[str] = None) -> bool:
        """
        使用 SCP 传输文件到服务器
        
        Args:
            local_file: 本地文件路径
            remote_path: 远程路径（可选，使用默认远程目录）
            
        Returns:
            是否成功
        """
        if not self.server_address:
            print("Error: Server address not configured!")
            return False
        
        local_path = Path(local_file)
        if not local_path.exists():
            print(f"Local file not found: {local_file}")
            return False
        
        # 确定远程路径
        if remote_path is None:
            remote_path = f"{self.remote_dir}/{local_path.name}"
        
        print(f"\nTransferring via SCP:")
        print(f"  From: {local_file}")
        print(f"  To: {self.server_user}@{self.server_address}:{remote_path}")
        
        # 构建 scp 命令
        cmd = ["scp"]
        
        if self.ssh_key_path and Path(self.ssh_key_path.expanduser()).exists():
            cmd.extend(["-i", self.ssh_key_path.expanduser()])
        
        cmd.extend([
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=30",
            str(local_path),
            f"{self.server_user}@{self.server_address}:{remote_path}"
        ])
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                file_size_mb = local_path.stat().st_size / (1024 * 1024)
                print(f"✓ Transfer completed!")
                print(f"  File size: {file_size_mb:.2f} MB")
                print(f"  Remote location: {remote_path}")
                return True
            else:
                print(f"✗ Transfer failed:")
                print(result.stderr)
                return False
                
        except Exception as e:
            print(f"✗ Error during transfer: {e}")
            return False
    
    def transfer_via_rsync(self,
                           local_dir: str,
                           exclude_patterns: list = None) -> bool:
        """
        使用 rsync 同步目录到服务器
        
        Args:
            local_dir: 本地目录
            exclude_patterns: 排除模式列表
            
        Returns:
            是否成功
        """
        if not self.server_address:
            print("Error: Server address not configured!")
            return False
        
        local_path = Path(local_dir)
        if not local_path.exists():
            print(f"Local directory not found: {local_dir}")
            return False
        
        print(f"\nSyncing via rsync:")
        print(f"  From: {local_dir}")
        print(f"  To: {self.server_user}@{self.server_address}:{self.remote_dir}")
        
        # 构建 rsync 命令
        cmd = ["rsync", "-avz", "--progress"]
        
        if self.ssh_key_path and Path(self.ssh_key_path.expanduser()).exists():
            cmd.extend(["-e", f"ssh -i {self.ssh_key_path.expanduser()}"])
        
        # 添加排除模式
        if exclude_patterns:
            for pattern in exclude_patterns:
                cmd.extend(["--exclude", pattern])
        
        cmd.extend([
            str(local_path) + "/",
            f"{self.server_user}@{self.server_address}:{self.remote_dir}/"
        ])
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                print(f"✓ Sync completed!")
                print(result.stdout)
                return True
            else:
                print(f"✗ Sync failed:")
                print(result.stderr)
                return False
                
        except Exception as e:
            print(f"✗ Error during sync: {e}")
            return False
    
    def generate_transfer_manifest(self,
                                   data_dir: str,
                                   manifest_file: str = None) -> str:
        """
        生成数据传输清单
        
        Args:
            data_dir: 数据目录
            manifest_file: 清单文件路径
            
        Returns:
            清单文件路径
        """
        data_path = Path(data_dir)
        
        if manifest_file is None:
            manifest_file = str(data_path / "transfer_manifest.json")
        
        # 统计数据
        total_files = 0
        total_size = 0
        file_types = {}
        
        for root, dirs, files in os.walk(data_path):
            for file in files:
                file_path = Path(root) / file
                file_size = file_path.stat().st_size
                
                total_files += 1
                total_size += file_size
                
                ext = file_path.suffix.lower()
                file_types[ext] = file_types.get(ext, 0) + 1
        
        manifest = {
            'generated_at': datetime.now().isoformat(),
            'source_directory': str(data_path.absolute()),
            'statistics': {
                'total_files': total_files,
                'total_size_bytes': total_size,
                'total_size_mb': round(total_size / (1024 * 1024), 2),
                'file_types': file_types
            },
            'transfer_info': {
                'server_address': self.server_address,
                'server_user': self.server_user,
                'remote_directory': self.remote_dir,
                'compression_format': 'tar.gz'
            },
            'contents': []
        }
        
        # 列出主要子目录
        for item in sorted(data_path.iterdir()):
            if item.is_dir():
                item_files = len(list(item.rglob('*')))
                manifest['contents'].append({
                    'name': item.name,
                    'type': 'directory',
                    'files': item_files
                })
        
        with open(manifest_file, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Generated transfer manifest:")
        print(f"  File: {manifest_file}")
        print(f"\nStatistics:")
        print(f"  Total files: {total_files:,}")
        print(f"  Total size: {total_size/(1024*1024):,.2f} MB")
        print(f"  File types: {file_types}")
        
        return manifest_file


def main():
    parser = argparse.ArgumentParser(description='Transfer robot data to training server')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['compress', 'scp', 'rsync', 'manifest'],
                       help='Transfer mode')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Data directory to transfer')
    parser.add_argument('--output-file', type=str, default=None,
                       help='Output file path (for compression)')
    parser.add_argument('--server-address', type=str, default=None,
                       help='Server IP or hostname')
    parser.add_argument('--server-user', type=str, default=None,
                       help='SSH username')
    parser.add_argument('--remote-dir', type=str, default='/data/robot_data',
                       help='Remote directory on server')
    parser.add_argument('--ssh-key', type=str, default=None,
                       help='SSH private key path')
    parser.add_argument('--exclude', type=str, nargs='+', default=[],
                       help='Patterns to exclude from rsync')
    
    args = parser.parse_args()
    
    transmitter = DataTransmitter(
        server_address=args.server_address,
        server_user=args.server_user,
        remote_dir=args.remote_dir,
        ssh_key_path=args.ssh_key
    )
    
    if args.mode == 'compress':
        transmitter.compress_data(args.data_dir, args.output_file)
    
    elif args.mode == 'scp':
        if not args.output_file:
            # 先压缩再传输
            compressed_file = transmitter.compress_data(args.data_dir)
            if compressed_file:
                transmitter.transfer_via_scp(compressed_file)
        else:
            transmitter.transfer_via_scp(args.output_file)
    
    elif args.mode == 'rsync':
        transmitter.transfer_via_rsync(args.data_dir, args.exclude)
    
    elif args.mode == 'manifest':
        transmitter.generate_transfer_manifest(args.data_dir)


if __name__ == '__main__':
    main()
