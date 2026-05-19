@echo off
echo ============================================================
echo   VMware 虚拟机文件传输助手
echo ============================================================
echo.

echo [1/4] 检查 D:\trans 文件夹...
if not exist "D:\trans" (
    echo 正在创建 D:\trans...
    mkdir "D:\trans"
) else (
    echo ✓ D:\trans 已存在
)

echo.
echo [2/4] 请在VMware中执行以下操作:
echo.
echo   ① 关闭或挂起虚拟机
echo   ② 右键虚拟机 → 设置(Settings)
echo   ③ 点击"选项(Options)"选项卡
echo   ④ 选择"共享文件夹(Shared Folders)"
echo   ⑤ 选择"总是启用(Always enabled)"
echo   ⑥ 点击"添加(Add)"
echo      - 宿主机路径(Path): D:\trans
echo      - 名称(Name): trans
echo   ⑦ 勾选"在Windows客户机中映射为网络驱动器"
echo   ⑧ 点击确定，启动虚拟机
echo.

set /p ready="完成上述操作后按回车继续..."

echo.
echo [3/4] 在Linux虚拟机中执行以下命令:
echo.
echo   # 方法A: 如果自动挂载成功
echo   cd /mnt/hgfs/trans
echo   cp -r /home/xiangcong/worldvla/* .
echo.
echo   # 方法B: 如果/mnt/hgfs不存在，手动挂载
echo   sudo mkdir -p /mnt/hgfs/trans
echo   sudo vmhgfs-fuse .host:/trans /mnt/hgfs/trans -o allow_other
echo   cd /mnt/hgfs/trans
echo   cp -r /home/xiangcong/worldvla/* .
echo.

echo [4/4] 传输完成后...
echo.
echo   文件将在 D:\trans\worldvla\ 中
echo   总大小约 1.9 GB
echo.

pause
