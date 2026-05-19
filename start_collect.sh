#!/bin/bash
# 启动遥操作数据采集脚本
# 解决Wayland下OpenCV按键问题

echo "=========================================="
echo "遥操作数据采集系统"
echo "=========================================="
echo ""
echo "显示帧率: 锁定 25 FPS"
echo "机械臂控制: 50 Hz"
echo ""
echo "操作说明:"
echo "  [空格] 开始/暂停录制"
echo "  [S]  保存本轮并进入下一轮"
echo "  [Q]  删除本轮数据并重新录制"
echo ""
echo "正在设置环境变量..."
echo ""

# 设置环境变量 - 强制使用X11后端
export QT_QPA_PLATFORM=xcb
export GDK_BACKEND=x11

# 运行Python脚本
python /home/xiangcong/worldvla/collect_teleop_data.py "$@"
