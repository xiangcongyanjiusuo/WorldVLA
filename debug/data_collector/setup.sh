#!/bin/bash
# 数据采集系统初始化脚本

echo "=========================================="
echo "  Robot Data Collection System Setup"
echo "=========================================="
echo ""

# 检查 Python 环境
echo "[1/5] Checking Python environment..."
if command -v python &> /dev/null; then
    echo "✓ Python found: $(python --version)"
else
    echo "✗ Python not found!"
    exit 1
fi

# 安装依赖
echo ""
echo "[2/5] Installing dependencies..."
pip install pyserial opencv-python numpy pillow -q
echo "✓ Dependencies installed"

# 设置串口权限
echo ""
echo "[3/5] Setting up serial port permissions..."
for port in /dev/ttyUSB0 /dev/ttyUSB1; do
    if [ -e "$port" ]; then
        sudo chmod 666 "$port"
        echo "✓ Set permissions for $port"
    else
        echo "○ $port not found (will check later)"
    fi
done

# 创建输出目录
echo ""
echo "[4/5] Creating output directories..."
mkdir -p ./collected_data
mkdir -p ./processed_data
mkdir -p ./logs
echo "✓ Directories created"

# 测试硬件连接
echo ""
echo "[5/5] Testing hardware connection..."
python robot_hardware.py
TEST_RESULT=$?

echo ""
echo "=========================================="
if [ $TEST_RESULT -eq 0 ]; then
    echo "  ✓ Setup completed successfully!"
else
    echo "  ⚠ Setup completed with warnings"
    echo "  Please check the hardware connections above"
fi
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Run: python main.py collect --mode teleop --task-name test --record"
echo "  2. Move the teacher arm to control the student arm"
echo "  3. Press Ctrl+C to stop recording"
echo ""
echo "For more information, see README.md"
