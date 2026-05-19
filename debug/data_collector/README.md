# 机械臂数据采集系统 (LeRobot + RynnVLA-002)

完整的数据采集、处理和训练准备系统，**完全兼容 LeRobot 标准和 RynnVLA-002 训练格式**。

## 🎯 系统特点

✅ **LeRobot 标准格式**：直接生成 HDF5 数据集，兼容 LeRobot 生态  
✅ **RynnVLA-002 就绪**：一键转换为 VLA/世界模型训练数据  
✅ **双臂遥操作**：主臂（教师）控制从臂（学生）  
✅ **双摄像头**：前视相机 + 手腕相机同步采集  
✅ **专业级工具链**：采集 → 转换 → Tokenize → 训练  

## 📁 完整文件结构

```
debug/data_collector/
├── control_robot.py          # ★ 主入口（类似 lerobot/scripts/control_robot.py）
├── collect_lerobot.py        # LeRobot 格式数据采集器
├── hdf5_to_rynnvla.py        # HDF5 → RynnVLA-002 转换器
├── robot_hardware.py         # 硬件控制核心
├── diagnose_hardware.py      # 硬件诊断工具
└── README.md                 # 本文档
```

## 🚀 快速开始（3 步完成）

### 第 1 步：测试硬件

```bash
cd /home/xiangcong/worldvla/debug/data_collector

python control_robot.py diagnose
```

### 第 2 步：采集数据（完全兼容你的旧命令）

```bash
# 和你之前使用的命令完全一样！
python control_robot.py record \
    --root data \
    --repo-id pick/so100_test \
    --tags pickbottle \
    --fps 30 \
    --episode-time-s 30 \
    --reset-time-s 6 \
    --num-episodes 50
```

**操作说明：**
- 运行后，**移动主臂**，从臂会实时跟随
- 按 **空格键** 开始/暂停录制
- 按 **S 键** 保存当前 episode 并开始新的
- 按 **Q 键** 退出
- 自动录制到 `data/pick/so100_test/` 目录

### 第 3 步：转换为 RynnVLA-002 格式

```bash
python control_robot.py convert \
    --input-dir data/pick/so100_test \
    --task-name pick_bottle
```

输出文件：
```
processed_data/convs/
├── pick_bottle_vla_his_1_lenact_20.json          # VLA 模型训练数据
├── pick_bottle_worldmodel_his_1_front.json       # 世界模型（前视）
├── pick_bottle_worldmodel_his_1_wrist.json       # 世界模型（手腕）
└── pick_bottle_statistics.json                    # 数据统计信息
```

## 🎯 一键式完整流程

如果你想一步到位：

```bash
python control_robot.py full-pipeline \
    --repo-id my_experiment \
    --num-episodes 10
```

这会自动：
1. ✅ 采集 10 个 episode 的数据
2. ✅ 提取原始图像和动作
3. ✅ 生成 VLA 对话文件
4. ✅ 生成世界模型对话文件
5. ✅ 计算数据统计信息

## 📊 输出数据格式

### LeRobot HDF5 格式（采集后）

```
data/pick/so100_test/
├── episode_000000.hdf5          # Episode 0
│   ├── obs/
│   │   ├── front_image          # (N, 256, 256, 3) uint8 - 前视图像
│   │   ├── wrist_image          # (N, 256, 256, 3) uint8 - 手腕图像
│   │   └── state                # (N, 6) float32 - 从臂状态
│   ├── action                   # (N, 6) float32 - 主臂动作
│   └── timestamp                # (N,) float32
├── episode_000001.hdf5          # Episode 1
└── ...
```

**可直接用于 LeRobot 训练！**

### RynnVLA-002 格式（转换后）

```json
{
  "conversations": [
    {
      "from": "human",
      "value": "What action should the robot take to Complete the task?<|state|><\|image\|><\|image\|>"
    },
    {
      "from": "gpt", 
      "value": "<|action|><|action|>..."
    }
  ],
  "image": ["front_img_path", "wrist_img_path"],
  "action": ["action_0.npy", "action_1.npy"],
  "state": [state_array]
}
```

**可直接用于 RynnVLA-002 训练！**

## 🔧 高级用法

### 自定义采集参数

```bash
python control_robot.py record \
    --root ./my_data \
    --repo-id complex_task/v1 \
    --tags grasp,lift,place,pour \
    --fps 60 \
    --episode-time-s 60 \
    --reset-time-s 10 \
    --num-episodes 100
```

### 只转换特定任务

```bash
python control_robot.py convert \
    --input-dir data/my_dataset \
    --output-dir ./processed \
    --task-name custom_task \
    --his 2 \                    # 使用 2 帧历史
    --len-action 25              # 预测 25 步动作
```

### 分别生成不同模型的数据

```bash
# 只生成 VLA 模型数据
python control_robot.py convert \
    --input-dir data/task \
    --task-name task \
    --generate-vla

# 只生成世界模型数据
python control_robot.py convert \
    --input-dir data/task \
    --task-name task \
    --generate-world-model

# 查看数据统计
python control_robot.py convert \
    --input-dir data/task \
    --task-name task \
    --calculate-stats
```

## 📈 与 RynnVLA-002 集成

### 数据归一化参数（已内置）

系统已配置好 RynnVLA-002 的标准归一化参数：

```python
# 动作范围（6 维关节角度）
MIN_VALUES_ACTION = [-27.33, -27.25, -56.60, -51.50, -70.14, -9.08]
MAX_VALUES_ACTION = [31.20, 29.44, 34.89, 45.88, 62.31, 74.57]

# 状态范围（6 维关节角度）
MIN_VALUES_STATE = [-88.68, 24.17, -8.70, -59.06, -161.02, -2.15]
MAX_VALUES_STATE = [73.48, 193.27, 182.46, 101.60, 172.62, 68.23]
```

### 下一步：Tokenize 并训练

转换完成后，在服务器上执行：

```bash
# 1. Tokenize VLA 数据
cd rynnvla-002/data_lerobot
python pretoken_lerobot_state.py \
    --input-file path/to/pick_bottle_vla_*.json \
    --output_dir tokens/vla_data \
    --resolution 256 \
    --tokenizer_path ../ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/...

# 2. 配置训练文件
# 编辑 rynnvla-002/configs/lerobot/*.yaml

# 3. 开始训练
cd rynnvla-002/exps_pretokenize
bash your_training_script.sh
```

## 🔍 故障排除

### 问题：主臂读数全是 0

**解决方案：**
```bash
# 运行诊断
python control_robot.py diagnose

# 如果 Test 1 显示主臂不动：
# 1. 确认你在移动主臂（不是从臂）
# 2. 检查串口是否接反（尝试交换 ttyUSB0/ttyUSB1）
# 3. 检查主臂电源是否开启
```

### 问题：从臂不跟随

**可能原因：**
1. 从臂扭矩未启用（诊断脚本会自动启用）
2. 动作值全为 0（主臂未移动）
3. 通信延迟过高

**检查方法：**
```bash
# 测试从臂单独控制
python diagnose_hardware.py
# 查看 Test 2 结果
```

### 问题：摄像头无法打开

```bash
# 检查设备权限
ls -l /dev/video*

# 设置权限
sudo chmod 666 /dev/video0 /dev/video2

# 测试摄像头
ffmpeg -f v4l2 -i /dev/video0 -frames 1 test.jpg
ffmpeg -f v4l2 -i /dev/video2 -frames 1 test.jpg
```

### 问题：HDF5 文件损坏或为空

```bash
# 检查 HDF5 内容
python -c "
import h5py
import numpy as np

with h5py.File('data/your_repo/episode_000000.hdf5', 'r') as f:
    print('Keys:', list(f.keys()))
    if 'obs' in f:
        print('Obs keys:', list(f['obs'].keys()))
    if 'action' in f:
        print('Action shape:', f['action'].shape)
"
```

## 💡 最佳实践

### 1. 数据质量建议

- ✅ **光照充足且均匀**：避免阴影和反光
- ✅ **动作流畅连贯**：避免突然的急停急起
- ✅ **覆盖多样性**：每个任务多录几个变体
- ✅ **标注清晰**：使用有意义的 tags 和 repo-id

### 2. 采集策略建议

**新手阶段（10-20 episodes）：**
```bash
python control_robot.py record \
    --repo-id beginner/practice \
    --num-episodes 20 \
    --episode-time-s 20
```

**正式采集（50-100 episodes）：**
```bash
python control_robot.py record \
    --repo-id production/task_name \
    --num-episodes 50 \
    --episode-time-s 30 \
    --fps 30
```

**大规模数据集（200+ episodes）：**
```bash
# 分批采集，每批 50 个
for batch in {1..4}; do
    python control_robot.py record \
        --repo-id large_scale/batch_$batch \
        --num-episodes 50
done
```

### 3. 存储空间规划

每个 episode（30秒 @ 30fps）大约占用：
- 图像数据：~50 MB（两个相机）
- HDF5 文件：~45 MB（压缩后）
- 50 个 episode ≈ 2.25 GB

建议预留 **10 GB 以上** 磁盘空间。

## 📞 技术支持

遇到问题？按顺序检查：

1. ✅ 运行 `python control_robot.py diagnose` 
2. ✅ 查看终端输出的错误信息
3. ✅ 对照本文档的故障排除章节
4. ✅ 检查硬件连接和电源

## 🎉 你现在可以开始了！

```bash
cd /home/xiangcong/worldvla/debug/data_collector

# 第一步：测试硬件
python control_robot.py diagnose

# 第二步：采集数据
python control_robot.py record \
    --root data \
    --repo-id pick/so100_test \
    --tags pickbottle \
    --fps 30 \
    --episode-time-s 30 \
    --reset-time-s 6 \
    --num-episodes 50

# 第三步：转换格式
python control_robot.py convert \
    --input-dir data/pick/so100_test \
    --task-name pick_bottle

# 完成！数据已准备好用于训练 🚀
```
