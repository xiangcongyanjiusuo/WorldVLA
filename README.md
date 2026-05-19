<p align="center">
    <img src="https://github.com/alibaba-damo-academy/RynnVLA-002/raw/main/rynnvla-002/assets/logo.png" width="80"/>
<p>

<h3 align="center">WorldVLA: 基于 RynnVLA-002 的机器人 VLA 二次开发</h3>

<h5 align="center">

[![Original Project](https://img.shields.io/badge/Original-RynnVLA--002-9C276A.svg)](https://github.com/alibaba-damo-academy/RynnVLA-002)
[![arXiv](https://img.shields.io/badge/Arxiv-2511.17502-AD1C18.svg?logo=arXiv)](https://arxiv.org/pdf/2511.17502)
[![License](https://img.shields.io/badge/License-Apache%202.0-yellow)](./LICENSE)
</h5>

---

## 项目简介

WorldVLA 是基于 [RynnVLA-002](https://github.com/alibaba-damo-academy/RynnVLA-002) 的二次开发项目，实现了从遥操作数据采集到模型训练的完整流程。本项目专注于将 RynnVLA-002 适配到实际机器人硬件平台，并提供了一套完整的数据处理工具链。分布式开发实现，于个人或小型处理机进行数据采集，本项目主要实现了数据采集，数据的hdf5到原始数据的转换。在服务器中应完成原始数据的归一化和Tokenizer处理。

**核心功能：**
- 遥操作数据采集（双机械臂 + 双摄像头）
- HDF5 格式数据存储
- 原始数据预处理（图像 + 动作）
- 训练数据生成（JSON 对话格式）

---

## 项目结构

```
worldvla/
├── collect_teleop_data.py          # 遥操作数据采集主程序
├── start_collect.sh                # 一键启动脚本
├── preprocess_hdf5_to_raw.py       # HDF5 → 原始数据预处理
── preprocess_hdf5_to_raw_shifted.py  # HDF5 → 原始数据预处理（优化版）
├── data/
│   ├── episode_*.hdf5              # 采集的原始 HDF5 数据
│   ├── out_put_pre/                # 预处理输出目录（空）
│   ├── out_put_pre_formatted/      # 格式化后的原始数据
│   │   └── Pick_and_Place/
│   │       └── episode_000002/
│   │           ├── front_image/    # 前视相机图像
│   │           ├── wrist_image/    # 腕部相机图像
│   │           ├── state/          # 机器人状态
│   │           ├── abs_action/     # 绝对动作
│   │           └── rel_action/     # 相对动作
│   ├── conversations/              # 生成的训练对话 JSON
│   └── auto_generated_hdf5_config.json  # HDF5 配置文件
└── RynnVLA-002/                    # RynnVLA-002 原始代码库
```

---

## 数据流程

### 步骤 1: 遥操作数据采集

**输入：** 无  
**输出：** `data/episode_*.hdf5`

```bash
# 启动数据采集
cd .../worldvla
bash start_collect.sh
```
**注意事项：**
机械臂连接和摄像头采用linux虚拟机
主动臂仅采用磁编码芯片，协议为GBot, 230400bps。从动臂为飞特舵机ST3215-C018,协议为Dynamixel, 1000000bps
video0为前视相机，video1为腕部相机
usb0为主动臂，usb1为从动臂
请根据实际情况修改代码

**操作说明：**
- `空格`：开始/暂停录制
- `S`：保存本轮并进入下一轮
- `Q`：删除本轮数据并重新录制
存储位于`data/episode_*.hdf5`

**采集内容：**
- 前视相机图像（640×480）
- 腕部相机图像（640×480）
- 教师臂角度（6 维）
- 学生臂角度（6 维）
- 时间戳

---

### 步骤 2: HDF5 数据预处理

**输入：** `data/episode_*.hdf5`  
**输出：** `data/out_put_pre/<task_name>/<episode_id>/`

```bash
# rel_action = action[t+i] - state[t]
python preprocess_hdf5_to_raw.py \
    --input_dir data \
    --output_dir data/out_put_pre


**输出目录结构：**
```text
out_put_pre_formatted/
└── Pick_and_Place/          # 任务名称
    └── episode_000002/      # 轮次
        ├── front_image/     # 前视图像 (PNG)
        │   ├── image_0.png
        │   ├── image_1.png
        │   └── ...
        ├── wrist_image/     # 腕部图像 (PNG)
        │   └── ...
        ├── state/           # 机器人状态 (NPY, 6 维)
        │   └── state_*.npy
        ├── abs_action/      # 绝对动作 (NPY, 6 维)
        │   └── action_*.npy
        └── rel_action/      # 相对动作 (NPY, 6 维)
            └── action_*.npy
```

**核心处理逻辑：**
- 对于每个时间步 `t`，生成训练样本
- 输入：`image[t]`, `wrist_image[t]`, `state[t]`
- 输出：未来 20 步动作序列（Action Chunking）
- 相对动作计算：`rel_action[i] = action[t+i] - action[t]`

**优化数据流：**
自动生成 HDF5 配置文件 `data/auto_generated_hdf5_config.json`，用于后续数据处理
但是需要将episode固定存放入data文件夹下，并且每个episode的文件名必须是episode_*.hdf5

```bash
python preprocess_hdf5_to_raw.py \
    --input_dir data \
    --generate_json
```
---

### 步骤 3: 生成训练对话 JSON

**输入：** `data/out_put_pre_formatted/`  
**输出：** `data/conversations/*.json`
输入前需要将out_put_pre中的raw数据转移到out_put_pre_formatted中，因为RynnVLA-002项目支持文本输入
而文本输入的内容就是后面文件夹后自定义的名字，Pick and Place,因此原数据文件夹out_put_pre必须清空
这是Tokenizer初始化的内容,可对比WorldVLA-002中的内容查看
参考 RynnVLA-002 的数据处理脚本生成训练数据：

```bash
cd RynnVLA-002/rynnvla-002/data

# VLA 模型数据生成
python action_state_model_conv_generation.py \
    --base_dir ../../data/out_put_pre_formatted \
    --his 1 \
    --len_action 20 \
    --task_name Pick_and_Place

# World Model 数据生成
python world_model_bi_views_conv_generation.py \
    --base_dir ../../data/out_put_pre_formatted \
    --his 1 \
    --len_action 20 \
    --task_name Pick_and_Place
```

**生成的 JSON 格式：**

**VLA 模型：**
```json
{
  "conversations": [
    {
      "from": "human",
      "value": "执行拾取放置任务<|state|><|image|><|image|>"
    },
    {
      "from": "gpt",
      "value": "<|action|><|action|>...<|action|>"
    }
  ],
  "image": [
    "path/to/front_image_0.png",
    "path/to/wrist_image_0.png"
  ],
  "action": [
    "path/to/action_0.npy",
    "path/to/action_1.npy",
    ...
  ],
  "state": [
    "path/to/state_0.npy"
  ]
}
```

**World Model：**
```json
{
  "conversations": [
    {
      "from": "human",
      "value": "根据当前图像和动作预测下一帧<|image|><|action|>"
    },
    {
      "from": "gpt",
      "value": "<|image|>"
    }
  ],
  "image": [...],
  "action": [...]
}
```

---

## 环境配置

### 系统要求

- **操作系统：** Linux (Ubuntu 20.04+)
- **Python：** 3.10+
- **GPU：** NVIDIA GPU (推荐 RTX 3090 或更高)
- **CUDA：** 11.7+

### 安装依赖

```bash
# 克隆项目
git clone http://172.20.10.79:3000/Lizheng/worldvla.git
cd worldvla

# 安装 RynnVLA-002 依赖
cd RynnVLA-002
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install -e .

# 安装数据采集依赖
cd ..
pip install opencv-python h5py numpy pyserial
```

---

## 快速开始

### 1. 数据采集

```bash
bash start_collect.sh
```

### 2. 数据预处理

```bash
python preprocess_hdf5_to_raw_shifted.py \
    --input_dir data \
    --output_dir data/out_put_pre_formatted
```

### 3. 生成训练数据

```bash
cd RynnVLA-002/rynnvla-002/data
python action_state_model_conv_generation.py \
    --base_dir ../../../data/out_put_pre_formatted \
    --his 1 \
    --len_action 20 \
    --task_name my_task
```

### 4. 训练模型

参考 [RynnVLA-002 训练文档](https://github.com/alibaba-damo-academy/RynnVLA-002)

---

## 数据格式说明

### HDF5 结构

```
episode_000000.hdf5
├── obs/
│   ├── front_image (T, 480, 640, 3)
│   ├── wrist_image (T, 480, 640, 3)
│   └── state (T, 6)
├── action (T, 6)
└── timestamp (T,)
```

### 动作维度说明

| 维度 | 含义 | 范围 |
|------|------|------|
| 0 | 关节 1 | -90° ~ 90° |
| 1 | 关节 2 | -90° ~ 90° |
| 2 | 关节 3 | -90° ~ 90° |
| 3 | 关节 4 | -90° ~ 90° |
| 4 | 关节 5 | -90° ~ 90° |
| 5 |  夹爪  | -90° ~ 0°  |

---

## 相关资源

- **原始论文：** [RynnVLA-002: A Unified Vision-Language-Action and World Model](https://arxiv.org/abs/2511.17502)
- **官方代码：** [RynnVLA-002 GitHub](https://github.com/alibaba-damo-academy/RynnVLA-002)
- **模型权重：** [HuggingFace](https://huggingface.co/Alibaba-DAMO-Academy/RynnVLA-002)

---

## 许可证

本项目采用 [Apache 2.0 许可证](./LICENSE)。

---

<div align="center">
  <p>如果这个项目对你有帮助，请给我们一个 ⭐ Star 支持！</p>
</div>
