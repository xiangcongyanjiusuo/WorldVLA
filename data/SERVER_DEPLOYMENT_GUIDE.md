#  Tokenization

##  

###  

1. ****
   - 3episodes (episode_000000, episode_000001, episode_000002)
   - episode: 320
   - : 640×480 ( + )
   - /: 6

2. ****
   - HDF5 → Raw 
   - : `/data/out_put_pre_formatted/Pick_and_Place/`

3. ****
   - VLA: `libero_vla_data_his_1_train_img_state_abs_ck_1_256.json` (839)
   - World Model: `libero_world_model_data_his_1_train_a2i_512_abs_front_all_data.json` (836)
   - World Model: `libero_world_model_data_his_1_train_a2i_512_abs_wrist_all_data.json` (836)

4. ****
   - : `rynnvla-002/data_lerobot/item_processor.py`
   - ActionMIN/MAX: 839
   - StateMIN/MAX: 839
   - :  [-1, 1]

---

##  

### A

```bash
# 
cd /home/xiangcong/worldvla
tar -czvf RynnVLA-002_for_server.tar.gz RynnVLA-002/

# 
scp RynnVLA-002_for_server.tar.gz user@server:/path/to/server/

# 
ssh user@server
cd /path/to/server/
tar -xzvf RynnVLA-002_for_server.tar.gz
```

### B

#### 

```
RynnVLA-002/
 rynnvla-002/
    ckpts/                          #  Chameleon
       chameleon/
          tokenizer/              # 
             text_tokenizer.json
             vqgan.yaml
             vqgan.ckpt
          base_model/             # 
       starting_point/             # 
   
    data_lerobot/                   #  
       item_processor.py           #  
       pretoken_lerobot_state.py   # VLA tokenization
       pretoken_lerobot.py         # World Model tokenization
       pre_tokenize_action_state_local.py
       pre_tokenize_action_local.py
       concate_record.py           # 
       concate_multi_record.py     # 
       convertsation.py            # 
       calculate_min_max_*.py      # 
   
    data/                           # LIBERO
       dataset.py
   
    model/                          #  
       chameleon_vae_ori.py        # Chameleon VAE
   
    xllmx/                          #  
       data/
           data_reader.py
           item_processor.py
   
    configs/                        #  
       lerobot/                    # 
           his_1_third_view_wrist_w_state_20_256_pretokenize.yaml
   
    exps_pretokenize/               #  
       libero_goal_his_2_...sh    # 
   
    evals_lerobot/                  # 

 data/                               #  
     out_put_pre_formatted/          # 
        Pick_and_Place/
            episode_000000/
               front_image/        (320PNG)
               wrist_image/        (320PNG)
               state/              (320npy)
               abs_action/         (300)
               rel_action/
            episode_000001/
            episode_000002/
    
     conversations/                  #  
        libero_vla_data_his_1_train_img_state_abs_ck_1_256.json
        libero_world_model_data_his_1_train_a2i_512_abs_front_all_data.json
        libero_world_model_data_his_1_train_a2i_512_abs_wrist_all_data.json
        README.md
    
     verify_normalization_simple.py  # 
```

---

##  

### Step 0: 

```bash
# 1. 
conda create -n rynnvla python=3.10 -y
conda activate rynnvla

# 2. 
cd /path/to/RynnVLA-002
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install -e .

# 3. 
pip install h5py pillow tqdm
```

### Step 1: Chameleon

```bash
cd /path/to/RynnVLA-002/rynnvla-002

# 
mkdir -p ckpts/chameleon/tokenizer
mkdir -p ckpts/chameleon/base_model
mkdir -p ckpts/starting_point

# 1: huggingface-cli
pip install huggingface_hub

# tokenizer
huggingface-cli download Alibaba-DAMO-Academy/WorldVLA chameleon/tokenizer/text_tokenizer.json --local-dir ./ckpts/chameleon/tokenizer/
huggingface-cli download Alibaba-DAMO-Academy/WorldVLA chameleon/tokenizer/vqgan.yaml --local-dir ./ckpts/chameleon/tokenizer/
huggingface-cli download Alibaba-DAMO-Academy/WorldVLA chameleon/tokenizer/vqgan.ckpt --local-dir ./ckpts/chameleon/tokenizer/

# base model
huggingface-cli download Alibaba-DAMO-Academy/WorldVLA base_model/ --local-dir ./ckpts/chameleon/base_model/

# starting point
huggingface-cli download Alibaba-DAMO-Academy/WorldVLA chameleon/starting_point/ --local-dir ./ckpts/starting_point/

# 2: git lfs
git lfs install
git clone https://huggingface.co/Alibaba-DAMO-Academy/WorldVLA.git temp_worldvla
cp -r temp_worldvla/chameleon/tokenizer/* ckpts/chameleon/tokenizer/
cp -r temp_worldvla/base_model/* ckpts/chameleon/base_model/
cp -r temp_worldvla/chameleon/starting_point/* ckpts/starting_point/
rm -rf temp_worldvla
```

** **

```bash
ls -lh ckpts/chameleon/tokenizer/
# :
# text_tokenizer.json (~MB)
# vqgan.yaml (~KB)
# vqgan.ckpt (~MB)

ls ckpts/chameleon/base_model/
# 

ls ckpts/starting_point/
# 
```

---

### Step 2: Tokenization

#### 2.1 Tokenize VLAState

```bash
cd /path/to/RynnVLA-002/rynnvla-002/data_lerobot

python pretoken_lerobot_state.py \
    --input_file /path/to/data/conversations/libero_vla_data_his_1_train_img_state_abs_ck_1_256.json \
    --output_dir /path/to/data/tokens/vla_data \
    --resolution 256 \
    --tokenizer_path ../ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/9624463a82ea5ce814af9b561dcd08a31082c3af
```

****
- VLAJSON
- tokenizedpickle
- 256×256VLA
- 32
- GPU

** **
```
All processes have completed.
 /path/to/data/tokens/vla_data/files/  .pkl 
```

#### 2.2 VLA Token

```bash
python -u concate_record.py \
    --sub_record_dir /path/to/data/tokens/vla_data \
    --save_path /path/to/data/tokens/vla_data/record.json
```

**** `record.json` tokenized

---

#### 2.3 Tokenize World Model

```bash
python pretoken_lerobot.py \
    --input_file /path/to/data/conversations/libero_world_model_data_his_1_train_a2i_512_abs_front_all_data.json \
    --output_dir /path/to/data/tokens/world_model_data_front \
    --resolution 256 \
    --tokenizer_path ../ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/9624463a82ea5ce814af9b561dcd08a31082c3af
```

#### 2.4 World Model Front Token

```bash
python -u concate_record.py \
    --sub_record_dir /path/to/data/tokens/world_model_data_front \
    --save_path /path/to/data/tokens/world_model_data_front/record.json
```

---

#### 2.5 Tokenize World Model

```bash
python pretoken_lerobot.py \
    --input_file /path/to/data/conversations/libero_world_model_data_his_1_train_a2i_512_abs_wrist_all_data.json \
    --output_dir /path/to/data/tokens/world_model_data_wrist \
    --resolution 256 \
    --tokenizer_path ../ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/9624463a82ea5ce814af9b561dcd08a31082c3af
```

#### 2.6 World Model Wrist Token

```bash
python -u concate_record.py \
    --sub_record_dir /path/to/data/tokens/world_model_data_wrist \
    --save_path /path/to/data/tokens/world_model_data_wrist/record.json
```

---

### Step 3: Token

```bash
python concate_multi_record.py \
    --input_files /path/to/data/tokens/vla_data/record.json \
               /path/to/data/tokens/world_model_data_front/record.json \
               /path/to/data/tokens/world_model_data_wrist/record.json \
    --output_file /path/to/data/concate_tokens/lerobot_all.json
```

** **

---

### Step 4: 


`/path/to/RynnVLA-002/rynnvla-002/configs/lerobot/his_1_third_view_wrist_w_state_20_256_pretokenize.yaml`

```yaml
data:
  train:
    - data_path: "/path/to/data/concate_tokens/lerobot_all.json"
      batch_size: 4
      num_workers: 0
      image: true
      action: true
      state: true

model:
  name: "chameleon"
  checkpoint: "../ckpts/starting_point/"  # 
  image_size: 256
  patch_size: 32
  action_dim: 6
  state_dim: 6
  time_horizon: 20

training:
  epochs: 100
  learning_rate: 5e-6
  weight_decay: 0.1
  dropout: 0.05
  max_seq_len: 4096
  gradient_accumulation_steps: 1
```

---

### Step 5: 

```bash
cd /path/to/RynnVLA-002/rynnvla-002/exps_pretokenize

# 
cp libero_goal_his_2_...sh my_lerobot_training.sh

# 
vim my_lerobot_training.sh

# 
bash my_lerobot_training.sh
```

---

##  

### Q1: Tokenization "No such file or directory"

****
- 
- Chameleon tokenizer

****
```bash
# 
ls /path/to/data/conversations/

# tokenizer
ls /path/to/RynnVLA-002/rynnvla-002/ckpts/chameleon/tokenizer/
```

### Q2: CUDA out of memory

****
- GPU
- batch_size

****
```bash
#  pretoken_lerobot_state.py  all_ranks
# 32816
all_ranks = 16  # 32
```

### Q3: 

****
```bash
cd /path/to/data
python verify_normalization_simple.py
```

[-1, 1]

### Q4: Tokenization

****
1. GPU
2. SSDHDD
3. num_workersIO

---

##  Tokenization

```
/path/to/data/
 tokens/
    vla_data/
       files/
          0.pkl
          1.pkl
          ...
          838.pkl  (839)
       0-of-32-record.jsonl
       1-of-32-record.jsonl
       ...
       record.json   
   
    world_model_data_front/
       files/
          0.pkl
          ... (836)
       record.json
   
    world_model_data_wrist/
        files/
           0.pkl
           ... (836)
        record.json

 concate_tokens/
     lerobot_all.json   
```

---

##  



- [ ] Chameleon tokenizertext_tokenizer.json, vqgan.yaml, vqgan.ckpt
- [ ] Base model
- [ ] Starting point
- [ ] item_processor.pyMIN/MAX
- [ ] JSON
- [ ] action/state
- [ ] Tokenizationrecord.json
- [ ] lerobot_all.json
- [ ] 
- [ ] GPUCUDA

---

##  

1. ****: Tokenization50GB+
2. ****: JSON
3. ****: Tokenization
4. ****: 10

---

****


