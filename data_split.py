import os
import random
import shutil

# 设定路径
data_dir = "/home/ecn2sgh/nuplan/dttp0718nuplan/testing_log/closed_loop_nonreactive_agents/DTPP_planner/2025-07-18 11:22:48.941566"
train_dir = "/home/ecn2sgh/nuplan/processed_data/train"
val_dir = "/home/ecn2sgh/nuplan/processed_data/valid"

# 创建训练集和验证集文件夹
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# 列出所有 npz 文件
all_files = [f for f in os.listdir(data_dir) if f.endswith('.npz')]

# 打乱顺序（保证随机性）
random.shuffle(all_files)

# 8:2 划分
split_idx = int(len(all_files) * 0.8)
train_files = all_files[:split_idx]
val_files = all_files[split_idx:]

# 拷贝文件到对应目录
for f in train_files:
    shutil.copy(os.path.join(data_dir, f), os.path.join(train_dir, f))

for f in val_files:
    shutil.copy(os.path.join(data_dir, f), os.path.join(val_dir, f))

print(f"训练集数量: {len(train_files)}")
print(f"验证集数量: {len(val_files)}")
