import os
import yaml
import numpy as np

# 修改为你的 npz 文件夹路径
npz_folder = '/home/edr2dl/nuplan/processed_data_0709'

# 读取前 100 个 .npz 文件
#npz_files = sorted([f for f in os.listdir(npz_folder) if f.endswith('.npz')])[:100]
npz_files = sorted([f for f in os.listdir(npz_folder) if f.endswith('.npz')])

# 提取每个 .npz 文件中的 token
tokens = []
for file in npz_files:
    path = os.path.join(npz_folder, file)
    try:
        data = np.load(path, allow_pickle=True)
        token = str(data['token'].item())  # 通常是 numpy string object
        tokens.append(token)
    except Exception as e:
        print(f"Error loading {file}: {e}")

print(f"成功提取 {len(tokens)} 个 token。")

# 读取原始 YAML
yaml_path = '/home/edr2dl/nuplan/DTPP-main-0709/test_scenario.yaml'
with open(yaml_path, 'r') as f:
    yaml_data = yaml.safe_load(f)

# 替换 scenario_tokens 字段
yaml_data['scenario_tokens'] = tokens

# 保存回 YAML（可选择另存）
output_yaml = '/home/edr2dl/nuplan/DTPP-main-0714/test_scenario_updated0715.yaml'
with open(output_yaml, 'w') as f:
    yaml.dump(yaml_data, f, default_flow_style=False)

print(f"已将 token 写入 {output_yaml}")
