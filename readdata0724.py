import os
import glob
import numpy as np
import pprint

def inspect_one_sample(folder):
    # 找到第一个 npz 文件
    npz_files = sorted(glob.glob(os.path.join(folder, '*.npz')))
    if not npz_files:
        print(f"No .npz files found in {folder}")
        return
    sample_file = npz_files[0]
    print(f"Inspecting file: {sample_file}\n")

    # 加载 npz
    data = np.load(sample_file, allow_pickle=True)

    # 打印所有顶层字段
    print("Top-level keys:")
    pprint.pprint(list(data.keys()))
    print()

    # 如果存在 data_env，先看它的内容
    if 'data_env' in data:
        print("Contents of data_env:")
        # data_env 可能是 dict 格式，或 numpy object array
        env = data['data_env'].item() if isinstance(data['data_env'], np.ndarray) else data['data_env']
        for k, v in env.items():
            print(f"  - {k}: type={type(v)}, shape={(v.shape if hasattr(v, 'shape') else 'N/A')}")
        print()

    # 查看 trajs 和 scores
    for key in ['trajs', 'scores']:
        if key in data:
            arr = data[key]
            print(f"{key!r}:")
            print(f"  - type: {type(arr)}")
            print(f"  - dtype: {arr.dtype}")
            print(f"  - shape: {arr.shape}")
            # 如果数组不太大，可以打印前几行
            flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim > 1 else arr.flatten()
            print(f"  - sample data (first 3 rows):\n{flat[:3]}")
            print()
        else:
            print(f"{key!r} not found in this file.\n")

if __name__ == "__main__":
    train_folder = "/home/ecn2sgh/nuplan/processed_data/train"
    valid_folder = "/home/ecn2sgh/nuplan/processed_data/valid"

    print("=== Train Set ===")
    inspect_one_sample(train_folder)
    print("\n=== Valid Set ===")
    inspect_one_sample(valid_folder)
