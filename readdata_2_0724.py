import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import csv

def extract_score_fields(folder):
    score_accumulator = defaultdict(list)
    files = sorted(glob.glob(os.path.join(folder, '*.npz')))
    for file in files:
        try:
            data = np.load(file, allow_pickle=True)
            score_obj = data['scores'].item()
            for key, arr in score_obj.items():
                score_accumulator[key].append(arr.astype(np.float32))  # (30,)
        except Exception as e:
            print(f"Error loading {file}: {e}")
    # Concatenate into one array per metric
    for key in score_accumulator:
        score_accumulator[key] = np.concatenate(score_accumulator[key], axis=0)
    return score_accumulator


# def plot_and_print_distribution(score_dict, prefix):
#     csv_path = f"{prefix}_score_statistics.csv"
#     with open(csv_path, 'w', newline='') as csvfile:
#         writer = csv.writer(csvfile)
#         writer.writerow(["score_name", "count", "mean", "std", "min", "max"])  # header

#         for key, values in score_dict.items():
#             count = len(values)
#             mean_val = np.mean(values)
#             std_val = np.std(values)
#             min_val = np.min(values)
#             max_val = np.max(values)

#             print(f"=== {prefix} - {key} ===")
#             print(f"  Count: {count}")
#             print(f"  Mean: {mean_val:.4f}")
#             print(f"  Std: {std_val:.4f}")
#             print(f"  Min: {min_val:.4f}")
#             print(f"  Max: {max_val:.4f}")
#             print()

#             # Write to CSV
#             writer.writerow([key, count, f"{mean_val:.4f}", f"{std_val:.4f}", f"{min_val:.4f}", f"{max_val:.4f}"])

#             # plot histogram
#             plt.hist(values, bins=40, edgecolor='black')
#             plt.title(f"{prefix} Score Distribution - {key}")
#             plt.xlabel(key)
#             plt.ylabel("Frequency")
#             plt.grid(True)
#             plt.tight_layout()
#             plt.savefig(f"{prefix}_{key}_distribution.png")
#             plt.close()

#     print(f"✅ CSV saved to: {csv_path}")
def plot_and_print_distribution(score_dict, prefix, save_dir):
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    # 构建 CSV 文件保存路径
    csv_path = os.path.join(save_dir, f"{prefix}_score_statistics.csv")

    # 写入统计信息到 CSV
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["score_name", "count", "mean", "std", "min", "max"])

        for key, values in score_dict.items():
            count = len(values)
            mean_val = np.mean(values)
            std_val = np.std(values)
            min_val = np.min(values)
            max_val = np.max(values)

            print(f"=== {prefix} - {key} ===")
            print(f"  Count: {count}")
            print(f"  Mean: {mean_val:.4f}")
            print(f"  Std: {std_val:.4f}")
            print(f"  Min: {min_val:.4f}")
            print(f"  Max: {max_val:.4f}")
            print()

            writer.writerow([key, count, f"{mean_val:.4f}", f"{std_val:.4f}", f"{min_val:.4f}", f"{max_val:.4f}"])

            # 保存直方图
            fig_path = os.path.join(save_dir, f"{prefix}_{key}_distribution.png")
            plt.hist(values, bins=40, edgecolor='black')
            plt.title(f"{prefix} Score Distribution - {key}")
            plt.xlabel(key)
            plt.ylabel("Frequency")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(fig_path)
            plt.close()

    print(f"✅ Statistics CSV saved to: {csv_path}")

if __name__ == "__main__":
    
    
    train_dir = "/home/ecn2sgh/nuplan/processed_data/train"
    valid_dir = "/home/ecn2sgh/nuplan/processed_data/valid"
    save_dir = "/home/jua3sgh/bosch_planning/data_distribute"

    print("Extracting scores from VALID set...")
    valid_scores = extract_score_fields(valid_dir)
    plot_and_print_distribution(valid_scores, "Valid", save_dir)

    print("Extracting scores from TRAIN set...")
    train_scores = extract_score_fields(train_dir)
    plot_and_print_distribution(train_scores, "Train", save_dir)

    

