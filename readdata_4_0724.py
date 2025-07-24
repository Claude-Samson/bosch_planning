import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
import csv
from torch.utils.data import DataLoader
from tqdm import tqdm
from scenario_tree_prediction_hydra import Encoder, Decoder
from train_utils_hydra import DrivingData  # 你的 Dataset 实现
from collections import defaultdict
def load_model(model_path, device, num_neighbors=10, num_candidates=30, variable_weights=False):
    """加载训练好的 encoder + decoder，同时去掉 DistributedDataParallel 的 'module.' 前缀"""
    checkpoint = torch.load(model_path, map_location=device)

    def strip_module_prefix(state_dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = k.replace("module.", "") if k.startswith("module.") else k
            new_state_dict[new_key] = v
        return new_state_dict

    encoder = Encoder().to(device)
    decoder = Decoder(neighbors=num_neighbors, max_branch=num_candidates,
                      variable_cost=variable_weights).to(device)

    encoder.load_state_dict(strip_module_prefix(checkpoint['encoder']))
    decoder.load_state_dict(strip_module_prefix(checkpoint['decoder']))

    encoder.eval()
    decoder.eval()
    return encoder, decoder

def save_stats_and_plots(score_dict, prefix, save_dir):
    """对 score_dict 中的每个 key 计算统计量，保存到 CSV，并绘制直方图"""
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, f"{prefix}_score_statistics.csv")

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["score_name", "count", "mean", "std", "min", "max"])
        for key, arr in score_dict.items():
            count = arr.size
            mean, std = arr.mean() if count>0 else 0, arr.std() if count>0 else 0
            mn, mx = arr.min() if count>0 else 0, arr.max() if count>0 else 0
            writer.writerow([key, count, f"{mean:.4f}", f"{std:.4f}", f"{mn:.4f}", f"{mx:.4f}"])
            # plot
            plt.hist(arr, bins=40, edgecolor='black')
            plt.title(f"{prefix} Distribution: {key}")
            plt.xlabel(key); plt.ylabel("Frequency"); plt.grid(True); plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{prefix}_{key}_hist.png"))
            plt.close()

    print(f"[+] Saved {prefix} stats to {csv_path}")


def plot_comparison_hist(true_dict, pred_dict, prefix, save_dir, bins=40):
    """
    在同一张图中对比真值和预测分布。
    true_dict, pred_dict: {'score_name': np.array([...]), ...}
    prefix: 'Train' 或 'Valid'
    """
    os.makedirs(save_dir, exist_ok=True)
    for key in true_dict.keys():
        true_vals = true_dict[key]
        pred_vals = pred_dict[key]

        plt.figure()
        plt.hist(true_vals, bins=bins, alpha=0.5, label='True', density=False)
        plt.hist(pred_vals, bins=bins, alpha=0.5, label='Pred', density=False)
        plt.title(f"{prefix} {key} Distribution: True vs Pred")
        plt.xlabel(key)
        plt.ylabel("Frequency")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}_{key}_compare_hist.png"))
        plt.close()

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


def infer_scores_in_batches(folder, encoder, decoder, device, 
                            batch_size=64, num_workers=4):
    """
    分 batch 遍历 folder 下的 .npz，用模型做推理并拆分 scores，
    返回同 infer_scores_on_folder 一样的字典格式输出。
    """
    # 1. 构造数据集 & DataLoader
    files = sorted(glob.glob(os.path.join(folder, '*.npz')))
    dataset = DrivingData(files, n_neighbors=10, n_candidates=30)
    loader = DataLoader(dataset, batch_size=batch_size, 
                        shuffle=False, num_workers=num_workers, pin_memory=True)

    NC_DIM, DRV_DIM, DIR_DIM, TTC_DIM, COM_DIM = 3,2,3,2,2
    accum = {k: [] for k in [
        'final_score','no_collision','drivable_area',
        'driving_direction','ttc','speed_limit',
        'progress','is_comfortable'
    ]}

    encoder.eval(); decoder.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Batched Inference"):
            # batch 解包 与训练时同样
            ego_past, neigh_past, map_lanes, map_cross, route_lanes, \
            ego_fut, neigh_fut, planned_trajs, _ = batch

            inputs = {
                'ego_agent_past':   ego_past.to(device),
                'neighbor_agents_past': neigh_past.to(device),
                'map_lanes':        map_lanes.to(device),
                'map_crosswalks':   map_cross.to(device),
                'route_lanes':      route_lanes.to(device),
            }
            planned = planned_trajs.to(device)  # [B, K, T, 6]

            # forward
            enc_out = encoder(inputs)
            traj_pred, pi, scores = decoder(
                enc_out, planned, inputs['neighbor_agents_past'], planned.shape[2]
            )
            # scores: [B, K, 14]
            B, K, _ = scores.shape
            s = scores.cpu()

            # 拆分、映射（同上）
            nc_logits, drv_logits, dir_logits, ttc_logits, speed_logits, prog_logits, comf_logits = \
                torch.split(s, [NC_DIM,DRV_DIM,DIR_DIM,TTC_DIM,1,1,COM_DIM], dim=-1)

            nc_idx   = nc_logits.softmax(-1).argmax(-1)
            drv_idx  = drv_logits.softmax(-1).argmax(-1)
            dir_idx  = dir_logits.softmax(-1).argmax(-1)
            ttc_idx  = ttc_logits.softmax(-1).argmax(-1)
            comf_idx = comf_logits.softmax(-1).argmax(-1)

            nc_score   = torch.tensor([0.0,0.5,1.0])[nc_idx]
            drv_score  = torch.tensor([0.0,1.0])[drv_idx]
            dir_score  = torch.tensor([0.0,0.5,1.0])[dir_idx]
            ttc_score  = torch.tensor([0.0,1.0])[ttc_idx]
            comf_score = torch.tensor([0.0,1.0])[comf_idx]

            speed_score    = speed_logits.squeeze(-1)
            progress_score = prog_logits.squeeze(-1)

            comfort_multi = torch.ones_like(comf_score)
            speed_multi   = torch.ones_like(speed_score)
            comfort_multi[comf_score==0] = 0.5
            speed_multi[speed_score<0.5] = 0.5

            final_score = (
                nc_score * drv_score * dir_score *
                comfort_multi * speed_multi *
                (5*progress_score + 5*ttc_score + 2*speed_score + 2*comf_score) / 14
            )

            # 存入 accum
            accum['final_score'].append(final_score.numpy().ravel())
            accum['no_collision'].append(nc_score.numpy().ravel())
            accum['drivable_area'].append(drv_score.numpy().ravel())
            accum['driving_direction'].append(dir_score.numpy().ravel())
            accum['ttc'].append(ttc_score.numpy().ravel())
            accum['speed_limit'].append(speed_score.numpy().ravel())
            accum['progress'].append(progress_score.numpy().ravel())
            accum['is_comfortable'].append(comf_score.numpy().ravel())

    # 拼接
    for k in accum:
        accum[k] = np.concatenate(accum[k], axis=0)
    return accum

if __name__ == "__main__":
    model_path = "/home/jua3sgh/bosch_planning/training_log/DTPP_training_score7/model_epoch_30_valADE_4.3275.pth"
    train_dir, valid_dir = "/home/ecn2sgh/nuplan/processed_data/train", "/home/ecn2sgh/nuplan/processed_data/valid"
    save_dir    = "/home/jua3sgh/bosch_planning/data_distribute/predict_1GPU"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, decoder = load_model(model_path, device)

    train_scores_pred= infer_scores_in_batches(train_dir, encoder, decoder, device, batch_size=64)
    valid_scores_pred = infer_scores_in_batches(valid_dir, encoder, decoder, device, batch_size=64)

    compare_dir = "/home/jua3sgh/bosch_planning/data_distribute/compare_1GPU"
    print("Extracting scores from VALID set...")
    valid_scores_gt = extract_score_fields(valid_dir)
    

    print("Extracting scores from TRAIN set...")
    train_scores_gt = extract_score_fields(train_dir)
    print(">> Plotting Train comparison histograms ...")

    plot_comparison_hist(train_scores_gt, train_scores_pred, "Train", compare_dir)

    print(">> Plotting Valid comparison histograms ...")
    plot_comparison_hist(valid_scores_gt, valid_scores_pred, "Valid", compare_dir)
