import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
import csv
from scenario_tree_prediction_hydra import Encoder, Decoder
from tqdm import tqdm  # 确保在文件顶部引入 tqdm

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
# check model structure
# def load_model(model_path, device, num_neighbors=10, num_candidates=30, variable_weights=False):
#     checkpoint = torch.load(model_path, map_location=device)

#     def strip_module_prefix(state_dict):
#         return {k.replace("module.", ""): v for k, v in state_dict.items()}

#     encoder = Encoder().to(device)
#     decoder = Decoder(neighbors=num_neighbors, max_branch=num_candidates,
#                       variable_cost=variable_weights).to(device)

#     ckpt_encoder = strip_module_prefix(checkpoint['encoder'])
#     ckpt_decoder = strip_module_prefix(checkpoint['decoder'])

#     # === 打印 encoder 模型结构 ===
#     print(">>> Encoder parameter structure:")
#     for name, param in encoder.named_parameters():
#         print(f"  [model] {name:60} | {tuple(param.shape)}")

#     print("\n>>> Checkpoint encoder state_dict keys:")
#     for name, param in ckpt_encoder.items():
#         print(f"  [ckpt ] {name:60} | {tuple(param.shape)}")

#     encoder.load_state_dict(ckpt_encoder)
#     decoder.load_state_dict(ckpt_decoder)

#     encoder.eval()
#     decoder.eval()
#     return encoder, decoder


#
# def infer_scores_on_folder(folder, encoder, decoder, device):
#     """
#     遍历 folder 下所有 .npz，做一次前向推理，提取每个样本的 scores 字典
#     返回值： dict of lists, key 对应每个维度，value 为 list of arrays
#     """
#     accum = {  # 用于存储所有样本的预测分数
#         'final_score': [], 'no_collision': [], 'drivable_area': [],
#         'driving_direction': [], 'ttc': [], 'speed_limit': [],
#         'progress': [], 'is_comfortable': []
#     }

#     npz_files = sorted(glob.glob(os.path.join(folder, '*.npz')))
#     #npz_files = sorted(glob.glob(os.path.join(folder, '*.npz')))[:20]

#     for path in tqdm(npz_files, desc=f"Inference ({os.path.basename(folder)})"):
#     #for path in npz_files:
#         data = np.load(path, allow_pickle=True)
#         # 重建输入 env dict
#         inputs = {
#             'ego_agent_past': torch.from_numpy(data['ego_agent_past']).unsqueeze(0).to(device),
#             'neighbor_agents_past': torch.from_numpy(data['neighbor_agents_past']).unsqueeze(0).to(device),
#             'map_lanes': torch.from_numpy(data['map_lanes']).unsqueeze(0).to(device),
#             'map_crosswalks': torch.from_numpy(data['map_crosswalks']).unsqueeze(0).to(device),
#             'route_lanes': torch.from_numpy(data['route_lanes']).unsqueeze(0).to(device),
#         }
#         # decoder 需要 planned_trajs (可以直接用 data['trajs'] 作为输入)
#         planned_trajs = torch.from_numpy(data['trajs']).unsqueeze(0).to(device)  # [1,30,80,6]
#         # forward
#         with torch.no_grad():
#             enc_out = encoder(inputs)
#             _, _, scores = decoder(enc_out, planned_trajs, inputs['neighbor_agents_past'], planned_trajs.shape[2])
#         # scores 是 Tensor [1,30] 或类似，或者字典形式？
#         # 如果 decoder 返回的是 tensor，我们只收集它；如果是 dict，则遍历 key
#         if isinstance(scores, torch.Tensor):
#             vals = scores.squeeze(0).cpu().numpy()  # shape (30,)
#             accum['final_score'].append(vals)
#         else:
#             # 假设 scores 是 dict of tensors
#             for k, t in scores.items():
#                 accum[k].append(t.squeeze(0).cpu().numpy())

#     # 拼接所有样本
#     for k in accum:
#         if len(accum[k]) > 0:
#             accum[k] = np.concatenate(accum[k], axis=0)
#         else:
#             accum[k] = np.array([], dtype=np.float32)
#     return accum


# def infer_scores_on_folder(folder, encoder, decoder, device):
#     """
#     遍历 folder 下所有 .npz，做一次前向推理，
#     并把 ScoreDecoder 返回的 [1,K,12] 大 tensor 拆分成 7 个子项 + 最终得分 final_score。
#     返回值：dict of arrays，key 对应每个维度，value shape=[总样本数, *]。
#     """
#     accum = {
#         'final_score': [],  # 综合得分
#         'no_collision': [],       # logits [K,3]
#         'drivable_area': [],      # logits [K,2]
#         'driving_direction': [],  # logits [K,3]
#         'ttc': [],                # logits [K,2]
#         'speed_limit': [],        # sigmoid 后 [K]
#         'progress': [],           # sigmoid 后 [K]
#         'is_comfortable': [],     # logits [K,1]
#     }

#     #npz_files = sorted(glob.glob(os.path.join(folder, '*.npz')))
#     npz_files = sorted(glob.glob(os.path.join(folder, '*.npz')))[:20]
#     for path in tqdm(npz_files, desc=f"Inference ({os.path.basename(folder)})"):
#         data = np.load(path, allow_pickle=True)
#         # 构建 inputs
#         inputs = {
#             'ego_agent_past': torch.from_numpy(data['ego_agent_past']).unsqueeze(0).to(device),
#             'neighbor_agents_past': torch.from_numpy(data['neighbor_agents_past']).unsqueeze(0).to(device),
#             'map_lanes': torch.from_numpy(data['map_lanes']).unsqueeze(0).to(device),
#             'map_crosswalks': torch.from_numpy(data['map_crosswalks']).unsqueeze(0).to(device),
#             'route_lanes': torch.from_numpy(data['route_lanes']).unsqueeze(0).to(device),
#         }
#         planned = torch.from_numpy(data['trajs']).unsqueeze(0).to(device)  # [1,K,T,6]

#         with torch.no_grad():
#             enc_out = encoder(inputs)
#             traj_pred, pi, scores = decoder(enc_out, planned,
#                                             inputs['neighbor_agents_past'],
#                                             planned.shape[2])
#         # scores: [1, K, 12]
#         sc = scores.squeeze(0).cpu().numpy()  # [K,12]

#         # ---- 拆分 12 维 ----
#         no_col = sc[:, 0:3]   # logits
#         dri    = sc[:, 3:5]
#         direc  = sc[:, 5:8]
#         ttc    = sc[:, 8:10]
#         speed  = sc[:, 10]    # sigmoid already applied in ScoreDecoder?
#         prog   = sc[:, 11]    # sigmoid
#         comf   = sc[:, 12-1:12]  # last dim as [K,1]

#         # ---- 计算 final_score（复用 calc_metrics 逻辑） ----
#         # 1) 分类转分数
#         import torch.nn.functional as F
#         nc_prob  = F.softmax(torch.tensor(no_col), dim=-1).numpy()
#         dc_prob  = F.softmax(torch.tensor(dri), dim=-1).numpy()
#         dir_prob = F.softmax(torch.tensor(direc), dim=-1).numpy()
#         ttc_prob = F.softmax(torch.tensor(ttc), dim=-1).numpy()
#         comf_prob= F.softmax(torch.tensor(comf), dim=-1).numpy()

#         # 2) argmax->score 映射
#         def map_score(prob, mapping):
#             idx = prob.argmax(axis=-1)
#             return np.array(mapping)[idx]
#             #return mapping[idx]

#         nc_val  = map_score(nc_prob,  [0.0,0.5,1.0])
#         dr_val  = map_score(dc_prob,  [0.0,1.0])
#         dir_val = map_score(dir_prob, [0.0,0.5,1.0])
#         ttc_val = map_score(ttc_prob, [0.0,1.0])
#         com_val = map_score(comf_prob,[0.0,1.0])

#         # 3) speed/prog 直接用 sigmoid 后值
#         spd = speed
#         prg = prog

#         # 4) multi factors
#         cmb_speed = np.where(spd<0.5, 0.5, 1.0)
#         cmb_comf  = np.where(com_val==0, 0.5, 1.0)

#         # 5) final_score 公式
#         final = (nc_val * dr_val * dir_val * cmb_comf * cmb_speed *
#                  (5*prg + 5*ttc_val + 2*spd + 2*com_val) / 14)

#         # ---- append ----
#         accum['final_score'].append(final)
#         accum['no_collision'].append(no_col)
#         accum['drivable_area'].append(dri)
#         accum['driving_direction'].append(direc)
#         accum['ttc'].append(ttc)
#         accum['speed_limit'].append(spd)
#         accum['progress'].append(prg)
#         accum['is_comfortable'].append(comf.squeeze(-1))

#     # 合并所有样本
#     for k,v in accum.items():
#         accum[k] = np.concatenate(v, axis=0)
#     return accum
def infer_scores_on_folder(folder, encoder, decoder, device):
    
    NC_DIM, DRV_DIM, DIR_DIM, TTC_DIM, COM_DIM = 3, 2, 3, 2, 2
    accum = {
        'final_score': [], 'no_collision': [], 'drivable_area': [],
        'driving_direction': [], 'ttc': [], 'speed_limit': [],
        'progress': [], 'is_comfortable': []
    }

    npz_files = sorted(glob.glob(os.path.join(folder, '*.npz')))#[:20]
    for path in tqdm(npz_files, desc=f"Inference ({os.path.basename(folder)})"):
        data = np.load(path, allow_pickle=True)
        inputs = {
            'ego_agent_past':   torch.from_numpy(data['ego_agent_past']).unsqueeze(0).to(device),
            'neighbor_agents_past': torch.from_numpy(data['neighbor_agents_past']).unsqueeze(0).to(device),
            'map_lanes':        torch.from_numpy(data['map_lanes']).unsqueeze(0).to(device),
            'map_crosswalks':   torch.from_numpy(data['map_crosswalks']).unsqueeze(0).to(device),
            'route_lanes':      torch.from_numpy(data['route_lanes']).unsqueeze(0).to(device),
        }
        planned_trajs = torch.from_numpy(data['trajs']).unsqueeze(0).to(device)

        with torch.no_grad():
            enc_out = encoder(inputs)
            _, _, scores = decoder(enc_out, planned_trajs,
                                   inputs['neighbor_agents_past'],
                                   planned_trajs.shape[2])
        # scores: [1, K, 14]
        scores = scores.squeeze(0).cpu()  # -> [K, 14]

        # 1) 拆分各 head 输出
        nc_logits, drv_logits, dir_logits, ttc_logits, speed_logits, prog_logits, comf_logits = torch.split(
            scores,
            [NC_DIM, DRV_DIM, DIR_DIM, TTC_DIM, 1, 1, COM_DIM],
            dim=-1
        )
        # nc_logits: [K,3], drv_logits: [K,2], dir_logits:[K,3], ttc_logits:[K,2], speed_logits:[K,1], prog_logits:[K,1], comf_logits:[K,2]

        # 2) 分类分支 softmax->argmax->映射
        nc_idx   = nc_logits.softmax(dim=-1).argmax(dim=-1)    # [K]
        drv_idx  = drv_logits.softmax(dim=-1).argmax(dim=-1)   # [K]
        dir_idx  = dir_logits.softmax(dim=-1).argmax(dim=-1)   # [K]
        ttc_idx  = ttc_logits.softmax(dim=-1).argmax(dim=-1)   # [K]
        comf_idx = comf_logits.softmax(dim=-1).argmax(dim=-1)  # [K]

        # 3) 构造映射 tensor
        nc_score   = torch.tensor([0.0, 0.5, 1.0], device=nc_idx.device)[nc_idx]   # [K]
        drv_score  = torch.tensor([0.0, 1.0],   device=drv_idx.device)[drv_idx]  # [K]
        dir_score  = torch.tensor([0.0, 0.5, 1.0], device=dir_idx.device)[dir_idx]  # [K]
        ttc_score  = torch.tensor([0.0, 1.0],   device=ttc_idx.device)[ttc_idx]   # [K]
        comf_score = torch.tensor([0.0, 1.0],   device=comf_idx.device)[comf_idx] # [K]

        # 4) 回归分支直接 sigmoid（模型内部已 sigmoid）并 squeeze
        speed_score    = speed_logits.squeeze(-1)   # [K]
        progress_score = prog_logits.squeeze(-1)    # [K]

        # 5) 构造 multi factor
        comfort_multi = torch.ones_like(comf_score)
        speed_multi   = torch.ones_like(speed_score)
        comfort_multi[comf_score == 0]  = 0.5
        speed_multi[speed_score < 0.5]  = 0.5

        # 6) 计算 final_score（复用 calc_metrics 里的公式）
        final_score = (
            nc_score * drv_score * dir_score * comfort_multi * speed_multi *
            (5*progress_score + 5*ttc_score + 2*speed_score + 2*comf_score) / 14
        )

        # 7) 存入 accum（转 numpy）
        accum['final_score'].append(final_score.cpu().numpy())
        accum['no_collision'].append(nc_score.cpu().numpy())
        accum['drivable_area'].append(drv_score.cpu().numpy())
        accum['driving_direction'].append(dir_score.cpu().numpy())
        accum['ttc'].append(ttc_score.cpu().numpy())
        accum['speed_limit'].append(speed_score.cpu().numpy())
        accum['progress'].append(progress_score.cpu().numpy())
        accum['is_comfortable'].append(comf_score.cpu().numpy())

    # 拼接所有样本
    for k in accum:
        accum[k] = np.concatenate(accum[k], axis=0) if accum[k] else np.zeros((0,), dtype=np.float32)
    return accum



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


if __name__ == "__main__":
    # 路径配置
    model_path = "/home/jua3sgh/bosch_planning/training_log/DTPP_training_score6/model_epoch_30_valADE_4.4869.pth"
    train_dir   = "/home/ecn2sgh/nuplan/processed_data/train"
    valid_dir   = "/home/ecn2sgh/nuplan/processed_data/valid"
    save_dir    = "/home/jua3sgh/bosch_planning/data_distribute/predict"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, decoder = load_model(model_path, device)

    # print(">> Inference on TRAIN set ...")
    train_scores_pred = infer_scores_on_folder(train_dir, encoder, decoder, device)
    # save_stats_and_plots(train_scores_pred, "Train", save_dir)

    # print(">> Inference on VALID set ...")
    valid_scores_pred = infer_scores_on_folder(valid_dir, encoder, decoder, device)
    # save_stats_and_plots(valid_scores_pred, "Valid", save_dir)

    compare_dir = "/home/jua3sgh/bosch_planning/data_distribute/compare"
    print("Extracting scores from VALID set...")
    valid_scores_gt = extract_score_fields(valid_dir)
    

    print("Extracting scores from TRAIN set...")
    train_scores_gt = extract_score_fields(train_dir)
    print(">> Plotting Train comparison histograms ...")

    plot_comparison_hist(train_scores_gt, train_scores_pred, "Train", compare_dir)

    print(">> Plotting Valid comparison histograms ...")
    plot_comparison_hist(valid_scores_gt, valid_scores_pred, "Valid", compare_dir)
