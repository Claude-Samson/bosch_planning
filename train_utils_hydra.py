import torch
import logging
import random
import numpy as np
from torch.utils.data import Dataset
from torch.nn import functional as F
import torch.nn as nn


def initLogging(log_file: str, level: str = "INFO"):
    logging.basicConfig(filename=log_file, filemode='w',
                        level=getattr(logging, level, None),
                        format='[%(levelname)s %(asctime)s] %(message)s',
                        datefmt='%m-%d %H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler())


def set_seed(CUR_SEED):
    random.seed(CUR_SEED)
    np.random.seed(CUR_SEED)
    torch.manual_seed(CUR_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DrivingData(Dataset):
    def __init__(self, data_list, n_neighbors, n_candidates):
        self.data_list = data_list
        self._n_neighbors = n_neighbors
        self._n_candidates = n_candidates
        self._time_length = 80

    def __len__(self):
        return len(self.data_list)
    
    def process_ego_trajectory(self, ego_trajectory):
        trajectory = np.zeros((self._n_candidates, self._time_length, 6), dtype=np.float32)
        if ego_trajectory.shape[0] > self._n_candidates:
            ego_trajectory = ego_trajectory[:self._n_candidates]
        
        if ego_trajectory.shape[1] < self._time_length:
            trajectory[:ego_trajectory.shape[0], :ego_trajectory.shape[1]] = ego_trajectory
        else:
            trajectory[:ego_trajectory.shape[0]] = ego_trajectory

        return trajectory

    def __getitem__(self, idx):
        data = np.load(self.data_list[idx], allow_pickle=True)
        ego = data['ego_agent_past']
        neighbors = data['neighbor_agents_past']
        route_lanes = data['route_lanes'] 
        map_lanes = data['map_lanes']
        map_crosswalks = data['map_crosswalks']
        ego_future_gt = data['ego_agent_future']
        neighbors_future_gt = data['neighbor_agents_future'][:self._n_neighbors]
        # first_stage = self.process_ego_trajectory(data['first_stage_ego_trajectory'][..., :6])
        planned_trajs = self.process_ego_trajectory(data['trajs'][..., :6])
        scores = data['scores'].item()
        # 1) 按 key 排序（保证顺序可控），也可以按你想要的其它顺序
        keys = ['final_score', 'no_collision', 'drivable_area', 'driving_direction', 'ttc', 'speed_limit', 'progress', 'is_comfortable']

        # 2) 把每个 (30,1) 的 array 拿出来，得到一个 list
        arrays = [scores[k].reshape(-1, 1) for k in keys]
        # 3) 沿着第 1 维（列）拼接
        #    arrays 是 [(30,1), (30,1), ..., ], concat 后变 (30, n)
        scores_gt = np.concatenate(arrays, axis=1)

        return ego, neighbors, map_lanes, map_crosswalks, route_lanes, ego_future_gt, neighbors_future_gt, planned_trajs, scores_gt

NC_DIM, DRV_DIM, DIR_DIM, TTC_DIM, COM_DIM = 3, 2, 3, 2, 2

def calc_loss(ego, ego_regularization, pi, scores, ego_gt, scores_gt):
    mask = torch.ne(ego.sum(-1), 0)

    regularization_loss = F.smooth_l1_loss(ego_regularization, ego[..., :3], reduction='none')
    regularization_loss = regularization_loss * mask[:, :, :, None]
    regularization_loss = regularization_loss.sum() / mask.sum()

    label = torch.zeros(scores.shape[0], dtype=torch.long).to(scores.device)    
    irl_loss = F.cross_entropy(pi, label)

    # score预测值
    non_collision_score, drivable_score, direction_score, TTC_score, speed_score, progress_score, comfortable_score = torch.split(
        scores,
        [NC_DIM, DRV_DIM, DIR_DIM, TTC_DIM, 1, 1, COM_DIM],
        dim=-1
    )                                     # 形状保持 [B,K,*]
    # 真值
    final_score_gt = scores_gt[:, :, 0]

    non_collision_gt   = (scores_gt[..., 1]*2).long()      # [B,K] 取值 0/1/2
    drivable_gt  = scores_gt[..., 2].long()      # [B,K] 取值 0/1
    direction_gt  = (scores_gt[..., 3]*2).long()      # [B,K] 取值 0/1/2
    TTC_gt  = scores_gt[..., 4].long()            # [B,K]   0/1
    speed_gt  = scores_gt[..., 5].float()
    progress_gt  = scores_gt[..., 6].float()
    comfortable_gt = scores_gt[..., 7].long()

    # (a) 三 / 二分类：CrossEntropyLoss  (logits, labels)
    ce = nn.CrossEntropyLoss()

    loss_non_collision  = ce(non_collision_score.view(-1, NC_DIM),  non_collision_gt.view(-1))
    loss_drivable = ce(drivable_score.view(-1, DRV_DIM), drivable_gt.view(-1))
    loss_direction = ce(direction_score.view(-1, DIR_DIM), direction_gt.view(-1))
    loss_TTC = ce(TTC_score.view(-1, TTC_DIM), TTC_gt.view(-1))
    loss_comfortable = ce(comfortable_score.view(-1, COM_DIM), comfortable_gt.view(-1))

    # criterion = nn.BCEWithLogitsLoss()  # 内部做 sigmoid + BCE
    criterion = nn.MSELoss()
    # loss_non_collision = criterion(non_collision_score, non_collision_gt)
    # loss_drivable = criterion(drivable_score, drivable_gt)
    # loss_direction = criterion(direction_score, direction_gt)
    loss_speed = torch.sqrt(criterion(speed_score.squeeze(), speed_gt))
    loss_progress = torch.sqrt(criterion(progress_score.squeeze(), progress_gt))
    score_loss = 5*loss_non_collision + loss_drivable + loss_direction + loss_TTC + loss_speed + 5*loss_progress + loss_comfortable

    # loss = irl_loss + 0.1 * regularization_loss + score_loss
    loss = score_loss
    loss_dict = {
        'non_collision': loss_non_collision.item(),
        'drivable': loss_drivable.item(),
        'direction': loss_direction.item(),
        'TTC': loss_TTC.item(),
        'speed': loss_speed.item(),
        'progress': loss_progress.item(),
        'comfortable': loss_comfortable.item(),
        'total': score_loss.item()
    }
    # print(loss_dict)
    return loss, loss_non_collision, loss_drivable, loss_direction, loss_TTC, loss_speed, loss_progress, loss_comfortable

def calc_metrics(plan_trajectory, scores, ego_future, scores_gt):

    non_collision_score, drivable_score, direction_score, TTC_score, speed_score, progress_score, comfortable_score = torch.split(
    scores,
    [NC_DIM, DRV_DIM, DIR_DIM, TTC_DIM, 1, 1, COM_DIM],
    dim=-1
    )                                     # 形状保持 [B,K,*]
    # logits -> 概率
    nc_prob  = F.softmax(non_collision_score, dim=-1)    # [..., 3]
    dir_prob = F.softmax(direction_score, dim=-1)   # [..., 3]
    drv_prob = F.softmax(drivable_score, dim=-1)   # [..., 2]
    TTC_prob = F.softmax(TTC_score, dim=-1)   # [..., 2]
    speed_score = speed_score.squeeze()
    progress_score = progress_score.squeeze()
    comfortable_prob = F.softmax(comfortable_score, dim=-1)   # [..., 2]
    # 取最大类
    nc_label = nc_prob.argmax(-1)            # 0/1/2
    # 映射回标量
    label_to_score = torch.tensor([0.0, 0.5, 1.0], device=nc_prob.device)
    non_collision_score = label_to_score[nc_label]   # [...,] 仅 0/0.5/1

    drv_label = drv_prob.argmax(-1)            
    # 映射回标量
    label_to_score = torch.tensor([0.0, 1.0], device=nc_prob.device)
    drivable_score = label_to_score[drv_label]   # [...,] 仅 0/1

    dir_label = dir_prob.argmax(-1)         
    # 映射回标量
    label_to_score = torch.tensor([0.0, 0.5, 1.0], device=dir_prob.device)
    direction_score = label_to_score[dir_label]   # [...,] 仅 0/0.5/1

    TTC_label = TTC_prob.argmax(-1)            
    # 映射回标量
    label_to_score = torch.tensor([0.0, 1.0], device=TTC_prob.device)
    TTC_score = label_to_score[TTC_label]   # [...,] 仅 0/1

    com_label = comfortable_prob.argmax(-1)            
    # 映射回标量
    label_to_score = torch.tensor([0.0, 1.0], device=comfortable_prob.device)
    comfortable_score = label_to_score[com_label]   # [...,] 仅 0/1

    comfort_multi_score = torch.ones(scores_gt.shape[0], scores_gt.shape[1]).to('cuda')
    speed_limit_score = torch.ones(scores_gt.shape[0], scores_gt.shape[1]).to('cuda')
    comfort_multi_score[comfortable_score == 0] = 0.5
    speed_limit_score[speed_score < 0.5] = 0.5

    final_score = non_collision_score * drivable_score * direction_score * comfort_multi_score * speed_limit_score * ( 5*progress_score + 5*TTC_score + 2*speed_score + 2*comfortable_score)/14
    best_idx = torch.argmax(final_score, dim=-1)
    # best_score_pre = final_score[torch.arange(plan_trajectory.shape[0]), best_idx]
    plan_trajectory_pre = plan_trajectory[torch.arange(plan_trajectory.shape[0]), best_idx]

    final_score_gt = scores_gt[:, :, 0]
    best_idx_gt = torch.argmax(final_score_gt, dim=-1)
    # best_score = final_score_gt[torch.arange(plan_trajectory.shape[0]), best_idx_gt]
    plan_trajectory_gt = plan_trajectory[torch.arange(plan_trajectory.shape[0]), best_idx_gt]

    plan_distance_score = torch.norm(plan_trajectory_pre[:, :, :2] - plan_trajectory_gt[:, :, :2], dim=-1)
    plan_distance = torch.norm(plan_trajectory_pre[:, :, :2] - ego_future[:, :, :2], dim=-1)
    score_error = torch.abs(final_score - final_score_gt)
    non_collision_gt = scores_gt[..., 1].float()
    non_collision_score_error = torch.abs(non_collision_score - non_collision_gt)


    # planning
    plannerADE = torch.mean(plan_distance)
    plannerFDE = torch.mean(plan_distance[:, -1])
    plannerADE_score = torch.mean(plan_distance_score)
    plannerFDE_score = torch.mean(plan_distance_score[:, -1])
    score_ADE = torch.mean(score_error)
    non_collision_score_ADE = torch.mean(non_collision_score_error)

    return plannerADE.item(), plannerFDE.item(), plannerADE_score.item(), plannerFDE_score.item(), score_ADE.item()
