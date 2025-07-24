import os
import csv
import glob
import torch
import argparse
import numpy as np
from torch import nn, optim
from tqdm import tqdm
from scenario_tree_prediction_hydra import Encoder, Decoder
from torch.utils.data import DataLoader
from train_utils_hydra import *
import torch.distributed as dist
import torch.multiprocessing as mp
import os



def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

# 0721
def train_epoch(data_loader, encoder, decoder, optimizer,device):
    epoch_loss = []
    epoch_metrics = []
    encoder.train()
    decoder.train()

    with tqdm(data_loader, desc="Training", unit="batch") as data_epoch:
        for batch in data_epoch:
            # prepare data for predictor
            #然后将函数体中所有 args.device 替换为 device。
            inputs = {
                'ego_agent_past': batch[0].to(device),
                'neighbor_agents_past': batch[1].to(device),
                'map_lanes': batch[2].to(device),
                'map_crosswalks': batch[3].to(device),
                'route_lanes': batch[4].to(device)
            }

            ego_gt_future = batch[5].to(device)
            neighbors_gt_future = batch[6].to(device)
            neighbors_future_valid = torch.ne(neighbors_gt_future[..., :3], 0)

            # encode
            optimizer.zero_grad()
            encoder_outputs = encoder(inputs)

            # second stage prediction
            # second stage prediction
            planned_trajs = batch[7].to(device)
            scores_gt = batch[8].to(device)

            planning_trajectory, pi, scores = \
                decoder(encoder_outputs, planned_trajs, inputs['neighbor_agents_past'], 80)
            loss = calc_loss(planned_trajs, planning_trajectory, pi, scores, \
                              ego_gt_future, scores_gt)

            # loss backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)
            optimizer.step()

            # compute metrics
            metrics = calc_metrics(planned_trajs, scores, ego_gt_future, scores_gt)
            epoch_metrics.append(metrics)
            epoch_loss.append(loss.item())
            data_epoch.set_postfix(loss='{:.4f}'.format(np.mean(epoch_loss)))

    # show metrics
    epoch_metrics = np.array(epoch_metrics)
    planningADE, planningFDE = np.mean(epoch_metrics[:, 0]), np.mean(epoch_metrics[:, 1])
    plannerADE_score, plannerFDE_score = np.mean(epoch_metrics[:, 2]), np.mean(epoch_metrics[:, 3])
    scoreADE = np.mean(epoch_metrics[:, 4])
    epoch_metrics = [planningADE, planningFDE, plannerADE_score, plannerFDE_score, scoreADE]    
    logging.info(f"plannerADE: {planningADE:.4f}, plannerFDE: {planningFDE:.4f}, " +
                 f"plannerADE_score: {plannerADE_score:.4f}, plannerFDE_score: {plannerFDE_score:.4f}, ScoreADE: {scoreADE:.4f}\n")

    return np.mean(epoch_loss), epoch_metrics


def valid_epoch(data_loader, encoder, decoder,device):
    epoch_loss = []
    epoch_metrics = []
    encoder.eval()
    decoder.eval()

    with tqdm(data_loader, desc="Validation", unit="batch") as data_epoch:
        for batch in data_epoch:
            # prepare data for predictor
            inputs = {
                'ego_agent_past': batch[0].to(device),
                'neighbor_agents_past': batch[1].to(device),
                'map_lanes': batch[2].to(device),
                'map_crosswalks': batch[3].to(device),
                'route_lanes': batch[4].to(device)
            }

            ego_gt_future = batch[5].to(device)
            neighbors_gt_future = batch[6].to(device)
            neighbors_future_valid = torch.ne(neighbors_gt_future[..., :3], 0)

            # predict
            with torch.no_grad():
                encoder_outputs = encoder(inputs)

                # second stage prediction
                planned_trajs = batch[7].to(device)
                scores_gt = batch[8].to(device)

                planning_trajectory, pi, scores = \
                    decoder(encoder_outputs, planned_trajs, inputs['neighbor_agents_past'], 80)
                loss = calc_loss(planned_trajs, planning_trajectory, pi, scores, \
                                ego_gt_future, scores_gt)
 
            # compute metrics
            metrics = calc_metrics(planned_trajs, scores, ego_gt_future, scores_gt)
            epoch_metrics.append(metrics)
            epoch_loss.append(loss.item())
            data_epoch.set_postfix(loss='{:.4f}'.format(np.mean(epoch_loss)))

    # show metrics
    epoch_metrics = np.array(epoch_metrics)
    planningADE, planningFDE = np.mean(epoch_metrics[:, 0]), np.mean(epoch_metrics[:, 1])
    plannerADE_score, plannerFDE_score = np.mean(epoch_metrics[:, 2]), np.mean(epoch_metrics[:, 3])
    scoreADE = np.mean(epoch_metrics[:, 4])
    epoch_metrics = [planningADE, planningFDE, plannerADE_score, plannerFDE_score, scoreADE]    
    logging.info(f"plannerADE: {planningADE:.4f}, plannerFDE: {planningFDE:.4f}, " +
                 f"plannerADE_score: {plannerADE_score:.4f}, plannerFDE_score: {plannerFDE_score:.4f}, ScoreADE: {scoreADE:.4f}\n")

    return np.mean(epoch_loss), epoch_metrics


def model_training(rank, world_size, args):
    # Logging
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    
    args.device = device  # 可选：给旧代码留兼容性
    
    log_path = f"./training_log/{args.name}/"
    if rank ==0:
        os.makedirs(log_path, exist_ok=True)
        initLogging(log_file=log_path+'train.log')

    logging.info("------------- {} -------------".format(args.name))
    logging.info("Batch size: {}".format(args.batch_size))
    logging.info("Learning rate: {}".format(args.learning_rate))
    logging.info("Use device: {}".format(args.device))

    # set seed
    set_seed(args.seed)

    # set up model
    encoder = Encoder().to(device)
    logging.info("Encoder Params: {}".format(sum(p.numel() for p in encoder.parameters())))
    decoder = Decoder(neighbors=args.num_neighbors, max_branch=args.num_candidates, \
                      variable_cost=args.variable_weights).to(device)
    logging.info("Decoder Params: {}".format(sum(p.numel() for p in decoder.parameters())))

    # ✅ 这里封装为分布式模型
    # encoder = torch.nn.parallel.DistributedDataParallel(encoder, device_ids=[rank])
    # decoder = torch.nn.parallel.DistributedDataParallel(decoder, device_ids=[rank])
    encoder = torch.nn.parallel.DistributedDataParallel(
    encoder, device_ids=[rank], find_unused_parameters=True)

    decoder = torch.nn.parallel.DistributedDataParallel(
    decoder, device_ids=[rank], find_unused_parameters=True)

    # set up optimizer
    optimizer = optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # training parameters
    train_epochs = args.train_epochs
    batch_size = args.batch_size
    
    # set up data loaders
    train_set = DrivingData(glob.glob(os.path.join(args.train_set, '*.npz')), args.num_neighbors, args.num_candidates)
    valid_set = DrivingData(glob.glob(os.path.join(args.valid_set, '*.npz')), args.num_neighbors, args.num_candidates)
    # train_loader = DataLoader(train_set, batch_size=batch_size, num_workers=os.cpu_count())
    # valid_loader = DataLoader(valid_set, batch_size=batch_size, num_workers=os.cpu_count())

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    valid_sampler = torch.utils.data.distributed.DistributedSampler(valid_set, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=train_sampler, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_set, batch_size=batch_size, sampler=valid_sampler, num_workers=4, pin_memory=True)
    if rank == 0:
            logging.info("Dataset Prepared: {} train, {} val".format(len(train_set), len(valid_set)))
    #logging.info("Dataset Prepared: {} train data, {} validation data\n".format(len(train_set), len(valid_set)))
    
    # begin training
    for epoch in range(train_epochs):
        train_sampler.set_epoch(epoch)
        valid_sampler.set_epoch(epoch)

        if rank == 0:
            logging.info(f"Epoch {epoch+1}/{args.train_epochs}")
        #logging.info(f"Epoch {epoch+1}/{train_epochs}")
        train_loss, train_metrics = train_epoch(train_loader, encoder, decoder, optimizer,device)
        val_loss, val_metrics = valid_epoch(valid_loader, encoder, decoder,device)

        scheduler.step()

        if rank == 0:
        
            log = {'epoch': epoch+1, 'loss': train_loss, 'lr': optimizer.param_groups[0]['lr'], 'val-loss': val_loss, 
                        'train-planningADE': train_metrics[0], 'train-planningFDE': train_metrics[1], 
                        'train-plannerADE_score': train_metrics[2], 'train-plannerFDE_score': train_metrics[3], 'train-scoreADE': train_metrics[4], 
                        'val-planningADE': val_metrics[0], 'val-planningFDE': val_metrics[1], 
                        'val-plannerADE_score': val_metrics[2], 'val-plannerFDE_score': val_metrics[3], 'val-scoreADE': val_metrics[4]}
            log_file = f'./training_log/{args.name}/train_log.csv'
            if epoch == 0:
                with open(log_file, 'w') as f:
                    writer = csv.writer(f)
                    writer.writerow(log.keys())
                    writer.writerow(log.values())
            else:
                with open(log_file, 'a') as f:
                    writer = csv.writer(f)
                    writer.writerow(log.values())

            torch.save({'encoder': encoder.state_dict(), 'decoder': decoder.state_dict()},
                       f'training_log/{args.name}/model_epoch_{epoch+1}_valADE_{val_metrics[0]:.4f}.pth')
            logging.info(f"Model saved at epoch {epoch+1}")
        # # save to training log
        # log = {'epoch': epoch+1, 'loss': train_loss, 'lr': optimizer.param_groups[0]['lr'], 'val-loss': val_loss, 
        #        'train-planningADE': train_metrics[0], 'train-planningFDE': train_metrics[1], 
        #        'train-plannerADE_score': train_metrics[2], 'train-plannerFDE_score': train_metrics[3], 'train-scoreADE': train_metrics[4], 
        #        'val-planningADE': val_metrics[0], 'val-planningFDE': val_metrics[1], 
        #        'val-plannerADE_score': val_metrics[2], 'val-plannerFDE_score': val_metrics[3], 'val-scoreADE': val_metrics[4]}

        # if epoch == 0:
        #     with open(f'./training_log/{args.name}/train_log.csv', 'w') as csv_file: 
        #         writer = csv.writer(csv_file) 
        #         writer.writerow(log.keys())
        #         writer.writerow(log.values())
        # else:
        #     with open(f'./training_log/{args.name}/train_log.csv', 'a') as csv_file: 
        #         writer = csv.writer(csv_file)
        #         writer.writerow(log.values())

        # # reduce learning rate
        # scheduler.step()

        # # save model at the end of epoch
        # model = {'encoder': encoder.state_dict(), 'decoder': decoder.state_dict()}
        # torch.save(model, f'training_log/{args.name}/model_epoch_{epoch+1}_valADE_{val_metrics[0]:.4f}.pth')
        # logging.info(f"Model saved in training_log/{args.name}\n")
    cleanup()



if __name__ == "__main__":
    # Arguments
    os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
    parser = argparse.ArgumentParser(description='Training')
    parser.add_argument('--name', type=str, help='log name', default="DTPP_training_score3")
    parser.add_argument('--seed', type=int, help='fix random seed', default=3407)
    parser.add_argument('--train_set', type=str, help='path to training data')
    parser.add_argument('--valid_set', type=str, help='path to validation data')
    parser.add_argument('--num_neighbors', type=int, help='number of neighbor agents to predict', default=10)
    parser.add_argument('--num_candidates', type=int, help='number of max candidate trajectories', default=30)
    parser.add_argument('--variable_weights', type=bool, help='use variable cost weights', default=False)
    parser.add_argument('--train_epochs', type=int, help='epochs of training', default=30)
    parser.add_argument('--batch_size', type=int, help='batch size', default=32)
    parser.add_argument('--learning_rate', type=float, help='learning rate', default=4e-4)
    parser.add_argument('--device', type=str, help='run on which device', default='cuda')
    # args = parser.parse_args()
    args = parser.parse_args(['--train_set', '/home/ecn2sgh/nuplan/processed_data/train', '--valid_set', '/home/ecn2sgh/nuplan/processed_data/valid'])


    world_size = torch.cuda.device_count()
    mp.spawn(model_training, args=(world_size, args), nprocs=world_size, join=True)

    # # Run model training
    # model_training(args)