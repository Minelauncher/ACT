import sys
sys.path.append("./")

import os

# act 디렉토리(현재 파일 위치)의 상위 폴더(aloha-devel)를 PYTHONPATH에 추가
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)   # ~/cobot_magic/aloha-devel
sys.path.append(PROJECT_ROOT)

try:
    import optuna
except ImportError:
    optuna = None
import shutil

import torch
import numpy as np

import pickle
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from copy import deepcopy
from tqdm import tqdm

from utils import load_data 
from utils import compute_dict_mean, set_seed, detach_dict
from policy import ACTPolicy, VQVAEACTPolicy, CNNMLPPolicy, DiffusionPolicy
# ── LeRobot 모델 래퍼 ──────────────────────────────────
try:
    from lerobot_policies import (
        LeRobotDiffusionPolicy,
        LeRobotACTPolicy,
        LeRobotVQBeTPolicy,
    )
    LEROBOT_AVAILABLE = True
except ImportError:
    LEROBOT_AVAILABLE = False
    print("[train.py] lerobot_policies 없음 - LeRobot 모델 비활성화")

def train(args, trial=None, save_artifacts=True):
    set_seed(1)

    base_dirs = [os.path.expanduser(d.strip()) for d in args.dataset_dir.split(',')]
    task_names = [t.strip() for t in args.task_name.split(',')]
    num_episodes_list = [int(n.strip()) for n in args.num_episodes.split(',')]

    # dataset_dir x task_name 조합으로 최종 경로 리스트 생성
    if len(base_dirs) > 1 and len(task_names) == 1:
        dataset_dirs = [os.path.join(d, task_names[0]) for d in base_dirs]
    elif len(base_dirs) == 1 and len(task_names) > 1:
        dataset_dirs = [os.path.join(base_dirs[0], t) for t in task_names]
    elif len(base_dirs) == len(task_names):
        dataset_dirs = [os.path.join(d, t) for d, t in zip(base_dirs, task_names)]
    else:
        raise ValueError(
            f"dataset_dir({len(base_dirs)})와 task_name({len(task_names)}) 개수가 맞지 않습니다. "
            "1:N, N:1, 또는 N:N 조합만 가능합니다.")

    if len(num_episodes_list) == 1 and len(dataset_dirs) > 1:
        num_episodes_list = num_episodes_list * len(dataset_dirs)

    assert len(dataset_dirs) == len(num_episodes_list), \
        f"최종 경로 개수({len(dataset_dirs)})와 num_episodes 개수({len(num_episodes_list)})가 다릅니다."

    dataset_dir = dataset_dirs
    num_episodes = num_episodes_list
    camera_names = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']

    # fixed parameters
    if args.policy_class == 'ACT':
        policy_config = {
            'lr': args.lr,
            'lr_backbone': args.lr_backbone,
            'backbone': args.backbone,
            'masks': args.masks,
            'weight_decay': args.weight_decay,
            'dilation': args.dilation,
            'position_embedding': args.position_embedding,
            'loss_function': args.loss_function,
            'chunk_size': args.chunk_size,
            'camera_names': camera_names,
            'use_depth_image': args.use_depth_image,
            'use_robot_base': args.use_robot_base,
            'kl_weight': args.kl_weight,
            'hidden_dim': args.hidden_dim,
            'dim_feedforward': args.dim_feedforward,
            'enc_layers': args.enc_layers,
            'dec_layers': args.dec_layers,
            'nheads': args.nheads,
            'dropout': args.dropout,
            'pre_norm': args.pre_norm
        }
    elif args.policy_class == 'VQVAEACT':
        policy_config = {
            "lr": args.lr,
            "lr_backbone": args.lr_backbone,
            "weight_decay": args.weight_decay,
            'masks': args.masks,
            "loss_function": args.loss_function,
            'dilation': args.dilation,
            'position_embedding': args.position_embedding,
            "backbone": args.backbone,
            "hidden_dim": args.hidden_dim,
            "dim_feedforward": args.dim_feedforward,
            "enc_layers": args.enc_layers,
            "dec_layers": args.dec_layers,
            "nheads": args.nheads,
            "dropout": args.dropout,
            "pre_norm": args.pre_norm,
            "camera_names": camera_names,
            "use_depth_image": args.use_depth_image,
            "use_robot_base": args.use_robot_base,
            "chunk_size": args.chunk_size,
            "vq_weight": args.vq_weight,
            "latent_dim": args.latent_dim,
            "num_latent_tokens": args.num_latent_tokens,
            "vq_codebook_size": args.vq_codebook_size,
            "vq_beta": args.vq_beta,
            "posterior_enc_layers": args.posterior_enc_layers,
            "posterior_dec_layers": args.posterior_dec_layers,
            "prior_weight": args.prior_weight,
            "prior_enc_layers": args.prior_enc_layers,
            "prior_dec_layers": args.prior_dec_layers,
            "cond_dropout": args.cond_dropout,
        }
    elif args.policy_class == 'CNNMLP':
        policy_config = {
            'lr': args.lr,
            'lr_backbone': args.lr_backbone,
            'backbone': args.backbone,
            'masks': args.masks,
            'weight_decay': args.weight_decay,
            'dilation': args.dilation,
            'position_embedding': args.position_embedding,
            'loss_function': args.loss_function,
            'chunk_size': 1,
            'camera_names': camera_names,
            'use_depth_image': args.use_depth_image,
            'use_robot_base': args.use_robot_base,
            'hidden_dim': args.hidden_dim
        }
    elif args.policy_class == 'Diffusion':
        policy_config = {
            'lr': args.lr,
            'lr_backbone': args.lr_backbone,
            'backbone': args.backbone,
            'masks': args.masks,
            'weight_decay': args.weight_decay,
            'dilation': args.dilation,
            'position_embedding': args.position_embedding,
            'loss_function': args.loss_function,
            'chunk_size': args.chunk_size,
            'camera_names': camera_names,
            'use_depth_image': args.use_depth_image,
            'use_robot_base': args.use_robot_base,
            'observation_horizon': args.observation_horizon,
            'action_horizon': args.action_horizon,
            'num_inference_timesteps': args.num_inference_timesteps,
            'ema_power': args.ema_power,
            'hidden_dim': args.hidden_dim
        }
    # ── LeRobot 모델들 ────────────────────────────────────
    elif args.policy_class == 'LeRobotDiffusion':
        policy_config = {
            'lr':                  args.lr,
            'lr_backbone':         args.lr_backbone,
            'weight_decay':        args.weight_decay,
            'camera_names':        camera_names,
            'state_dim':           args.state_dim,
            'chunk_size':          args.chunk_size,
            'observation_horizon': args.observation_horizon,
            'use_depth_image':     args.use_depth_image,
            'use_robot_base':      args.use_robot_base,
            'pretrained_path':     getattr(args, 'pretrained_path', ''),
            'image_shape':         (3, 480, 848),
        }
    elif args.policy_class == 'LeRobotACT':
        policy_config = {
            'lr':                  args.lr,
            'lr_backbone':         args.lr_backbone,
            'weight_decay':        args.weight_decay,
            'camera_names':        camera_names,
            'state_dim':           args.state_dim,
            'chunk_size':          args.chunk_size,
            'observation_horizon': getattr(args, 'observation_horizon', 1),
            'kl_weight':           args.kl_weight,
            'hidden_dim':          args.hidden_dim,
            'dim_feedforward':     args.dim_feedforward,
            'enc_layers':          args.enc_layers,
            'dec_layers':          args.dec_layers,
            'nheads':              args.nheads,
            'use_depth_image':     args.use_depth_image,
            'use_robot_base':      args.use_robot_base,
            'pretrained_path':     getattr(args, 'pretrained_path', ''),
        }
    elif args.policy_class == 'LeRobotVQBeT':
        policy_config = {
            'lr':                  args.lr,
            'weight_decay':        args.weight_decay,
            'camera_names':        camera_names,
            'state_dim':           args.state_dim,
            'chunk_size':          args.chunk_size,
            'observation_horizon': args.observation_horizon,
            'use_depth_image':     args.use_depth_image,
            'use_robot_base':      args.use_robot_base,
            'pretrained_path':     getattr(args, 'pretrained_path', ''),
        }
    else:
        raise NotImplementedError

    config = {
        'num_epochs': args.num_epochs,
        'ckpt_dir': args.ckpt_dir,
        'policy_class': args.policy_class,
        'policy_config': policy_config,
        'seed': args.seed,
        'pretrain_ckpt_dir': args.pretrain_ckpt,
        'grad_accum_steps': args.grad_accum_steps,
    }

    train_dataloader, val_dataloader, stats, _ = load_data(
        dataset_dir, num_episodes, args.arm_delay_time,
        args.use_depth_image, args.use_robot_base, camera_names,
        args.batch_size, args.batch_size,
        image_aug=args.image_aug,
        aug_brightness=args.aug_brightness,
        aug_contrast=args.aug_contrast,
        aug_saturation=args.aug_saturation,
        aug_hue=args.aug_hue,
        aug_color_p=args.aug_color_p,
        aug_erasing_p=args.aug_erasing_p,
        aug_erasing_scale=(args.aug_erasing_scale_min, args.aug_erasing_scale_max),
        obs_horizon=args.observation_horizon if args.policy_class in
                    ('LeRobotDiffusion', 'LeRobotACT', 'LeRobotVQBeT') else 1,
    )

    if not os.path.isdir(args.ckpt_dir):
        os.makedirs(args.ckpt_dir)

    if save_artifacts:
        stats_path = os.path.join(args.ckpt_dir, args.ckpt_stats_name)
        with open(stats_path, 'wb') as f:
            pickle.dump(stats, f)

    best_ckpt_info = train_process(
        train_dataloader,
        val_dataloader,
        config,
        stats,
        trial=trial,
        save_artifacts=save_artifacts
    )

    best_epoch, min_val_loss, best_state_dict = best_ckpt_info

    if save_artifacts:
        ckpt_path = os.path.join(args.ckpt_dir, args.ckpt_name)
        torch.save(best_state_dict, ckpt_path)
        print(f'Best ckpt, val loss {min_val_loss:.6f} @ epoch{best_epoch}')

    return float(min_val_loss)


def make_policy(policy_class, policy_config, pretrain_ckpt_dir):
    if policy_class == 'ACT':
        policy = ACTPolicy(policy_config)
        if len(pretrain_ckpt_dir) != 0:
            state_dict = torch.load(pretrain_ckpt_dir)
            
            loading_status = policy.deserialize(state_dict)
            if not loading_status:
                print("ckpt path not exist")
    elif policy_class == 'VQVAEACT':
        policy = VQVAEACTPolicy(policy_config)
        if len(pretrain_ckpt_dir) != 0:
            state_dict = torch.load(pretrain_ckpt_dir)
            loading_status = policy.deserialize(state_dict)
            if not loading_status:
                print("ckpt path not exist")
    elif policy_class == 'CNNMLP':
        policy = CNNMLPPolicy(policy_config)
        if len(pretrain_ckpt_dir) != 0:
            loading_status = policy.deserialize(torch.load(pretrain_ckpt_dir))
            if not loading_status:
                print("ckpt path not exist")
    elif policy_class == 'Diffusion':
        policy = DiffusionPolicy(policy_config)
        if len(pretrain_ckpt_dir) != 0:
            loading_status = policy.deserialize(torch.load(pretrain_ckpt_dir))
            if not loading_status:
                print("ckpt path not exist")
    # ── LeRobot 모델들 ────────────────────────────────────
    elif policy_class == 'LeRobotDiffusion':
        policy = LeRobotDiffusionPolicy(policy_config)
        if len(pretrain_ckpt_dir) != 0:
            policy.deserialize(torch.load(pretrain_ckpt_dir))
    elif policy_class == 'LeRobotACT':
        policy = LeRobotACTPolicy(policy_config)
        if len(pretrain_ckpt_dir) != 0:
            policy.deserialize(torch.load(pretrain_ckpt_dir))
    elif policy_class == 'LeRobotVQBeT':
        policy = LeRobotVQBeTPolicy(policy_config)
        if len(pretrain_ckpt_dir) != 0:
            policy.deserialize(torch.load(pretrain_ckpt_dir))
    else:
        raise NotImplementedError
    return policy


def make_optimizer(policy_class, policy):
    if policy_class == 'ACT':
        optimizer = policy.configure_optimizers()
    elif policy_class == 'VQVAEACT':
        optimizer = policy.configure_optimizers()
    elif policy_class == 'CNNMLP':
        optimizer = policy.configure_optimizers()
    elif policy_class == 'Diffusion':
        optimizer = policy.configure_optimizers()
    # ── LeRobot 모델들 ────────────────────────────────────
    elif policy_class in ('LeRobotDiffusion', 'LeRobotACT', 'LeRobotVQBeT'):
        optimizer = policy.configure_optimizers()
    else:
        raise NotImplementedError
    return optimizer


def forward_pass(policy_config, data, policy):
    image_data, image_depth_data, qpos_data, action_data, action_is_pad = data
    (image_data, qpos_data, action_data, action_is_pad) = (image_data.cuda(), qpos_data.cuda(),
                                                           action_data.cuda(), action_is_pad.cuda())
    if policy_config['use_depth_image']:
        image_depth_data = image_depth_data.cuda()
    else:
        image_depth_data = None
    return policy(image_data, image_depth_data, qpos_data, action_data, action_is_pad)


def get_val_metric_key(policy_class):
    if policy_class in ['ACT', 'VQVAEACT']:
        return 'recon'
    elif policy_class == 'CNNMLP':
        return 'mse'
    elif policy_class == 'Diffusion':
        return 'l2_loss'
    # ── LeRobot 모델들 ────────────────────────────────────
    elif policy_class == 'LeRobotDiffusion':
        return 'l2_loss'
    elif policy_class in ('LeRobotACT', 'LeRobotVQBeT'):
        return 'recon'
    else:
        raise NotImplementedError(f"Unknown policy_class: {policy_class}")
    

def train_process(train_dataloader, val_dataloader, config, stats, trial=None, save_artifacts=True):
    post_process = lambda a: a * stats['qpos_std'] + stats['qpos_mean']
    num_epochs = config['num_epochs']
    ckpt_dir = config['ckpt_dir']
    seed = config['seed']
    policy_class = config['policy_class']
    policy_config = config['policy_config']
    pretrain_ckpt_dir = config['pretrain_ckpt_dir']
    metric_key = get_val_metric_key(policy_class)

    set_seed(seed)

    policy = make_policy(policy_class, policy_config, pretrain_ckpt_dir)
    policy.cuda()
    optimizer = make_optimizer(policy_class, policy)

    train_history = []
    validation_history = []
    min_val_loss = np.inf
    best_ckpt_info = None

    for epoch in tqdm(range(num_epochs)):
        print(f'\nEpoch {epoch}')

        # validation
        with torch.inference_mode():
            policy.eval()
            epoch_dicts = []
            for batch_idx, data in enumerate(val_dataloader):
                forward_dict, result = forward_pass(policy_config, data, policy)
                epoch_dicts.append(forward_dict)

            epoch_summary = compute_dict_mean(epoch_dicts)
            validation_history.append(epoch_summary)

            epoch_val_loss = epoch_summary[metric_key]

            if epoch_val_loss < min_val_loss:
                min_val_loss = epoch_val_loss
                best_ckpt_info = (epoch, min_val_loss, deepcopy(policy.serialize()))

        print(f'Val {metric_key}: {epoch_val_loss:.5f}')
        summary_string = ''
        for k, v in epoch_summary.items():
            summary_string += f'{k}: {v.item():.3f} '
        print(summary_string)

        # Optuna pruning
        if trial is not None:
            trial.report(float(epoch_val_loss.item()), step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        # training
        policy.train()
        accum_steps = int(config.get('grad_accum_steps', 1))
        optimizer.zero_grad(set_to_none=True)

        epoch_train_dicts = []
        last_batch_idx = -1

        for batch_idx, data in enumerate(train_dataloader):
            last_batch_idx = batch_idx
            forward_dict, result = forward_pass(policy_config, data, policy)

            loss = forward_dict['loss']
            (loss / accum_steps).backward()

            if (batch_idx + 1) % accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            detached = detach_dict(forward_dict)
            train_history.append(detached)
            epoch_train_dicts.append(detached)

        if (last_batch_idx + 1) % accum_steps != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        epoch_summary = compute_dict_mean(epoch_train_dicts)
        epoch_train_loss = epoch_summary['loss']
        print(f'Train loss: {epoch_train_loss:.5f}')
        summary_string = ''
        for k, v in epoch_summary.items():
            summary_string += f'{k}: {v.item():.3f} '
        print(summary_string)

        if save_artifacts and epoch % 100 == 0:
            ckpt_path = os.path.join(ckpt_dir, f'policy_epoch_{epoch}_seed_{seed}.ckpt')
            torch.save(policy.serialize(), ckpt_path)
            plot_history(train_history, validation_history, epoch + 1, ckpt_dir, seed)

    if save_artifacts:
        ckpt_path = os.path.join(ckpt_dir, f'policy_last.ckpt')
        torch.save(policy.serialize(), ckpt_path)

    best_epoch, min_val_loss, best_state_dict = best_ckpt_info

    if save_artifacts:
        ckpt_path = os.path.join(ckpt_dir, f'policy_epoch_{best_epoch}_seed_{seed}.ckpt')
        torch.save(best_state_dict, ckpt_path)
        print(f'Training finished:\nSeed {seed}, val loss {min_val_loss:.6f} at epoch {best_epoch}')
        plot_history(train_history, validation_history, num_epochs, ckpt_dir, seed)

    return best_ckpt_info


def plot_history(train_history, validation_history, num_epochs, ckpt_dir, seed):
    # save training curves
    for key in train_history[0]:
        plot_path = os.path.join(ckpt_dir, f'train_val_{key}_seed_{seed}.png')
        plt.figure()
        train_values = [summary[key].item() for summary in train_history]
        val_values = [summary[key].item() for summary in validation_history]
        plt.plot(np.linspace(0, num_epochs-1, len(train_history)), train_values, label='train')
        plt.plot(np.linspace(0, num_epochs-1, len(validation_history)), val_values, label='validation')
        # plt.ylim([-0.1, 1])
        plt.tight_layout()
        plt.legend()
        plt.title(key)
        plt.savefig(plot_path)
        plt.close()
    print(f'Saved plots to {ckpt_dir}')


def run_optuna(args):
    if optuna is None:
        raise ImportError("optuna is not installed. Install it with `pip install optuna` or run without --use_optuna.")
    base_ckpt_dir = args.ckpt_dir
    os.makedirs(base_ckpt_dir, exist_ok=True)

    def objective(trial):
        # 공통 탐색 공간
        args.lr = trial.suggest_float("lr", 1e-5, 3e-4, log=True)
        args.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        args.dropout = trial.suggest_float("dropout", 0.0, 0.2)

        # policy별 탐색 공간
        if args.policy_class == "ACT":
            args.kl_weight = trial.suggest_float("kl_weight", 0.1, 30.0, log=True)
            args.chunk_size = trial.suggest_categorical("chunk_size", [20, 32, 40])
        elif args.policy_class == "VQVAEACT":
            args.vq_weight = trial.suggest_float("vq_weight", 0.1, 4.0, log=True)
            args.vq_beta = trial.suggest_float("vq_beta", 0.05, 1.0, log=True)
            args.prior_weight = trial.suggest_float("prior_weight", 0.01, 1.0, log=True)
            args.cond_dropout = trial.suggest_float("cond_dropout", 0.0, 0.3)
            args.chunk_size = trial.suggest_categorical("chunk_size", [20, 32, 40])
        elif args.policy_class == "Diffusion":
            args.chunk_size = trial.suggest_categorical("chunk_size", [16, 24, 32, 40])
        elif args.policy_class == "CNNMLP":
            pass
        # ── LeRobot 모델들 ────────────────────────────────────
        elif args.policy_class == "LeRobotDiffusion":
            args.chunk_size = trial.suggest_categorical("chunk_size", [16, 24, 32])
            args.observation_horizon = trial.suggest_categorical("observation_horizon", [1, 2, 3])
        elif args.policy_class == "LeRobotACT":
            args.chunk_size = trial.suggest_categorical("chunk_size", [32, 50, 100])
            args.kl_weight = trial.suggest_float("kl_weight", 1.0, 50.0, log=True)
            args.hidden_dim = trial.suggest_categorical("hidden_dim", [256, 512])
            args.dim_feedforward = trial.suggest_categorical("dim_feedforward", [1600, 3200])
        elif args.policy_class == "LeRobotVQBeT":
            args.chunk_size = trial.suggest_categorical("chunk_size", [16, 24, 32])
            args.observation_horizon = trial.suggest_categorical("observation_horizon", [1, 2, 3])
        else:
            raise NotImplementedError

        trial_ckpt_dir = os.path.join(base_ckpt_dir, f"trial_{trial.number}")

        if os.path.isdir(trial_ckpt_dir):
            shutil.rmtree(trial_ckpt_dir)
        os.makedirs(trial_ckpt_dir, exist_ok=True)

        old_ckpt_dir = args.ckpt_dir
        args.ckpt_dir = trial_ckpt_dir

        try:
            val_metric = train(args, trial=trial, save_artifacts=False)
        finally:
            args.ckpt_dir = old_ckpt_dir

        return val_metric

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=max(2, args.optuna_trials // 5),
        n_warmup_steps=args.optuna_prune_warmup_epochs,
    )

    sampler = optuna.samplers.TPESampler(seed=args.seed)

    study = optuna.create_study(
        study_name=args.optuna_study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )

    study.optimize(objective, n_trials=args.optuna_trials)

    print("\n===== Optuna finished =====")
    print("Best trial:", study.best_trial.number)
    print("Best value:", study.best_value)
    print("Best params:")
    for k, v in study.best_trial.params.items():
        print(f"  {k}: {v}")

    # best params 반영 후 최종 1회 재학습
    for k, v in study.best_trial.params.items():
        setattr(args, k, v)

    args.ckpt_dir = os.path.join(base_ckpt_dir, "best_run")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    final_val = train(args, trial=None, save_artifacts=True)
    print(f'Final retrain val metric: {final_val:.6f}')


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', action='store', type=str, help='dataset_dir (comma-separated for multiple)', default='./dataset', required=True)
    parser.add_argument('--ckpt_dir', action='store', type=str, help='ckpt_dir', required=True)
    parser.add_argument('--num_episodes', action='store', type=str, help='num_episodes (comma-separated, one per dataset_dir)', required=True)
   
    parser.add_argument('--pretrain_ckpt', action='store', type=str, help='pretrain_ckpt', default='', required=False)
    # ── LeRobot: HF Hub 모델 ID 또는 로컬 경로 ──────────────
    parser.add_argument('--pretrained_path', action='store', type=str,
                        help='LeRobot pretrained model (HF Hub ID or local path). '
                             'e.g. "lerobot/diffusion_pusht". 비어있으면 scratch 학습.',
                        default='', required=False)
    parser.add_argument('--task_name', action='store', type=str, help='task_name', default='aloha_mobile_dummy', required=False)
    
    parser.add_argument('--ckpt_name', action='store', type=str, help='ckpt_name', default='policy_best.ckpt', required=False)
    parser.add_argument('--ckpt_stats_name', action='store', type=str, help='ckpt_stats_name', default='dataset_stats.pkl', required=False)
    parser.add_argument('--policy_class', action='store', type=str,
                    help='policy_class: CNNMLP, ACT, VQVAEACT, Diffusion, LeRobotDiffusion, LeRobotACT, LeRobotVQBeT',
                    default='ACT', required=False)
    parser.add_argument('--batch_size', action='store', type=int, help='batch_size', default=32, required=False)
    parser.add_argument('--grad_accum_steps', action='store', type=int, help='grad_accum_steps', default=1, required=False)
    parser.add_argument('--seed', action='store', type=int, help='seed', default=0, required=False)
    parser.add_argument('--num_epochs', action='store', type=int, help='num_epochs', default=3000, required=False)

    parser.add_argument('--lr', action='store', type=float, help='lr', default=4e-5, required=False)
    parser.add_argument('--weight_decay', type=float, help='weight_decay', default=1e-4, required=False)
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)", required=False)
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features", required=False)
    parser.add_argument('--masks', action='store_true',
                        help="Train segmentation head if the flag is provided")

    parser.add_argument('--state_dim', action='store', type=int, help='state_dim', default=14, required=False)
    parser.add_argument('--lr_backbone', action='store', type=float, help='lr_backbone', default=4e-5, required=False)
    parser.add_argument('--backbone', action='store', type=str, help='backbone', default='resnet18', required=False)
    parser.add_argument('--loss_function', action='store', type=str, help='loss_function l1 l2 l1+l2', default='l1', required=False)
    parser.add_argument('--enc_layers', action='store', type=int, help='enc_layers', default=4, required=False)
    parser.add_argument('--dec_layers', action='store', type=int, help='dec_layers', default=7, required=False)
    parser.add_argument('--nheads', action='store', type=int, help='nheads', default=8, required=False)
    parser.add_argument('--dropout', default=0.1, type=float, help="Dropout applied in the transformer", required=False)
    parser.add_argument('--pre_norm', action='store_true', required=False)

    # 이미지 증강
    parser.add_argument('--image_aug', action='store_true')

    parser.add_argument('--aug_brightness', type=float, default=0.2)
    parser.add_argument('--aug_contrast', type=float, default=0.2)
    parser.add_argument('--aug_saturation', type=float, default=0.2)
    parser.add_argument('--aug_hue', type=float, default=0.02)
    parser.add_argument('--aug_color_p', type=float, default=0.8)

    parser.add_argument('--aug_erasing_p', type=float, default=0.25)
    parser.add_argument('--aug_erasing_scale_min', type=float, default=0.02)
    parser.add_argument('--aug_erasing_scale_max', type=float, default=0.08)

    # for ACT
    parser.add_argument('--kl_weight', action='store', type=float, help='KL Weight', default=1.0, required=False)
    parser.add_argument('--chunk_size', action='store', type=int, help='chunk_size', default=32, required=False)
    parser.add_argument('--hidden_dim', action='store', type=int, help='hidden_dim', default=512, required=False)
    parser.add_argument('--dim_feedforward', action='store', type=int, help='dim_feedforward', default=3200, required=False)
    parser.add_argument('--temporal_agg',  action='store', type=bool, help='temporal_agg', default=True, required=False)

    # for VQVAEACT (ACT 기반)
    parser.add_argument('--vq_weight', action='store', type=float,
                        help='VQ loss weight (recon + vq_weight * vq_loss)', default=1.0, required=False)

    parser.add_argument('--num_latent_tokens', action='store', type=int,
                        help='Number of discrete latent tokens L (DETR-style latent queries)', default=4, required=False)

    parser.add_argument('--latent_dim', action='store', type=int,
                        help='Latent code dimension D per token (before projecting to hidden_dim)', default=32, required=False)

    parser.add_argument('--vq_codebook_size', action='store', type=int,
                        help='VQ codebook size K', default=512, required=False)

    parser.add_argument('--vq_beta', action='store', type=float,
                        help='VQ commitment beta', default=0.25, required=False)

    parser.add_argument('--cond_dropout', action='store', type=float,
                        help='Condition dropout prob for transformer inputs', default=0.0, required=False)

    # optional: posterior encoder/decoder depth override (없으면 enc_layers/dec_layers 사용)
    parser.add_argument('--posterior_enc_layers', action='store', type=int,
                        help='Posterior encoder layers (default: enc_layers)', default=None, required=False)

    parser.add_argument('--posterior_dec_layers', action='store', type=int,
                        help='Posterior decoder layers (default: dec_layers)', default=None, required=False)
    
    parser.add_argument('--prior_weight', type=float, default=0.1)
    parser.add_argument('--prior_enc_layers', type=int, default=None)
    parser.add_argument('--prior_dec_layers', type=int, default=None)

    # for Diffusion
    parser.add_argument('--observation_horizon', action='store', type=int, help='observation_horizon', default=1, required=False)
    parser.add_argument('--action_horizon', action='store', type=int, help='action_horizon', default=8, required=False)
    parser.add_argument('--num_inference_timesteps', action='store', type=int, help='num_inference_timesteps', default=10, required=False)
    parser.add_argument('--ema_power', action='store', type=int, help='ema_power', default=0.75, required=False)

    parser.add_argument('--use_robot_base', action='store', type=bool, help='use_robot_base', default=False, required=False)

    parser.add_argument('--arm_delay_time', action='store', type=int, help='arm_delay_time', default=0, required=False)

    parser.add_argument('--use_depth_image', action='store', type=bool, help='use_depth_image', default=False, required=False)

    # Optuna
    parser.add_argument('--use_optuna', action='store_true')
    parser.add_argument('--optuna_trials', type=int, default=20)
    parser.add_argument('--optuna_study_name', type=str, default='act_optuna')
    parser.add_argument('--optuna_prune_warmup_epochs', type=int, default=10)

    args = parser.parse_args()
    return args


def main():
    args = get_arguments()

    if args.use_optuna:
        run_optuna(args)
    else:
        train(args)

if __name__ == '__main__':
    main()
# python act/train.py --dataset_dir ~/data --pretrain_ckpt policy_best.ckpt --ckpt_dir ~/train_dir/ --num_episodes 20 --batch_size 10 --num_epochs 2000 
