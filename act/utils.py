import numpy as np
import torch
import os
import h5py
from torch.utils.data import TensorDataset, DataLoader
import random
import torchvision.transforms as T
import IPython

e = IPython.embed
import cv2

class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats, arm_delay_time,
                 use_depth_image, use_robot_base,
                 is_train=False, enable_image_aug=False,
                 aug_brightness=0.2, aug_contrast=0.2, aug_saturation=0.2, aug_hue=0.02, aug_color_p=0.8,
                 aug_erasing_p=0.25, aug_erasing_scale=(0.02, 0.08),
                 obs_horizon=1):
        """
        episode_ids : list of (dataset_dir, local_episode_id) tuples,
                      or list of int (legacy single-dir mode).
        dataset_dir : base directory (used only in legacy single-dir mode).
        obs_horizon : 연속 관측 프레임 수.
            1 (기본값) → 기존 동작 그대로 (단일 프레임)
            N > 1      → [start_ts-N+1, ..., start_ts] N개 프레임을 시간축으로 쌓아 반환.
                         image shape: [N_cam, N, C, H, W]
                         qpos  shape: [N, state_dim]
                         LeRobot Diffusion Policy 등에서 사용.
        """
        super(EpisodicDataset).__init__()

        if episode_ids and isinstance(episode_ids[0], (list, tuple)):
            self.episode_ids = episode_ids
        else:
            self.episode_ids = [(dataset_dir, eid) for eid in episode_ids]
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.is_sim = None
        self.use_depth_image = use_depth_image
        self.arm_delay_time = arm_delay_time
        self.use_robot_base = use_robot_base
        self.obs_horizon = obs_horizon

        # ---- aug flags FIRST ----
        self.is_train = is_train
        self.enable_image_aug = enable_image_aug

        if self.is_train and self.enable_image_aug:
            self.color_jitter = T.ColorJitter(
                brightness=aug_brightness,
                contrast=aug_contrast,
                saturation=aug_saturation,
                hue=aug_hue
            )
            self.color_p = aug_color_p
            self.random_erasing = T.RandomErasing(
                p=aug_erasing_p, scale=aug_erasing_scale, ratio=(0.3, 3.3), value="random"
            )
        else:
            self.color_jitter = None
            self.random_erasing = None
            self.color_p = 0.0

    def __len__(self):
        return len(self.episode_ids)

    def __getitem__(self, index):
        dir_path, episode_id = self.episode_ids[index]
        dataset_path = os.path.join(dir_path, f'episode_{episode_id}.hdf5')

        with h5py.File(dataset_path, 'r') as root:
            is_sim = root.attrs['sim']
            is_compress = root.attrs['compress']
            original_action_shape = root['/action'].shape
            max_action_len = original_action_shape[0]  # max_episode
            if self.use_robot_base:
                original_action_shape = (original_action_shape[0], original_action_shape[1] + 2)

            start_ts = np.random.choice(max_action_len)  # 随机抽取一个索引
            actions = root['/observations/qpos'][1:]
            actions = np.append(actions, actions[-1][np.newaxis, :], axis=0)

            # ── obs_horizon 연속 프레임 인덱스 계산 ──
            # [start_ts - obs_horizon + 1, ..., start_ts] 범위,
            # 에피소드 앞쪽이면 첫 프레임(0)으로 패딩
            obs_indices = [max(0, start_ts - self.obs_horizon + 1 + i)
                           for i in range(self.obs_horizon)]  # 길이 obs_horizon

            image_dict = dict()       # cam → [obs_horizon, H, W, C]
            image_depth_dict = dict()

            for cam_name in self.camera_names:
                frames = []
                for ts in obs_indices:
                    if is_compress:
                        decoded = root[f'/observations/images/{cam_name}'][ts]
                        frames.append(cv2.imdecode(decoded, 1))
                    else:
                        frames.append(root[f'/observations/images/{cam_name}'][ts])
                image_dict[cam_name] = frames  # list of H×W×C arrays

                if self.use_depth_image:
                    depth_frames = [root[f'/observations/images_depth/{cam_name}'][ts]
                                    for ts in obs_indices]
                    image_depth_dict[cam_name] = depth_frames

            qpos_seq = []
            for ts in obs_indices:
                q = root['/observations/qpos'][ts].astype(np.float32)
                if self.use_robot_base:
                    q = np.concatenate((q, root['/base_action'][ts].astype(np.float32)), axis=0)
                qpos_seq.append(q)

            qpos = np.stack(qpos_seq, axis=0)   # [obs_horizon, state_dim]

            if self.obs_horizon == 1:
                qpos = qpos[0]

            start_action = min(start_ts, max_action_len - 1)
            idx = max(0, start_action - self.arm_delay_time)
            action = actions[idx:]
            if self.use_robot_base:
                action = np.concatenate((action, root['/base_action'][idx:]), axis=1)
            action_len = max_action_len - idx

        padded_action = np.zeros(original_action_shape, dtype=np.float32)
        padded_action[:action_len] = action
        action_is_pad = np.zeros(max_action_len)
        action_is_pad[action_len:] = 1

        # ── 이미지 텐서 구성 ──
        all_cam_images = []
        for cam_name in self.camera_names:
            # frames: list of obs_horizon H×W×C arrays → [obs_horizon, C, H, W]
            stacked = np.stack(image_dict[cam_name], axis=0)          # [N_obs, H, W, C]
            stacked = torch.from_numpy(stacked).float()
            stacked = torch.einsum('n h w c -> n c h w', stacked)     # [N_obs, C, H, W]
            stacked = stacked / 255.0
            all_cam_images.append(stacked)

        # all_cam_images: [N_cam, N_obs, C, H, W]
        image_data = torch.stack(all_cam_images, dim=0)

        # obs_horizon == 1이면 시간 축 squeeze → 기존 [N_cam, C, H, W] 형태 유지
        if self.obs_horizon == 1:
            image_data = image_data.squeeze(1)   # [N_cam, C, H, W]

        # ---- image augmentation (train only) ----
        if self.is_train and self.enable_image_aug and self.color_jitter is not None:
            if self.obs_horizon == 1:
                for k in range(image_data.shape[0]):
                    if np.random.random() < self.color_p:
                        image_data[k] = self.color_jitter(image_data[k]).clamp(0.0, 1.0)
                for k in range(image_data.shape[0]):
                    image_data[k] = self.random_erasing(image_data[k]).clamp(0.0, 1.0)
            else:
                # obs_horizon > 1: 카메라 × 시간 축 순회
                for k in range(image_data.shape[0]):
                    for t in range(image_data.shape[1]):
                        if np.random.random() < self.color_p:
                            image_data[k, t] = self.color_jitter(image_data[k, t]).clamp(0.0, 1.0)
                    for t in range(image_data.shape[1]):
                        image_data[k, t] = self.random_erasing(image_data[k, t]).clamp(0.0, 1.0)

        # depth
        image_depth_data = torch.zeros(1, dtype=torch.float32)
        if self.use_depth_image:
            all_depth = []
            for cam_name in self.camera_names:
                stacked = np.stack(image_depth_dict[cam_name], axis=0)
                all_depth.append(torch.from_numpy(stacked).float())
            image_depth_data = torch.stack(all_depth, dim=0) / 255.0
            if self.obs_horizon == 1:
                image_depth_data = image_depth_data.squeeze(1)

        qpos_data = torch.from_numpy(qpos).float()
        qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        action_data = torch.from_numpy(padded_action).float()
        action_is_pad = torch.from_numpy(action_is_pad).bool()
        action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]

        return image_data, image_depth_data, qpos_data, action_data, action_is_pad


def get_norm_stats(dataset_dir, num_episodes, use_robot_base):
    """
    dataset_dir : str or list of str
    num_episodes : int or list of int (per directory)
    """
    if isinstance(dataset_dir, str):
        dataset_dir = [dataset_dir]
    if isinstance(num_episodes, int):
        num_episodes = [num_episodes]

    all_qpos_data = []
    all_action_data = []

    for d, n in zip(dataset_dir, num_episodes):
        for episode_idx in range(n):
            dataset_path = os.path.join(d, f'episode_{episode_idx}.hdf5')
            with h5py.File(dataset_path, 'r') as root:
                qpos = root['/observations/qpos'][()]
                action = root['/action'][()]
                if use_robot_base:
                    qpos = np.concatenate((qpos, root['/base_action'][()]), axis=1)
                    action = np.concatenate((action, root['/base_action'][()]), axis=1)
            all_qpos_data.append(torch.from_numpy(qpos))
            all_action_data.append(torch.from_numpy(action))

    all_qpos_data = torch.stack(all_qpos_data)
    all_action_data = torch.stack(all_action_data)

    # normalize action data
    action_mean = all_action_data.mean(dim=[0, 1], keepdim=True)
    action_std = all_action_data.std(dim=[0, 1], keepdim=True)
    action_std = torch.clip(action_std, 1e-2, np.inf)  # clipping

    # normalize qpos data
    qpos_mean = all_qpos_data.mean(dim=[0, 1], keepdim=True)
    qpos_std = all_qpos_data.std(dim=[0, 1], keepdim=True)
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf)  # clipping

    stats = {"action_mean": action_mean.numpy().squeeze(), "action_std": action_std.numpy().squeeze(),
             "qpos_mean": qpos_mean.numpy().squeeze(), "qpos_std": qpos_std.numpy().squeeze(),
             "example_qpos": qpos}

    return stats


def load_data(dataset_dir, num_episodes, arm_delay_time, use_depth_image,
              use_robot_base, camera_names, batch_size_train, batch_size_val,
              image_aug=False,
              aug_brightness=0.2, aug_contrast=0.2, aug_saturation=0.2, aug_hue=0.02, aug_color_p=0.8,
              aug_erasing_p=0.25, aug_erasing_scale=(0.02, 0.08),
              obs_horizon=1):
    """
    dataset_dir : str or list of str
    num_episodes : int or list of int (per directory)
    """
    if isinstance(dataset_dir, str):
        dataset_dir = [dataset_dir]
    if isinstance(num_episodes, int):
        num_episodes = [num_episodes]

    # (dir, local_id) 튜플 리스트 구성
    all_episodes = []
    for d, n in zip(dataset_dir, num_episodes):
        for eid in range(n):
            all_episodes.append((d, eid))

    total = len(all_episodes)
    print(f'\nData from: {dataset_dir}  total episodes: {total}\n')

    # obtain train test split
    train_ratio = 0.8
    shuffled_indices = np.random.permutation(total)

    split = int(train_ratio * total)
    train_episodes = [all_episodes[i] for i in shuffled_indices[:split]]
    val_episodes = [all_episodes[i] for i in shuffled_indices[split:]]

    # obtain normalization stats for qpos and action
    norm_stats = get_norm_stats(dataset_dir, num_episodes, use_robot_base)

    train_dataset = EpisodicDataset(
        train_episodes, dataset_dir[0], camera_names, norm_stats, arm_delay_time,
        use_depth_image, use_robot_base,
        is_train=True, enable_image_aug=image_aug,
        aug_brightness=aug_brightness, aug_contrast=aug_contrast, aug_saturation=aug_saturation, aug_hue=aug_hue,
        aug_color_p=aug_color_p,
        aug_erasing_p=aug_erasing_p, aug_erasing_scale=aug_erasing_scale,
        obs_horizon=obs_horizon,
    )

    val_dataset = EpisodicDataset(
        val_episodes, dataset_dir[0], camera_names, norm_stats, arm_delay_time,
        use_depth_image, use_robot_base,
        is_train=False, enable_image_aug=False,
        obs_horizon=obs_horizon,
    )

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=True,
                                  num_workers=1, prefetch_factor=1)

    val_dataloader = DataLoader(val_dataset, batch_size=batch_size_val, shuffle=True, pin_memory=True, num_workers=1,
                                prefetch_factor=1)

    return train_dataloader, val_dataloader, norm_stats, train_dataset.is_sim


# env utils
def sample_box_pose():
    x_range = [0.0, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])

    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    cube_quat = np.array([1, 0, 0, 0])
    return np.concatenate([cube_position, cube_quat])


def sample_insertion_pose():
    # Peg
    x_range = [0.1, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    peg_quat = np.array([1, 0, 0, 0])
    peg_pose = np.concatenate([peg_position, peg_quat])

    # Socket
    x_range = [-0.2, -0.1]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    socket_quat = np.array([1, 0, 0, 0])
    socket_pose = np.concatenate([socket_position, socket_quat])

    return peg_pose, socket_pose


# helper functions
def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result


def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
