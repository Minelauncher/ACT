"""
lerobot_policies.py

LeRobot 모델들을 현재 코드베이스 인터페이스에 맞게 래핑하는 파일.

지원 모델:
  - LeRobotDiffusion  : LeRobot Diffusion Policy (DDPM/DDIM + UNet1D or Transformer)
  - LeRobotACT        : LeRobot ACT Policy

외부 인터페이스는 기존 ACTPolicy / DiffusionPolicy 와 동일:
  policy(image, depth_image, robot_state, actions=None, action_is_pad=None)
  → training : (loss_dict, a_hat)
  → inference : a_hat  [B, chunk_size, state_dim]

설치:
  pip install "lerobot[aloha]@git+https://github.com/huggingface/lerobot.git"

변경 이력:
  - lerobot 0.4+ API 대응: input_shapes/output_shapes → input_features/output_features (PolicyFeature)
  - import 경로: lerobot.policies.* (신버전 기준)
  - [버그수정] ACT/VQBeT _forward_infer: unsqueeze(0) → unsqueeze(1) (배치·시퀀스 차원 혼동)
  - [버그수정] forward() 리턴 타입 방어: tuple/dict 모두 처리
  - [버그수정] Diffusion _forward_infer: torch.no_grad() 추가
  - [개선] image_shape 하드코딩 제거 → args_override['image_shape'] 으로 외부 지정 가능
  - [정리] _obs_deque 미사용 코드 제거
"""

import torch
import torch.nn as nn
from collections import deque
import numpy as np


# ───────────────────────────────────────────────
# PolicyFeature 헬퍼: 버전별 호환 임포트
# ───────────────────────────────────────────────

def _get_policy_feature_cls():
    """
    lerobot 버전에 따라 PolicyFeature / FeatureType 클래스를 반환.
    신버전(0.4+): lerobot.configs.types
    구버전       : 직접 dict로 처리 (fallback)
    """
    try:
        from lerobot.configs.types import PolicyFeature, FeatureType
        return PolicyFeature, FeatureType
    except ImportError:
        return None, None


def _build_input_features(camera_names, state_dim, image_shape=(3, 480, 640)):
    """
    input_features dict 생성. lerobot 버전에 따라 분기.

    image_shape : (C, H, W) 튜플. args_override의 'image_shape' 키로 외부 지정 가능.
    """
    PolicyFeature, FeatureType = _get_policy_feature_cls()

    if PolicyFeature is not None:
        # lerobot 0.4+ 신 API
        features = {
            f"observation.images.{c}": PolicyFeature(
                type=FeatureType.VISUAL, shape=image_shape
            )
            for c in camera_names
        }
        features["observation.state"] = PolicyFeature(
            type=FeatureType.STATE, shape=(state_dim,)
        )
    else:
        # 구 API fallback (dict 형태)
        features = {
            f"observation.images.{c}": list(image_shape)
            for c in camera_names
        }
        features["observation.state"] = [state_dim]

    return features


def _build_output_features(state_dim):
    """
    output_features dict 생성. lerobot 버전에 따라 분기.
    """
    PolicyFeature, FeatureType = _get_policy_feature_cls()

    if PolicyFeature is not None:
        return {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(state_dim,))
        }
    else:
        return {"action": [state_dim]}


# ───────────────────────────────────────────────
# 공통 헬퍼: 현재 코드의 텐서 → LeRobot batch dict
# ───────────────────────────────────────────────

def _build_lerobot_batch(image, robot_state, camera_names, actions=None, action_is_pad=None):
    """
    단일 프레임 배치 빌더. 추론(select_action)용.

    image       : [B, N_cam, C, H, W]
    robot_state : [B, state_dim]
    → observation.images.* : [B, C, H, W]
    → observation.state    : [B, state_dim]
    """
    batch = {}
    for i, cam_name in enumerate(camera_names):
        batch[f"observation.images.{cam_name}"] = image[:, i]
    batch["observation.state"] = robot_state
    if actions is not None:
        batch["action"] = actions
    if action_is_pad is not None:
        batch["action_is_pad"] = action_is_pad
    return batch


def _build_lerobot_batch_from_image(image, robot_state, camera_names,
                                     actions=None, action_is_pad=None):
    """
    학습용 배치 빌더. 데이터로더의 image shape에 따라 자동 분기.

    obs_horizon == 1  → image: [B, N_cam, C, H, W]
                        → observation.images.* : [B, C, H, W]
    obs_horizon > 1   → image: [B, N_cam, N_obs, C, H, W]
                        → observation.images.* : [B, N_obs, C, H, W]
    """
    batch = {}
    for i, cam_name in enumerate(camera_names):
        cam_img = image[:, i]   # [B, C, H, W] 또는 [B, N_obs, C, H, W]
        batch[f"observation.images.{cam_name}"] = cam_img

    # robot_state: [B, state_dim] → obs_horizon > 1이면 [B, N_obs, state_dim] 필요
    # image에서 N_obs를 추론해 맞춰줌
    if image.dim() == 6:  # [B, N_cam, N_obs, C, H, W]
        if robot_state.dim() == 3:
            # 이미 [B, N_obs, state_dim] 형태면 그대로 사용
            batch["observation.state"] = robot_state
        else:
            n_obs = image.shape[2]
            batch["observation.state"] = robot_state.unsqueeze(1).expand(-1, n_obs, -1)
    else:
        batch["observation.state"] = robot_state

    if actions is not None:
        batch["action"] = actions
    if action_is_pad is not None:
        batch["action_is_pad"] = action_is_pad
    return batch


def _build_lerobot_batch_with_obs_steps(image, robot_state, camera_names,
                                         n_obs_steps,
                                         actions=None, action_is_pad=None):
    """
    단일 프레임을 n_obs_steps번 복제하는 구버전 헬퍼. (하위 호환용, 직접 사용 비권장)
    데이터로더에서 실제 연속 프레임을 주지 않는 경우의 fallback.
    """
    batch = {}
    for i, cam_name in enumerate(camera_names):
        single = image[:, i]
        batch[f"observation.images.{cam_name}"] = (
            single.unsqueeze(1).expand(-1, n_obs_steps, -1, -1, -1)
        )
    batch["observation.state"] = (
        robot_state.unsqueeze(1).expand(-1, n_obs_steps, -1)
    )
    if actions is not None:
        batch["action"] = actions
    if action_is_pad is not None:
        batch["action_is_pad"] = action_is_pad
    return batch


# ═══════════════════════════════════════════════
# 1. LeRobot Diffusion Policy 래퍼
# ═══════════════════════════════════════════════

class LeRobotDiffusionPolicy(nn.Module):
    """
    LeRobot DiffusionPolicy 래퍼.

    args_override 필수 키:
        camera_names          : list[str]
        state_dim             : int
        chunk_size            : int   (action prediction horizon)
        observation_horizon   : int   (몇 프레임을 쌓아서 conditioning, 기본 2)
        lr                    : float
        weight_decay          : float
        pretrained_path       : str | None  (HF Hub ID 또는 로컬 경로)
                                  예: "lerobot/diffusion_pusht"
                                  None이면 scratch 학습
    """

    def __init__(self, args_override):
        super().__init__()

        # ── config import ──
        try:
            from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy as _LP
            from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        except ImportError as e:
            raise ImportError(
                "lerobot가 설치되어 있지 않습니다.\n"
                "pip install 'lerobot[aloha]@git+https://github.com/huggingface/lerobot.git'"
            ) from e

        self.camera_names = args_override['camera_names']
        self.state_dim    = args_override['state_dim']
        self.chunk_size   = args_override['chunk_size']
        self.obs_horizon  = args_override.get('observation_horizon', 2)
        self.image_shape  = tuple(args_override.get('image_shape', (3, 480, 640)))
        pretrained_path   = args_override.get('pretrained_path', None)
        self.num_inference_timesteps = args_override.get('num_inference_timesteps', None)

        # ★ LeRobot Diffusion horizon 계산
        # base = n_obs_steps + chunk_size - 1
        # UNet down_dims 길이에 따른 다운샘플링 배수(2^N)의 배수로 올림 처리
        down_dims  = args_override.get('down_dims', (512, 1024, 2048))
        ds_factor  = 2 ** len(down_dims)           # 기본값: 2^3 = 8
        raw_horizon = self.obs_horizon + self.chunk_size - 1
        self.horizon = ((raw_horizon + ds_factor - 1) // ds_factor) * ds_factor
        print(f"[DiffusionPolicy] chunk={self.chunk_size}, obs={self.obs_horizon}, "
              f"raw_horizon={raw_horizon} → aligned horizon={self.horizon} (ds_factor={ds_factor})")

        # ── 모델 생성 ──
        if pretrained_path:
            self._policy = _LP.from_pretrained(pretrained_path)
        else:
            # ★ 신 API: input_features / output_features (lerobot 0.4+)
            input_features  = _build_input_features(self.camera_names, self.state_dim, self.image_shape)
            output_features = _build_output_features(self.state_dim)

            try:
                # 신 API 시도 (0.4+)
                cfg = DiffusionConfig(
                    input_features=input_features,
                    output_features=output_features,
                    horizon=self.horizon,
                    n_obs_steps=self.obs_horizon,
                    down_dims=down_dims,
                )
            except TypeError:
                # 구 API fallback
                cfg = DiffusionConfig(
                    input_shapes={k: v if isinstance(v, list) else list(v.shape)
                                  for k, v in input_features.items()},
                    output_shapes={"action": [self.state_dim]},
                    horizon=self.horizon,
                    n_obs_steps=self.obs_horizon,
                    down_dims=down_dims,
                )
            self._policy = _LP(cfg)

        # ── optimizer ──
        self._optimizer = torch.optim.AdamW(
            self._policy.parameters(),
            lr=args_override.get('lr', 1e-4),
            weight_decay=args_override.get('weight_decay', 1e-4),
        )

    # ── forward ──────────────────────────────────

    def __call__(self, image, depth_image, robot_state, actions=None, action_is_pad=None):
        """
        training (actions 있음) → (loss_dict, a_hat)
        inference (actions 없음) → a_hat  [B, chunk_size, state_dim]
        """
        if actions is not None:
            return self._forward_train(image, robot_state, actions, action_is_pad)
        else:
            return self._forward_infer(image, robot_state)

    def _forward_train(self, image, robot_state, actions, action_is_pad):
        # ★ LeRobot Diffusion은 batch["action"].shape[1] == config.horizon 이어야 함
        T = actions.shape[1]
        if T < self.horizon:
            pad = actions[:, -1:, :].expand(-1, self.horizon - T, -1)
            actions = torch.cat([actions, pad], dim=1)
            if action_is_pad is not None:
                pad_flag = torch.ones(action_is_pad.shape[0], self.horizon - T,
                                      dtype=action_is_pad.dtype,
                                      device=action_is_pad.device)
                action_is_pad = torch.cat([action_is_pad, pad_flag], dim=1)
        elif T > self.horizon:
            actions = actions[:, :self.horizon, :]
            if action_is_pad is not None:
                action_is_pad = action_is_pad[:, :self.horizon]

        # 데이터로더가 obs_horizon > 1일 때 [B, N_cam, N_obs, C, H, W]를 주고,
        # obs_horizon == 1일 때 [B, N_cam, C, H, W]를 줌.
        # 두 경우 모두 _build_lerobot_batch_from_image로 처리.
        batch = _build_lerobot_batch_from_image(
            image, robot_state, self.camera_names,
            actions=actions, action_is_pad=action_is_pad,
        )

        result = self._policy.forward(batch)
        if isinstance(result, tuple):
            loss = result[0]
            loss_dict_raw = result[1] if (len(result) > 1 and isinstance(result[1], dict)) else {}
        elif isinstance(result, dict):
            loss_dict_raw = result
            loss = loss_dict_raw.get('loss', next(iter(loss_dict_raw.values())))
        else:
            loss = result
            loss_dict_raw = {}

        loss_dict = dict(loss_dict_raw)
        loss_dict['loss'] = loss
        loss_dict.setdefault('l2_loss', loss)
        return loss_dict, None

    def _forward_infer(self, image, robot_state):
        """
        추론: [1, chunk_size, action_dim] full chunk 반환.

        lerobot select_action은 내부 action queue 기반으로 동작:
          - 첫 호출: obs deque 업데이트 + 전체 chunk 추론 → queue 채움 → action[0] 반환
          - 이후 호출: queue에서 pop만 수행 (재추론 없음)
        따라서 첫 호출 후 chunk_size-1번 더 호출해 queue를 drain하면
        private API 없이 full chunk를 얻을 수 있음.
        """
        batch = _build_lerobot_batch(image, robot_state, self.camera_names)

        # num_inference_timesteps 적용 (설정된 경우)
        if self.num_inference_timesteps is not None:
            try:
                self._policy.diffusion.num_inference_steps = self.num_inference_timesteps
            except AttributeError:
                try:
                    self._policy.config.num_inference_steps = self.num_inference_timesteps
                except AttributeError:
                    pass

        with torch.no_grad():
            # 첫 호출: obs deque 업데이트 + 전체 chunk 추론
            first = self._policy.select_action(batch)
            if first.dim() == 1:
                first = first.unsqueeze(0)   # [1, action_dim]
            action_list = [first]

            # queue drain: 나머지 chunk_size-1 개 (재추론 없이 pop만)
            for _ in range(self.chunk_size - 1):
                a = self._policy.select_action(batch)
                if a.dim() == 1:
                    a = a.unsqueeze(0)
                action_list.append(a)

        actions = torch.stack(action_list, dim=1)   # [1, chunk_size, action_dim]
        return actions

    def reset(self):
        self._policy.reset()

    def configure_optimizers(self):
        return self._optimizer

    def serialize(self):
        return self._policy.state_dict()

    def deserialize(self, model_dict):
        result = self._policy.load_state_dict(model_dict, strict=False)
        print(f"[LeRobotDiffusion] load: missing={result.missing_keys}, "
              f"unexpected={result.unexpected_keys}")
        return True


# ═══════════════════════════════════════════════
# 2. LeRobot ACT Policy 래퍼
# ═══════════════════════════════════════════════

class LeRobotACTPolicy(nn.Module):
    """
    LeRobot ACTPolicy 래퍼.

    args_override 필수 키:
        camera_names          : list[str]
        state_dim             : int
        chunk_size            : int
        lr                    : float
        weight_decay          : float
        pretrained_path       : str | None
        kl_weight             : float  (기본 10.0)
        hidden_dim            : int    (기본 512)
        nheads                : int    (기본 8)
        enc_layers            : int    (기본 4)
        dec_layers            : int    (기본 7)
        dim_feedforward       : int    (기본 3200)
    """

    def __init__(self, args_override):
        super().__init__()

        try:
            from lerobot.policies.act.modeling_act import ACTPolicy as _LP
            from lerobot.policies.act.configuration_act import ACTConfig
        except ImportError as e:
            raise ImportError(
                "lerobot가 설치되어 있지 않습니다.\n"
                "pip install 'lerobot[aloha]@git+https://github.com/huggingface/lerobot.git'"
            ) from e

        self.camera_names = args_override['camera_names']
        self.state_dim    = args_override['state_dim']
        self.chunk_size   = args_override['chunk_size']
        self.image_shape  = tuple(args_override.get('image_shape', (3, 480, 640)))
        pretrained_path   = args_override.get('pretrained_path', None)

        if pretrained_path:
            self._policy = _LP.from_pretrained(pretrained_path)
        else:
            input_features  = _build_input_features(self.camera_names, self.state_dim, self.image_shape)
            output_features = _build_output_features(self.state_dim)

            try:
                # 신 API (0.4+)
                cfg = ACTConfig(
                    input_features=input_features,
                    output_features=output_features,
                    chunk_size=self.chunk_size,
                    n_obs_steps=args_override.get('observation_horizon', 1),
                    kl_weight=args_override.get('kl_weight', 10.0),
                    dim_model=args_override.get('hidden_dim', 512),
                    n_heads=args_override.get('nheads', 8),
                    n_encoder_layers=args_override.get('enc_layers', 4),
                    n_decoder_layers=args_override.get('dec_layers', 7),
                    dim_feedforward=args_override.get('dim_feedforward', 3200),
                )
            except TypeError:
                # 구 API fallback
                cfg = ACTConfig(
                    input_shapes={k: v if isinstance(v, list) else list(v.shape)
                                  for k, v in input_features.items()},
                    output_shapes={"action": [self.state_dim]},
                    chunk_size=self.chunk_size,
                    n_obs_steps=args_override.get('observation_horizon', 1),
                    kl_weight=args_override.get('kl_weight', 10.0),
                    dim_model=args_override.get('hidden_dim', 512),
                    n_heads=args_override.get('nheads', 8),
                    n_encoder_layers=args_override.get('enc_layers', 4),
                    n_decoder_layers=args_override.get('dec_layers', 7),
                    dim_feedforward=args_override.get('dim_feedforward', 3200),
                )
            self._policy = _LP(cfg)

        self._optimizer = torch.optim.AdamW(
            self._policy.parameters(),
            lr=args_override.get('lr', 1e-4),
            weight_decay=args_override.get('weight_decay', 1e-4),
        )

    def __call__(self, image, depth_image, robot_state, actions=None, action_is_pad=None):
        if actions is not None:
            return self._forward_train(image, robot_state, actions, action_is_pad)
        else:
            return self._forward_infer(image, robot_state)

    def _forward_train(self, image, robot_state, actions, action_is_pad):
        # obs_horizon > 1일 때 image가 [B, N_cam, N_obs, C, H, W]로 오므로
        # obs_horizon-aware builder를 사용해야 robot_state 차원이 맞게 처리됨
        batch = _build_lerobot_batch_from_image(
            image, robot_state, self.camera_names, actions, action_is_pad
        )

        # lerobot forward() 리턴 형태 분기:
        #   (a) loss_scalar              — 현재 lerobot (단일 텐서)
        #   (b) (loss_scalar, loss_dict) — 구버전 lerobot
        #   (c) (loss_scalar, None)      — 일부 버전
        result = self._policy.forward(batch)
        if isinstance(result, tuple):
            loss = result[0]
            loss_dict_raw = result[1] if (len(result) > 1 and isinstance(result[1], dict)) else {}
        elif isinstance(result, dict):
            loss_dict_raw = result
            loss = loss_dict_raw.get('loss', next(iter(loss_dict_raw.values())))
        else:
            loss = result
            loss_dict_raw = {}

        loss_dict = dict(loss_dict_raw)
        loss_dict['loss'] = loss
        if 'recon' not in loss_dict and 'reconstruction_loss' in loss_dict:
            loss_dict['recon'] = loss_dict['reconstruction_loss']
        loss_dict.setdefault('recon', loss)

        # ACT는 내부 CVAE 예측값을 별도로 노출하지 않음 (None 반환 의도적)
        return loss_dict, None

    def _forward_infer(self, image, robot_state):
        """
        첫 select_action 호출로 내부 queue가 chunk_size개로 채워지고,
        이후 호출은 재추론 없이 queue에서 pop만 함.
        → [1, chunk_size, action_dim] full chunk 반환.
        """
        batch = _build_lerobot_batch(image, robot_state, self.camera_names)
        with torch.no_grad():
            first = self._policy.select_action(batch)
            if first.dim() == 1:
                first = first.unsqueeze(0)   # [1, action_dim]
            action_list = [first]
            for _ in range(self.chunk_size - 1):
                a = self._policy.select_action(batch)
                if a.dim() == 1:
                    a = a.unsqueeze(0)
                action_list.append(a)
        action = torch.stack(action_list, dim=1)   # [1, chunk_size, action_dim]
        return action

    def reset(self):
        self._policy.reset()

    def configure_optimizers(self):
        return self._optimizer

    def serialize(self):
        return self._policy.state_dict()

    def deserialize(self, model_dict):
        result = self._policy.load_state_dict(model_dict, strict=False)
        print(f"[LeRobotACT] load: missing={result.missing_keys}, "
              f"unexpected={result.unexpected_keys}")
        return True


# ═══════════════════════════════════════════════
# 3. LeRobot VQ-BeT Policy 래퍼 (보너스)
# ═══════════════════════════════════════════════

class LeRobotVQBeTPolicy(nn.Module):
    """
    LeRobot VQ-BeT Policy 래퍼.

    args_override 필수 키:
        camera_names, state_dim, chunk_size,
        lr, weight_decay,
        pretrained_path (optional)
    """

    def __init__(self, args_override):
        super().__init__()

        try:
            from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy as _LP
            from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
        except ImportError as e:
            raise ImportError(
                "lerobot가 설치되어 있지 않습니다.\n"
                "pip install 'lerobot@git+https://github.com/huggingface/lerobot.git'"
            ) from e

        self.camera_names = args_override['camera_names']
        self.state_dim    = args_override['state_dim']
        self.chunk_size   = args_override['chunk_size']
        self.image_shape  = tuple(args_override.get('image_shape', (3, 480, 640)))
        pretrained_path   = args_override.get('pretrained_path', None)

        # VQBeT는 시퀀스 모델이라 observation_horizon >= 2 필요.
        # argparse 기본값이 1이므로 여기서 강제로 최소 2로 보정.
        obs_horizon = args_override.get('observation_horizon', 1)
        if obs_horizon < 2:
            import warnings
            warnings.warn(
                f"[LeRobotVQBeT] observation_horizon={obs_horizon}은 VQBeT에 부적합합니다. "
                f"2로 강제 보정합니다. --observation_horizon 2 이상을 권장합니다.",
                UserWarning,
            )
            obs_horizon = 2
        self.obs_horizon = obs_horizon

        if pretrained_path:
            self._policy = _LP.from_pretrained(pretrained_path)
        else:
            input_features  = _build_input_features(self.camera_names, self.state_dim, self.image_shape)
            output_features = _build_output_features(self.state_dim)

            try:
                # 신 API (0.4+)
                cfg = VQBeTConfig(
                    input_features=input_features,
                    output_features=output_features,
                    action_chunk_size=self.chunk_size,
                    n_obs_steps=obs_horizon,
                )
            except TypeError:
                # 구 API fallback
                cfg = VQBeTConfig(
                    input_shapes={k: v if isinstance(v, list) else list(v.shape)
                                  for k, v in input_features.items()},
                    output_shapes={"action": [self.state_dim]},
                    action_chunk_size=self.chunk_size,
                    n_obs_steps=obs_horizon,
                )
            self._policy = _LP(cfg)

        self._optimizer = torch.optim.AdamW(
            self._policy.parameters(),
            lr=args_override.get('lr', 1e-4),
            weight_decay=args_override.get('weight_decay', 1e-4),
        )

    def __call__(self, image, depth_image, robot_state, actions=None, action_is_pad=None):
        if actions is not None:
            # obs_horizon > 1일 때 image shape을 올바르게 처리하는 builder 사용
            batch = _build_lerobot_batch_from_image(
                image, robot_state, self.camera_names, actions, action_is_pad
            )
            # lerobot forward() 리턴 형태 분기:
            #   (a) loss_scalar              — 현재 lerobot (단일 텐서)
            #   (b) (loss_scalar, loss_dict) — 구버전 lerobot
            #   (c) (loss_scalar, None)      — 일부 버전
            result = self._policy.forward(batch)
            if isinstance(result, tuple):
                loss = result[0]
                loss_dict_raw = result[1] if (len(result) > 1 and isinstance(result[1], dict)) else {}
            elif isinstance(result, dict):
                loss_dict_raw = result
                loss = loss_dict_raw.get('loss', next(iter(loss_dict_raw.values())))
            else:
                loss = result
                loss_dict_raw = {}
            loss_dict = dict(loss_dict_raw)
            loss_dict['loss'] = loss
            loss_dict.setdefault('recon', loss)
            return loss_dict, None
        else:
            # 첫 select_action으로 내부 queue를 chunk_size개로 채운 뒤 drain
            batch = _build_lerobot_batch(image, robot_state, self.camera_names)
            with torch.no_grad():
                first = self._policy.select_action(batch)
                if first.dim() == 1:
                    first = first.unsqueeze(0)
                action_list = [first]
                for _ in range(self.chunk_size - 1):
                    a = self._policy.select_action(batch)
                    if a.dim() == 1:
                        a = a.unsqueeze(0)
                    action_list.append(a)
            action = torch.stack(action_list, dim=1)   # [1, chunk_size, action_dim]
            return action

    def reset(self):
        self._policy.reset()

    def configure_optimizers(self):
        return self._optimizer

    def serialize(self):
        return self._policy.state_dict()

    def deserialize(self, model_dict):
        result = self._policy.load_state_dict(model_dict, strict=False)
        print(f"[LeRobotVQBeT] load: missing={result.missing_keys}")
        return True
