import torch
import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms
from detr.main import build_ACT_model_and_optimizer, build_VQVAE_ACT_model_and_optimizer,build_CNNMLP_model_and_optimizer, build_diffusion_model_and_optimizer

import IPython
e = IPython.embed


class DiffusionPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_diffusion_model_and_optimizer(args_override)
        self.model = model
        self.optimizer = optimizer

    def configure_optimizers(self):
        return self.optimizer

    def __call__(self, image, depth_image, robot_state, actions=None, action_is_pad=None):
        B = robot_state.shape[0]
        if actions is not None:
            noise, noise_pred = self.model(image, depth_image, robot_state, actions, action_is_pad)
            # L2 loss
            all_l2 = F.mse_loss(noise_pred, noise, reduction='none')
            loss = (all_l2 * ~action_is_pad.unsqueeze(-1)).mean()

            loss_dict = {}
            loss_dict['l2_loss'] = loss
            loss_dict['loss'] = loss
            return loss_dict, (noise, noise_pred)
        else:  # inference time
            return self.model(image, depth_image, robot_state, actions, action_is_pad)

    def serialize(self):
        return self.model.serialize()

    def deserialize(self, model_dict):
        return self.model.deserialize(model_dict)


class ACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override)

        self.model = model  # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.loss_function = args_override['loss_function']

        print(f'KL Weight {self.kl_weight}')

    def __call__(self, image, depth_image, robot_state, actions=None, action_is_pad=None):

        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        depth_normalize = transforms.Normalize(mean=[0.5], std=[0.5])

        image = normalize(image)  # 图像归一化
        if depth_image is not None:
            depth_image = depth_normalize(depth_image)

        # 总共max个步 只取前model.num_queries个 
        if actions is not None:  # training time
            actions = actions[:, :self.model.num_queries]
            action_is_pad = action_is_pad[:, :self.model.num_queries]

            a_hat, (mu, logvar) = self.model(image, depth_image, robot_state, actions, action_is_pad)

            loss_dict = dict()
            if self.loss_function == 'l1':
                all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            elif self.loss_function == 'l2':
                all_l1 = F.mse_loss(actions, a_hat, reduction='none')
            else:
                all_l1 = F.smooth_l1_loss(actions, a_hat, reduction='none')

            recon = (all_l1 * ~action_is_pad.unsqueeze(-1)).mean()

            loss_dict['recon'] = recon
            if self.kl_weight != 0:
                total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
                loss_dict['kl'] = total_kld[0]
                loss_dict['loss'] = loss_dict['recon'] + loss_dict['kl'] * self.kl_weight
            else:
                loss_dict['loss'] = loss_dict['recon']

            return loss_dict, a_hat
        else:  # inference time
            a_hat, (_, _) = self.model(image, depth_image, robot_state)  # no action, sample from prior
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

    def serialize(self):
        return self.state_dict()

    def deserialize(self, loaded_state_dict):
        """
        ckpt랑 현재 모델 구조가 안 맞는 경우:
        - shape이 작은 ckpt weight는 겹치는 부분만 복사
        - 나머지 차원은 현재 모델 초기값 유지
        - ckpt에 없는 새 레이어(depth_backbones 등)는 그냥 초기값 유지
        """
        model_state = self.state_dict()
        new_state = {}

        for k, v in loaded_state_dict.items():
            if k not in model_state:
                # 현재 모델에 없는 키 → 무시
                print(f"[ckpt] unexpected key (ignored): {k}")
                continue

            if model_state[k].shape != v.shape:
                print(f"[ckpt] shape mismatch on {k}: ckpt {tuple(v.shape)}, model {tuple(model_state[k].shape)}")

                param = model_state[k].clone()

                with torch.no_grad():
                    if param.ndim == 1:
                        # bias 같이 1D 텐서
                        n0 = min(param.shape[0], v.shape[0])
                        param[:n0] = v[:n0]

                    elif param.ndim == 2:
                        # Linear weight [out, in]
                        n0 = min(param.shape[0], v.shape[0])
                        n1 = min(param.shape[1], v.shape[1])
                        param[:n0, :n1] = v[:n0, :n1]

                    elif param.ndim == 4:
                        # Conv weight [out, in, kH, kW]
                        n0 = min(param.shape[0], v.shape[0])  # out
                        n1 = min(param.shape[1], v.shape[1])  # in
                        param[:n0, :n1, :, :] = v[:n0, :n1, :, :]

                    else:
                        # 혹시 모르는 경우 → 그냥 모델 초기값 유지
                        print(f"[ckpt] skip {k} (unsupported ndim={param.ndim}), keep model init.")

                new_state[k] = param
            else:
                # shape 완전히 같으면 그대로 사용
                new_state[k] = v

        # strict=False 로 missing key(새 레이어) 허용
        incompatible = self.load_state_dict(new_state, strict=False)
        print("[ckpt] missing keys after load:", incompatible.missing_keys)
        print("[ckpt] unexpected keys after load:", incompatible.unexpected_keys)
        return True

class VQVAEACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        self.model, self.optimizer = build_VQVAE_ACT_model_and_optimizer(args_override)

        # VQ loss 가중치(최소변경)
        self.vq_weight = args_override["vq_weight"]
        self.prior_weight = args_override["prior_weight"]
        self.loss_function = args_override["loss_function"]

    def __call__(self, image, depth_image, robot_state, actions=None, action_is_pad=None):
        # 여기 전처리는 ACTPolicy와 동일하게 맞추는 게 “완전 동일 구조”임
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if depth_image is not None:
            depth_normalize = transforms.Normalize(mean=[0.5], std=[0.5])
            depth_image = depth_normalize(depth_image)

        # train
        if actions is not None:
            actions = actions[:, :self.model.num_queries]
            action_is_pad = action_is_pad[:, :self.model.num_queries]

            a_hat, aux = self.model(image, depth_image, robot_state, actions, action_is_pad)  # 모델이 (a_hat, aux) 반환

            # recon loss (ACTPolicy 스타일 유지)
            if self.loss_function == "l1":
                all_err = F.l1_loss(actions, a_hat, reduction="none")
            elif self.loss_function == "l2":
                all_err = F.mse_loss(actions, a_hat, reduction="none")
            else:
                all_err = F.smooth_l1_loss(actions, a_hat, reduction="none")

            recon = (all_err * ~action_is_pad.unsqueeze(-1)).mean()
            vq = aux["vq_loss"]  # posterior에서 vq_loss 제공
            vq_perplexity = aux["vq_perplexity"]

            prior = aux["prior_loss"]

            loss = recon + self.vq_weight * vq + self.prior_weight * prior

            loss_dict = {
                "recon": recon,
                "vq": vq,
                "prior": prior,
                "vq_perplexity": vq_perplexity,
                "loss": loss,
            }
            return loss_dict, a_hat

        # inference
        a_hat, _aux = self.model(image, depth_image, robot_state)
        return a_hat

    def configure_optimizers(self):
        return self.optimizer

    def serialize(self):
        return self.state_dict()

    def deserialize(self, loaded_state_dict):
        incompatible = self.load_state_dict(loaded_state_dict, strict=False)
        print("[ckpt] missing keys:", incompatible.missing_keys)
        print("[ckpt] unexpected keys:", incompatible.unexpected_keys)

        critical_missing = [
            k for k in incompatible.missing_keys
            if not k.startswith("model.depth_backbones")
        ]

        if len(critical_missing) > 0 or len(incompatible.unexpected_keys) > 0:
            print("[ckpt] ERROR: incompatible checkpoint for current VQVAEACT config")
            return False

        return True


class CNNMLPPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_CNNMLP_model_and_optimizer(args_override)
        self.model = model  # decoder
        self.optimizer = optimizer
        self.loss_function = args_override['loss_function']

    # 而 __call__ 在对象被调用时执行
    def __call__(self, image, depth_image, robot_state, actions=None,
                 action_is_pad=None):
        env_state = None  # TODO

        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        depth_normalize = transforms.Normalize(mean=[0.5], std=[0.5])
        image = normalize(image)  # 图像归一化
        if depth_image is not None:
            depth_image = depth_normalize(depth_image)
        if actions is not None:  # training time
            actions = actions[:, 0]  # 动作
            a_hat = self.model(image, depth_image, robot_state, actions, action_is_pad)
            # 均方误差
            if self.loss_function == 'l1':
                mse = F.l1_loss(actions, a_hat)
            elif self.loss_function == 'l2':
                mse = F.mse_loss(actions, a_hat)
            else:
                mse = F.smooth_l1_loss(actions, a_hat)

            loss_dict = dict()
            loss_dict['mse'] = mse
            loss_dict['loss'] = loss_dict['mse']
            return loss_dict, a_hat

        else:  # inference time
            a_hat = self.model(image, depth_image, robot_state)  # no action, sample from prior
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

    def serialize(self):
        return self.state_dict()

    def deserialize(self, model_dict):
        return self.load_state_dict(model_dict)


def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld
