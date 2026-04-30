# gradcam_utils.py
import re
import torch
import torch.nn.functional as F

def get_module_by_path(root, path: str):
    """
    예) "model.backbones.0.0.body.layer4"
    숫자 토큰은 ModuleList/Sequential 인덱스로 처리
    """
    cur = root
    for tok in path.split("."):
        if re.fullmatch(r"\d+", tok):
            cur = cur[int(tok)]
        else:
            cur = getattr(cur, tok)
    return cur

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self._act = None
        self._hook = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self._act = out
        self._act.retain_grad()

    def close(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    @torch.enable_grad()
    def __call__(self, image, depth_image, robot_state,
                 target_step=0, target_dim=None, use_l2=True):
        self.model.zero_grad(set_to_none=True)

        a_hat = self.model(image, depth_image, robot_state)  # (B,T,D)
        if a_hat.dim() != 3:
            raise RuntimeError(f"Expected (B,T,D), got {tuple(a_hat.shape)}")

        if target_dim is not None:
            score = a_hat[:, target_step, target_dim].sum()
        else:
            vec = a_hat[:, target_step, :]
            score = (vec.pow(2).sum(dim=-1).sqrt()).sum() if use_l2 else vec.sum()

        score.backward()

        act = self._act
        grad = self._act.grad
        if act is None or grad is None:
            raise RuntimeError("No activation/grad captured. Check target_layer path.")

        weights = grad.mean(dim=(2, 3), keepdim=True)     # (B,C,1,1)
        cam = (weights * act).sum(dim=1, keepdim=True)    # (B,1,h,w)
        cam = F.relu(cam)

        # normalize per-sample
        B = cam.shape[0]
        cam_ = cam.view(B, -1)
        cam_min = cam_.min(dim=1, keepdim=True)[0].view(B,1,1,1)
        cam_max = cam_.max(dim=1, keepdim=True)[0].view(B,1,1,1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam, a_hat

def overlay_cam_on_bgr(bgr_uint8, cam_01, alpha=0.45):
    """
    bgr_uint8: (H,W,3) uint8 (cv2 이미지 그대로)
    cam_01:    (H,W) float [0,1]
    """
    import numpy as np
    import cv2

    heat = (cam_01 * 255).astype(np.uint8)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)  # BGR
    out = (bgr_uint8.astype(np.float32) * (1 - alpha) +
           heat.astype(np.float32) * alpha)
    return out.clip(0, 255).astype(np.uint8)

class MultiGradCAM:
    """
    여러 레이어(카메라별 backbone layer4 등)에 동시에 hook 걸고,
    한 번의 forward/backward로 CAM을 여러 개 뽑는다.
    """
    def __init__(self, model, target_layers_dict):
        """
        target_layers_dict: {"front": layer_module, "left": layer_module, "right": layer_module}
        """
        self.model = model
        self.layers = target_layers_dict
        self._acts = {k: None for k in target_layers_dict.keys()}
        self._hooks = []

        for k, layer in target_layers_dict.items():
            h = layer.register_forward_hook(self._make_hook(k))
            self._hooks.append(h)

    def _make_hook(self, key):
        def _hook(module, inp, out):
            self._acts[key] = out
            self._acts[key].retain_grad()
        return _hook

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.enable_grad()
    def __call__(self, image, depth_image, robot_state, target_step=0, target_dim=None, use_l2=True):
        self.model.zero_grad(set_to_none=True)

        a_hat = self.model(image, depth_image, robot_state)  # (B,T,D)
        if a_hat.dim() != 3:
            raise RuntimeError(f"Expected (B,T,D), got {tuple(a_hat.shape)}")

        if target_dim is not None:
            score = a_hat[:, target_step, target_dim].sum()
        else:
            vec = a_hat[:, target_step, :]
            score = (vec.pow(2).sum(dim=-1).sqrt()).sum() if use_l2 else vec.sum()

        score.backward()

        cams = {}
        for k, act in self._acts.items():
            if act is None or act.grad is None:
                raise RuntimeError(f"No activation/grad for key={k}. Check layer path.")
            grad = act.grad

            weights = grad.mean(dim=(2, 3), keepdim=True)     # (B,C,1,1)
            cam = (weights * act).sum(dim=1, keepdim=True)    # (B,1,h,w)
            cam = F.relu(cam)

            # normalize per-sample
            B = cam.shape[0]
            cam_ = cam.view(B, -1)
            cam_min = cam_.min(dim=1, keepdim=True)[0].view(B,1,1,1)
            cam_max = cam_.max(dim=1, keepdim=True)[0].view(B,1,1,1)
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

            cams[k] = cam

        return cams, a_hat
