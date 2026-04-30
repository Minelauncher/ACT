# detr_vqvae.py
# - 기존 detr_vae.py 구조를 최대한 유지하면서 Gaussian VAE -> VQ-VAE로 교체
# - latent를 L개 토큰(prefix)로 transformer encoder src 앞에 붙여 넣음

import torch
from torch import nn
import numpy as np
from collections import OrderedDict

from .backbone import build_backbone, DepthNet
from .transformer import build_transformer,TransformerEncoder, TransformerEncoderLayer,TransformerDecoder, TransformerDecoderLayer


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.FloatTensor(sinusoid_table).unsqueeze(0)  # [1, n_position, d_hid]


class VectorQuantizer(nn.Module):
    """
    Straight-through VQ (VQ-VAE style)
    입력:  z_e [N, D]
    출력:  z_q_st [N, D], vq_loss (scalar), info dict(perplexity 등)
    """
    def __init__(self, num_codes: int, code_dim: int, beta: float = 0.25):
        super().__init__()
        self.num_codes = int(num_codes)
        self.code_dim = int(code_dim)
        self.beta = float(beta)

        self.codebook = nn.Embedding(self.num_codes, self.code_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / self.num_codes, 1.0 / self.num_codes)

    @torch.no_grad()
    def _perplexity(self, encodings: torch.Tensor) -> torch.Tensor:
        # encodings: [N, K] one-hot
        avg_probs = encodings.float().mean(dim=0)
        entropy = -(avg_probs * (avg_probs + 1e-10).log()).sum()
        return torch.exp(entropy)

    def forward(self, z_e: torch.Tensor):
        assert z_e.dim() == 2 and z_e.size(-1) == self.code_dim

        e = self.codebook.weight  # [K, D]
        # squared L2 distance: ||z||^2 + ||e||^2 - 2 z e^T
        z2 = (z_e ** 2).sum(dim=1, keepdim=True)          # [N,1]
        e2 = (e ** 2).sum(dim=1).unsqueeze(0)             # [1,K]
        dist = z2 + e2 - 2.0 * (z_e @ e.t())              # [N,K]

        indices = torch.argmin(dist, dim=1)               # [N]
        z_q = self.codebook(indices)                      # [N,D]

        # VQ losses
        codebook_loss = torch.mean((z_q.detach() - z_e) ** 2)
        commit_loss = torch.mean((z_q - z_e.detach()) ** 2)
        vq_loss = codebook_loss + self.beta * commit_loss

        # straight-through estimator
        z_q_st = z_e + (z_q - z_e).detach()

        # perplexity (hard one-hot 기준: 모니터링용)
        encodings = torch.zeros(z_e.size(0), self.num_codes, device=z_e.device, dtype=z_e.dtype)
        encodings.scatter_(1, indices.unsqueeze(1), 1)
        perplexity = self._perplexity(encodings)

        info = {
            "indices": indices,
            "perplexity": perplexity.detach(),
            "codebook_loss": codebook_loss.detach(),
            "commit_loss": commit_loss.detach(),
        }
        return z_q_st, vq_loss, info


def build_posterior_encoder(args):
    d_model = args.hidden_dim
    dropout = args.dropout
    nhead = args.nheads
    dim_feedforward = args.dim_feedforward
    num_encoder_layers = args.posterior_enc_layers
    normalize_before = args.pre_norm
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(
        d_model, nhead, dim_feedforward, dropout, activation, normalize_before
    )
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    posterior_encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)
    return posterior_encoder

def build_posterior_decoder(args):
    d_model = args.hidden_dim
    dropout = args.dropout
    nhead = args.nheads
    dim_feedforward = args.dim_feedforward
    num_decoder_layers = args.posterior_dec_layers
    normalize_before = args.pre_norm
    activation = "relu"

    decoder_layer = TransformerDecoderLayer(
        d_model, nhead, dim_feedforward, dropout, activation, normalize_before
    )
    # transformer.py의 Transformer는 decoder_norm을 항상 LayerNorm으로 둠
    decoder_norm = nn.LayerNorm(d_model)
    # return_intermediate=False면 output.unsqueeze(0)로 반환하므로 기존처럼 [0] 인덱싱 가능
    posterior_decoder = TransformerDecoder(
        decoder_layer,
        num_decoder_layers,
        norm=decoder_norm,
        return_intermediate=False,
    )
    return posterior_decoder

def build_prior_encoder(args):
    d_model = args.hidden_dim
    dropout = args.dropout
    nhead = args.nheads
    dim_feedforward = args.dim_feedforward
    num_encoder_layers = args.prior_enc_layers
    normalize_before = args.pre_norm
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(
        d_model, nhead, dim_feedforward, dropout, activation, normalize_before
    )
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    return TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)


def build_prior_decoder(args):
    d_model = args.hidden_dim
    dropout = args.dropout
    nhead = args.nheads
    dim_feedforward = args.dim_feedforward
    num_decoder_layers = args.prior_dec_layers
    normalize_before = args.pre_norm
    activation = "relu"

    decoder_layer = TransformerDecoderLayer(
        d_model, nhead, dim_feedforward, dropout, activation, normalize_before
    )
    decoder_norm = nn.LayerNorm(d_model)
    return TransformerDecoder(
        decoder_layer,
        num_decoder_layers,
        norm=decoder_norm,
        return_intermediate=False,
    )


class DETRVQVAE(nn.Module):
    """
    - 기존 DETRVAE(=detr_vae.py) 구조 유지
    - posterior encoder는 (robot_state + action_seq)를 받아 latent token L개를 뽑는다
    - latent token들을 VQ로 quantize해서 transformer encoder src 앞에 prefix로 주입
    """
    def __init__(
        self,
        backbones,
        depth_backbones,
        transformer,
        posterior_encoder,
        posterior_decoder,
        prior_encoder,
        prior_decoder,
        state_dim,
        num_queries,
        camera_names,
        # VQ 관련
        num_latent_tokens: int = 4,
        latent_dim: int = 32,
        codebook_size: int = 512,
        vq_beta: float = 0.25,
        vq_weight: float = 1.0,
        cond_dropout: float = 0.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names

        self.transformer = transformer
        self.posterior_encoder = posterior_encoder
        self.posterior_decoder = posterior_decoder

        hidden_dim = transformer.d_model
        self.action_head = nn.Linear(hidden_dim, state_dim)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.prior_encoder = prior_encoder
        self.prior_decoder = prior_decoder

        # prior: L개 query (posterior와 별개로 두는게 깔끔)
        self.prior_query_embed = nn.Embedding(num_latent_tokens, hidden_dim)

        # prior output token -> codebook logits(K)
        self.prior_head = nn.Linear(hidden_dim, codebook_size)

        # -------------------------
        # Vision backbones (기존 유지)
        # -------------------------
        if backbones is not None:
            if depth_backbones is not None:
                self.depth_backbones = nn.ModuleList(depth_backbones)
                self.input_proj = nn.Conv2d(
                    backbones[0].num_channels + depth_backbones[0].num_channels,
                    hidden_dim, kernel_size=1
                )
            else:
                self.depth_backbones = None
                self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)

            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)
        else:
            self.backbones = None
            self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)
            self.pos = nn.Embedding(2, hidden_dim)

        # -------------------------
        # VQ latent 설정
        # -------------------------
        self.num_latent_tokens = int(num_latent_tokens)  # L
        self.latent_dim = int(latent_dim)                # D
        self.codebook_size = int(codebook_size)
        self.vq_weight = float(vq_weight)

        # posterior encoder 입력 토큰
        self.encoder_action_proj = nn.Linear(state_dim, hidden_dim)
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)

        # posterior: learnable latent queries (DETR-style pooling) + token-wise projection
        # - CLS 토큰 대신 L개의 learnable query가 encoder memory를 cross-attn으로 읽어 latent token을 만든다.
        #self.posterior_query_embed = nn.Embedding(self.num_latent_tokens, hidden_dim)
        self.posterior_latent_embed = nn.Embedding(self.num_latent_tokens, hidden_dim)
        self.z_e_token_proj = nn.Linear(hidden_dim, self.latent_dim)

        # CLS 출력(hidden_dim) -> (L * latent_dim) 로 projection
        self.vq = VectorQuantizer(self.codebook_size, self.latent_dim, beta=vq_beta)

        # latent 토큰(latent_dim) -> transformer hidden_dim
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim)

        # transformer.py가 latent_pos.weight를 [L, hidden_dim]으로 받으니 Embedding(L, hidden_dim)
        self.latent_pos = nn.Embedding(self.num_latent_tokens, hidden_dim)
        self.robot_state_pos = nn.Embedding(1, hidden_dim)

        # posterior encoder positional encoding(기존과 동일한 철학)
        # robot_state, action_seq 길이 = 1 + num_queries (기존 파일이 이 가정 사용)
        #self.register_buffer("pos_table", get_sinusoid_encoding_table(1 + num_queries, hidden_dim))
        self.register_buffer("pos_table", get_sinusoid_encoding_table(1 + num_queries + self.num_latent_tokens, hidden_dim))

        self.cond_dropout = cond_dropout

    def _posterior_latent_tokens(self, robot_state, actions, action_is_pad):
        """
        actions가 있을 때(학습/검증)만 posterior latent token을 만든다.
        반환:
          latent_input: [L, B, hidden_dim]
          aux: dict(vq_loss, perplexity 등)
        """
        bs, _ = robot_state.shape

        action_embed = self.encoder_action_proj(actions)             # [B, T, H]
        robot_state_embed = self.encoder_joint_proj(robot_state)     # [B, H]
        robot_state_embed = robot_state_embed.unsqueeze(1)           # [B, 1, H]

        """
        # CLS 제거: (robot_state + action_seq)만 encoder에 넣고,
        # L개의 learnable query가 decoder의 cross-attn으로 encoder memory를 pooling한다.
        encoder_input = torch.cat([robot_state_embed, action_embed], dim=1)  # [B, 1+T, H]
        encoder_input = encoder_input.permute(1, 0, 2)                        # [1+T, B, H]

        robot_is_pad = torch.full((bs, 1), False, device=robot_state.device)  # robot_state는 pad 아님
        is_pad = torch.cat([robot_is_pad, action_is_pad], dim=1)              # [B, 1+T]

        # pos_table은 (1 + 1 + num_queries)로 만들어져 있으니, 필요한 길이(1+T)만 슬라이스해서 사용
        seq_len = encoder_input.shape[0]  # 1+T
        pos_embed = self.pos_table[:, :seq_len, :].clone().detach().permute(1, 0, 2)  # [1+T, 1, H]

        memory = self.posterior_encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)  # [1+T, B, H]

        # learnable latent queries -> decoder (self-attn + cross-attn) -> [L, B, H]
        query_pos = self.posterior_query_embed.weight.unsqueeze(1).repeat(1, bs, 1)  # [L, B, H]
        tgt = torch.zeros_like(query_pos)                                            # [L, B, H]
        dec_out = self.posterior_decoder(
            tgt,
            memory,
            query_pos=query_pos,
            pos=pos_embed,
            memory_key_padding_mask=is_pad,
        )[0]  # [L, B, H]

        # decoder 출력 토큰별로 z_e 생성: [L,B,H] -> [B,L,D] -> [B*L,D]
        z_e = self.z_e_token_proj(dec_out.permute(1, 0, 2).contiguous())  # [B, L, D]
        """

        # 1) action / robot state embed
        action_embed = self.encoder_action_proj(actions)             # [B, T, H]
        robot_state_embed = self.encoder_joint_proj(robot_state)     # [B, H]
        robot_state_embed = robot_state_embed.unsqueeze(1)           # [B, 1, H]

        # 2) learnable latent token 추가
        latent_tokens = self.posterior_latent_embed.weight.unsqueeze(0).repeat(bs, 1, 1)  # [B, L, H]

        # 3) posterior encoder 입력: [robot_state, actions, latent_tokens]
        encoder_input = torch.cat([robot_state_embed, action_embed, latent_tokens], dim=1)  # [B, 1+T+L, H]
        encoder_input = encoder_input.permute(1, 0, 2).contiguous()                          # [1+T+L, B, H]

        # 4) padding mask
        robot_is_pad = torch.full((bs, 1), False, device=robot_state.device)
        latent_is_pad = torch.full((bs, self.num_latent_tokens), False, device=robot_state.device)
        is_pad = torch.cat([robot_is_pad, action_is_pad, latent_is_pad], dim=1)              # [B, 1+T+L]

        # 5) positional embedding
        seq_len = encoder_input.shape[0]
        pos_embed = self.pos_table[:, :seq_len, :].clone().detach().permute(1, 0, 2)         # [1+T+L, 1, H]

        # 6) self-attention only encoder
        memory = self.posterior_encoder(
            encoder_input,
            pos=pos_embed,
            src_key_padding_mask=is_pad
        )  # [1+T+L, B, H]

        # 7) 뒤쪽 latent token들만 추출
        latent_out = memory[-self.num_latent_tokens:]                                         # [L, B, H]

        # 8) z_e 생성
        z_e = self.z_e_token_proj(latent_out.permute(1, 0, 2).contiguous())                  # [B, L, D]


        z_e_flat = z_e.reshape(bs * self.num_latent_tokens, self.latent_dim)

        z_q_flat, vq_loss, info = self.vq(z_e_flat)  # [B*L, D]
        z_q = z_q_flat.view(bs, self.num_latent_tokens, self.latent_dim)  # [B, L, D]

        # transformer용 latent_input: [B,L,H] -> [L,B,H]
        latent_h = self.latent_out_proj(z_q)                 # [B, L, H]
        latent_input = latent_h.permute(1, 0, 2).contiguous() # [L, B, H]

        aux = {
            "vq_loss": vq_loss,
            "vq_perplexity": info["perplexity"],
            "vq_codebook_loss": info["codebook_loss"],
            "vq_commit_loss": info["commit_loss"],
            "vq_indices": info["indices"],  # [B*L]
        }
        return latent_input, aux
    
    def _prior_latent_tokens(self, src, src_pos, robot_state_input):
        """
        src: [B,H,Hf,Wf_total]
        src_pos: [B,H,Hf,Wf_total]  (backbone에서 나온 pos)
        robot_state_input: [1,B,H]
        returns:
        latent_input: [L,B,H]
        aux: dict(prior_logits, prior_indices, prior_loss(optional))
        """
        bs = src.shape[0]
        H = src.shape[1]

        # (1) vision tokens flatten -> [S,B,H]
        src_flat = src.flatten(2).permute(2, 0, 1).contiguous()
        pos_flat = src_pos.flatten(2).permute(2, 0, 1).contiguous()

        # (2) state token을 memory 앞에 붙임
        memory_in = torch.cat([robot_state_input, src_flat], dim=0)  # [1+S,B,H]

        # pos도 같은 길이로
        state_pos = self.robot_state_pos.weight.unsqueeze(1).repeat(1, bs, 1)  # [1,B,H]
        pos_in = torch.cat([state_pos, pos_flat], dim=0)  # [1+S,B,H]

        # (3) prior encoder
        memory = self.prior_encoder(memory_in, pos=pos_in, src_key_padding_mask=None)  # [1+S,B,H]

        # (4) prior decoder: L개 query로 pooling
        query_pos = self.prior_query_embed.weight.unsqueeze(1).repeat(1, bs, 1)  # [L,B,H]
        tgt = torch.zeros_like(query_pos)
        dec_out = self.prior_decoder(
            tgt,
            memory,
            query_pos=query_pos,
            pos=pos_in,
            memory_key_padding_mask=None,
        )[0]  # [L,B,H]

        # (5) logits -> indices
        hs = dec_out.permute(1, 0, 2).contiguous()  # [B,L,H]
        logits = self.prior_head(hs)                # [B,L,K]
        indices = torch.argmax(logits, dim=-1)      # [B,L]

        # (6) codebook lookup -> latent_input
        z_q = self.vq.codebook(indices.reshape(-1)).view(bs, self.num_latent_tokens, self.latent_dim)  # [B,L,D]
        latent_h = self.latent_out_proj(z_q)  # [B,L,H]
        latent_input = latent_h.permute(1, 0, 2).contiguous()  # [L,B,H]

        aux = {"prior_logits": logits, "prior_indices": indices}
        return latent_input, aux

    def forward(self, image, depth_image, robot_state, actions=None, action_is_pad=None):
        is_training = actions is not None
        bs, _ = robot_state.shape

        # (A) posterior latent_input (train only)
        if is_training:
            latent_input, aux = self._posterior_latent_tokens(robot_state, actions, action_is_pad)
        else:
            aux = {}

        # (B) vision 준비 (기존 유지)
        # 2) vision tokens 준비 (기존 유지)
        all_cam_features = []
        all_cam_pos = []
        for cam_id, _ in enumerate(self.camera_names):
            features, src_pos = self.backbones[cam_id](image[:, cam_id])
            features = features[0]
            src_pos = src_pos[0]
            
            # src_pos가 batch=1로 나오는 구현을 보정 (CVAEACT는 브로드캐스트로 통과하지만 VQ prior는 cat 때문에 필수)
            if src_pos.shape[0] == 1 and features.shape[0] > 1:
            	src_pos = src_pos.repeat(features.shape[0], 1, 1, 1)

            if self.depth_backbones is not None and depth_image is not None:
                features_depth = self.depth_backbones[cam_id](depth_image[:, cam_id].unsqueeze(1))
                all_cam_features.append(self.input_proj(torch.cat([features, features_depth], dim=1)))
            else:
                all_cam_features.append(self.input_proj(features))

            all_cam_pos.append(src_pos)

        # 3) robot_state 토큰(1개) 준비 (기존 유지)
        robot_state_input = self.input_proj_robot_state(robot_state)  # [B, H]
        robot_state_input = robot_state_input.unsqueeze(0)            # [1, B, H]

        # 4) 카메라 축을 width로 fold (기존 유지)
        src = torch.cat(all_cam_features, dim=3)   # [B, H, Hf, Wf_total]
        src_pos = torch.cat(all_cam_pos, dim=3)

        # Prior이 백본에 영향을 끼치지 않게 detach
        src_prior = src.detach()
        src_pos_prior = src_pos.detach()
        robot_state_input_prior = robot_state_input.detach()
    
        # (C) prior latent_input (inference) or prior loss (train)
        if not is_training:
            latent_input, prior_aux = self._prior_latent_tokens(src_prior, src_pos_prior, robot_state_input_prior)
            aux.update(prior_aux)
        else:
            # prior teacher-forcing: posterior indices를 target으로
            _latent_prior, prior_aux = self._prior_latent_tokens(src_prior, src_pos_prior, robot_state_input_prior)
            logits = prior_aux["prior_logits"]  # [B,L,K]
            target = aux["vq_indices"].view(bs, self.num_latent_tokens)  # [B,L]
            prior_loss = torch.nn.functional.cross_entropy(
                logits.reshape(bs * self.num_latent_tokens, self.codebook_size),
                target.reshape(-1),
            )
            aux["prior_loss"] = prior_loss

        # (D) policy transformer 호출 (기존 유지)
        # Condition Dropout CFG like
        src_cd = src
        src_pos_cd = src_pos
        robot_state_cd = robot_state_input

        if is_training and self.cond_dropout > 0.0:
            p = self.cond_dropout
            #per-sample dropout mask (batch independent)
            keep = (torch.rand(bs, device=src.device) > p).float() # [B]
            keep_src = keep.view(bs, 1, 1, 1) # [B, 1, 1, 1]
            keep_state = keep.view(1, bs, 1) # [1, B, 1]

            src_cd =src_cd * keep_src
            src_pos_cd = src_pos_cd * keep_src
            robot_state_cd = robot_state_cd * keep_state

        # 5) transformer 호출 (latent prefix는 transformer.py에서 encoder src 앞에 붙음)
        hs = self.transformer(
            self.query_embed.weight,
            src_cd, src_pos_cd, None,
            robot_state_cd, self.robot_state_pos.weight,
            latent_input, self.latent_pos.weight
        )[0]  # [B, Q, H] 쪽으로 쓰는 흐름(기존과 동일한 인덱싱 관례)

        a_hat = self.action_head(hs)
        return a_hat, aux


def build_vqvae(args):
    # state_dim 결정 로직은 기존 detr_vae.py build()와 맞춰야 함
    state_dim = 16 if args.use_robot_base else 14

    backbones = []
    depth_backbones = None
    if args.use_depth_image:
        depth_backbones = []

    for _ in args.camera_names:
        backbones.append(build_backbone(args))
        if args.use_depth_image:
            depth_backbones.append(DepthNet())

    transformer = build_transformer(args)
    posterior_encoder = build_posterior_encoder(args)  # VQ는 KL과 무관하므로 항상 posterior encoder를 둔다(최소 변경)
    posterior_decoder = build_posterior_decoder(args)

    prior_encoder = build_prior_encoder(args)
    prior_decoder = build_prior_decoder(args)

    model = DETRVQVAE(
        backbones=backbones,
        depth_backbones=depth_backbones,
        transformer=transformer,
        posterior_encoder=posterior_encoder,
        posterior_decoder=None, #posterior_decoder,
        prior_encoder=prior_encoder,
        prior_decoder=prior_decoder,
        state_dim=state_dim,
        num_queries=args.chunk_size,
        camera_names=args.camera_names,
        num_latent_tokens=getattr(args, "num_latent_tokens", 4),
        latent_dim=getattr(args, "latent_dim", 32),
        codebook_size=getattr(args, "vq_codebook_size", 512),
        vq_beta=getattr(args, "vq_beta", 0.25),
        vq_weight=getattr(args, "vq_weight", 1.0),
        cond_dropout=getattr(args, "cond_dropout", 0.0),
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters / 1e6,))
    return model
