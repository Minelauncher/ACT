# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR 스타일 Transformer (Encoder–Decoder)

torch.nn.Transformer 기반을 가져오되, DETR 관례에 맞게 일부 수정됨:
  1) Positional Encoding을 Multi-Head Attention의 q/k에 직접 더해서 전달
  2) Encoder 마지막의 extra LayerNorm 처리 방식 조정
  3) Decoder가 각 레이어의 출력들을 stack으로 반환 가능(return_intermediate_dec)

이 프로젝트(ACT 계열)에서는 보통 아래처럼 사용됨:
  - Encoder 입력(src/memory): [latent prefix tokens] + [vision tokens] + [robot_state tokens]
  - Decoder query(query_embed): action query(= learnable queries)
"""

import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn, Tensor


class Transformer(nn.Module):
    """
    DETR 스타일 Encoder–Decoder Transformer.

    입력 텐서 규약(중요):
      - vision feature(src)가 4D일 때: [B, C, H, W]  (CNN backbone 출력)
      - vision feature(src)가 3D일 때: [B, HW, C] 또는 [HW, B, C]로 들어올 수 있는데,
        여기 구현은 [B, HW, C]를 가정하고 [HW, B, C]로 변환함.

      - query_embed: [num_queries, C]  (decoder query embedding)
      - pos(vision pos): 4D일 때 [B, C, H, W] (혹은 broadcast 가능한 형태),
        내부에서 [HW, B, C]로 변환 후 사용.

      - latent_input: [L, B, C]  (레이턴트 프리픽스 토큰들, seq-first)
      - latent_pos:   [L, C]     (레이턴트 토큰 positional embedding, seq-first 후 batch repeat)

      - robot_state_input: [S, B, C]  (로봇 상태 토큰들, seq-first)
      - robot_state_pos:   [S, C]     (로봇 상태 토큰 positional embedding)
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
        return_intermediate_dec: bool = False,
    ):
        super().__init__()

        # -------------------------
        # Encoder 구성
        # -------------------------
        encoder_layer = TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, normalize_before
        )
        # PreNorm(normalize_before=True)일 때만 encoder 끝에 norm을 둠(구현 그대로 유지)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        # -------------------------
        # Decoder 구성
        # -------------------------
        decoder_layer = TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, normalize_before
        )
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(
            decoder_layer,
            num_decoder_layers,
            decoder_norm,
            return_intermediate=return_intermediate_dec,
        )

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self) -> None:
        # 일반적인 Xavier 초기화 (원본 구현 유지)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        query_embed: Tensor,
        src: Tensor,
        pos: Tensor,
        is_pad: Tensor,
        robot_state_input: Tensor,
        robot_state_pos: Optional[Tensor] = None,
        latent_input: Optional[Tensor] = None,
        latent_pos: Optional[Tensor] = None,
    ) -> Tensor:
        """
        반환:
          hs: [num_decoder_layers, B, num_queries, C] 형태로 사용되는 것을 목표로,
              마지막에 hs.transpose(1, 2)를 수행함(원본 코드 유지).

        NOTE:
          - len(src.shape)==4 경로에서는 latent/robot_state 토큰을 encoder 입력 앞/뒤에 concat한다.
          - len(src.shape)==3 경로에서는 concat을 수행하지 않는다(원본 코드 그대로).
        """
        # TODO: input에 H,W가 있을 때만 flatten한다. (현재는 src.ndim==4로 판단)

        if len(src.shape) == 4:
            # ---------------------------------------------
            # (1) Vision feature: [B,C,H,W] -> [HW,B,C]
            # ---------------------------------------------
            bs, c, h, w = src.shape
            src = src.flatten(2).permute(2, 0, 1)  # [HW, B, C]

            # ---------------------------------------------
            # (2) Padding mask 구성
            #     - 이 구현은 vision/latent/robot_state는 패딩이 없다고 가정하고 전부 False로 둠.
            #     - (원래 인자로 받은 is_pad는 여기서 덮어써짐: 원본 동작 유지)
            # ---------------------------------------------
            src_is_pad = torch.full((src.shape[1], src.shape[0]), False, device=src.device)  # [B, HW]

            # latent_input/robot_state_input은 None이면 여기서 shape 접근으로 크래시 날 수 있음(원본 그대로)
            latent_is_pad = torch.full(
                (latent_input.shape[1], latent_input.shape[0]), False, device=src.device
            )  # [B, L]
            robot_state_is_pad = torch.full(
                (robot_state_input.shape[1], robot_state_input.shape[0]), False, device=src.device
            )  # [B, S]

            # ---------------------------------------------
            # (3) Positional encoding 정리
            #   - pos: [B,C,H,W] -> [HW,B,C]
            #   - query_embed: [Q,C] -> [Q,B,C]
            #   - latent_pos/robot_state_pos도 [L,C]/[S,C] -> [L,B,C]/[S,B,C]
            # ---------------------------------------------
            pos = pos.flatten(2).permute(2, 0, 1)  # [HW, B, C]
            # pos가 batch=1로 들어오는 경우에만 batch로 확장
            if pos.shape[1] == 1 and bs > 1:
            	pos = pos.repeat(1, bs, 1)         # [HW, bs, C]
            	
            query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)  # [Q,B,C]

            robot_state_pos = robot_state_pos.unsqueeze(1).repeat(1, bs, 1)  # [S,B,C]
            latent_pos = latent_pos.unsqueeze(1).repeat(1, bs, 1)  # [L,B,C]

            # ---------------------------------------------
            # (4) 핵심: latent prefix + vision + robot_state 를 encoder 입력 시퀀스로 concat
            #   Encoder가 보는 토큰 시퀀스:
            #     [latent_input (L)] + [vision src (HW)] + [robot_state_input (S)]
            # ---------------------------------------------
            pos = torch.cat([latent_pos, pos, robot_state_pos], axis=0)  # [L+HW+S, B, C]
            src = torch.cat([latent_input, src, robot_state_input], axis=0)  # [L+HW+S, B, C]
            is_pad = torch.cat([latent_is_pad, src_is_pad, robot_state_is_pad], axis=1)  # [B, L+HW+S]

        else:
            # ---------------------------------------------
            # src가 이미 토큰 형태로 들어온 경우
            # (원본 구현: 여기서는 latent/robot_state를 concat하지 않음)
            # ---------------------------------------------
            assert len(src.shape) == 3

            # 원본 주석: flatten NxHWxC to HWxNxC
            bs, hw, c = src.shape
            src = src.permute(1, 0, 2)  # [HW, B, C]

            # pos: [HW,C]라고 가정하고 [HW,B,C]로 확장
            pos = pos.unsqueeze(1).repeat(1, bs, 1)  # [HW,B,C]
            query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)  # [Q,B,C]

        # ---------------------------------------------
        # Decoder 입력(tgt)은 0으로 시작 (DETR 관례)
        # query embedding은 query_pos로 별도 주입
        # ---------------------------------------------
        tgt = torch.zeros_like(query_embed)  # [Q,B,C]

        # Encoder 실행: memory = [S_total, B, C]
        memory = self.encoder(src, pos=pos, src_key_padding_mask=is_pad)

        # Decoder 실행:
        #  - self-attn: tgt/query들끼리
        #  - cross-attn: query가 encoder memory를 참조
        hs = self.decoder(
            tgt,
            memory,
            query_pos=query_embed,
            pos=pos,
            memory_key_padding_mask=is_pad,
        )

        # hs shape 정리:
        # 원본 구현은 hs.transpose(1,2)로 [layers, B, Q, C] 형태로 맞춰 반환
        hs = hs.transpose(1, 2)
        return hs


class TransformerEncoder(nn.Module):
    """Encoder 레이어 N개를 순차적으로 적용하는 래퍼."""

    def __init__(self, encoder_layer: nn.Module, num_layers: int, norm: Optional[nn.Module] = None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src: Tensor,
        pos: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        output = src
        for layer in self.layers:
            output = layer(
                output,
                pos=pos,
                src_key_padding_mask=src_key_padding_mask,
                src_mask=mask,
            )

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerDecoder(nn.Module):
    """Decoder 레이어 N개를 순차 적용. return_intermediate면 각 레이어 출력 stack 반환."""

    def __init__(
        self,
        decoder_layer: nn.Module,
        num_layers: int,
        norm: Optional[nn.Module] = None,
        return_intermediate: bool = False,
    ):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        query_pos: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
    ) -> Tensor:
        output = tgt
        intermediate = []

        for layer in self.layers:
            output = layer(
                output,
                memory,
                query_pos=query_pos,
                pos=pos,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
            )
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            # [num_layers, Q, B, C] 형태로 stack되어 반환 (원본 유지)
            return torch.stack(intermediate)

        # return_intermediate=False면 [1, Q, B, C]로 감싸서 반환 (원본 유지)
        return output.unsqueeze(0)


class TransformerEncoderLayer(nn.Module):
    """Encoder 1개 레이어: self-attn + FFN (+ residual + norm)."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        # FFN: d_model -> dim_feedforward -> d_model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    @staticmethod
    def with_pos_embed(tensor: Tensor, pos: Optional[Tensor]) -> Tensor:
        # DETR 관례: attention에서 q/k에 pos를 더해줌
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        src: Tensor,
        pos: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # PostNorm: attention -> add&norm -> ffn -> add&norm
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(
            q, k, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(
        self,
        src: Tensor,
        pos: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # PreNorm: norm -> attention -> add -> norm -> ffn -> add
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(
            q, k, value=src2, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )[0]
        src = src + self.dropout1(src2)

        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(
        self,
        src: Tensor,
        pos: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if self.normalize_before:
            return self.forward_pre(src, pos, src_key_padding_mask, src_mask)
        return self.forward_post(src, pos, src_key_padding_mask, src_mask)


class TransformerDecoderLayer(nn.Module):
    """Decoder 1개 레이어: self-attn + cross-attn + FFN (+ residual + norm)."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    @staticmethod
    def with_pos_embed(tensor: Tensor, pos: Optional[Tensor]) -> Tensor:
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt: Tensor,
        memory: Tensor,
        query_pos: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # PostNorm

        # (1) Decoder self-attn: query들끼리 attention
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # (2) Cross-attn: decoder query가 encoder memory를 참조
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # (3) FFN
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(
        self,
        tgt: Tensor,
        memory: Tensor,
        query_pos: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # PreNorm
        tgt2 = self.norm1(tgt)

        # (1) self-attn
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout1(tgt2)

        # (2) cross-attn
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout2(tgt2)

        # (3) FFN
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        query_pos: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if self.normalize_before:
            return self.forward_pre(
                tgt,
                memory,
                query_pos,
                pos,
                tgt_key_padding_mask,
                memory_key_padding_mask,
                tgt_mask,
                memory_mask,
            )
        return self.forward_post(
            tgt,
            memory,
            query_pos,
            pos,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            tgt_mask,
            memory_mask,
        )


def _get_clones(module: nn.Module, N: int) -> nn.ModuleList:
    """동일 레이어를 deep copy로 N개 복제(파라미터 공유 없음)."""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def build_transformer(args) -> Transformer:
    """학습 args로 Transformer를 생성하는 헬퍼."""
    return Transformer(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
    )


def _get_activation_fn(activation: str):
    """문자열로 activation 선택."""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")
