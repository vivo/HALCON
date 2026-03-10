import logging
from dataclasses import dataclass
from typing import Optional, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from .embeddings import compute_rope_rotations
from .embeddings import TimestepEmbedder
from .blocks import MLP, ChannelLastConv1d, ConvMLP
from .transformer_layers import (FinalBlock, JointBlock, MMDitSingleBlock)
from .utils import resample

log = logging.getLogger()


@dataclass
class PreprocessedConditions:
    clip_f: torch.Tensor
    sync_f: torch.Tensor
    text_f: torch.Tensor
    clip_f_c: torch.Tensor
    text_f_c: torch.Tensor


class MMmodule(nn.Module):

    def __init__(self,
                 *,
                 latent_dim: int,
                 clip_dim: int,
                 sync_dim: int,
                 text_dim: int,
                 hidden_dim: int,
                 depth: int,
                 fused_depth: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int,
                 clip_seq_len: int,
                 sync_seq_len: int,
                 text_seq_len: int = 77,
                 latent_mean: Optional[torch.Tensor] = None,
                 latent_std: Optional[torch.Tensor] = None,
                 empty_string_feat: Optional[torch.Tensor] = None,
                 v2: bool = False,
                 kernel_size: int = 7,
                 sync_kernel: int = 7,
                 use_inpaint: bool = False,
                 use_mlp: bool = False,
                 cross_attend: bool = False,
                 daac: bool = False,
                 add_video: bool = False,
                 triple_fusion: bool = False,
                 gated_video: bool = False) -> None:
        super().__init__()

        self.v2 = v2
        self.latent_dim = latent_dim
        self._latent_seq_len = latent_seq_len
        self._clip_seq_len = clip_seq_len
        self._sync_seq_len = sync_seq_len
        self._text_seq_len = text_seq_len
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.cross_attend = cross_attend
        self.daac = daac
        self.add_video = add_video
        self.gated_video = gated_video
        self.triple_fusion = triple_fusion
        self.use_inpaint = use_inpaint
        if self.gated_video:
            self.gated_mlp = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim*2, hidden_dim * 4, bias=False),
                nn.SiLU(),
                nn.Linear(hidden_dim * 4, hidden_dim, bias=False),
                nn.Sigmoid()
            )
            # 初始化最后一层权重为零，促进初始均匀融合
            nn.init.zeros_(self.gated_mlp[3].weight)
        if self.triple_fusion:
            self.gated_mlp_v = nn.Sequential(
                nn.LayerNorm(hidden_dim * 3),
                nn.Linear(hidden_dim*3, hidden_dim * 4, bias=False),
                nn.SiLU(),
                nn.Linear(hidden_dim * 4, hidden_dim, bias=False),
                nn.Sigmoid()
            )
            self.gated_mlp_t = nn.Sequential(
                nn.LayerNorm(hidden_dim * 3),
                nn.Linear(hidden_dim*3, hidden_dim * 4, bias=False),
                nn.SiLU(),
                nn.Linear(hidden_dim * 4, hidden_dim, bias=False),
                nn.Sigmoid()
            )
            nn.init.zeros_(self.gated_mlp_v[3].weight)
            nn.init.zeros_(self.gated_mlp_t[3].weight)
        if v2:
            padding_size = (kernel_size - 1) // 2
            if use_inpaint:
                self.audio_input_proj = nn.Sequential(
                    ChannelLastConv1d(latent_dim*2, hidden_dim, kernel_size=kernel_size, padding=padding_size),
                    nn.SiLU(),
                    ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=kernel_size, padding=padding_size),
                )
            else:
                self.audio_input_proj = nn.Sequential(
                    ChannelLastConv1d(latent_dim, hidden_dim, kernel_size=kernel_size, padding=padding_size),
                    nn.SiLU(),
                    ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=kernel_size, padding=padding_size),
                )

            self.clip_input_proj = nn.Sequential(
                nn.Linear(clip_dim, hidden_dim),
                nn.SiLU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )
            sync_pad = (sync_kernel - 1) // 2
            self.sync_input_proj = nn.Sequential(
                ChannelLastConv1d(sync_dim, hidden_dim, kernel_size=sync_kernel, padding=sync_pad),
                nn.SiLU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )

            self.text_input_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.SiLU(),
                MLP(hidden_dim, hidden_dim * 4),
            )
        else:
            self.audio_input_proj = nn.Sequential(
                ChannelLastConv1d(latent_dim, hidden_dim, kernel_size=7, padding=3),
                nn.SELU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=7, padding=3),
            )

            self.clip_input_proj = nn.Sequential(
                nn.Linear(clip_dim, hidden_dim),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )

            self.sync_input_proj = nn.Sequential(
                ChannelLastConv1d(sync_dim, hidden_dim, kernel_size=7, padding=3),
                nn.SELU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )

            self.text_input_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                MLP(hidden_dim, hidden_dim * 4),
            )
        
        self.clip_cond_proj = nn.Linear(hidden_dim, hidden_dim)
        if use_mlp:
            self.text_cond_proj = nn.Sequential(
                nn.Linear(1024, hidden_dim),
                MLP(hidden_dim, hidden_dim * 4),
            )
        else:
            self.text_cond_proj = nn.Linear(1024, hidden_dim)
        self.global_cond_mlp = MLP(hidden_dim, hidden_dim * 4)
        # each synchformer output segment has 8 feature frames
        self.sync_pos_emb = nn.Parameter(torch.zeros((1, 1, 8, sync_dim)))

        self.final_layer = FinalBlock(hidden_dim, latent_dim)

        if v2:
            self.t_embed = TimestepEmbedder(hidden_dim,
                                            frequency_embedding_size=hidden_dim,
                                            max_period=1)
        else:
            self.t_embed = TimestepEmbedder(hidden_dim,
                                            frequency_embedding_size=256,
                                            max_period=10000)
        self.joint_blocks = nn.ModuleList([
            JointBlock(text_dim, hidden_dim,
                       num_heads,
                       mlp_ratio=mlp_ratio,
                       pre_only=(i == depth - fused_depth - 1)) for i in range(depth - fused_depth)
        ])
        
        self.fused_blocks = nn.ModuleList([
            MMDitSingleBlock(text_dim, hidden_dim, num_heads, mlp_ratio=mlp_ratio, kernel_size=kernel_size, padding=padding_size, cross_attend=cross_attend, daac=daac)
            for i in range(fused_depth)
        ])

        if empty_string_feat is None:
            empty_string_feat = torch.zeros((77, 1024))
        
        empty_t5_feat = torch.zeros((77, 2048))

        self.empty_string_feat = nn.Parameter(empty_string_feat, requires_grad=False)
        self.empty_t5_feat = nn.Parameter(empty_t5_feat, requires_grad=False)
        self.empty_clip_feat = nn.Parameter(torch.zeros(1, clip_dim), requires_grad=True)
        self.empty_sync_feat = nn.Parameter(torch.zeros(1, sync_dim), requires_grad=True)

        self.initialize_weights()
        self.initialize_rotations()

    def initialize_rotations(self):
        base_freq = 1.0
        latent_rot = compute_rope_rotations(self._latent_seq_len,
                                            self.hidden_dim // self.num_heads,
                                            10000,
                                            freq_scaling=base_freq,
                                            device=self.device)
        clip_rot = compute_rope_rotations(self._clip_seq_len,
                                          self.hidden_dim // self.num_heads,
                                          10000,
                                          freq_scaling=base_freq * self._latent_seq_len /
                                          self._clip_seq_len,
                                          device=self.device)

        self.latent_rot = nn.Buffer(latent_rot, persistent=False)
        self.clip_rot = nn.Buffer(clip_rot, persistent=False)

    def update_seq_lengths(self, latent_seq_len: int, clip_seq_len: int, sync_seq_len: int) -> None:
        self._latent_seq_len = latent_seq_len
        self._clip_seq_len = clip_seq_len
        self._sync_seq_len = sync_seq_len
        self.initialize_rotations()

    def initialize_weights(self):

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.joint_blocks:
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.clip_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.clip_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].bias, 0)
        for block in self.fused_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.conv.weight, 0)
        nn.init.constant_(self.final_layer.conv.bias, 0)

        # empty string feat shall be initialized by a CLIP encoder
        nn.init.constant_(self.sync_pos_emb, 0)
        nn.init.constant_(self.empty_clip_feat, 0)
        nn.init.constant_(self.empty_sync_feat, 0)

    def padding_text(self, text_f):
        padding_size = self.text_input_proj[0].in_features - text_f.size(2)
        if padding_size > 0:
            # 填充 text_f 的特征维度两侧
            text_f = F.pad(text_f, pad=(0, padding_size), mode='constant', value=0)
        return text_f

    def preprocess_conditions(self, clip_f: torch.Tensor, sync_f: torch.Tensor,
                              text_f: torch.Tensor, t5_features: torch.Tensor, metaclip_global_text_features: torch.Tensor) -> PreprocessedConditions:
        """
        cache computations that do not depend on the latent/time step
        i.e., the features are reused over steps during inference
        """
        # breakpoint()
        assert clip_f.shape[1] == self._clip_seq_len, f'{clip_f.shape=} {self._clip_seq_len=}'
        assert sync_f.shape[1] == self._sync_seq_len, f'{sync_f.shape=} {self._sync_seq_len=}'
        assert text_f.shape[1] == self._text_seq_len, f'{text_f.shape=} {self._text_seq_len=}'

        bs = clip_f.shape[0]

        # B * num_segments (24) * 8 * 768
        num_sync_segments = self._sync_seq_len // 8
        sync_f = sync_f.view(bs, num_sync_segments, 8, -1) + self.sync_pos_emb
        sync_f = sync_f.flatten(1, 2)  # (B, VN, D)

        # extend vf to match x
        clip_f = self.clip_input_proj(clip_f)  # (B, VN, D)
        sync_f = self.sync_input_proj(sync_f)  # (B, VN, D)

        if t5_features is not None:

            if metaclip_global_text_features is not None:
                text_f_c = self.text_cond_proj(metaclip_global_text_features)  # (B, D)
            else:
                text_f_c = self.text_cond_proj(text_f.mean(dim=1))  # (B, D)
            # 计算填充长度
            padding_size = t5_features.size(2) - text_f.size(2)  # 渴望填充的数量
            # 当确实需要填充的时候，确保填充是正数
            if padding_size > 0:
                # 填充 text_f 的特征维度两侧
                text_f = F.pad(text_f, pad=(0, padding_size), mode='constant', value=0)  # 在最后一个维度上进行填充
            else:
                text_f = text_f  # 如果填充长度不是正数，则不需要填充
            text_concat = torch.cat((text_f, t5_features), dim=1)
            text_f = self.text_input_proj(text_concat)  # (B, VN, D)
        else:
            if metaclip_global_text_features is not None:
                text_f_c = self.text_cond_proj(metaclip_global_text_features)  # (B, D)
            else:
                text_f_c = self.text_cond_proj(text_f.mean(dim=1))  # (B, D)
            
            padding_size = self.text_input_proj[0].in_features - text_f.size(2)
            if padding_size > 0:
                # 填充 text_f 的特征维度两侧
                text_f = F.pad(text_f, pad=(0, padding_size), mode='constant', value=0)

            text_f = self.text_input_proj(text_f)  # (B, VN, D)

        # upsample the sync features to match the audio
        sync_f = sync_f.transpose(1, 2)  # (B, D, VN)
        # sync_f = resample(sync_f, self._latent_seq_len)
        sync_f = F.interpolate(sync_f, size=self._latent_seq_len, mode='nearest-exact')
        sync_f = sync_f.transpose(1, 2)  # (B, N, D)

        # get conditional features from the clip side
        clip_f_c = self.clip_cond_proj(clip_f.mean(dim=1))  # (B, D)

        return PreprocessedConditions(clip_f=clip_f,
                                      sync_f=sync_f,
                                      text_f=text_f,
                                      clip_f_c=clip_f_c,
                                      text_f_c=text_f_c)

    def predict_flow(self, latent: torch.Tensor, t: torch.Tensor,
                     conditions: PreprocessedConditions, inpaint_masked_input=None, cfg_scale:float=1.0,cfg_dropout_prob:float=0.0,scale_phi:float=0.0
                     ) -> torch.Tensor:
        """
        for non-cacheable computations
        """
        # print(f'cfg_scale: {cfg_scale}, cfg_dropout_prob: {cfg_dropout_prob}, scale_phi: {scale_phi}')
        assert latent.shape[1] == self._latent_seq_len, f'{latent.shape=} {self._latent_seq_len=}'
        empty_conditions = None
        if inpaint_masked_input is not None:
            inpaint_masked_input = inpaint_masked_input.transpose(1,2)
        clip_f = conditions.clip_f
        sync_f = conditions.sync_f
        text_f = conditions.text_f
        clip_f_c = conditions.clip_f_c
        text_f_c = conditions.text_f_c
            
        # breakpoint()
        if inpaint_masked_input is not None:
            latent = torch.cat([latent,inpaint_masked_input],dim=2)
        latent = self.audio_input_proj(latent)  # (B, N, D)
        global_c = self.global_cond_mlp(clip_f_c + text_f_c)  # (B, D)
        # global_c = text_f_c
        #print(f"[DEBUG] t_emb.shape = {self.t_embed(t).shape}, global_c.shape = {global_c.shape}")
        global_c = self.t_embed(t).unsqueeze(1) + global_c.unsqueeze(1)  # (B, D)
        extended_c = global_c + sync_f

        for block in self.joint_blocks:
            latent, clip_f, text_f = block(latent, clip_f, text_f, global_c, extended_c,
                                           self.latent_rot, self.clip_rot)  # (B, N, D)
        if self.add_video:
            if clip_f.shape[1] != latent.shape[1]:
                clip_f = resample(clip_f, latent)

            if self.triple_fusion:
                text_f = torch.mean(text_f, dim=1, keepdim=True) # (bsz, 1, D)
                text_f = text_f.expand(-1,latent.shape[1], -1) # (T_audio, D)
                fusion = torch.concat((latent, clip_f, text_f),dim=-1)
                gate_v = self.gated_mlp_v(fusion)
                gate_t = self.gated_mlp_t(fusion)
                # modulated_latent = gate * latent # 非对称设计
                latent = latent + gate_v * clip_f + gate_t * text_f
            elif self.gated_video:
                fusion = torch.concat((latent, clip_f),dim=-1)
                gate = self.gated_mlp(fusion)
                modulated_latent = gate * latent # 非对称设计
                latent = latent + modulated_latent
            else:
                latent = latent + clip_f
        
        for block in self.fused_blocks:
            if self.cross_attend:
                # latent = block(latent, extended_c, self.latent_rot, context=text_f)
                latent = block(latent, extended_c, self.latent_rot, context=self.padding_text(text_f))
            else:
                latent = block(latent, extended_c, self.latent_rot)

        # should be extended_c; this is a minor implementation error #55
        flow = self.final_layer(latent, extended_c)  # (B, N, out_dim), remove t
        return flow

    def forward(self, latent: torch.Tensor, t: torch.Tensor, clip_f: torch.Tensor, sync_f: torch.Tensor,
                text_f: torch.Tensor, inpaint_masked_input, t5_features, metaclip_global_text_features, cfg_scale:float,cfg_dropout_prob:float,scale_phi:float) -> torch.Tensor:
        """
        latent: (B, N, C) 
        vf: (B, T, C_V)
        t: (B,)
        """
        # breakpoint()
        # print(f'cfg_scale: {cfg_scale}, cfg_dropout_prob: {cfg_dropout_prob}, scale_phi: {scale_phi}')
        if self.use_inpaint and inpaint_masked_input is None:
            inpaint_masked_input = torch.zeros_like(latent, device=latent.device)
        latent = latent.permute(0, 2, 1)

        if cfg_dropout_prob > 0.0:
            if inpaint_masked_input is not None:
                null_embed = torch.zeros_like(inpaint_masked_input,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((inpaint_masked_input.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                inpaint_masked_input = torch.where(dropout_mask, null_embed, inpaint_masked_input)

            null_embed = torch.zeros_like(clip_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((clip_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # clip_f = torch.where(dropout_mask, null_embed, clip_f)
            clip_f = torch.where(dropout_mask, self.empty_clip_feat, clip_f)
            null_embed = torch.zeros_like(sync_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((sync_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # sync_f = torch.where(dropout_mask, null_embed, sync_f)
            sync_f = torch.where(dropout_mask, self.empty_sync_feat, sync_f)
            null_embed = torch.zeros_like(text_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((text_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # text_f = torch.where(dropout_mask, null_embed, text_f)
            text_f = torch.where(dropout_mask, self.empty_string_feat, text_f)
            if t5_features is not None:
                null_embed = torch.zeros_like(t5_features,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((t5_features.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                # t5_features = torch.where(dropout_mask, null_embed, t5_features)
                t5_features = torch.where(dropout_mask, self.empty_t5_feat, t5_features)
            if metaclip_global_text_features is not None:
                null_embed = torch.zeros_like(metaclip_global_text_features,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((metaclip_global_text_features.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                metaclip_global_text_features = torch.where(dropout_mask, null_embed, metaclip_global_text_features)
            # null_embed = torch.zeros_like(clip_f_c,device=latent.device)
            # dropout_mask = torch.bernoulli(torch.full((clip_f_c.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # clip_f_c = torch.where(dropout_mask, null_embed, clip_f_c)
            # null_embed = torch.zeros_like(text_f_c,device=latent.device)
            # dropout_mask = torch.bernoulli(torch.full((text_f_c.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # text_f_c = torch.where(dropout_mask, null_embed, text_f_c)

        if cfg_scale != 1.0:
            # empty_conditions = self.get_empty_conditions(latent.shape[0])
            # breakpoint()
            bsz = latent.shape[0]
            latent = torch.cat([latent,latent], dim=0)
            if inpaint_masked_input is not None:
                empty_inpaint_masked_input = torch.zeros_like(inpaint_masked_input, device=latent.device)
                inpaint_masked_input = torch.cat([inpaint_masked_input,empty_inpaint_masked_input], dim=0)
            t = torch.cat([t, t], dim=0)
            empty_clip_f = torch.zeros_like(clip_f, device=latent.device)
            empty_sync_f = torch.zeros_like(sync_f, device=latent.device)
            empty_text_f = torch.zeros_like(text_f, device=latent.device)

            # clip_f = torch.cat([clip_f,empty_clip_f], dim=0)
            # sync_f = torch.cat([sync_f,empty_sync_f], dim=0)
            # text_f = torch.cat([text_f,empty_text_f], dim=0)
            clip_f = safe_cat(clip_f,self.get_empty_clip_sequence(bsz), dim=0, match_dim=1)
            sync_f = safe_cat(sync_f,self.get_empty_sync_sequence(bsz), dim=0, match_dim=1)
            text_f = safe_cat(text_f,self.get_empty_string_sequence(bsz), dim=0, match_dim=1)
            if t5_features is not None:
                empty_t5_features = torch.zeros_like(t5_features, device=latent.device)
                # t5_features = torch.cat([t5_features,empty_t5_features], dim=0)
                t5_features = torch.cat([t5_features,self.get_empty_t5_sequence(bsz)], dim=0)
            if metaclip_global_text_features is not None:
                empty_metaclip_global_text_features = torch.zeros_like(metaclip_global_text_features, device=latent.device)
                metaclip_global_text_features = torch.cat([metaclip_global_text_features,empty_metaclip_global_text_features], dim=0)
            # metaclip_global_text_features = torch.cat([metaclip_global_text_features,metaclip_global_text_features], dim=0)
            # clip_f_c = torch.cat([clip_f_c,empty_clip_f_c], dim=0)
            # text_f_c = torch.cat([text_f_c,empty_text_f_c], dim=0)

        conditions = self.preprocess_conditions(clip_f, sync_f, text_f, t5_features, metaclip_global_text_features)
        flow = self.predict_flow(latent, t, conditions, inpaint_masked_input, cfg_scale,cfg_dropout_prob,scale_phi)
        if cfg_scale != 1.0:
            cond_output, uncond_output = torch.chunk(flow, 2, dim=0)
            cfg_output = uncond_output + (cond_output - uncond_output) * cfg_scale
            if scale_phi != 0.0:
                cond_out_std = cond_output.std(dim=1, keepdim=True)
                out_cfg_std = cfg_output.std(dim=1, keepdim=True)
                flow = scale_phi * (cfg_output * (cond_out_std/out_cfg_std)) + (1-scale_phi) * cfg_output
            else:
                flow = cfg_output
        flow = flow.permute(0, 2, 1)
        return flow

    def get_empty_string_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_string_feat.unsqueeze(0).expand(bs, -1, -1)

    def get_empty_t5_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_t5_feat.unsqueeze(0).expand(bs, -1, -1)

    def get_empty_clip_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_clip_feat.unsqueeze(0).expand(bs, self._clip_seq_len, -1)

    def get_empty_sync_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_sync_feat.unsqueeze(0).expand(bs, self._sync_seq_len, -1)

    def get_empty_conditions(
            self,
            bs: int,
            *,
            negative_text_features: Optional[torch.Tensor] = None) -> PreprocessedConditions:
        if negative_text_features is not None:
            empty_text = negative_text_features
        else:
            empty_text = self.get_empty_string_sequence(1)

        empty_clip = self.get_empty_clip_sequence(1)
        empty_sync = self.get_empty_sync_sequence(1)
        conditions = self.preprocess_conditions(empty_clip, empty_sync, empty_text)
        conditions.clip_f = conditions.clip_f.expand(bs, -1, -1)
        conditions.sync_f = conditions.sync_f.expand(bs, -1, -1)
        conditions.clip_f_c = conditions.clip_f_c.expand(bs, -1)
        if negative_text_features is None:
            conditions.text_f = conditions.text_f.expand(bs, -1, -1)
            conditions.text_f_c = conditions.text_f_c.expand(bs, -1)

        return conditions

    def load_weights(self, src_dict) -> None:
        if 't_embed.freqs' in src_dict:
            del src_dict['t_embed.freqs']
        if 'latent_rot' in src_dict:
            del src_dict['latent_rot']
        if 'clip_rot' in src_dict:
            del src_dict['clip_rot']

        self.load_state_dict(src_dict, strict=True)

    @property
    def device(self) -> torch.device:
        return self.empty_clip_feat.device

    @property
    def latent_seq_len(self) -> int:
        return self._latent_seq_len

    @property
    def clip_seq_len(self) -> int:
        return self._clip_seq_len

    @property
    def sync_seq_len(self) -> int:
        return self._sync_seq_len



class MMTPmodule(MMmodule):
    def __init__(self,
                 *,
                 latent_dim: int,
                 clip_dim: int,
                 sync_dim: int,
                 text_dim: int,
                 hidden_dim: int,
                 depth: int,
                 fused_depth: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int,
                 clip_seq_len: int,
                 sync_seq_len: int,
                 text_seq_len: int = 77,
                 latent_mean: Optional[torch.Tensor] = None,
                 latent_std: Optional[torch.Tensor] = None,
                 empty_string_feat: Optional[torch.Tensor] = None,
                 v2: bool = False,
                 kernel_size: int = 7,
                 sync_kernel: int = 7,
                 use_inpaint: bool = False,
                 use_mlp: bool = False,
                 cross_attend: bool = False,
                 add_video: bool = False,
                 triple_fusion: bool = False,
                 gated_video: bool = False,
                 # Add your own parameters for MMTPmodule below
                 extra_param: Optional[int] = None
                 ) -> None:
        # Call the parent class initializer with all original args
        super().__init__(latent_dim=latent_dim,
                         clip_dim=clip_dim,
                         sync_dim=sync_dim,
                         text_dim=text_dim,
                         hidden_dim=hidden_dim,
                         depth=depth,
                         fused_depth=fused_depth,
                         num_heads=num_heads,
                         mlp_ratio=mlp_ratio,
                         latent_seq_len=latent_seq_len,
                         clip_seq_len=clip_seq_len,
                         sync_seq_len=sync_seq_len,
                         text_seq_len=text_seq_len,
                         latent_mean=latent_mean,
                         latent_std=latent_std,
                         empty_string_feat=empty_string_feat,
                         v2=v2,
                         kernel_size=kernel_size,
                         sync_kernel=sync_kernel,
                         use_inpaint=use_inpaint,
                         use_mlp=use_mlp,
                         cross_attend=cross_attend,
                         add_video=add_video,
                         triple_fusion=triple_fusion,
                         gated_video=gated_video)

    def preprocess_conditions(self, clip_f: torch.Tensor, sync_f: torch.Tensor,
                              text_f: torch.Tensor, t5_features: torch.Tensor, metaclip_global_text_features: torch.Tensor) -> PreprocessedConditions:
        """
        cache computations that do not depend on the latent/time step
        i.e., the features are reused over steps during inference
        """
        # breakpoint()
        assert clip_f.shape[1] == self._clip_seq_len, f'{clip_f.shape=} {self._clip_seq_len=}'
        assert sync_f.shape[1] == self._sync_seq_len, f'{sync_f.shape=} {self._sync_seq_len=}'
        assert text_f.shape[1] == self._text_seq_len, f'{text_f.shape=} {self._text_seq_len=}'

        bs = clip_f.shape[0]

        # B * num_segments (24) * 8 * 768
        num_sync_segments = self._sync_seq_len // 8
        sync_f = sync_f.view(bs, num_sync_segments, 8, -1) + self.sync_pos_emb
        sync_f = sync_f.flatten(1, 2)  # (B, VN, D)

        # extend vf to match x
        clip_f = self.clip_input_proj(clip_f)  # (B, VN, D)
        sync_f = self.sync_input_proj(sync_f)  # (B, VN, D)

        if t5_features is not None:

            if metaclip_global_text_features is not None:
                text_f_c = self.text_cond_proj(metaclip_global_text_features)  # (B, D)
            else:
                text_f_c = self.text_cond_proj(text_f.mean(dim=1))  # (B, D)
            # 计算填充长度
            padding_size = t5_features.size(2) - text_f.size(2)  # 渴望填充的数量
            # 当确实需要填充的时候，确保填充是正数
            if padding_size > 0:
                # 填充 text_f 的特征维度两侧
                text_f = F.pad(text_f, pad=(0, padding_size), mode='constant', value=0)  # 在最后一个维度上进行填充
            else:
                text_f = text_f  # 如果填充长度不是正数，则不需要填充
            text_concat = torch.cat((text_f, t5_features), dim=1)
            text_f = self.text_input_proj(text_concat)  # (B, VN, D)
        else:
            if metaclip_global_text_features is not None:
                text_f_c = self.text_cond_proj(metaclip_global_text_features)  # (B, D)
            else:
                text_f_c = self.text_cond_proj(text_f.mean(dim=1))  # (B, D)
            
            padding_size = self.text_input_proj[0].in_features - text_f.size(2)
            if padding_size > 0:
                # 填充 text_f 的特征维度两侧
                text_f = F.pad(text_f, pad=(0, padding_size), mode='constant', value=0)

            text_f = self.text_input_proj(text_f)  # (B, VN, D)

        # upsample the sync features to match the audio
        sync_f = sync_f.transpose(1, 2)  # (B, D, VN)
        # sync_f = resample(sync_f, self._latent_seq_len)
        sync_f = F.interpolate(sync_f, size=self._latent_seq_len, mode='nearest-exact')
        sync_f = sync_f.transpose(1, 2)  # (B, N, D)

        # get conditional features from the clip side
        clip_f_c = self.clip_cond_proj(clip_f.mean(dim=1))  # (B, D)

        return PreprocessedConditions(clip_f=clip_f,
                                      sync_f=sync_f,
                                      text_f=text_f,
                                      clip_f_c=clip_f_c,
                                      text_f_c=text_f_c)


    def prepare_timing_control_inputs(
        self, 
        latent: torch.Tensor,
        timing_plan: list[list[tuple[int, int]]],
        event_t5_features: list[torch.Tensor],
        cfg_scale: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        整理 latent, t5_features，并生成事件级 float attention mask。支持 CFG。
        不再使用 pad_sequence，因为所有长度都是一致的。

        Returns:
            latents_padded: [N_total * 2, T_total, C] if cfg else [N_total, T_total, C]
            t5_padded:      [N_total * 2, L, C]
            event_mask:     [N_total * 2, T_total]
            batch_indices:  [N_total * 2]，表示每个事件属于哪个 batch
        """
        cond_latents = []
        cond_feats = []
        cond_masks = []
        cond_batch_indices = []

        uncond_latents = []
        uncond_feats = []
        uncond_masks = []
        uncond_batch_indices = []

        T_total = latent.shape[1]
        D = latent.shape[2]

        for b in range(len(timing_plan)):
            plan = timing_plan[b]
            t5_b = event_t5_features[b]            # (N_event, L, C)
            latent_b = latent[b]             # (T_total, C)

            for i, (s, e) in enumerate(plan):
                # s = s.item()
                # e = e.item()

                lat_seg = torch.zeros(T_total, D, device=latent.device)
                lat_seg[s:e] = latent_b[s:e]

                mask = torch.full((T_total,), float('-inf'), device=latent.device)
                mask[s:e] = 0.0

                t5_seg = t5_b[i].to(latent.device)  # (L, C)

                # Conditional version
                cond_latents.append(lat_seg)
                cond_feats.append(t5_seg)
                cond_masks.append(mask)
                cond_batch_indices.append(b)

                # Unconditional version (CFG)
                if cfg_scale != 1.0:
                    empty_t5 = self.get_empty_t5_sequence(1)[0]  # (L, C)
                    uncond_latents.append(lat_seg)
                    uncond_feats.append(empty_t5)
                    uncond_masks.append(mask)
                    uncond_batch_indices.append(b)

        # Final stacking
        all_latents = cond_latents + uncond_latents
        all_feats = cond_feats + uncond_feats
        all_masks = cond_masks + uncond_masks
        all_batch_indices = cond_batch_indices + uncond_batch_indices  # [N_total * 2]

        latents_padded = torch.stack(all_latents, dim=0)    # [N_total * 2, T_total, C]
        t5_padded = torch.stack(all_feats, dim=0)           # [N_total * 2, L, C]
        event_mask = torch.stack(all_masks, dim=0)          # [N_total * 2, T_total]
        batch_indices = torch.tensor(all_batch_indices, device=latent.device, dtype=torch.long)

        return latents_padded, t5_padded, event_mask, batch_indices

    def select_conditions_by_indices(
        self,
        conditions: PreprocessedConditions,
        t: torch.Tensor,
        batch_indices: torch.Tensor,
        cfg_scale: float = 1.0,   # 新增
    ) -> tuple[PreprocessedConditions, torch.Tensor]:
        """
        当 cfg_scale <= 1：视为无 CFG，输入期望 [B, ...]，输出 [N, ...]
        当 cfg_scale > 1 ：视为开启 CFG，输入期望 [2B, ...]，输出 [2N, ...]（cond + uncond）
        """

        total_available = conditions.clip_f.shape[0]
        if t.shape[0] != total_available:
            raise ValueError(f"Expected t.shape[0] == {total_available}, but got {t.shape[0]}")

        # -------- 无 CFG 分支：只选 cond，保持和训练期一致 --------
        if cfg_scale <= 1.0:
            # 这里 batch_indices 长度就是 N
            idx = batch_indices
            if idx.numel() == 0:
                # 返回空 batch，形状对齐
                return PreprocessedConditions(
                    clip_f   = conditions.clip_f[:0],
                    sync_f   = conditions.sync_f[:0],
                    text_f   = conditions.text_f[:0],
                    clip_f_c = conditions.clip_f_c[:0],
                    text_f_c = conditions.text_f_c[:0],
                ), t[:0]

            if idx.max().item() >= total_available:
                raise IndexError(f"batch_indices contains max index = {idx.max().item()}, but only {total_available} samples available")

            conditions_exp = PreprocessedConditions(
                clip_f   = conditions.clip_f[idx],
                sync_f   = conditions.sync_f[idx],
                text_f   = conditions.text_f[idx],
                clip_f_c = conditions.clip_f_c[idx],
                text_f_c = conditions.text_f_c[idx],
            )
            t_exp = t[idx]
            return conditions_exp, t_exp

        # -------- 开 CFG 分支：需要 [cond; uncond] 成对 --------
        if total_available % 2 != 0:
            raise ValueError(f"CFG enabled: expected even number of conditions (2B), got {total_available}")

        B = total_available // 2
        if batch_indices.numel() % 2 != 0:
            raise ValueError(f"CFG enabled: expected even number of batch_indices (2N), got {batch_indices.numel()}")

        N_total = batch_indices.shape[0] // 2
        if batch_indices.max().item() >= B:
            raise IndexError(f"batch_indices contains max index = {batch_indices.max().item()}, but only {B} cond/uncond samples available")

        # 前半 cond，后半 uncond
        cond_indices = batch_indices[:N_total]
        uncond_indices = batch_indices[N_total:]

        cond_part = PreprocessedConditions(
            clip_f   = conditions.clip_f[:B],
            sync_f   = conditions.sync_f[:B],
            text_f   = conditions.text_f[:B],
            clip_f_c = conditions.clip_f_c[:B],
            text_f_c = conditions.text_f_c[:B],
        )
        uncond_part = PreprocessedConditions(
            clip_f   = conditions.clip_f[B:],
            sync_f   = conditions.sync_f[B:],
            text_f   = conditions.text_f[B:],
            clip_f_c = conditions.clip_f_c[B:],
            text_f_c = conditions.text_f_c[B:],
        )

        cond_selected = PreprocessedConditions(
            clip_f   = cond_part.clip_f[cond_indices],
            sync_f   = cond_part.sync_f[cond_indices],
            text_f   = cond_part.text_f[cond_indices],
            clip_f_c = cond_part.clip_f_c[cond_indices],
            text_f_c = cond_part.text_f_c[cond_indices],
        )
        uncond_selected = PreprocessedConditions(
            clip_f   = uncond_part.clip_f[uncond_indices],
            sync_f   = uncond_part.sync_f[uncond_indices],
            text_f   = uncond_part.text_f[uncond_indices],
            clip_f_c = uncond_part.clip_f_c[uncond_indices],
            text_f_c = uncond_part.text_f_c[uncond_indices],
        )

        conditions_exp = PreprocessedConditions(
            clip_f   = torch.cat([cond_selected.clip_f,   uncond_selected.clip_f],   dim=0),
            sync_f   = torch.cat([cond_selected.sync_f,   uncond_selected.sync_f],   dim=0),
            text_f   = torch.cat([cond_selected.text_f,   uncond_selected.text_f],   dim=0),
            clip_f_c = torch.cat([cond_selected.clip_f_c, uncond_selected.clip_f_c], dim=0),
            text_f_c = torch.cat([cond_selected.text_f_c, uncond_selected.text_f_c], dim=0),
        )

        t_exp = torch.cat([t[:B][cond_indices], t[B:][uncond_indices]], dim=0)  # [2N]
        return conditions_exp, t_exp

    def predict_flow(self, latent: torch.Tensor, t: torch.Tensor,
                     conditions: PreprocessedConditions, inpaint_masked_input=None, cfg_scale:float=1.0,cfg_dropout_prob:float=0.0,scale_phi:float=0.0,
                     tp_features=None, use_cross_attn=False, mask=None) -> torch.Tensor:
        """
        for non-cacheable computations
        """
        # print(f'cfg_scale: {cfg_scale}, cfg_dropout_prob: {cfg_dropout_prob}, scale_phi: {scale_phi}')
        assert latent.shape[1] == self._latent_seq_len, f'{latent.shape=} {self._latent_seq_len=}'
        empty_conditions = None
        if inpaint_masked_input is not None:
            inpaint_masked_input = inpaint_masked_input.transpose(1,2)
        clip_f = conditions.clip_f
        sync_f = conditions.sync_f
        text_f = conditions.text_f
        clip_f_c = conditions.clip_f_c
        text_f_c = conditions.text_f_c
            
        # breakpoint()
        if inpaint_masked_input is not None:
            latent = torch.cat([latent,inpaint_masked_input],dim=2)
        latent = self.audio_input_proj(latent)  # (B, N, D)
        global_c = self.global_cond_mlp(clip_f_c + text_f_c)  # (B, D)
        # global_c = text_f_c
        #print(f"[DEBUG] t_emb.shape = {self.t_embed(t).shape}, global_c.shape = {global_c.shape}")
        global_c = self.t_embed(t).unsqueeze(1) + global_c.unsqueeze(1)  # (B, D)
        extended_c = global_c + sync_f

        for block in self.joint_blocks:
            latent, clip_f, text_f = block(latent, clip_f, text_f, global_c, extended_c, self.latent_rot, self.clip_rot)  # (B, N, D)
        if self.add_video:
            if clip_f.shape[1] != latent.shape[1]:
                clip_f = resample(clip_f, latent)

            if self.triple_fusion:
                text_f = torch.mean(text_f, dim=1, keepdim=True) # (bsz, 1, D)
                text_f = text_f.expand(-1,latent.shape[1], -1) # (T_audio, D)
                fusion = torch.concat((latent, clip_f, text_f),dim=-1)
                gate_v = self.gated_mlp_v(fusion)
                gate_t = self.gated_mlp_t(fusion)
                # modulated_latent = gate * latent # 非对称设计
                latent = latent + gate_v * clip_f + gate_t * text_f
            elif self.gated_video:
                fusion = torch.concat((latent, clip_f),dim=-1)
                gate = self.gated_mlp(fusion)
                modulated_latent = gate * latent # 非对称设计
                latent = latent + modulated_latent
            else:
                latent = latent + clip_f
        
        for block in self.fused_blocks:
            if self.cross_attend and use_cross_attn:
                # latent = block(latent, extended_c, self.latent_rot, context=text_f)
                latent = block(latent, extended_c, self.latent_rot, context=tp_features, mask=mask)
            else:
                latent = block(latent, extended_c, self.latent_rot)

        # should be extended_c; this is a minor implementation error #55
        flow = self.final_layer(latent, extended_c)  # (B, N, out_dim), remove t
        return flow

    def apply_cfg(
        self,
        flow: torch.Tensor,
        cfg_scale: float = 1.0,
        scale_phi: float = 0.0
    ) -> torch.Tensor:
        """
        应用 classifier-free guidance (CFG) 与可选的 scale_phi 标准差归一化，并转置为 [B, C, T]。
        
        参数:
            flow (Tensor): shape = [2N, T, C]，前 N 为 cond，后 N 为 uncond
            cfg_scale (float): CFG 引导强度（默认 1.0 = 无引导）
            scale_phi (float): 是否进行标准差归一化，范围 [0, 1]

        返回:
            Tensor: shape = [N or 2N, C, T]
        """
        if cfg_scale != 1.0:
            cond_output, uncond_output = torch.chunk(flow, 2, dim=0)
            cfg_output = uncond_output + (cond_output - uncond_output) * cfg_scale

            if scale_phi != 0.0:
                cond_out_std = cond_output.std(dim=1, keepdim=True)
                out_cfg_std = cfg_output.std(dim=1, keepdim=True)
                cfg_output = scale_phi * (cfg_output * (cond_out_std / out_cfg_std)) + \
                             (1 - scale_phi) * cfg_output

            flow = cfg_output

        return flow.permute(0, 2, 1)  # [B, T, C] -> [B, C, T]

    def forward(self, latent: torch.Tensor, t: torch.Tensor, clip_f: torch.Tensor, sync_f: torch.Tensor, text_f: torch.Tensor, 
                timing_plan: list[tuple[int,int]],     # [(s0,e0), (s1,e1), ...]
                # sub_prompts: list[torch.Tensor],       # (k, text_seq_len, text_dim)
                inpaint_masked_input, event_t5_features, t5_features, metaclip_global_text_features, cfg_scale:float,cfg_dropout_prob:float,scale_phi:float, alpha=0.3) -> torch.Tensor:
        """
        latent: (B, N, C)
        vf: (B, T, C_V)
        t: (B,)
        """
        # breakpoint()
        # print(f'cfg_scale: {cfg_scale}, cfg_dropout_prob: {cfg_dropout_prob}, scale_phi: {scale_phi}')
        if self.use_inpaint and inpaint_masked_input is None:
            inpaint_masked_input = torch.zeros_like(latent, device=latent.device)
        latent = latent.permute(0, 2, 1)

        if timing_plan:
            latents_padded, t5_padded, event_mask, batch_indices = self.prepare_timing_control_inputs(latent, timing_plan, event_t5_features, cfg_scale)
        else:
            t5_padded = None


        if cfg_dropout_prob > 0.0:
            if inpaint_masked_input is not None:
                null_embed = torch.zeros_like(inpaint_masked_input,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((inpaint_masked_input.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                inpaint_masked_input = torch.where(dropout_mask, null_embed, inpaint_masked_input)

            null_embed = torch.zeros_like(clip_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((clip_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # clip_f = torch.where(dropout_mask, null_embed, clip_f)
            clip_f = torch.where(dropout_mask, self.empty_clip_feat, clip_f)
            null_embed = torch.zeros_like(sync_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((sync_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # sync_f = torch.where(dropout_mask, null_embed, sync_f)
            sync_f = torch.where(dropout_mask, self.empty_sync_feat, sync_f)
            null_embed = torch.zeros_like(text_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((text_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # text_f = torch.where(dropout_mask, null_embed, text_f)
            text_f = torch.where(dropout_mask, self.empty_string_feat, text_f)
            if t5_features is not None:
                null_embed = torch.zeros_like(t5_features,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((t5_features.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                # t5_features = torch.where(dropout_mask, null_embed, t5_features)
                t5_features = torch.where(dropout_mask, self.empty_t5_feat, t5_features)
            if t5_padded is not None:
                p = cfg_dropout_prob
                E, L, C = t5_padded.shape
                mask = torch.bernoulli(
                    torch.full((E, 1, 1), p, device=t5_padded.device, dtype=t5_padded.dtype)
                ).bool()

                t5_padded = torch.where(mask, self.empty_t5_feat.unsqueeze(0), t5_padded)
            if metaclip_global_text_features is not None:
                null_embed = torch.zeros_like(metaclip_global_text_features,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((metaclip_global_text_features.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                metaclip_global_text_features = torch.where(dropout_mask, null_embed, metaclip_global_text_features)
            # null_embed = torch.zeros_like(clip_f_c,device=latent.device)
            # dropout_mask = torch.bernoulli(torch.full((clip_f_c.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # clip_f_c = torch.where(dropout_mask, null_embed, clip_f_c)
            # null_embed = torch.zeros_like(text_f_c,device=latent.device)
            # dropout_mask = torch.bernoulli(torch.full((text_f_c.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # text_f_c = torch.where(dropout_mask, null_embed, text_f_c)


        if cfg_scale != 1.0:
            N = batch_indices.numel() // 2
            assert torch.equal(batch_indices[:N].cpu().sort().values, batch_indices[N:].cpu().sort().values)
            # empty_conditions = self.get_empty_conditions(latent.shape[0])
            # breakpoint()
            bsz = latent.shape[0]
            latent = torch.cat([latent,latent], dim=0)
            if inpaint_masked_input is not None:
                empty_inpaint_masked_input = torch.zeros_like(inpaint_masked_input, device=latent.device)
                inpaint_masked_input = torch.cat([inpaint_masked_input,empty_inpaint_masked_input], dim=0)
            t = torch.cat([t, t], dim=0)
            empty_clip_f = torch.zeros_like(clip_f, device=latent.device)
            empty_sync_f = torch.zeros_like(sync_f, device=latent.device)
            empty_text_f = torch.zeros_like(text_f, device=latent.device)

            # clip_f = torch.cat([clip_f,empty_clip_f], dim=0)
            # sync_f = torch.cat([sync_f,empty_sync_f], dim=0)
            # text_f = torch.cat([text_f,empty_text_f], dim=0)
            clip_f = safe_cat(clip_f,self.get_empty_clip_sequence(bsz), dim=0, match_dim=1)
            sync_f = safe_cat(sync_f,self.get_empty_sync_sequence(bsz), dim=0, match_dim=1)
            text_f = safe_cat(text_f,self.get_empty_string_sequence(bsz), dim=0, match_dim=1)
            if t5_features is not None:
                empty_t5_features = torch.zeros_like(t5_features, device=latent.device)
                # t5_features = torch.cat([t5_features,empty_t5_features], dim=0)
                t5_features = torch.cat([t5_features,self.get_empty_t5_sequence(bsz)], dim=0)
            if metaclip_global_text_features is not None:
                empty_metaclip_global_text_features = torch.zeros_like(metaclip_global_text_features, device=latent.device)
                metaclip_global_text_features = torch.cat([metaclip_global_text_features,empty_metaclip_global_text_features], dim=0)
            # metaclip_global_text_features = torch.cat([metaclip_global_text_features,metaclip_global_text_features], dim=0)
            # clip_f_c = torch.cat([clip_f_c,empty_clip_f_c], dim=0)
            # text_f_c = torch.cat([text_f_c,empty_text_f_c], dim=0)


        # conditions = self.preprocess_conditions(clip_f, sync_f, text_f, t5_features, metaclip_global_text_features)
        conditions = self.preprocess_conditions(clip_f, sync_f, text_f, t5_features, metaclip_global_text_features)
        base_flow = self.predict_flow(latent, t, conditions, inpaint_masked_input, cfg_scale,cfg_dropout_prob,scale_phi)
        base_flow = self.apply_cfg(base_flow, cfg_scale=cfg_scale, scale_phi=scale_phi)

        # time plan latent segments
        conditions_exp, t_exp = self.select_conditions_by_indices(conditions, t, batch_indices, cfg_scale)
        tp_flow = self.predict_flow(latents_padded, t_exp, conditions_exp, inpaint_masked_input, cfg_scale,cfg_dropout_prob,scale_phi, 
                                    tp_features=t5_padded, use_cross_attn=True, mask=event_mask)
        tp_flow = self.apply_cfg(tp_flow, cfg_scale=cfg_scale, scale_phi=scale_phi)
        
        N = tp_flow.shape[0]
        cond_batch_indices = batch_indices[:N]  # [N]
        mask_cond = event_mask[:N]
        W_i = (mask_cond == 0.0).to(dtype=base_flow.dtype, device=base_flow.device).unsqueeze(1)

        # 按 base 样本聚合 timing 轨道：Σ (W_i * tp_flow_i) 与 Σ W_i
        o_timing_sum = torch.zeros_like(base_flow)     # [B, C, T]
        W_sum        = torch.zeros_like(base_flow[:, :1, :])  # [B, 1, T]

        for i in range(N):
            b = cond_batch_indices[i].item()   # 该事件属于的 batch 样本
            o_timing_sum[b] = o_timing_sum[b] + W_i[i] * tp_flow[i]
            W_sum[b]        = W_sum[b]        + W_i[i]

        # 允许偶发重叠：对 o_timing 做按 ΣW 归一；用于门控的 W 再 clip 到 [0,1]
        o_timing_norm = torch.where(W_sum > 0, o_timing_sum / (W_sum + 1e-8), o_timing_sum)  # [B, C, T]
        W = W_sum.clamp_(0.0, 1.0)  # [B, 1, T]  窗外=0，窗内=1（若你做了软边界，这里会是 0~1）

        # 逐时刻 LERP（增量门控）：窗外不变，窗内做 base + alpha*timing
        fused_flow = base_flow + alpha * W * (o_timing_norm - base_flow)  # [B, C, T]

        return fused_flow



        # fused_flow = base_flow.clone()
        # # 累加事件影响
        # for i in range(N):
        #     b = cond_batch_indices[i].item()
        #     fused_flow[b] = fused_flow[b] + alpha * tp_flow[i]

        # return fused_flow



@dataclass
class _DAACGroup:
    """记录一组(1+k)的索引与 (s,e) """
    base_row: int
    sub_rows: List[int]
    window_slices: List[Tuple[int,int]]  # 与 sub_rows 一一对应
    alpha: float = 0.35

class MMDAACmodule(MMmodule):
    def __init__(self,
                 *,
                 latent_dim: int,
                 clip_dim: int,
                 sync_dim: int,
                 text_dim: int,
                 hidden_dim: int,
                 depth: int,
                 fused_depth: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int,
                 clip_seq_len: int,
                 sync_seq_len: int,
                 text_seq_len: int = 77,
                 latent_mean: Optional[torch.Tensor] = None,
                 latent_std: Optional[torch.Tensor] = None,
                 empty_string_feat: Optional[torch.Tensor] = None,
                 v2: bool = False,
                 daac: bool = True,
                 kernel_size: int = 7,
                 sync_kernel: int = 7,
                 use_inpaint: bool = False,
                 use_mlp: bool = False,
                 cross_attend: bool = False,
                 add_video: bool = False,
                 triple_fusion: bool = False,
                 gated_video: bool = False,
                 # Add your own parameters for MMTPmodule below
                 extra_param: Optional[int] = None
                 ) -> None:
        # Call the parent class initializer with all original args
        super().__init__(latent_dim=latent_dim,
                         clip_dim=clip_dim,
                         sync_dim=sync_dim,
                         text_dim=text_dim,
                         hidden_dim=hidden_dim,
                         depth=depth,
                         fused_depth=fused_depth,
                         num_heads=num_heads,
                         mlp_ratio=mlp_ratio,
                         latent_seq_len=latent_seq_len,
                         clip_seq_len=clip_seq_len,
                         sync_seq_len=sync_seq_len,
                         text_seq_len=text_seq_len,
                         latent_mean=latent_mean,
                         latent_std=latent_std,
                         empty_string_feat=empty_string_feat,
                         v2=v2,
                         kernel_size=kernel_size,
                         sync_kernel=sync_kernel,
                         use_inpaint=use_inpaint,
                         use_mlp=use_mlp,
                         cross_attend=cross_attend,
                         daac=daac,
                         add_video=add_video,
                         triple_fusion=triple_fusion,
                         gated_video=gated_video)


    def predict_flow(self, latent: torch.Tensor, t: torch.Tensor,
                     conditions: PreprocessedConditions, inpaint_masked_input=None, cfg_scale:float=1.0,cfg_dropout_prob:float=0.0,scale_phi:float=0.0
                     ) -> torch.Tensor:
        """
        for non-cacheable computations
        """
        # print(f'cfg_scale: {cfg_scale}, cfg_dropout_prob: {cfg_dropout_prob}, scale_phi: {scale_phi}')
        assert latent.shape[1] == self._latent_seq_len, f'{latent.shape=} {self._latent_seq_len=}'
        empty_conditions = None
        if inpaint_masked_input is not None:
            inpaint_masked_input = inpaint_masked_input.transpose(1,2)
        clip_f = conditions.clip_f
        sync_f = conditions.sync_f
        text_f = conditions.text_f
        clip_f_c = conditions.clip_f_c
        text_f_c = conditions.text_f_c
            
        # breakpoint()
        if inpaint_masked_input is not None:
            latent = torch.cat([latent,inpaint_masked_input],dim=2)
        latent = self.audio_input_proj(latent)  # (B, N, D)
        global_c = self.global_cond_mlp(clip_f_c + text_f_c)  # (B, D)
        # global_c = text_f_c
        #print(f"[DEBUG] t_emb.shape = {self.t_embed(t).shape}, global_c.shape = {global_c.shape}")
        global_c = self.t_embed(t).unsqueeze(1) + global_c.unsqueeze(1)  # (B, D)
        extended_c = global_c + sync_f

        for block in self.joint_blocks:
            latent, clip_f, text_f = block(latent, clip_f, text_f, global_c, extended_c,
                                           self.latent_rot, self.clip_rot)  # (B, N, D)
        if self.add_video:
            if clip_f.shape[1] != latent.shape[1]:
                clip_f = resample(clip_f, latent)

            if self.triple_fusion:
                text_f = torch.mean(text_f, dim=1, keepdim=True) # (bsz, 1, D)
                text_f = text_f.expand(-1,latent.shape[1], -1) # (T_audio, D)
                fusion = torch.concat((latent, clip_f, text_f),dim=-1)
                gate_v = self.gated_mlp_v(fusion)
                gate_t = self.gated_mlp_t(fusion)
                # modulated_latent = gate * latent # 非对称设计
                latent = latent + gate_v * clip_f + gate_t * text_f
            elif self.gated_video:
                fusion = torch.concat((latent, clip_f),dim=-1)
                gate = self.gated_mlp(fusion)
                modulated_latent = gate * latent # 非对称设计
                latent = latent + modulated_latent
            else:
                latent = latent + clip_f
        
        for block in self.fused_blocks:
            if self.cross_attend:
                # latent = block(latent, extended_c, self.latent_rot, context=text_f)
                latent = block(latent, extended_c, self.latent_rot, context=text_f)
            else:
                latent = block(latent, extended_c, self.latent_rot)

        # should be extended_c; this is a minor implementation error #55
        flow = self.final_layer(latent, extended_c)  # (B, N, out_dim), remove t
        return flow


    def preprocess_conditions(self, clip_f: torch.Tensor, sync_f: torch.Tensor,
                              text_f: torch.Tensor, t5_features: torch.Tensor, metaclip_global_text_features: torch.Tensor) -> PreprocessedConditions:
        """
        cache computations that do not depend on the latent/time step
        i.e., the features are reused over steps during inference
        """
        # breakpoint()
        assert clip_f.shape[1] == self._clip_seq_len, f'{clip_f.shape=} {self._clip_seq_len=}'
        assert sync_f.shape[1] == self._sync_seq_len, f'{sync_f.shape=} {self._sync_seq_len=}'
        assert text_f.shape[1] == self._text_seq_len, f'{text_f.shape=} {self._text_seq_len=}'

        bs = clip_f.shape[0]

        # B * num_segments (24) * 8 * 768
        num_sync_segments = self._sync_seq_len // 8
        sync_f = sync_f.view(bs, num_sync_segments, 8, -1) + self.sync_pos_emb
        sync_f = sync_f.flatten(1, 2)  # (B, VN, D)

        # extend vf to match x
        clip_f = self.clip_input_proj(clip_f)  # (B, VN, D)
        sync_f = self.sync_input_proj(sync_f)  # (B, VN, D)

        if t5_features is not None:

            if metaclip_global_text_features is not None:
                text_f_c = self.text_cond_proj(metaclip_global_text_features)  # (B, D)
            else:
                text_f_c = self.text_cond_proj(text_f.mean(dim=1))  # (B, D)
            # 计算填充长度
            padding_size = t5_features.size(2) - text_f.size(2)  # 渴望填充的数量
            # 当确实需要填充的时候，确保填充是正数
            if padding_size > 0:
                # 填充 text_f 的特征维度两侧
                text_f = F.pad(text_f, pad=(0, padding_size), mode='constant', value=0)  # 在最后一个维度上进行填充
            else:
                text_f = text_f  # 如果填充长度不是正数，则不需要填充
            text_concat = torch.cat((text_f, t5_features), dim=1)
            text_f = self.text_input_proj(text_concat)  # (B, VN, D)
        else:
            if metaclip_global_text_features is not None:
                text_f_c = self.text_cond_proj(metaclip_global_text_features)  # (B, D)
            else:
                text_f_c = self.text_cond_proj(text_f.mean(dim=1))  # (B, D)
            
            padding_size = self.text_input_proj[0].in_features - text_f.size(2)
            if padding_size > 0:
                # 填充 text_f 的特征维度两侧
                text_f = F.pad(text_f, pad=(0, padding_size), mode='constant', value=0)

            text_f = self.text_input_proj(text_f)  # (B, VN, D)

        # upsample the sync features to match the audio
        sync_f = sync_f.transpose(1, 2)  # (B, D, VN)
        # sync_f = resample(sync_f, self._latent_seq_len)
        sync_f = F.interpolate(sync_f, size=self._latent_seq_len, mode='nearest-exact')
        sync_f = sync_f.transpose(1, 2)  # (B, N, D)

        # get conditional features from the clip side
        clip_f_c = self.clip_cond_proj(clip_f.mean(dim=1))  # (B, D)

        return PreprocessedConditions(clip_f=clip_f,
                                      sync_f=sync_f,
                                      text_f=text_f,
                                      clip_f_c=clip_f_c,
                                      text_f_c=text_f_c)


    def _pad_to_len(self, x: torch.Tensor, L: int, dim: int = 0):
        """右侧 0-pad 到长度 L；x 支持 [L, C] 或 [B, L, C] 等。"""
        pad_len = L - x.size(dim)
        if pad_len <= 0:
            return x
        pad_shape = list(x.shape)
        pad_shape[dim] = pad_len
        pad = x.new_zeros(pad_shape)
        return torch.cat([x, pad], dim=dim)

    def _build_groups_inputs(
        self,
        latent: torch.Tensor,                         # [B, T, C]
        text_f_base: torch.Tensor,                    # [B, Ltxt, Ctxt]
        timing_plan: List[List[Tuple[int, int]]],     # len=B；每样本 k 个 (s,e)
        t5_features: List[List[torch.Tensor]],        # len=B；每样本 k 个 [Ltxt, Ctxt]
        alpha: float
    ):
        """
        固定长度版本的 DAAC 组构建：
        - 假设 base 文本和所有子文本长度均为同一个 Ltxt（固定）。
        - 不做任何 pad/max；若不一致直接抛错。
        返回:
        - latents_grouped: List[Tensor [1+k, C, T]]
        - texts_grouped:   List[Tensor [1+k, Ltxt, Ctxt]]
        - groups:          List[_DAACGroup]
        - Ltxt_each:       List[int]（恒等于 Ltxt）
        """
        device = latent.device
        B, C, T = latent.shape
        assert len(timing_plan) == B, f"timing_plan len={len(timing_plan)} != B={B}"
        assert len(t5_features) == B, f"t5_features len={len(t5_features)} != B={B}"

        groups, latents_grouped, texts_grouped = [], [], []
        text_f_base = self.padding_text(text_f_base)

        for b in range(B):
            plan_b = timing_plan[b]
            k = len(plan_b)

            # base 行
            lat_list = [latent[b]]          # [T, C]
            txt_list = [text_f_base[b].to(device)]     # [Ltxt, Ctxt]

            sub_rows, window_slices = [], []

            if k > 0:
                # 与 timing_plan 一一对应；子分支 latent 用全长 T（DAAC 内部按窗口使用）
                assert len(t5_features[b]) == k, \
                    f"t5_features[{b}] 个数={len(t5_features[b])} 与 timing_plan k={k} 不一致。"
                for j, (s, e) in enumerate(plan_b):
                    lat_list.append(latent[b])                      # [T, C]
                    txt_list.append(t5_features[b][j].to(device))   # [Ltxt, Ctxt]
                    sub_rows.append(len(lat_list) - 1)              # 子行索引
                    window_slices.append((int(s), int(e)))

            # 叠成一组（base 在第 0 行）
            lat_group = torch.stack(lat_list, dim=0).to(device)  # [1+k, T, C]
            txt_group = torch.stack(txt_list, dim=0).to(device)  # [1+k, Ltxt, Ctxt]

            latents_grouped.append(lat_group)
            texts_grouped.append(txt_group)
            groups.append(_DAACGroup(
                base_row=0,
                sub_rows=sub_rows,
                window_slices=window_slices,
                alpha=alpha
            ))

        return latents_grouped, texts_grouped, groups

    def _run_one_group(
        self,
        lat_group: torch.Tensor,     # [1+k, T, C]
        t: torch.Tensor,             # [1,]
        clip_f: torch.Tensor,        # [1, ..., Cc]
        sync_f: torch.Tensor,        # [1, ..., Cs]
        text_f: torch.Tensor,        # [1, ..., Cs]
        txt_group: torch.Tensor,     # [1+k, Lmax, Ctxt]
        metaclip_global_text_features: Optional[torch.Tensor],
        inpaint_masked_input,
        enable_daac: bool,
        group_cfg: Optional[_DAACGroup],            # enable_daac=False 时可传 None
    ) -> torch.Tensor:
        """仅返回 base 行输出 [1, N, out_dim]"""
        Bg = lat_group.size(0)  # = 1+k 或 1
        clip_g = clip_f.expand(Bg, *clip_f.shape[1:])
        sync_g = sync_f.expand(Bg, *sync_f.shape[1:])
        text_g = text_f.expand(Bg, *text_f.shape[1:])
        t_g    = t.expand(Bg)

        
        conds = self.preprocess_conditions(clip_g, sync_g, text_g, None, metaclip_global_text_features)

        if inpaint_masked_input is not None:
            inpaint_masked_input = inpaint_masked_input.transpose(1,2)
        lat = self.audio_input_proj(lat_group)           # [*, N, D]
        global_c = self.global_cond_mlp(conds.clip_f_c + conds.text_f_c)
        global_c = self.t_embed(t_g).unsqueeze(1) + global_c.unsqueeze(1)
        extended_c = global_c + conds.sync_f

        # joint blocks
        for block in self.joint_blocks:
            lat, _clip, _text = block(lat, conds.clip_f, conds.text_f, global_c, extended_c,
                                    self.latent_rot, self.clip_rot)

        # fused blocks with/without DAAC
        if enable_daac and group_cfg is not None:
            daac_cfg = {
                "window_slices": group_cfg.window_slices,
                "alpha": group_cfg.alpha,
                "base_index": group_cfg.base_row,
                "enable_decoupling": True,
                "enable_aggregating": True,
            }
        else:
            daac_cfg = None  # 走普通 cross-attn（uncond）

        for block in self.fused_blocks:
            if self.cross_attend:
                lat = block(lat, extended_c, self.latent_rot, context=txt_group, mask=None, daac_cfg=daac_cfg)
            else:
                lat = block(lat, extended_c, self.latent_rot)

        flow = self.final_layer(lat, extended_c)         # [*, N, out_dim]
        base_idx = 0 if (group_cfg is None) else group_cfg.base_row
        return flow[base_idx:base_idx+1]


    def forward(self, latent: torch.Tensor, t: torch.Tensor, clip_f: torch.Tensor, sync_f: torch.Tensor, text_f: torch.Tensor, 
                timing_plan: List[List[Tuple[int,int]]],     # 外层 B；内层 k*(s,e)
                inpaint_masked_input, t5_features: List[torch.Tensor],
                metaclip_global_text_features,
                cfg_scale: float, cfg_dropout_prob: float, scale_phi: float, alpha=0.35) -> torch.Tensor:
        """
        兼容 DAAC + CFG：
        - cond 路径：按组 [1+k]，传 daac_cfg 给 DAACCrossAttention；
        - uncond 路径：每组仅 [1]，不传 daac_cfg，条件改为 empty；
        - 最后对 base 输出做 CFG 合成（支持 scale_phi）。
        """
        B, T, C = latent.shape

        if self.use_inpaint and inpaint_masked_input is None:
            inpaint_masked_input = torch.zeros_like(latent, device=latent.device)
        latent = latent.permute(0, 2, 1)

        if cfg_dropout_prob > 0.0:
            if inpaint_masked_input is not None:
                null_embed = torch.zeros_like(inpaint_masked_input,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((inpaint_masked_input.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                inpaint_masked_input = torch.where(dropout_mask, null_embed, inpaint_masked_input)

            null_embed = torch.zeros_like(clip_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((clip_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # clip_f = torch.where(dropout_mask, null_embed, clip_f)
            clip_f = torch.where(dropout_mask, self.empty_clip_feat, clip_f)
            null_embed = torch.zeros_like(sync_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((sync_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # sync_f = torch.where(dropout_mask, null_embed, sync_f)
            sync_f = torch.where(dropout_mask, self.empty_sync_feat, sync_f)
            null_embed = torch.zeros_like(text_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((text_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # text_f = torch.where(dropout_mask, null_embed, text_f)
            text_f = torch.where(dropout_mask, self.empty_string_feat, text_f)
            if metaclip_global_text_features is not None:
                null_embed = torch.zeros_like(metaclip_global_text_features,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((metaclip_global_text_features.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                metaclip_global_text_features = torch.where(dropout_mask, null_embed, metaclip_global_text_features)
            # null_embed = torch.zeros_like(clip_f_c,device=latent.device)
            # dropout_mask = torch.bernoulli(torch.full((clip_f_c.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # clip_f_c = torch.where(dropout_mask, null_embed, clip_f_c)
            # null_embed = torch.zeros_like(text_f_c,device=latent.device)
            # dropout_mask = torch.bernoulli(torch.full((text_f_c.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # text_f_c = torch.where(dropout_mask, null_embed, text_f_c)

        # === 1) 先跑 cond（DAAC 组）===
        lat_groups, txt_groups, groups = self._build_groups_inputs(
            latent, text_f, timing_plan, t5_features, alpha=alpha
        )
        cond_base_outs = []  # List[[1,N,D]]
        for b in range(B):
            cond_base = self._run_one_group(
                lat_group=lat_groups[b],
                t=t[b:b+1],
                clip_f=clip_f[b:b+1],
                sync_f=sync_f[b:b+1],
                text_f=text_f[b:b+1],
                txt_group=txt_groups[b],
                metaclip_global_text_features=(None if metaclip_global_text_features is None else metaclip_global_text_features[b:b+1]),
                inpaint_masked_input=(None if inpaint_masked_input is None else inpaint_masked_input[b:b+1]),
                enable_daac=True,
                group_cfg=groups[b],
            )
            cond_base_outs.append(cond_base)
        cond_out = torch.cat(cond_base_outs, dim=0)  # [B, N, D]

        # 若不启用 CFG，直接返回 cond 输出（与父类一致的形状）
        if cfg_scale == 1.0:
            return cond_out.permute(0, 2, 1)

        # === 2) 再跑 uncond（仅 base=1，无 DAAC）===
        clip_u = self.get_empty_clip_sequence(B)   # [B, Ltxt, Ctxt_proj_in]
        sync_u = self.get_empty_sync_sequence(B)
        txt_u  = self.get_empty_string_sequence(B)
        t5_u = self.get_empty_t5_sequence(B)

        uncond_out = self._run_one_group(
            lat_group=latent,                         # [B, T, C]（注意与上文保持同一布局）
            t=t,                                      # [B]
            clip_f=clip_u,
            sync_f=sync_u,
            text_f=txt_u,
            txt_group=t5_u,
            metaclip_global_text_features=None,
            inpaint_masked_input=inpaint_masked_input,
            enable_daac=False,
            group_cfg=None,
        )  # -> [B, N, D]

        # === 3) CFG 合成（含 scale_phi 校正，与父类一致）===
        cfg_output = uncond_out + (cond_out - uncond_out) * cfg_scale
        if scale_phi != 0.0:
            cond_std = cond_out.std(dim=1, keepdim=True)
            cfg_std  = cfg_output.std(dim=1, keepdim=True)
            flow = scale_phi * (cfg_output * (cond_std / (cfg_std + 1e-6))) + (1 - scale_phi) * cfg_output
        else:
            flow = cfg_output

        flow = flow.permute(0, 2, 1)
        return flow




class MMARmodule(MMmodule):
    def __init__(self,
                 *,
                 latent_dim: int,
                 clip_dim: int,
                 sync_dim: int,
                 text_dim: int,
                 hidden_dim: int,
                 depth: int,
                 fused_depth: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int = 0,
                 clip_seq_len: int = 0,
                 sync_seq_len: int = 0,
                 text_seq_len: int = 77,
                 latent_mean=None,
                 latent_std=None,
                 empty_string_feat=None,
                 v2: bool = True,
                 kernel_size: int = 7,
                 sync_kernel: int = 7,
                 use_inpaint: bool = True,
                 use_mlp: bool = False,
                 cross_attend: bool = False,
                 daac: bool = False,
                 add_video: bool = False,
                 triple_fusion: bool = False,
                 gated_video: bool = False):
        # 先按原逻辑构建整个父类（保持 use_inpaint=True 以便其它逻辑生效）
        super().__init__(latent_dim=latent_dim,
                         clip_dim=clip_dim,
                         sync_dim=sync_dim,
                         text_dim=text_dim,
                         hidden_dim=hidden_dim,
                         depth=depth,
                         fused_depth=fused_depth,
                         num_heads=num_heads,
                         mlp_ratio=mlp_ratio,
                         latent_seq_len=latent_seq_len,
                         clip_seq_len=clip_seq_len,
                         sync_seq_len=sync_seq_len,
                         text_seq_len=text_seq_len,
                         latent_mean=latent_mean,
                         latent_std=latent_std,
                         empty_string_feat=empty_string_feat,
                         v2=v2,
                         kernel_size=kernel_size,
                         sync_kernel=sync_kernel,
                         use_inpaint=use_inpaint,
                         use_mlp=use_mlp,
                         cross_attend=cross_attend,
                         daac=daac,
                         add_video=add_video,
                         triple_fusion=triple_fusion,
                         gated_video=gated_video)

        # 仅当 v2 且 use_inpaint=True 时，用 latent_dim 覆盖掉父类里 latent_dim*2 的那层
        if self.v2 and self.use_inpaint:
            padding_size = (kernel_size - 1) // 2
            self.audio_input_proj = nn.Sequential(
                ChannelLastConv1d(latent_dim, hidden_dim, kernel_size=kernel_size, padding=padding_size),
                nn.SiLU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=kernel_size, padding=padding_size),
            )

    def forward(self, latent: torch.Tensor, t: torch.Tensor, clip_f: torch.Tensor, sync_f: torch.Tensor,
                text_f: torch.Tensor, inpaint_mask, inpaint_masked_input, t5_features, metaclip_global_text_features, 
                cfg_scale:float,cfg_dropout_prob:float,scale_phi:float, timing_plan=None, event_t5_features=None) -> torch.Tensor:
        """
        latent: (B, C, T) 
        vf: (B, T, C_V)
        t: (B,)
        """
        # breakpoint()
        # print(f'cfg_scale: {cfg_scale}, cfg_dropout_prob: {cfg_dropout_prob}, scale_phi: {scale_phi}')
        # if self.use_inpaint and inpaint_masked_input is None:
        #     inpaint_masked_input = torch.zeros_like(latent, device=latent.device)
        latent = latent.permute(0, 2, 1)    # (B, C, T) -> (B, T, C)
        
        if cfg_dropout_prob > 0.0:
            if inpaint_masked_input is not None:
                null_embed = torch.zeros_like(inpaint_masked_input,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((inpaint_masked_input.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                inpaint_masked_input = torch.where(dropout_mask, null_embed, inpaint_masked_input)

            null_embed = torch.zeros_like(clip_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((clip_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # clip_f = torch.where(dropout_mask, null_embed, clip_f)
            clip_f = torch.where(dropout_mask, self.empty_clip_feat, clip_f)
            null_embed = torch.zeros_like(sync_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((sync_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # sync_f = torch.where(dropout_mask, null_embed, sync_f)
            sync_f = torch.where(dropout_mask, self.empty_sync_feat, sync_f)
            null_embed = torch.zeros_like(text_f,device=latent.device)
            dropout_mask = torch.bernoulli(torch.full((text_f.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # text_f = torch.where(dropout_mask, null_embed, text_f)
            text_f = torch.where(dropout_mask, self.empty_string_feat, text_f)
            if t5_features is not None:
                null_embed = torch.zeros_like(t5_features,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((t5_features.shape[0], 1, 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                # t5_features = torch.where(dropout_mask, null_embed, t5_features)
                t5_features = torch.where(dropout_mask, self.empty_t5_feat, t5_features)
            if metaclip_global_text_features is not None:
                null_embed = torch.zeros_like(metaclip_global_text_features,device=latent.device)
                dropout_mask = torch.bernoulli(torch.full((metaclip_global_text_features.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
                metaclip_global_text_features = torch.where(dropout_mask, null_embed, metaclip_global_text_features)
            # null_embed = torch.zeros_like(clip_f_c,device=latent.device)
            # dropout_mask = torch.bernoulli(torch.full((clip_f_c.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # clip_f_c = torch.where(dropout_mask, null_embed, clip_f_c)
            # null_embed = torch.zeros_like(text_f_c,device=latent.device)
            # dropout_mask = torch.bernoulli(torch.full((text_f_c.shape[0], 1), cfg_dropout_prob, device=latent.device)).to(torch.bool)
            # text_f_c = torch.where(dropout_mask, null_embed, text_f_c)
        
        
        # 保存 cfg 扩展前的 latent (B, C, T)
        latent_bct_orig = latent.permute(0, 2, 1)  # (B, T, C) -> (B, C, T)

        if cfg_scale != 1.0:
            # empty_conditions = self.get_empty_conditions(latent.shape[0])
            # breakpoint()
            bsz = latent.shape[0]
            latent = torch.cat([latent,latent], dim=0)
            if inpaint_masked_input is not None:
                empty_inpaint_masked_input = torch.zeros_like(inpaint_masked_input, device=latent.device)
                inpaint_masked_input = torch.cat([inpaint_masked_input,empty_inpaint_masked_input], dim=0)
            t = torch.cat([t, t], dim=0)
            empty_clip_f = torch.zeros_like(clip_f, device=latent.device)
            empty_sync_f = torch.zeros_like(sync_f, device=latent.device)
            empty_text_f = torch.zeros_like(text_f, device=latent.device)

            # clip_f = torch.cat([clip_f,empty_clip_f], dim=0)
            # sync_f = torch.cat([sync_f,empty_sync_f], dim=0)
            # text_f = torch.cat([text_f,empty_text_f], dim=0)
            clip_f = safe_cat(clip_f,self.get_empty_clip_sequence(bsz), dim=0, match_dim=1)
            sync_f = safe_cat(sync_f,self.get_empty_sync_sequence(bsz), dim=0, match_dim=1)
            text_f = safe_cat(text_f,self.get_empty_string_sequence(bsz), dim=0, match_dim=1)
            if t5_features is not None:
                empty_t5_features = torch.zeros_like(t5_features, device=latent.device)
                # t5_features = torch.cat([t5_features,empty_t5_features], dim=0)
                t5_features = torch.cat([t5_features,self.get_empty_t5_sequence(bsz)], dim=0)
            if metaclip_global_text_features is not None:
                empty_metaclip_global_text_features = torch.zeros_like(metaclip_global_text_features, device=latent.device)
                metaclip_global_text_features = torch.cat([metaclip_global_text_features,empty_metaclip_global_text_features], dim=0)
            # metaclip_global_text_features = torch.cat([metaclip_global_text_features,metaclip_global_text_features], dim=0)
            # clip_f_c = torch.cat([clip_f_c,empty_clip_f_c], dim=0)
            # text_f_c = torch.cat([text_f_c,empty_text_f_c], dim=0)

        conditions = self.preprocess_conditions(clip_f, sync_f, text_f, t5_features, metaclip_global_text_features)
        flow = self.predict_flow(latent, t, conditions, None, cfg_scale, cfg_dropout_prob,scale_phi)
        if cfg_scale != 1.0:
            cond_output, uncond_output = torch.chunk(flow, 2, dim=0)
            cfg_output = uncond_output + (cond_output - uncond_output) * cfg_scale
            if scale_phi != 0.0:
                cond_out_std = cond_output.std(dim=1, keepdim=True)
                out_cfg_std = cfg_output.std(dim=1, keepdim=True)
                flow = scale_phi * (cfg_output * (cond_out_std/out_cfg_std)) + (1-scale_phi) * cfg_output
            else:
                flow = cfg_output
        flow = flow.permute(0, 2, 1)

        # -------- 在输出 flow 上应用 mask：只更新 mask==1 的位置 --------
        if inpaint_mask is not None:
            # inpaint_mask: (B, 1, T)，0=更新，1=保留
            update_mask = (inpaint_mask == 1)          # bool, (B, 1, T)，会在 C 维自动广播
            latent_bct = latent.permute(0, 2, 1)       # (B, T, C) -> (B, C, T)
            flow = torch.where(update_mask, flow, latent_bct_orig)

        return flow




def truncate_to_target(tensor, target_size, dim=1):
    current_size = tensor.size(dim)
    if current_size > target_size:
        slices = [slice(None)] * tensor.dim()
        slices[dim] = slice(0, target_size)
        return tensor[slices]
    return tensor

def pad_to_target(tensor, target_size, dim=1, pad_value=0):
    current_size = tensor.size(dim)
    if current_size < target_size:
        pad_size = target_size - current_size
        
        pad_config = [0, 0] * tensor.dim()
        pad_index = 2 * (tensor.dim() - dim - 1) + 1
        pad_config[pad_index] = pad_size
        
        return torch.nn.functional.pad(tensor, pad_config, value=pad_value)
    return tensor


def safe_cat(tensor1, tensor2, dim=0, match_dim=1):

    target_size = tensor2.size(match_dim)

    if tensor1.size(match_dim) > target_size:
        tensor1 = truncate_to_target(tensor1, target_size, match_dim)
        
    else:
        tensor1 = pad_to_target(tensor1, target_size, match_dim)
    
    return torch.cat([tensor1, tensor2], dim=dim)

