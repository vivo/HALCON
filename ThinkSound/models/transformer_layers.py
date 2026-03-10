from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
from einops.layers.torch import Rearrange
from typing import Optional

from .embeddings import apply_rope
from .blocks import MLP, ChannelLastConv1d, ConvMLP
try:
    from flash_attn import flash_attn_func, flash_attn_kvpacked_func
    print('flash_attn installed, using Flash Attention')
except ImportError as e:
    print(e)
    print('flash_attn not installed, disabling Flash Attention')
    flash_attn_kvpacked_func = None
    flash_attn_func = None

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    # training will crash without these contiguous calls and the CUDNN limitation
    # I believe this is related to https://github.com/pytorch/pytorch/issues/133974
    # unresolved at the time of writing
    fa_dtype_in = q.dtype

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = F.scaled_dot_product_attention(q, k, v)
    out = rearrange(out, 'b h n d -> b n (h d)').contiguous()
    return out
    q, k, v = map(lambda t: rearrange(t, 'b h n d -> b n h d').to(torch.bfloat16), (q, k, v))
    # print(f"q dtype: {q.dtype}")
    # print(f"k dtype: {k.dtype}")
    # print(f"v dtype: {v.dtype}")
    # breakpoint()
    out = flash_attn_func(q, k, v)
    out = rearrange(out.to(fa_dtype_in), 'b n h d -> b n (h d)')
    # out = rearrange(out.to(fa_dtype_in), 'b h n d -> b n (h d)').contiguous()
    return out

def attention_with_mask(
    q: Tensor,              # [B, H, q_len, D]
    k: Tensor,              # [B, H, k_len, D]
    v: Tensor,              # [B, H, k_len, D]
    mask: Optional[Tensor] = None  # [B, q_len], 1=keep, 0=mask
) -> Tensor:
    # Handle CUDNN limitation
    fa_dtype_in = q.dtype
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    if mask is not None:
        B, H, q_len, _ = q.shape
        _, _, k_len, _ = k.shape

        # Expand to match attention shape
        attn_mask = mask[:, None, :, None]          # [B, 1, q_len, 1]
        attn_mask = attn_mask.expand(B, H, q_len, k_len)  # [B, H, q_len, k_len]
    else:
        attn_mask = None

    # Use scaled dot-product attention
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

    # Rearrange: [B, H, q_len, D] → [B, q_len, H * D]
    out = rearrange(out, 'b h n d -> b n (h d)').contiguous()

    return out


class SelfAttention(nn.Module):

    def __init__(self, dim: int, nheads: int):
        super().__init__()
        self.dim = dim
        self.nheads = nheads

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = nn.RMSNorm(dim // nheads)
        self.k_norm = nn.RMSNorm(dim // nheads)

        self.split_into_heads = Rearrange('b n (h d j) -> b h n d j',
                                          h=nheads,
                                          d=dim // nheads,
                                          j=3)

    def pre_attention(
            self, x: torch.Tensor,
            rot: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: batch_size * n_tokens * n_channels
        qkv = self.qkv(x)
        q, k, v = self.split_into_heads(qkv).chunk(3, dim=-1)
        q = q.squeeze(-1)
        k = k.squeeze(-1)
        v = v.squeeze(-1)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if rot is not None:
            q = apply_rope(q, rot)
            k = apply_rope(k, rot)

        return q, k, v

    def forward(
            self,
            x: torch.Tensor,  # batch_size * n_tokens * n_channels
    ) -> torch.Tensor:
        q, v, k = self.pre_attention(x)
        out = attention(q, k, v)
        return out

class CrossAttention(nn.Module):

    def __init__(self, text_dim: int, dim: int, nheads: int):
        super().__init__()
        self.dim = dim
        self.nheads = nheads

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(text_dim, dim * 2, bias=False)
        self.q_norm = nn.RMSNorm(dim // nheads)
        self.k_norm = nn.RMSNorm(dim // nheads)

        self.split_q_into_heads = Rearrange('b n (h d) -> b h n d',
                                          h=nheads,
                                          d=dim // nheads)
        self.split_kv_into_heads = Rearrange('b n (h d j) -> b h n d j',
                                          h=nheads,
                                          d=dim // nheads,
                                          j=2)

    def pre_attention(
            self, x: torch.Tensor,
            context: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: batch_size * n_tokens * n_channels
        q = self.to_q(x)
        kv = self.to_kv(context)
        q = self.split_q_into_heads(q)
        k, v = self.split_kv_into_heads(kv).chunk(2, dim=-1)
        q = q.squeeze(-1)
        k = k.squeeze(-1)
        v = v.squeeze(-1)
        q = self.q_norm(q)
        k = self.k_norm(k)


        return q, k, v

    def forward(
            self, x: torch.Tensor, context=None, mask=None
    ) -> torch.Tensor:
        q, k, v = self.pre_attention(x, context=context)
        out = attention_with_mask(q, k, v, mask)
        return out

class DAACCrossAttention(nn.Module):
    """
    Drop-in 版本：与 CrossAttention 接口保持一致；
    仅当传入 daac_cfg 时启用 DAAC，否则等价于普通 CrossAttention。
    """
    def __init__(self, text_dim: int, dim: int, nheads: int):
        super().__init__()
        self.dim = dim
        self.nheads = nheads

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(text_dim, dim * 2, bias=False)
        self.q_norm = nn.RMSNorm(dim // nheads)
        self.k_norm = nn.RMSNorm(dim // nheads)

        self.split_q_into_heads = Rearrange('b n (h d) -> b h n d', h=nheads, d=dim // nheads)
        self.split_kv_into_heads = Rearrange('b n (h d j) -> b h n d j', h=nheads, d=dim // nheads, j=2)

    def pre_attention(self, x: torch.Tensor, context: Optional[torch.Tensor]):
        q = self.to_q(x)                          # [B, N, D]
        kv = self.to_kv(context)                  # [B, N_text, 2D]
        q = self.split_q_into_heads(q)            # [B, H, N, Dh]
        k, v = self.split_kv_into_heads(kv).chunk(2, dim=-1)  # [B,H,N_text,Dh,1] x2
        q = q.squeeze(-1)                         # [B, H, N, Dh]
        k = k.squeeze(-1)                         # [B, H, N_text, Dh]
        v = v.squeeze(-1)                         # [B, H, N_text, Dh]
        q = self.q_norm(q)
        k = self.k_norm(k)
        return q, k, v

    @torch.no_grad()
    def _decouple_q(self, q: torch.Tensor, window_slices: list[tuple[int, int]], base_index: int = 0):
        """
        q: [B, H, N, Dh]
        window_slices: [(s0,e0), (s1,e1), ...]  以 base 的 N 轴为准；∑Lj == N_base
        约定 batch: 0=base, 1..k=sub_j
        """
        q_base = q[base_index]  # [H, N_base, Dh]
        B = q.shape[0]
        for j, (s, e) in enumerate(window_slices, start=1):
            if j >= B:  # 容错：若子分支不足
                break
            Lj = e - s
            Nj = q[j].shape[1]  # 子分支自身长度（可能是 Lj 或 pad 到 T）
            use = min(Lj, Nj)
            if use > 0:
                q[j, :, :use, :] = q_base[:, s:s+use, :]
        return q

    def _aggregate_o(self, out_all: torch.Tensor, window_slices: list[tuple[int, int]],
                    alpha: float = 0.35, base_index: int = 0, use_soft_window: bool = True) -> torch.Tensor:
        """
        逐 window 聚合，但严格等价于：
            o_base = α * o_base + (1 - α) * o_timing
        做法：对每个 window 把子分支输出贴回时间线上并求“逐点加权平均”的 o_timing，
            最后一次性按固定 α 融合（不做动态权）。
        """
        O_base = out_all[base_index]           # [Nb, D]
        Nb, D = O_base.shape
        B = out_all.shape[0]

        # 累加器：各时间步的加权和与权重和
        num = O_base.new_zeros((Nb, D))
        den = O_base.new_zeros((Nb, 1))

        def make_window_w(L: int, device, dtype):
            if not use_soft_window:
                return torch.ones(L, 1, device=device, dtype=dtype)
            # Hann 窗，边界自然过渡；两端为0，中间最大
            # 如不希望端点为0，可在此加微小下限：+1e-6
            w = torch.hann_window(L, periodic=False, dtype=dtype, device=device).unsqueeze(1)
            return w

        for j, (s, e) in enumerate(window_slices, start=1):
            if j >= B:
                break

            sub = out_all[j]  # [Nj, D]
            Lj = max(0, int(e) - int(s))
            if Lj <= 0:
                continue

            Nj = sub.shape[0]
            use = min(Lj, Nj)
            if use <= 0:
                continue

            s_ = max(0, min(s, Nb))
            e_ = max(0, min(s + use, Nb))
            if e_ <= s_:
                continue

            seg_len = e_ - s_
            seg = sub[:seg_len]  # [seg_len, D]
            w = make_window_w(seg_len, seg.device, seg.dtype)  # [seg_len, 1]

            # 贴回时间线上（仅做 o_timing 的构造；α 在最后一步统一使用）
            num[s_:e_, :] += w * seg
            den[s_:e_,  :] += w

        # 若无任何覆盖，直接返回
        if torch.all(den == 0):
            return out_all

        # 逐点加权平均得到 o_timing
        eps = 1e-6
        o_timing = torch.where(den > 0, num / (den + eps), torch.zeros_like(num))

        # 严格按公式融合
        out_all[base_index] = alpha * O_base + (1.0 - alpha) * o_timing
        return out_all

    def forward(self,
                x: torch.Tensor,                       # [B, N, D]
                context: Optional[torch.Tensor] = None,# [B, N_text, text_dim]
                mask: Optional[torch.Tensor] = None,
                daac_cfg: Optional[dict] = None
                ) -> torch.Tensor:
        # 1) 标准预处理拿到 q,k,v
        q, k, v = self.pre_attention(x, context=context)  # q,k,v: [B, H, N, Dh] / [B,H,N_text,Dh]

        # 2) 判断是否启用 DAAC（cond）：
        use_daac = (
            daac_cfg is not None
            and daac_cfg.get('enable_decoupling', True)
            and len(daac_cfg.get('window_slices', [])) > 0
        )

        if not use_daac:
            # —— 纯 CrossAttention（uncond 或者不需要 DAAC 的 cond）——
            out = attention(q, k, v)  # 把多头还原到 [B, N, D]
            return out

        # 3) DAAC-cond 路径：先 decouple，再注意力，再 aggregate
        q = self._decouple_q(
            q,
            window_slices=daac_cfg['window_slices'],
            base_index=daac_cfg.get('base_index', 0),
        )

        out_all = attention(q, k, v)  # [B, N, D]

        if daac_cfg.get('enable_aggregating', True):
            out_all = self._aggregate_o(
                out_all,
                window_slices=daac_cfg['window_slices'],
                alpha=daac_cfg.get('alpha', 0.35),
                base_index=daac_cfg.get('base_index', 0),
                use_soft_window=daac_cfg.get('use_soft_window', True),
            )
        return out_all


class MMDitSingleBlock(nn.Module):

    def __init__(self,
                text_dim: int,
                dim: int,
                nhead: int,
                mlp_ratio: float = 4.0,
                pre_only: bool = False,
                kernel_size: int = 7,
                padding: int = 3,
                cross_attend: bool = False,
                daac: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = SelfAttention(dim, nhead)
        if cross_attend:
            # self.cross_gate = nn.Parameter(torch.zeros(1))
            self.cross_gate = nn.Parameter(torch.ones(1), requires_grad=False)
            if daac:
                self.cross_attn = DAACCrossAttention(text_dim, dim, nhead)
            else:
                self.cross_attn = CrossAttention(text_dim, dim, nhead)
        self.pre_only = pre_only
        if pre_only:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))
        else:
            if kernel_size == 1:
                self.linear1 = nn.Linear(dim, dim)
            else:
                self.linear1 = ChannelLastConv1d(dim, dim, kernel_size=kernel_size, padding=padding)
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)

            if kernel_size == 1:
                self.ffn = MLP(dim, int(dim * mlp_ratio))
            else:
                self.ffn = ConvMLP(dim,
                                   int(dim * mlp_ratio),
                                   kernel_size=kernel_size,
                                   padding=padding)

            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def pre_attention(self, x: torch.Tensor, c: torch.Tensor, rot: Optional[torch.Tensor]):
        # x: BS * N * D
        # cond: BS * D
        modulation = self.adaLN_modulation(c)
        if self.pre_only:
            (shift_msa, scale_msa) = modulation.chunk(2, dim=-1)
            gate_msa = shift_mlp = scale_mlp = gate_mlp = None
        else:
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
             gate_mlp) = modulation.chunk(6, dim=-1)

        x = modulate(self.norm1(x), shift_msa, scale_msa)
        q, k, v = self.attn.pre_attention(x, rot)
        return (q, k, v), (gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def post_attention(self, x: torch.Tensor, attn_out: torch.Tensor, c: tuple[torch.Tensor],
                       context=None, mask=None, daac_cfg: Optional[dict] = None):
        if self.pre_only:
            return x

        (gate_msa, shift_mlp, scale_mlp, gate_mlp) = c
        x = x + self.linear1(attn_out) * gate_msa
        
        if context is not None and hasattr(self, "cross_attn"):
            if daac_cfg is not None:
                # 使用 DAAC cross
                cross_out = self.cross_attn(x, context=context, daac_cfg=daac_cfg)
            else:
                # 使用普通 cross
                cross_out = self.cross_attn(x, context=context, mask=mask)
            x = x + torch.tanh(self.cross_gate) * cross_out

        r = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + self.ffn(r) * gate_mlp

        return x

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                rot: Optional[torch.Tensor], context: torch.Tensor = None, mask=None, daac_cfg=None) -> torch.Tensor:
        # x: BS * N * D
        # cond: BS * D
        x_qkv, x_conditions = self.pre_attention(x, cond, rot)
        attn_out = attention(*x_qkv)
        x = self.post_attention(x, attn_out, x_conditions, context = context, mask=mask, daac_cfg=daac_cfg)

        return x


class JointBlock(nn.Module):

    def __init__(self, text_dim: int, dim: int, nhead: int, mlp_ratio: float = 4.0, pre_only: bool = False):
        super().__init__()
        self.pre_only = pre_only
        self.latent_block = MMDitSingleBlock(text_dim,
                                            dim,
                                            nhead,
                                            mlp_ratio,
                                            pre_only=False,
                                            kernel_size=3,
                                            padding=1)
        self.clip_block = MMDitSingleBlock(text_dim,
                                            dim,
                                            nhead,
                                            mlp_ratio,
                                            pre_only=pre_only,
                                            kernel_size=3,
                                            padding=1)
        self.text_block = MMDitSingleBlock(text_dim, dim, nhead, mlp_ratio, pre_only=pre_only, kernel_size=1)

    def forward(self, latent: torch.Tensor, clip_f: torch.Tensor, text_f: torch.Tensor,
                global_c: torch.Tensor, extended_c: torch.Tensor, latent_rot: torch.Tensor,
                clip_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # latent: BS * N1 * D
        # clip_f: BS * N2 * D
        # c: BS * (1/N) * D
        x_qkv, x_mod = self.latent_block.pre_attention(latent, extended_c, latent_rot)
        c_qkv, c_mod = self.clip_block.pre_attention(clip_f, global_c, clip_rot)
        t_qkv, t_mod = self.text_block.pre_attention(text_f, global_c, rot=None)

        latent_len = latent.shape[1]
        clip_len = clip_f.shape[1]
        text_len = text_f.shape[1]

        joint_qkv = [torch.cat([x_qkv[i], c_qkv[i], t_qkv[i]], dim=2) for i in range(3)]

        attn_out = attention(*joint_qkv)
        x_attn_out = attn_out[:, :latent_len]
        c_attn_out = attn_out[:, latent_len:latent_len + clip_len]
        t_attn_out = attn_out[:, latent_len + clip_len:]

        latent = self.latent_block.post_attention(latent, x_attn_out, x_mod)
        if not self.pre_only:
            clip_f = self.clip_block.post_attention(clip_f, c_attn_out, c_mod)
            text_f = self.text_block.post_attention(text_f, t_attn_out, t_mod)

        return latent, clip_f, text_f


class FinalBlock(nn.Module):

    def __init__(self, dim, out_dim):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.conv = ChannelLastConv1d(dim, out_dim, kernel_size=7, padding=3)

    def forward(self, latent, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        latent = modulate(self.norm(latent), shift, scale)
        latent = self.conv(latent)
        return latent
