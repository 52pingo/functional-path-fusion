"""V20p fusion module: an intermediate version of the functional-path fusion framework.

This module implements the V20p fusion block used as an intermediate version of
the visible--thermal fusion architecture.  At each feature-pyramid level the two
backbone features are combined as

    fused = anchor + sigmoid(w1) * P1 + sigmoid(w2) * P2 + sigmoid(w3) * P3
    out   = fused + Refine(fused)

where anchor = (F_ir + F_rgb) / 2 and the three interaction terms are:

  * P1: zero-initialized 1x1 channel interaction on the unfiltered features;
  * P2: multi-scale Gaussian structural exchange with bidirectional
        cross-attention;
  * P3: detail selection, obtained from a Haar DWT decomposition
        (LL = structure, LH/HL/HH = gated detail) or, with use_dwt=False,
        from a Gaussian low-pass residual with absolute-magnitude selection.

Optional components of V20p: QRG (Quality Routing Gate), a scene-adaptive
pre-filter before fusion.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt(x):
    """1-level Haar DWT. Returns LL, LH, HL, HH at half spatial resolution.

    LL = low-pass structure, LH/HL/HH = horizontal/vertical/diagonal detail.
    """
    B, C, H, W = x.shape
    # pad to even
    if H % 2 != 0:
        x = F.pad(x, (0, 0, 0, 1))
    if W % 2 != 0:
        x = F.pad(x, (0, 1, 0, 0))
    _, _, H, W = x.shape
    x_r = x.view(1, B * C, H, W)

    lo = torch.tensor([[[[1., 1.]]]], device=x.device, dtype=x.dtype) / 2.0
    hi = torch.tensor([[[[1., -1.]]]], device=x.device, dtype=x.dtype) / 2.0

    lo_h = lo.expand(B * C, 1, 1, 2)
    hi_h = hi.expand(B * C, 1, 1, 2)
    lo_v = lo.view(1, 1, 2, 1).expand(B * C, 1, 2, 1)
    hi_v = hi.view(1, 1, 2, 1).expand(B * C, 1, 2, 1)

    L = F.conv2d(x_r, lo_h, groups=B * C, stride=(1, 2))
    H = F.conv2d(x_r, hi_h, groups=B * C, stride=(1, 2))
    LL = F.conv2d(L, lo_v, groups=B * C, stride=(2, 1))
    LH = F.conv2d(L, hi_v, groups=B * C, stride=(2, 1))
    HL = F.conv2d(H, lo_v, groups=B * C, stride=(2, 1))
    HH = F.conv2d(H, hi_v, groups=B * C, stride=(2, 1))

    _, _, H2, W2 = LL.shape
    return (
        LL.reshape(B, C, H2, W2),
        LH.reshape(B, C, H2, W2),
        HL.reshape(B, C, H2, W2),
        HH.reshape(B, C, H2, W2),
    )


# ============================================================
#  SubbandGate: learnable per-subband weights for detail recombination
# ============================================================

class SubbandGate(nn.Module):
    """Learnable gating for DWT detail subbands (LH, HL, HH).

    GAP each subband -> concat [B,3C] -> MLP -> 3 sigmoid gates.
    Init: zero-last-layer -> gates = sigmoid(0) = 0.5 (all subbands half-open).
    """
    def __init__(self, ch):
        super().__init__()
        mid = max(ch // 4, 16)
        self.gate = nn.Sequential(
            nn.Linear(3 * ch, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, 3),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, lh, hl, hh, target_size):
        """lh,hl,hh: [B,C,H/2,W/2]. target_size: (H,W) to upsample to."""
        pooled = torch.cat([
            lh.mean(dim=(2, 3)),
            hl.mean(dim=(2, 3)),
            hh.mean(dim=(2, 3)),
        ], dim=1)  # [B, 3C]
        w = torch.sigmoid(self.gate(pooled))  # [B, 3]
        detail = (w[:, 0:1, None, None] * F.interpolate(lh, size=target_size, mode='bilinear', align_corners=False) +
                  w[:, 1:2, None, None] * F.interpolate(hl, size=target_size, mode='bilinear', align_corners=False) +
                  w[:, 2:3, None, None] * F.interpolate(hh, size=target_size, mode='bilinear', align_corners=False))
        return detail, w.detach()


# ============================================================
#  QRGate: Quality Routing Gate (pre-filter)
# ============================================================

class QRGate(nn.Module):
    """Scene-adaptive quality routing pre-filter.

    q = sigmoid(MLP(GAP(rgb_feat)))
    rgb_effective = q * rgb + (1-q) * ir

    Init: q=0.5 -> rgb_eff = 0.5*(rgb+ir), V20 anchor equivalent.
    Night (q->0): rgb_eff -> ir, fusion degrades gracefully to IR-only.
    Day   (q->1): rgb_eff -> rgb, full V20 fusion benefit.
    """
    def __init__(self, ch_rgb):
        super().__init__()
        h = max(16, ch_rgb // 8)
        self.mlp = nn.Sequential(
            nn.Linear(ch_rgb, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, rgb_feat, ir_feat):
        gap = rgb_feat.mean(dim=(2, 3))
        q = torch.sigmoid(self.mlp(gap))  # [B, 1]
        rgb_eff = q.view(-1, 1, 1, 1) * rgb_feat + (1 - q.view(-1, 1, 1, 1)) * ir_feat
        return rgb_eff, q


# ============================================================
#  Gaussian kernel helpers (V20 legacy, for --no-dwt ablation)
# ============================================================

def make_gaussian_kernel_2d(sigma, channels, kernel_size=None):
    if kernel_size is None:
        kernel_size = max(3, 2 * int(math.ceil(3.0 * sigma)) + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    ax = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    g1d = torch.exp(-0.5 * (ax / sigma) ** 2)
    g1d = g1d / g1d.sum()
    g2d = g1d[:, None] * g1d[None, :]
    return g2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, kernel_size, kernel_size)


def gaussian_blur_2d(x, sigma, kernel_size=None):
    if kernel_size is None:
        kernel_size = 2 * int(math.ceil(3.0 * sigma)) + 1
    if kernel_size % 2 == 0:
        kernel_size += 1
    C = x.shape[1]
    ax = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    g1d = torch.exp(-0.5 * (ax / sigma) ** 2)
    g1d = g1d / g1d.sum()
    kernel = g1d[:, None] * g1d[None, :]
    kernel = kernel.unsqueeze(0).unsqueeze(0).expand(C, 1, kernel_size, kernel_size)
    return F.conv2d(x, kernel, padding=kernel_size // 2, groups=C)


# ============================================================
#  Lightweight Cross-Attention (V20 P2, unchanged)
# ============================================================

class LightCrossAttn(nn.Module):
    def __init__(self, ch, num_heads=4):
        super().__init__()
        self.ch = ch
        self.num_heads = num_heads
        self.head_dim = ch // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Conv2d(ch, ch, 1, bias=False)
        self.kv_proj = nn.Conv2d(ch, ch * 2, 1, bias=False)
        self.out_proj = nn.Conv2d(ch, ch, 1, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, source, target):
        B, C, H, W = source.shape
        q = self.q_proj(source).view(B, self.num_heads, self.head_dim, H * W)
        kv = self.kv_proj(target).view(B, 2, self.num_heads, self.head_dim, H * W)
        k, v = kv[:, 0], kv[:, 1]
        attn = torch.softmax((q.transpose(-2, -1) @ k) * self.scale, dim=-1)
        out = (attn @ v.transpose(-2, -1)).transpose(-2, -1).reshape(B, C, H, W)
        return source + self.out_proj(out)


# ============================================================
#  Multi-Scale Structural Fusion (V20 P2, unchanged)
# ============================================================

class MultiScaleStructureFusion(nn.Module):
    def __init__(self, ch, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        sigmas = [1.0, 2.0, 4.0]
        for i, sigma in enumerate(sigmas):
            kernel = make_gaussian_kernel_2d(sigma, ch)
            self.register_buffer(f'gaussian_{i}', kernel)
        self.cross_ir = nn.ModuleList([LightCrossAttn(ch) for _ in range(num_scales)])
        self.cross_rgb = nn.ModuleList([LightCrossAttn(ch) for _ in range(num_scales)])
        self.scale_w = nn.Parameter(torch.ones(num_scales) / num_scales)
        self.out_proj = nn.Conv2d(ch * 2, ch, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, ir_low, rgb_low):
        C = ir_low.shape[1]
        ir_enhanced = 0.0
        rgb_enhanced = 0.0
        w = F.softmax(self.scale_w, dim=0)
        for i in range(self.num_scales):
            kernel = getattr(self, f'gaussian_{i}')
            pad = kernel.shape[-1] // 2
            ir_s = F.conv2d(ir_low, kernel, padding=pad, groups=C)
            rgb_s = F.conv2d(rgb_low, kernel, padding=pad, groups=C)
            ir_s_e = self.cross_ir[i](ir_s, rgb_s)
            rgb_s_e = self.cross_rgb[i](rgb_s, ir_s)
            ir_enhanced = ir_enhanced + w[i] * ir_s_e
            rgb_enhanced = rgb_enhanced + w[i] * rgb_s_e
        combined = torch.cat([ir_enhanced, rgb_enhanced], dim=1)
        return self.out_proj(combined)


# ============================================================
#  P123FusionLevelV20p: V20 fusion + DWT decomposition
# ============================================================

class P123FusionLevelV20p(nn.Module):
    """V20's P1/P2/P3 fusion with DWT replacing GaussianBlur decomposition.

    use_dwt=True:  DWT -> LL=base, LH+HL+HH=gated detail
    use_dwt=False: GaussianBlur(sigma=3) -> base, x-base = detail  (V20 legacy)
    """
    def __init__(self, ch, use_dwt=True):
        super().__init__()
        self.use_dwt = use_dwt

        # P1: zero-init Conv1x1 identity interaction
        self.p1_ir = nn.Conv2d(ch, ch, 1)
        self.p1_rgb = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.p1_ir.weight); nn.init.zeros_(self.p1_ir.bias)
        nn.init.zeros_(self.p1_rgb.weight); nn.init.zeros_(self.p1_rgb.bias)

        # P2: Multi-scale structural fusion (unchanged)
        self.p2_fusion = MultiScaleStructureFusion(ch)

        # DWT subband gates (for detail recombination)
        if use_dwt:
            self.ir_subband = SubbandGate(ch)
            self.rgb_subband = SubbandGate(ch)

        # Learnable band weights
        self.w1_raw = nn.Parameter(torch.zeros(1))
        self.w2_raw = nn.Parameter(torch.zeros(1))
        self.w3_raw = nn.Parameter(torch.zeros(1))

        # Refine residual (near-zero-init)
        self.refine = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )
        nn.init.normal_(self.refine[-1].weight, mean=0.0, std=0.001)
        nn.init.constant_(self.refine[-1].bias, 0)

    def forward(self, ir_feat, rgb_feat):
        target_size = ir_feat.shape[-2:]

        if self.use_dwt:
            ir_ll, ir_lh, ir_hl, ir_hh = haar_dwt(ir_feat)
            rgb_ll, rgb_lh, rgb_hl, rgb_hh = haar_dwt(rgb_feat)

            # P2 base: fusion at LL resolution (H/2×W/2) to avoid P3 OOM
            p2_delta = self.p2_fusion(ir_ll, rgb_ll)
            p2_delta = F.interpolate(p2_delta, size=target_size, mode='bilinear', align_corners=False)

            # P3 detail: gated LH+HL+HH, upsampled
            ir_p3, _ = self.ir_subband(ir_lh, ir_hl, ir_hh, target_size)
            rgb_p3, _ = self.rgb_subband(rgb_lh, rgb_hl, rgb_hh, target_size)
        else:
            # V20 legacy: GaussianBlur + stride-2 pool for P2 (mem-safe)
            sigma_struct = 3.0
            k_size = 2 * int(math.ceil(3.0 * sigma_struct)) + 1
            ir_p2_base = gaussian_blur_2d(ir_feat, sigma_struct, k_size)
            rgb_p2_base = gaussian_blur_2d(rgb_feat, sigma_struct, k_size)
            ir_p2_base = F.avg_pool2d(ir_p2_base, 2)
            rgb_p2_base = F.avg_pool2d(rgb_p2_base, 2)
            p2_delta = self.p2_fusion(ir_p2_base, rgb_p2_base)
            p2_delta = F.interpolate(p2_delta, size=target_size, mode='bilinear', align_corners=False)
            ir_p3 = ir_feat - F.interpolate(ir_p2_base, size=target_size, mode='bilinear', align_corners=False)
            rgb_p3 = rgb_feat - F.interpolate(rgb_p2_base, size=target_size, mode='bilinear', align_corners=False)

        # P1: Raw identity channel interaction
        p1 = self.p1_ir(ir_feat) + self.p1_rgb(rgb_feat)

        # P3: Sparse detail — max-select (edge_mode switches the rule for probes)
        _em = getattr(self, 'edge_mode', 'select')
        if _em == 'rank':
            # Rank-based allocation by the empirical CDF rank of |detail|.
            # Invariant to any strictly increasing per-modality map; if one stream is
            # constant (dead), its rank is 0 and the other stream takes over.
            def _cdf_rank(x, bins=128):
                B = x.shape[0]
                out = torch.empty_like(x)
                for b in range(B):
                    v = x[b].abs().flatten()
                    lo, hi = float(v.min()), float(v.max())
                    if hi - lo < 1e-8:
                        out[b] = 0.0
                        continue
                    hist = torch.histc(v, bins=bins, min=lo, max=hi)
                    cdf = torch.cumsum(hist, 0) / v.numel()
                    idx = ((v - lo) / (hi - lo) * (bins - 1)).long().clamp(0, bins - 1)
                    out[b] = cdf[idx].view_as(x[b])
                return out
            with torch.no_grad():
                u_i = _cdf_rank(ir_p3)
                u_r = _cdf_rank(rgb_p3)
                den = u_i + u_r
                w = torch.where(den > 1e-6, u_i / den.clamp_min(1e-6),
                                torch.full_like(u_i, 0.5))
            p3 = w * ir_p3 + (1 - w) * rgb_p3
        elif _em == 'mean':
            p3 = (ir_p3 + rgb_p3) * 0.5
        elif _em == 'ir':
            p3 = ir_p3
        elif _em == 'rgb':
            p3 = rgb_p3
        elif _em == 'coincide':
            p3 = torch.sign(ir_p3 + rgb_p3) * (ir_p3.abs() * rgb_p3.abs()).sqrt()
        else:
            p3 = torch.where(ir_p3.abs() > rgb_p3.abs(), ir_p3, rgb_p3)

        w1 = torch.sigmoid(self.w1_raw)
        w2 = torch.sigmoid(self.w2_raw)
        w3 = torch.sigmoid(self.w3_raw)
        _aa = getattr(self, 'anchor_alpha', 0.5)   # 0.5 = the fixed mean anchor
        anchor = _aa * ir_feat + (1.0 - _aa) * rgb_feat
        fused = w1 * p1 + w2 * p2_delta + w3 * p3 + anchor

        return self.refine(fused) + fused

    def get_weights(self):
        return {
            'w1': torch.sigmoid(self.w1_raw).item(),
            'w2': torch.sigmoid(self.w2_raw).item(),
            'w3': torch.sigmoid(self.w3_raw).item(),
        }


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
