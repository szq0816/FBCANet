import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

class SpectralBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual
        return self.relu(x)

class SpectralLocal(nn.Module):
    def __init__(self, in_channels, out_channels=64):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, out_channels, 1)  # 1x1 投影
        self.block1 = SpectralBlock(out_channels)
        self.block2 = SpectralBlock(out_channels)
        self.block3 = SpectralBlock(out_channels)
        self.block4 = SpectralBlock(out_channels)
        self.block5 = SpectralBlock(out_channels)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.view(b, c, h * w)
        x = self.proj(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        # x = self.block5(x)
        return x.view(b, -1, h, w).permute(0, 2, 3, 1)

class SpectralGlobal(nn.Module):
    def __init__(self, in_channels, dim=64,num_heads=4,patch_size=11):
        super().__init__()
        self.proj1 = nn.Linear(in_channels, dim)
        self.spectral_pe = nn.Parameter(torch.randn(dim) * 0.02)
        self.freq = SpectralGFEF(dim)
        self.proj2 = nn.Linear(dim, dim)
        self.attn = BCGA(in_dims=dim, token_dim=dim, num_heads=num_heads,H=patch_size,W=patch_size)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).reshape(-1, c)
        x = self.proj1(x)
        x = x + self.spectral_pe


        x = x.view(b, h, w, -1).permute(0, 3, 1, 2)
        x = self.freq(x)
        x = x.permute(0, 2, 3, 1).reshape(b, h * w, -1)

        x = self.proj2(x)

        attn_out = self.attn(x)

        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x.view(b, h, w, -1)



class SpatialLocal(nn.Module):
    def __init__(self, in_channels, out_channels=64):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        self.dfai1 = DFAI(
            in_channels=out_channels,
            ratio=(0.25, 0.25),
            patch=(8, 8),
            isdct=True
        )
        self.dfai2 = DFAI(
            in_channels=out_channels,
            ratio=(0.25, 0.25),
            patch=(8, 8),
            isdct=True
        )
        self.dfai3 = DFAI(
            in_channels=out_channels,
            ratio=(0.25, 0.25),
            patch=(8, 8),
            isdct=True
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.proj(x)
        residual = x

        x1 = self.dfai1(x)
        x = residual + x1
        residual = x

        x2 = self.dfai2(x)
        x = residual + x2
        residual = x

        x3 = self.dfai3(x)
        x = residual + x3

        x = self.relu(x)
        return x

class SpatialGlobal(nn.Module):
    def __init__(self, in_channels, dim=64, num_heads=4,patch_size=11):
        super().__init__()
        total_dim = dim * num_heads
        self.proj_in = nn.Linear(in_channels, total_dim)
        self.freq = SpatialGFEF(total_dim)
        self.attn = BCGA(in_dims=total_dim,token_dim=dim,num_heads=num_heads,H=patch_size,W=patch_size)
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, C)  # [B, N, C]
        x = self.proj_in(x)
        x_4d = x.permute(0, 2, 1).view(B, -1, H, W)  # [B, total_dim, H, W]
        x_4d = self.freq(x_4d)  # [B, total_dim, H, W]
        x = x_4d.view(B, -1, N).permute(0, 2, 1)  # [B, N, total_dim]
        # ===================================
        x = self.attn(x)                               # [B, N, dim]
        x = x.reshape(B, H, W, self.dim).permute(0, 3, 1, 2)  # [B, dim, H, W]
        return x


class SpectralGFEF(nn.Module):
    def __init__(self, in_channels, reduction=2):
        super().__init__()
        self.in_channels = in_channels

        self.real_conv1 = nn.Conv1d(1, 1, kernel_size=1)
        self.real_dw = nn.Conv1d(1, 1, kernel_size=3, padding=1, groups=1)
        self.imag_conv1 = nn.Conv1d(1, 1, kernel_size=1)
        self.imag_dw = nn.Conv1d(1, 1, kernel_size=3, padding=1, groups=1)
        self.act = nn.SiLU()

        self.freq_mlp = nn.Sequential(
            nn.Conv1d(2, 4, 1),
            nn.SiLU(),
            nn.Conv1d(4, 2, 1)
        )

        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(2, 1, 1),
            nn.Sigmoid()
        )
        self.sa = nn.Sequential(
            nn.Conv1d(2, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        identity = x

        x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)
        x_fft = torch.fft.rfft(x_flat, dim=-1, norm='ortho')

        real = torch.real(x_fft).unsqueeze(1)  # [N, 1, F]
        imag = torch.imag(x_fft).unsqueeze(1)

        # ✅ 独立处理
        real = self.act(self.real_dw(self.act(self.real_conv1(real))))
        imag = self.act(self.imag_dw(self.act(self.imag_conv1(imag))))

        freq_cat = torch.cat([real, imag], dim=1)  # [N, 2, F]

        # ✅ MLP 残差
        freq_cat = self.freq_mlp(freq_cat) + freq_cat

        ca_w = self.ca(freq_cat)
        sa_w = self.sa(freq_cat)
        freq_att = freq_cat * ca_w * sa_w

        real_out, imag_out = freq_att.chunk(2, dim=1)
        real_out = real_out.squeeze(1)
        imag_out = imag_out.squeeze(1)
        fft_recon = torch.complex(real_out, imag_out)

        x_recon = torch.fft.irfft(fft_recon, n=C, dim=-1, norm='ortho')
        x_recon = x_recon.view(B, H, W, C).permute(0, 3, 1, 2)

        return identity + self.alpha * x_recon

class SpatialGFEF(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.freq_norm = nn.BatchNorm2d(dim)

        self.shared_conv1 = nn.Conv2d(dim, dim, 1)
        self.shared_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.act = nn.SiLU()


        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 2, dim // 4, 1),
            nn.SiLU(),
            nn.Conv2d(dim // 4, dim * 2, 1),
            nn.Sigmoid()
        )
        self.sa = nn.Sequential(
            nn.Conv2d(dim * 2, 1, 3, padding=1),
            nn.Sigmoid()
        )

        self.proj = nn.Conv2d(dim, dim, 1)
        self.alpha = nn.Parameter(torch.ones(1))

    def forward(self, x):
        identity = x
        x_freq = self.freq_norm(x)

        ffted = torch.fft.rfft2(x_freq, norm='ortho')
        real = torch.real(ffted)
        imag = torch.imag(ffted)

        real = self.act(self.shared_dw(self.act(self.shared_conv1(real))))
        imag = self.act(self.shared_dw(self.act(self.shared_conv1(imag))))

        freq_cat = torch.cat([real, imag], dim=1)

        # 通道 + 空间注意力
        ca_w = self.ca(freq_cat)
        sa_w = self.sa(freq_cat)
        freq_att = freq_cat * ca_w * sa_w

        real_out, imag_out = freq_att.chunk(2, dim=1)
        fft_recon = torch.complex(real_out, imag_out)
        x_recon = torch.fft.irfft2(fft_recon, s=x.shape[-2:], norm='ortho')
        x_recon = self.proj(x_recon)

        # 可学习残差
        return identity + self.alpha * x_recon



import torch
import torch.nn as nn
import einops

class BCGA(nn.Module):
    def __init__(self, in_dims=512, token_dim=256, num_heads=4, H=11, W=11):
        super().__init__()
        self.H, self.W = H, W
        self.N = H * W

        # LGA core
        self.to_query = nn.Linear(in_dims, token_dim * num_heads)
        self.to_key = nn.Linear(in_dims, token_dim * num_heads)

        # ✅ 小方差初始化（关键！）
        self.w_g = nn.Parameter(torch.randn(token_dim * num_heads, 1) * 0.01)

        self.Proj = nn.Linear(token_dim * num_heads, token_dim * num_heads)
        self.norm_out = nn.LayerNorm(token_dim * num_heads)
        self.final = nn.Linear(token_dim * num_heads, token_dim)

        # Spatial & Channel Attention (no sigmoid!)
        self.spatial_conv = nn.Conv2d(in_dims, in_dims, 3, 1, 1)
        self.spatial_norm = nn.BatchNorm2d(in_dims)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.channel_conv = nn.Conv2d(in_dims, in_dims, 1)

    def forward(self, x):
        B, N, C = x.shape
        assert N == self.N, f"Token number {N} != H*W={self.N}"

        # Step 1: LGA core
        Q = self.to_query(x)
        K = self.to_key(x)
        Q = F.normalize(Q, dim=-1)
        K = F.normalize(K, dim=-1)


        A = Q @ self.w_g
        A = F.normalize(A, dim=1)

        G = torch.sum(A * Q, dim=1)
        G = einops.repeat(G, "b d -> b repeat d", repeat=N)


        x_reshaped = x.transpose(1, 2).reshape(B, C, self.H, self.W)

        # Spatial
        spatial_feat = self.spatial_norm(x_reshaped)
        spatial_feat = self.spatial_conv(spatial_feat)
        spatial_feat = F.relu(spatial_feat)
        spatial_weight_flat = spatial_feat.reshape(B, C, -1).transpose(1, 2)

        # Channel
        channel_feat = self.avgpool(x_reshaped)
        channel_feat = self.channel_conv(channel_feat)
        channel_feat = F.relu(channel_feat)


        channel_weight_flat = channel_feat.squeeze(-1).squeeze(-1)
        channel_weight_expanded = einops.repeat(channel_weight_flat, "b c -> b n c", n=N)
        attention_bias = torch.sigmoid(spatial_weight_flat) * torch.sigmoid(channel_weight_expanded)

        out = self.Proj(G * K) + Q + attention_bias

        out = self.norm_out(out)
        out = F.gelu(out)
        out = self.final(out)
        return out


import torch_dct as DCT
class DSI(nn.Module):
    def __init__(self,
                 in_channels,
                 ratio,
                 isdct=True):
        super(DSI, self).__init__()
        self.ratio = ratio
        self.isdct = isdct

        if not self.isdct:

            self.spatial1x1 = nn.Sequential(
                nn.Conv2d(in_channels, 1, kernel_size=1, bias=False),
                nn.Sigmoid()
            )
        else:

            num_groups = max(1, in_channels // 8)
            self.dct_norm = nn.GroupNorm(num_groups, in_channels)


            reduction = 4
            self.gate_network = nn.Sequential(
                nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_channels // reduction),
                nn.GELU(),
                nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
                nn.Sigmoid()
            )


            self.source_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1,
                                         groups=in_channels, bias=False)


            self.alpha = nn.Parameter(torch.tensor(0.0))

    def _compute_weight(self, h, w, ratio):
        h0 = int(h * ratio[0])
        w0 = int(w * ratio[1])
        weight = torch.ones((h, w), requires_grad=False)
        weight[:h0, :w0] = 0
        return weight

    def forward(self, x):
        _, _, h0, w0 = x.size()

        if not self.isdct:
            return x * self.spatial1x1(x)


        idct = DCT.dct_2d(x, norm='ortho')
        weight = self._compute_weight(h0, w0, self.ratio).to(x.device)
        weight = weight.view(1, h0, w0).expand_as(idct)
        dct = idct * weight
        dct_ = DCT.idct_2d(dct, norm='ortho')


        high_freq = self.dct_norm(dct_)

        gate = self.gate_network(high_freq)

        source = self.source_conv(high_freq)
        clean_high_freq = source * gate

        return x + self.alpha * clean_high_freq


class DCI(nn.Module):
    def __init__(self,
                 in_channels,
                 patch,
                 ratio,
                 isdct=True
                 ):
        super(DCI, self).__init__()
        self.in_channels = in_channels
        self.h = patch[0]
        self.w = patch[1]
        self.ratio = ratio
        self.isdct = isdct


        self.channel1x1 = nn.Sequential(
            *[nn.Conv2d(in_channels, in_channels, 1, groups=32)],
        )
        self.channel2x1 = nn.Sequential(
            *[nn.Conv2d(in_channels, in_channels, 1, groups=32)],
        )
        self.relu = nn.ReLU()

    def _compute_weight(self, h, w, ratio):
        h0 = int(h * ratio[0])
        w0 = int(w * ratio[1])
        weight = torch.ones((h, w), requires_grad=False)
        weight[:h0, :w0] = 0
        return weight

    def forward(self, x):
        n, c, h, w = x.size()
        if not self.isdct:
            amaxp = F.adaptive_max_pool2d(x, output_size=(1, 1))
            aavgp = F.adaptive_avg_pool2d(x, output_size=(1, 1))
            channel = self.channel1x1(self.relu(amaxp)) + self.channel1x1(self.relu(aavgp))

            return x * torch.sigmoid(self.channel2x1(channel))

        idct = DCT.dct_2d(x, norm='ortho')
        weight = self._compute_weight(h, w, self.ratio).to(x.device)
        weight = weight.view(1, h, w).expand_as(idct)
        dct = idct * weight
        dct_ = DCT.idct_2d(dct, norm='ortho')
        amaxp = F.adaptive_max_pool2d(dct_, output_size=(self.h, self.w))
        aavgp = F.adaptive_avg_pool2d(dct_, output_size=(self.h, self.w))

        amaxp = torch.sum(self.relu(amaxp), dim=[2, 3]).view(n, c, 1, 1)
        aavgp = torch.sum(self.relu(aavgp), dim=[2, 3]).view(n, c, 1, 1)

        channel = self.channel1x1(amaxp) + self.channel1x1(aavgp)
        return x * torch.sigmoid(self.channel2x1(channel))

class DFAI(nn.Module):
    def __init__(self,
                 in_channels,
                 ratio=(0.25, 0.25),
                 patch=(8, 8),
                 isdct=True):
        super(DFAI, self).__init__()

        self.spatial = DSI(in_channels, ratio=ratio, isdct=isdct)
        self.channel = DCI(in_channels, patch=patch, ratio=ratio, isdct=isdct)

        self.out = nn.Sequential(
            *[nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
              nn.GroupNorm(32, in_channels)]
        )
    def forward(self, x):
        spatial = self.spatial(x)
        channel = self.channel(x)
        return self.out(spatial + channel)


class DoubleBranchFusion(nn.Module):
    def __init__(self, in_channels, out_channels=None, reduction=16):

        super().__init__()
        self.out_channels = out_channels if out_channels is not None else in_channels

        def make_branch():
            return nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
                nn.GELU(),
                nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
                nn.Sigmoid()
            )

        self.branch_spatial = make_branch()
        self.branch_spectral = make_branch()

        if self.out_channels != in_channels:
            self.proj_out = nn.Conv2d(in_channels, self.out_channels, 1)
        else:
            self.proj_out = nn.Identity()

    def forward(self, spatial, spectral):
        spatial = spatial.permute(0, 3, 1, 2)
        spectral = spectral.permute(0, 3, 1, 2)


        w_s = self.branch_spatial(spatial)
        w_p = self.branch_spectral(spectral)
        fused = spatial * torch.sigmoid(w_s) + spectral * torch.sigmoid(w_p)

        fused = self.proj_out(fused)

        return fused.permute(0, 2, 3, 1)



class Classifier(nn.Module): #增加非线性层
    def __init__(self, in_dim, num_classes, hidden_dim=None, dropout=0.5):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = in_dim

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        # x: [B, H, W, D]
        x = x.permute(0, 3, 1, 2)
        return self.classifier(x)

class FBCANet(nn.Module):
    def __init__(self, in_channels, num_classes, dim=64,reduction=16,patch_size=11):
        super().__init__()
        self.spectral_local = SpectralLocal(in_channels, dim)
        self.spectral_global = SpectralGlobal(in_channels, dim,num_heads=1,patch_size=patch_size)

        self.spatial_local = SpatialLocal(in_channels, dim)
        self.spatial_global = SpatialGlobal(in_channels, dim,num_heads=4,patch_size=patch_size)
        self.freq_proj = nn.Conv2d(in_channels, dim, kernel_size=1, bias=False)
        self.fusion2 = DoubleBranchFusion(dim, dim, reduction)

        self.classifier = Classifier(dim, num_classes)

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape

        spec_local = self.spectral_local(x)
        spec_global = self.spectral_global(x)

        spa_local = self.spatial_local(x)
        spa_global = self.spatial_global(x)

        spa_local = spa_local.permute(0, 2, 3, 1)
        spa_global = spa_global.permute(0, 2, 3, 1)

        combined_spatial = spa_local + spa_global
        combined_spectral = spec_local + spec_global

        fused_feat = self.fusion2(combined_spatial, combined_spectral)
        pred = self.classifier(fused_feat)
        return pred