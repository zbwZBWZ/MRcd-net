import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

# ==================== 新增：可微光流对齐函数 ====================
def feature_warp(feature, flow):
    """
    可微双线性采样：根据光流场对齐特征图
    Args:
        feature: [B, C, H, W]  待对齐特征
        flow: [B, 2, H, W]     光流场（水平+垂直偏移）
    Returns:
        warped: [B, C, H, W]   对齐后的特征
    """
    B, C, H, W = feature.shape
    # 生成标准网格坐标
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=feature.device),
        torch.arange(W, device=feature.device),
        indexing='ij'
    )
    grid = torch.stack([grid_x, grid_y], dim=0).float()
    grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)

    # 叠加光流偏移
    warped_grid = grid + flow
    # 归一化到[-1, 1]（grid_sample要求）
    warped_grid[:, 0] = 2 * warped_grid[:, 0] / (W - 1) - 1
    warped_grid[:, 1] = 2 * warped_grid[:, 1] / (H - 1) - 1
    warped_grid = warped_grid.permute(0, 2, 3, 1)

    # 双线性采样
    warped = F.grid_sample(
        feature, warped_grid,
        mode='bilinear', padding_mode='border', align_corners=True
    )
    return warped


# ==================== 新增：三级由粗到细轻量级配准子网络 ====================
class LightRegistrationHead(nn.Module):
    """
    输入: T1/T2的4层特征 [C1(24), C2(32), C3(96), C4(320)]
    输出: 对齐后的4层T2特征 + 4层光流
    """
    def __init__(self, channels=[24, 32, 96, 320]):
        super().__init__()
        # Level4（最粗，C4层）：输入640通道
        self.flow_head4 = nn.Sequential(
            nn.Conv2d(channels[3] * 2, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1)
        )
        # Level3（C3层）：输入192+2=194通道
        self.flow_head3 = nn.Sequential(
            nn.Conv2d(channels[2] * 2 + 2, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1)
        )
        # Level2（C2层）：输入64+2=66通道
        self.flow_head2 = nn.Sequential(
            nn.Conv2d(channels[1] * 2 + 2, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, 1)
        )

    def forward(self, feats1, feats2):
        C1_1, C2_1, C3_1, C4_1 = feats1   # T1的4层特征
        C1_2, C2_2, C3_2, C4_2 = feats2   # T2的4层特征

        # ---------- Level4: 最粗尺度 ----------
        x4 = torch.cat([C4_1, C4_2], dim=1)
        flow4 = self.flow_head4(x4)
        warp_C4 = feature_warp(C4_2, flow4)

        # ---------- Level3: 中尺度 ----------
        flow4_up = F.interpolate(flow4, scale_factor=2, mode='bilinear', align_corners=True)
        x3 = torch.cat([C3_1, C3_2, flow4_up], dim=1)
        flow3 = self.flow_head3(x3) + flow4_up   # 残差连接
        warp_C3 = feature_warp(C3_2, flow3)

        # ---------- Level2: 细尺度 ----------
        flow3_up = F.interpolate(flow3, scale_factor=2, mode='bilinear', align_corners=True)
        x2 = torch.cat([C2_1, C2_2, flow3_up], dim=1)
        flow2 = self.flow_head2(x2) + flow3_up   # 残差连接
        warp_C2 = feature_warp(C2_2, flow2)

        # ---------- Level1: 最细尺度（直接上采样光流） ----------
        flow1 = F.interpolate(flow2, scale_factor=2, mode='bilinear', align_corners=True)
        warp_C1 = feature_warp(C1_2, flow1)

        warped_feats = [warp_C1, warp_C2, warp_C3, warp_C4]
        flows = [flow1, flow2, flow3, flow4]   # 从细到粗
        return warped_feats, flows


# ==================== 新增：几何-语义双向交互模块 ====================
class BidirectionalFusion(nn.Module):
    """
    输入: diff_feat[B,C,H,W] 特征差分, flow[B,2,H,W] 光流
    输出: 融合增强后的特征 [B,C,H,W]，通道数不变
    """
    def __init__(self, in_channels):
        super().__init__()
        # 光流→几何注意力：2通道升维到C通道
        self.flow_attn = nn.Sequential(
            nn.Conv2d(2, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )
        # 语义变化注意力
        self.sem_attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )
        # 最终融合卷积（深度可分离）
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, diff_feat, flow):
        # 1. 几何加权语义：光流注意力抑制配准误差导致的虚警
        flow_weight = self.flow_attn(flow)
        sem_enhanced = diff_feat * flow_weight

        # 2. 语义加权几何：变化注意力引导光流关注变化区域
        sem_weight = self.sem_attn(diff_feat)
        # 反向反馈（不改变光流，仅作为特征调制）
        sem_enhanced = sem_enhanced * (1 + sem_weight)

        # 3. 融合输出
        out = self.fuse(sem_enhanced)
        return out



# ========================
# 1. ECA 轻量注意力
# ========================
class ECA(nn.Module):
    def __init__(self, channel, k_size=3):
        super(ECA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


# ========================
# 2. 轻量化多尺度融合 LMFFM
# ========================
class LMFFM(nn.Module):
    def __init__(self, in_channels, out_channels=64):
        super(LMFFM, self).__init__()
        self.dwconv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3,
                                 dilation=3, padding=3, groups=in_channels, bias=False)
        self.dwconv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3,
                                 dilation=6, padding=6, groups=in_channels, bias=False)
        self.dwconv3 = nn.Conv2d(in_channels, in_channels, kernel_size=3,
                                 dilation=12, padding=12, groups=in_channels, bias=False)
        self.conv1x1 = nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.dwconv1(x)
        x2 = self.dwconv2(x)
        x3 = self.dwconv3(x)
        out = torch.cat([x, x1, x2, x3], dim=1)
        out = self.conv1x1(out)
        out = self.bn(out)
        out = self.relu(out)
        return out


# ========================
# 4. 主模型 MobileCDNet（支持消融实验）
# ========================
class MobileCDNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, use_lmffm=True):
        super(MobileCDNet, self).__init__()
        self.use_lmffm = use_lmffm

        # ========== 主干网络 ==========
        self.backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features[:16]
        self.feat_indices = [3, 6, 10, 15]

        # ========== 先跑一次前向传播，自动获取真实的通道数 ==========
        with torch.no_grad():
            dummy = torch.randn(1, 3, 256, 256)
            real_channels = []
            real_sizes = []
            for i, layer in enumerate(self.backbone):
                dummy = layer(dummy)
                if i in self.feat_indices:
                    real_channels.append(dummy.shape[1])
                    real_sizes.append(dummy.shape[2:])
            print(f"✅ 自动检测到的真实通道数: {real_channels}")

        # ========== ECA 注意力 ==========
        self.eca1 = ECA(channel=real_channels[2])
        self.eca2 = ECA(channel=real_channels[3])

        # ========== LMFFM 模块或普通融合模块 ==========
        if self.use_lmffm:
            self.lmffm1 = LMFFM(in_channels=real_channels[0], out_channels=real_channels[0])
            self.lmffm2 = LMFFM(in_channels=real_channels[1], out_channels=real_channels[1])
            self.lmffm3 = LMFFM(in_channels=real_channels[2], out_channels=64)
            self.lmffm4 = LMFFM(in_channels=real_channels[3], out_channels=128)
        else:
            # 普通融合：1x1卷积，保持输出通道数与LMFFM完全一致
            self.fusion1 = nn.Sequential(
                nn.Conv2d(real_channels[0], real_channels[0], kernel_size=1, bias=False),
                nn.BatchNorm2d(real_channels[0]),
                nn.ReLU(inplace=True)
            )
            self.fusion2 = nn.Sequential(
                nn.Conv2d(real_channels[1], real_channels[1], kernel_size=1, bias=False),
                nn.BatchNorm2d(real_channels[1]),
                nn.ReLU(inplace=True)
            )
            self.fusion3 = nn.Sequential(
                nn.Conv2d(real_channels[2], 64, kernel_size=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
            self.fusion4 = nn.Sequential(
                nn.Conv2d(real_channels[3], 128, kernel_size=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True)
            )

        # ========== 计算解码器输入通道数 ==========
        decoder_in_channels = real_channels[0] + real_channels[1] + 64 + 128
        print(f"✅ 解码器输入通道数: {decoder_in_channels}")

        # ========== 解码器（输出改为1通道） ==========
        self.decoder = nn.Sequential(
            nn.Conv2d(decoder_in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1)
        )

    def forward(self, x1, x2):
        # 保存原始输入尺寸，用于最后上采样
        original_size = x1.shape[2:]

        feats1 = []
        feats2 = []

        # ========== 提取特征 + ECA ==========
        for i, layer in enumerate(self.backbone):
            x1 = layer(x1)
            x2 = layer(x2)
            if i in self.feat_indices:
                if i == 10:
                    x1 = self.eca1(x1)
                    x2 = self.eca1(x2)
                if i == 15:
                    x1 = self.eca2(x1)
                    x2 = self.eca2(x2)
                feats1.append(x1)
                feats2.append(x2)

        # ========== LMFFM 融合 + 差分 ==========
        diff_feats = []
        for i, (f1, f2) in enumerate(zip(feats1, feats2)):
            if self.use_lmffm:
                if i == 0:
                    f1 = self.lmffm1(f1)
                    f2 = self.lmffm1(f2)
                elif i == 1:
                    f1 = self.lmffm2(f1)
                    f2 = self.lmffm2(f2)
                elif i == 2:
                    f1 = self.lmffm3(f1)
                    f2 = self.lmffm3(f2)
                elif i == 3:
                    f1 = self.lmffm4(f1)
                    f2 = self.lmffm4(f2)
            else:
                # 使用普通融合
                if i == 0:
                    f1 = self.fusion1(f1)
                    f2 = self.fusion1(f2)
                elif i == 1:
                    f1 = self.fusion2(f1)
                    f2 = self.fusion2(f2)
                elif i == 2:
                    f1 = self.fusion3(f1)
                    f2 = self.fusion3(f2)
                elif i == 3:
                    f1 = self.fusion4(f1)
                    f2 = self.fusion4(f2)

            diff = torch.abs(f1 - f2)
            diff_feats.append(diff)

        # ========== 特征拼接 ==========
        for i in range(len(diff_feats)):
            if i == 0:
                fused = diff_feats[i]
            else:
                fused = torch.cat([
                    fused,
                    F.interpolate(diff_feats[i], size=fused.shape[2:], mode='bilinear', align_corners=True)
                ], dim=1)

        # ========== 解码器 ==========
        out = self.decoder(fused)

        # ========== 关键修复：强制上采样回原始尺寸！ ==========
        out = F.interpolate(out, size=original_size, mode='bilinear', align_corners=True)

        return out, feats1[-1], feats2[-1]


# ==================== 修正版：MR-CDNet 主模型 ====================
class MRCDNet(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        # ========== 主干：和 MobileCDNet 完全一致，保证权重可复用 ==========
        self.backbone = mobilenet_v2(weights=None).features[:16]
        self.feat_indices = [3, 6, 10, 15]

        # ========== 自动获取真实通道数（和原模型对齐） ==========
        with torch.no_grad():
            dummy = torch.randn(1, 3, 256, 256)
            real_channels = []
            real_sizes = []
            for i, layer in enumerate(self.backbone):
                dummy = layer(dummy)
                if i in self.feat_indices:
                    real_channels.append(dummy.shape[1])
                    real_sizes.append(dummy.shape[2:])
        self.channels = real_channels  # [24, 32, 64, 160]

        # ========== ECA 注意力（和原模型完全一致） ==========
        self.eca1 = ECA(channel=real_channels[2])
        self.eca2 = ECA(channel=real_channels[3])

        # ========== LMFFM 模块（和原模型参数完全一致，保证权重可加载） ==========
        self.lmffm1 = LMFFM(in_channels=real_channels[0], out_channels=real_channels[0])
        self.lmffm2 = LMFFM(in_channels=real_channels[1], out_channels=real_channels[1])
        self.lmffm3 = LMFFM(in_channels=real_channels[2], out_channels=64)
        self.lmffm4 = LMFFM(in_channels=real_channels[3], out_channels=128)

        # ========== 解码器（和原模型完全一致） ==========
        decoder_in_channels = real_channels[0] + real_channels[1] + 64 + 128
        self.decoder = nn.Sequential(
            nn.Conv2d(decoder_in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1)
        )

        # ========== 新增：配准子网络 ==========
        self.reg_head = LightRegistrationHead(channels=real_channels)

        # ========== 新增：4层双向交互模块 ==========
        self.fuse1 = BidirectionalFusion(real_channels[0])
        self.fuse2 = BidirectionalFusion(real_channels[1])
        self.fuse3 = BidirectionalFusion(64)
        self.fuse4 = BidirectionalFusion(128)

    def forward(self, x1, x2):
        original_size = x1.shape[2:]

        # ========== 第一步：共享主干提取4层特征 ==========
        features1 = []
        features2 = []

        x = x1
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in self.feat_indices:
                if i == 10:
                    x = self.eca1(x)
                if i == 15:
                    x = self.eca2(x)
                features1.append(x)

        x = x2
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in self.feat_indices:
                if i == 10:
                    x = self.eca1(x)
                if i == 15:
                    x = self.eca2(x)
                features2.append(x)

        # ========== 第二步：配准对齐 T2 特征 ==========
        warped_feats2, flows = self.reg_head(features1, features2)
        flow1, flow2, flow3, flow4 = flows

        # ========== 第三步：分别做 LMFFM → 差分 → 交互增强 ==========
        # 第4层（最深）
        f1_4 = self.lmffm4(features1[3])
        f2_4 = self.lmffm4(warped_feats2[3])
        diff4 = torch.abs(f1_4 - f2_4)
        d4 = self.fuse4(diff4, flow4)

        # 第3层
        f1_3 = self.lmffm3(features1[2])
        f2_3 = self.lmffm3(warped_feats2[2])
        diff3 = torch.abs(f1_3 - f2_3)
        d3 = self.fuse3(diff3, flow3)

        # 第2层
        f1_2 = self.lmffm2(features1[1])
        f2_2 = self.lmffm2(warped_feats2[1])
        diff2 = torch.abs(f1_2 - f2_2)
        d2 = self.fuse2(diff2, flow2)

        # 第1层（最浅）
        f1_1 = self.lmffm1(features1[0])
        f2_1 = self.lmffm1(warped_feats2[0])
        diff1 = torch.abs(f1_1 - f2_1)
        d1 = self.fuse1(diff1, flow1)

        # ========== 第四步：自顶向下多尺度融合（和原模型逻辑一致） ==========
        d4_up = F.interpolate(d4, size=d3.shape[2:], mode='bilinear', align_corners=True)
        d3_cat = torch.cat([d3, d4_up], dim=1)

        d3_up = F.interpolate(d3_cat, size=d2.shape[2:], mode='bilinear', align_corners=True)
        d2_cat = torch.cat([d2, d3_up], dim=1)

        d2_up = F.interpolate(d2_cat, size=d1.shape[2:], mode='bilinear', align_corners=True)
        d1_cat = torch.cat([d1, d2_up], dim=1)

        # ========== 第五步：解码器 + 上采样回原图尺寸 ==========
        out = self.decoder(d1_cat)
        out = F.interpolate(out, size=original_size, mode='bilinear', align_corners=True)

        return out, flows

#消融
class MRCDNet_Ablation(nn.Module):
    def __init__(self, use_change_aware=True, use_bidirectional=True, use_joint_loss=True):
        super().__init__()
        from torchvision.models import mobilenet_v2
        self.backbone = mobilenet_v2(weights=None).features

        self.eca1 = ECA(24)
        self.eca2 = ECA(32)
        self.lmffm1 = LMFFM(96, 24)
        self.lmffm2 = LMFFM(128, 32)
        self.lmffm3 = LMFFM(256, 64)
        self.lmffm4 = LMFFM(640, 128)

        self.decoder = nn.Sequential(
            nn.Conv2d(248, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1, padding=0),
        )

        self.use_change_aware = use_change_aware
        self.use_bidirectional = use_bidirectional

        if use_change_aware:
            self.reg_head = LightRegistrationHead(channels=[24, 32, 96, 320])
        else:
            self.reg_head = LightRegistrationHead(channels=[24, 32, 96, 320])  # 普通配准

        if use_bidirectional:
            self.fuse1 = BidirectionalFusion(24)
            self.fuse2 = BidirectionalFusion(32)
            self.fuse3 = BidirectionalFusion(64)
            self.fuse4 = BidirectionalFusion(128)

    def forward(self, x1, x2):
        features1, features2 = [], []
        x = x1
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in [3, 6, 13, 18]: features1.append(x)
        x = x2
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in [3, 6, 13, 18]: features2.append(x)

        warped_feats2, flows = self.reg_head(features1, features2)
        flow1, flow2, flow3, flow4 = flows

        # LMFFM + 可选交互
        f4_cat = torch.cat([features1[3], warped_feats2[3]], dim=1)
        d4 = self.lmffm4(f4_cat)
        if self.use_bidirectional:
            d4 = self.fuse4(d4, flow4)

        f3_cat = torch.cat([features1[2], warped_feats2[2]], dim=1)
        d3 = self.lmffm3(f3_cat)
        if self.use_bidirectional:
            d3 = self.fuse3(d3, flow3)

        f2_cat = torch.cat([features1[1], warped_feats2[1]], dim=1)
        d2 = self.lmffm2(f2_cat)
        d2 = self.eca2(d2)
        if self.use_bidirectional:
            d2 = self.fuse2(d2, flow2)

        f1_cat = torch.cat([features1[0], warped_feats2[0]], dim=1)
        d1 = self.lmffm1(f1_cat)
        d1 = self.eca1(d1)
        if self.use_bidirectional:
            d1 = self.fuse1(d1, flow1)

        # 多尺度融合
        d4_up = F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=True)
        d3_cat = torch.cat([d3, d4_up], dim=1)
        d3_up = F.interpolate(d3_cat, scale_factor=2, mode='bilinear', align_corners=True)
        d2_cat = torch.cat([d2, d3_up], dim=1)
        d2_up = F.interpolate(d2_cat, scale_factor=2, mode='bilinear', align_corners=True)
        d1_cat = torch.cat([d1, d2_up], dim=1)

        out = self.decoder(d1_cat)
        out = F.interpolate(out, scale_factor=4, mode='bilinear', align_corners=True)
        return out, flows
