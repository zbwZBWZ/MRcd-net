import torch
import torch.nn as nn
import torch.nn.functional as F
from . import MobileNetV2


def warp_feature(feature, flow):
    """
    可微双线性采样：用光流对特征图进行对齐
    feature: [B, C, H, W] 原始特征
    flow: [B, 2, H, W] 光流场（x方向位移, y方向位移）
    return: [B, C, H, W] 对齐后的特征
    """
    B, C, H, W = feature.shape
    # 生成标准网格坐标
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=feature.device),
        torch.arange(W, device=feature.device),
        indexing='ij'
    )
    grid = torch.stack([grid_x, grid_y], dim=0).float()  # [2, H, W]
    grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)  # [B, 2, H, W]

    # 叠加光流位移
    warped_grid = grid + flow

    # 归一化到[-1, 1]，适配grid_sample要求
    warped_grid[:, 0] = 2 * warped_grid[:, 0] / (W - 1) - 1
    warped_grid[:, 1] = 2 * warped_grid[:, 1] / (H - 1) - 1
    warped_grid = warped_grid.permute(0, 2, 3, 1)  # [B, H, W, 2]

    # 双线性采样
    warped_feat = F.grid_sample(
        feature, warped_grid,
        mode='bilinear', padding_mode='border',
        align_corners=True
    )
    return warped_feat

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class NeighborFeatureAggregation(nn.Module):
    def __init__(self, in_d):
        super(NeighborFeatureAggregation, self).__init__()
        self.in_d = in_d
        self.downsample = nn.AvgPool2d(stride=2, kernel_size=2)

        self.conv2d1 = nn.Sequential(
            nn.Conv2d(self.in_d[0], self.in_d[1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(self.in_d[1]),
            nn.ReLU(inplace=True)
        )
        self.conv2d2 = nn.Sequential(
            nn.Conv2d(self.in_d[1], self.in_d[1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(self.in_d[1]),
            nn.ReLU(inplace=True)
        )
        self.conv2d3 = nn.Sequential(
            nn.Conv2d(self.in_d[2], self.in_d[2], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(self.in_d[2]),
            nn.ReLU(inplace=True)
        )
        self.conv2d4 = nn.Sequential(
            nn.Conv2d(self.in_d[3], self.in_d[3], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(self.in_d[3]),
            nn.ReLU(inplace=True)
        )
        self.DoubleConv5 = DoubleConv(self.in_d[4], self.in_d[3])

        self.cat4 = DoubleConv(2*self.in_d[3], self.in_d[2], self.in_d[3])
        self.cat3 = DoubleConv(2 * self.in_d[2], self.in_d[1], self.in_d[2])
        self.cat2 = DoubleConv(3 * self.in_d[1], self.in_d[1], 2*self.in_d[1])

        self.cls = nn.Conv2d(self.in_d[1], 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x1_1, x1_2, x1_3, x1_4, x1_5, x2_1, x2_2, x2_3, x2_4, x2_5):
        c1 = torch.abs(x1_1 - x2_1)
        c2 = torch.abs(x1_2 - x2_2)
        c3 = torch.abs(x1_3 - x2_3)
        c4 = torch.abs(x1_4 - x2_4)
        c5 = torch.abs(x1_5 - x2_5)

        d1 = self.downsample(c1)
        d1 = self.conv2d1(d1)
        d2 = self.conv2d2(c2)
        d3 = self.conv2d3(c3)
        d4 = self.conv2d4(c4)
        d5 = self.DoubleConv5(c5)

        e4 = F.interpolate(d5, scale_factor=(2, 2), mode='bilinear')
        f4 = self.cat4(torch.cat([d4, e4], dim=1))
        e3 = F.interpolate(f4, scale_factor=(2, 2), mode='bilinear')
        f3 = self.cat3(torch.cat([d3, e3], dim=1))
        e2 = F.interpolate(f3, scale_factor=(2, 2), mode='bilinear')
        s2 = self.cat2(torch.cat([e2, d2, d1], dim=1))
        mask = self.cls(s2)

        return mask

class BaseNet(nn.Module):
    def __init__(self, input_nc=3, output_nc=1):
        super(BaseNet, self).__init__()
        self.backbone = MobileNetV2.mobilenet_v2(pretrained=True)
        channles = [16, 24, 32, 96, 320]
        self.swa = NeighborFeatureAggregation(channles)

    def forward(self, x1, x2):
        x1_1, x1_2, x1_3, x1_4, x1_5 = self.backbone(x1)
        x2_1, x2_2, x2_3, x2_4, x2_5 = self.backbone(x2)
        mask = self.swa(x1_1, x1_2, x1_3, x1_4, x1_5, x2_1, x2_2, x2_3, x2_4, x2_5)
        mask_p2 = F.interpolate(mask, scale_factor=(4, 4), mode='bilinear')
        mask_p2 = torch.sigmoid(mask_p2)
        return mask_p2


