import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np


class KaimingInitMixin:
    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # By default use fan_in mode and leaky relu non-linearity with a=0
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


Identity = nn.Identity

class DualConstraintLoss(nn.Module):
    def __init__(self, alpha=0.4, beta=0.6):
        super(DualConstraintLoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.alpha = alpha  # 辐射一致性约束权重（伪变化抑制）
        self.beta = beta    # 边缘监督损失权重

    def forward(self, outputs, labels, feats1, feats2):
        """
        参数说明：
            outputs: 模型输出 [B, 2, H, W]
            labels: 真实标签 [B, H, W]
            feats1: 主干输出的T1最后一层特征 [B, C, H/8, W/8]
            feats2: 主干输出的T2最后一层特征 [B, C, H/8, W/8]
        """
        # 1. 基础交叉熵损失
        loss_ce = self.ce_loss(outputs, labels)

        # 2. 辐射一致性约束损失（伪变化抑制）
        unchange_mask = (labels == 0).float()
        unchange_mask = F.interpolate(unchange_mask.unsqueeze(1), size=feats1.shape[2:], mode='nearest')
        feat_diff = torch.norm(feats1 - feats2, p=2, dim=1, keepdim=True)
        loss_rc = torch.sum(feat_diff * unchange_mask) / (torch.sum(unchange_mask) + 1e-8)

        # 3. 边缘监督损失
        loss_edge = 0.0
        batch_size = labels.shape[0]
        for i in range(batch_size):
            label_np = labels[i].detach().cpu().numpy().astype(np.uint8) * 255
            edge_np = cv2.Canny(label_np, 100, 200)
            edge = torch.from_numpy(edge_np / 255).float().to(labels.device)
            if torch.sum(edge) > 0:
                edge_loss_i = F.cross_entropy(outputs[i:i+1], labels[i:i+1], reduction='none')
                loss_edge += torch.sum(edge_loss_i * edge) / (torch.sum(edge) + 1e-8)
        loss_edge /= batch_size

        # 4. 总损失
        total_loss = loss_ce + self.alpha * loss_rc + self.beta * loss_edge
        return total_loss, loss_ce, loss_rc, loss_edge