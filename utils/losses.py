import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, true):
        probs = torch.sigmoid(logits)
        probs = probs.squeeze(1)
        true = true.float().squeeze()
        intersection = (probs * true).sum()
        union = probs.sum() + true.sum()
        return 1 - (2. * intersection + self.smooth) / (union + self.smooth)


class DualConstraintLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=0.2):
        super(DualConstraintLoss, self).__init__()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()
        self.alpha = alpha
        self.beta = beta

    def forward(self, outputs, labels, feats1, feats2):
        # 强制修正维度
        outputs = outputs.squeeze()
        if len(outputs.shape) == 3:
            outputs = outputs.unsqueeze(1)
        labels = labels.float().squeeze()

        # 1. 基础 BCE-Dice 损失
        loss_bce = self.bce_loss(outputs, labels.unsqueeze(1))
        loss_dice = self.dice_loss(outputs, labels)
        loss_base = loss_bce + loss_dice

        # 2. 辐射一致性约束损失
        unchange_mask = (labels == 0).float()
        unchange_mask = F.interpolate(unchange_mask.unsqueeze(1), size=feats1.shape[2:], mode='nearest')
        feat_diff = torch.norm(feats1 - feats2, p=2, dim=1, keepdim=True)
        loss_rc = torch.sum(feat_diff * unchange_mask) / (torch.sum(unchange_mask) + 1e-8)

        # 3. 边缘监督损失（修复：确保始终是 Tensor）
        loss_edge = torch.tensor(0.0, device=outputs.device)  # 初始化为 Tensor
        batch_size = labels.shape[0]
        valid_edge_count = 0

        for i in range(batch_size):
            label_np = labels[i].detach().cpu().numpy().astype(np.uint8) * 255
            edge_np = cv2.Canny(label_np, 100, 200)
            edge = torch.from_numpy(edge_np / 255).float().to(labels.device)

            if torch.sum(edge) > 0:
                edge_loss_i = F.binary_cross_entropy_with_logits(
                    outputs[i:i + 1],
                    labels[i:i + 1].unsqueeze(1),
                    reduction='none'
                )
                edge_loss_i = edge_loss_i.squeeze(1)
                loss_edge += torch.sum(edge_loss_i * edge) / (torch.sum(edge) + 1e-8)
                valid_edge_count += 1

        if valid_edge_count > 0:
            loss_edge /= valid_edge_count

        # 4. 总损失
        total_loss = loss_base + self.alpha * loss_rc + self.beta * loss_edge
        return total_loss, loss_base, loss_rc, loss_edge