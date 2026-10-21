import os
import numpy as np
import torch


def inverse_standardization(data, mean, std):
    return data * std + mean



class custom_loss:

    def __init__(self, device, mean=None, std=None):
        self.device = device

        # 주피터 노트북 어디서나 에러 안 나는 절대 경로 계산
        current_dir = os.path.dirname(os.path.abspath(__file__))
        db_dir = os.path.join(current_dir, "DB", "standardization")

        if mean is None:
            mean_path = os.path.join(db_dir, "mean.npy")
            self.mean = torch.tensor(np.load(mean_path), dtype=torch.float, device=self.device)
        else:
            self.mean = mean.to(self.device)

        if std is None:
            std_path = os.path.join(db_dir, "std.npy")
            self.std = torch.tensor(np.load(std_path), dtype=torch.float, device=self.device)
        else:
            self.std = std.to(self.device)

    def mae(self, output, label, purpose='train'):
        output = output[0] if isinstance(output, (tuple, list)) else output
        output = output.reshape(label.shape)

        nan_mask = ~torch.isnan(label)
        
        if purpose == 'train':
            return torch.mean(torch.abs(output[nan_mask] - label[nan_mask]))
        
        elif purpose == 'lookup':
            real_output = inverse_standardization(output, self.mean, self.std)
            real_label = inverse_standardization(label, self.mean, self.std)
            return torch.mean(torch.abs(real_output[nan_mask] - real_label[nan_mask]))
        
        else:
            raise ValueError("purpose must be 'train' or 'lookup'")


    def r2_score(self, preds, targets):

        nan_mask = ~torch.isnan(targets)
        preds = preds[nan_mask]
        targets = targets[nan_mask]
               
        preds = inverse_standardization(preds, self.mean, self.std)
        targets = inverse_standardization(targets, self.mean, self.std)

        targets_mean = targets.mean()
        ss_res = torch.sum((targets - preds) ** 2)
        ss_tot = torch.sum((targets - targets_mean) ** 2)
        
        return 1 - (ss_res / (ss_tot + 1e-12))
