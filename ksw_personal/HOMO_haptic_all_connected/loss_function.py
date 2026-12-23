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
            print(f'{db_dir}의 mean 사용')
        else:
            self.mean = torch.as_tensor(mean, dtype = torch.float32, device = self.device)

        if std is None:
            std_path = os.path.join(db_dir, "std.npy")
            self.std = torch.tensor(np.load(std_path), dtype=torch.float, device=self.device)
            print(f'{db_dir}의 std 사용')
        else:
            self.std = torch.as_tensor(std, dtype=torch.float32, device = self.device)


    def mae(self, output, label, purpose='train'):
        if isinstance(output, (tuple, list)):
            output = output[0]

        # [batch_size, num_targets]
        if label.ndim == 1:
            label = label.unsqueeze(-1)

        output = output.reshape(label.shape)

        # 타깃별 NaN 마스크
        mask = ~torch.isnan(label)

        # Boolean Indexing 대신 torch.where
        safe_output = torch.where(mask, output, 0.0)# torch.zeros_like(output))
        safe_label = torch.where(mask, label, 0.0)# torch.zeros_like(label))

        # 오차 계산
        error = torch.abs(safe_output - safe_label)

        if purpose == 'lookup':
            # Target별 실제 단위로 변환
            # self.std: [num_targets]
            error = error * self.std

        elif purpose != 'train':
            raise ValueError("purpose must be 'train' or 'lookup'")

        # 타깃별 유효 데이터 수
        count = mask.sum(dim=0)

        # 타깃별 MAE
        mae_per_target = (error.sum(dim=0) / count.clamp_min(1))

        # 유효 데이터가 없는 타깃 제외
        valid = count > 0 #(출력 타겟의 개수(근데 이제 라벨 하나도 없으면 제거))

        # 유효한 타깃의 MAE를 동일 가중치로 평균
        return (mae_per_target.sum() / valid.sum().clamp_min(1))



    def r2_score(self, preds, targets):
        preds = preds.reshape(targets.shape)

        # NaN Mask
        mask = ~torch.isnan(targets)

        # Boolean Indexing 대신 torch.where 사용
        safe_preds = torch.where(mask, preds, 0.0)
        safe_targets = torch.where(mask, targets, 0.0)

        # Target별 유효 데이터 개수
        count = mask.sum(dim=0)

        # Target별 평균
        target_mean = (safe_targets.sum(dim=0) / count.clamp_min(1))

        # Target별 잔차 제곱합
        ss_res = ((safe_preds - safe_targets) ** 2).sum(dim=0)

        # Target별 전체 제곱합
        centered = torch.where(mask, safe_targets - target_mean, 0.0)
        ss_tot = (centered ** 2).sum(dim=0)

        # 0으로 나누는 것을 방지
        eps = 1e-8
        denominator = torch.clamp(ss_tot, min=eps)

        r2 = 1 - ss_res / denominator


        # 유효 샘플이 2개 미만이거나 분산이 0인 Target 제외
        valid_r2 = (count >= 2) & (ss_tot > 0)
        r2 = torch.where(valid_r2, r2, torch.full_like(r2, float("nan")))

        # 유효한 Target들의 R² 평균
        return torch.nanmean(r2)