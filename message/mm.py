def mae(self, output, label, purpose='train'):
    if isinstance(output, (tuple, list)):
        output = output[0]

    output = output.reshape(label.shape)
    mask = ~torch.isnan(label)

    # NaN target 위치는 계산에서 제외
    safe_output = torch.where(
        mask, output, torch.zeros_like(output)
    )
    safe_label = torch.where(
        mask, label, torch.zeros_like(label)
    )

    if purpose == 'train':
        error = torch.abs(safe_output - safe_label)

    elif purpose == 'lookup':
        error = torch.abs(
            (safe_output - safe_label) * self.std
        )

    else:
        raise ValueError("purpose must be 'train' or 'lookup'")

    return error.sum() / mask.sum().clamp_min(1)





train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    num_workers=4,
    exclude_keys=[
        "z", "edge_attr", "edge_type",
        "binding_mask", "metal_mask",
        "num_binding_atoms",
        "num_dummy_markers", "sample_id"
    ]
)f




타깃별 동등한 기여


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
    safe_output = torch.where(
        mask, output, torch.zeros_like(output)
    )
    safe_label = torch.where(
        mask, label, torch.zeros_like(label)
    )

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
    mae_per_target = (
        error.sum(dim=0) / count.clamp_min(1)
    )

    # 유효 데이터가 없는 타깃 제외
    valid = count > 0

    # 유효한 타깃의 MAE를 동일 가중치로 평균
    return (
        mae_per_target.sum() / valid.sum().clamp_min(1)
    )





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
    target_mean = (
        safe_targets.sum(dim=0) / count.clamp_min(1)
    )

    # Target별 잔차 제곱합
    ss_res = ((safe_preds - safe_targets) ** 2).sum(dim=0)

    # Target별 전체 제곱합
    centered = torch.where(
        mask, safe_targets - target_mean, 0.0
    )
    ss_tot = (centered ** 2).sum(dim=0)

    # 0으로 나누는 것을 방지
    denominator = torch.where(
        ss_tot > 0, ss_tot, torch.ones_like(ss_tot)
    )

    r2 = 1 - ss_res / denominator

    # 유효 샘플이 2개 미만이거나 분산이 0인 Target 제외
    valid_r2 = (count >= 2) & (ss_tot > 0)
    r2 = torch.where(
        valid_r2, r2, torch.full_like(r2, float("nan"))
    )

    # 유효한 Target들의 R² 평균
    return torch.nanmean(r2)
