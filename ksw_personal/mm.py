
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
)


