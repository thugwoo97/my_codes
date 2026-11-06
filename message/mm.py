
import time
import numpy as np
import torch

def profile_pipeline(
    model, train_loader, optimizer, loss_fn,
    device, steps=100, warmup=10
):
    device = torch.device(device)
    model.train()

    results = {
        "DataLoader": [],
        "CPU_to_GPU": [],
        "Training": []
    }

    iterator = iter(train_loader)

    for i in range(steps + warmup):
        try:
            t0 = time.perf_counter()
            batch = next(iterator)
            t1 = time.perf_counter()
        except StopIteration:
            break

        batch = batch.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        pred = model(batch)
        loss = loss_fn(pred, batch.y)
        loss.backward()
        optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t3 = time.perf_counter()

        if i >= warmup:
            results["DataLoader"].append((t1 - t0) * 1000)
            results["CPU_to_GPU"].append((t2 - t1) * 1000)
            results["Training"].append((t3 - t2) * 1000)

    if not results["Training"]:
        raise ValueError("측정할 배치가 부족합니다.")

    print("\n=== Pipeline Profiling ===")

    for key, values in results.items():
        arr = np.array(values)
        print(
            f"{key:12s}: "
            f"mean={arr.mean():.2f} ms | "
            f"p95={np.percentile(arr, 95):.2f} ms"
        )

    total = sum(np.mean(v) for v in results.values())
    print(f"\nTotal: {total:.2f} ms/step")




=== Pipeline Profiling ===
DataLoader  : mean=106.90 ms | p95=554.92 ms
CPU_to_GPU  : mean=0.71 ms | p95=1.06 ms
Training    : mean=74.38 ms | p95=301.99 ms
Batch   8 | Loading:   -15.45 ms | Transfer:   0.34 ms | Training:  15.10 ms

Total: 181.99 ms/step
