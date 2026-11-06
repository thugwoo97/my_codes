
import time
import numpy as np
import torch

def profile_pipeline_fixed(
    model, train_loader, optimizer, loss_fn,
    device, epochs=3
):
    device = torch.device(device)
    model.train()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    records = []

    for epoch in range(epochs):
        # Worker 시작 시간 별도 측정
        t_start = time.perf_counter_ns()
        iterator = iter(train_loader)
        worker_start_ms = (
            time.perf_counter_ns() - t_start
        ) / 1e6

        print(
            f"\nEpoch {epoch+1} | "
            f"Iterator init: {worker_start_ms:.2f} ms"
        )

        for i, batch in enumerate(iterator):
            sync()
            t0 = time.perf_counter_ns()

            # 참고: for문이 이미 batch를 가져왔으므로
            # 이 구간에서는 로딩 시간을 측정할 수 없음.
            # 아래 별도 함수에서 정확히 측정.

            batch = batch.to(device, non_blocking=True)
            sync()
            t1 = time.perf_counter_ns()

            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = loss_fn(pred, batch.y)
            loss.backward()
            optimizer.step()
            sync()
            t2 = time.perf_counter_ns()

            if epoch > 0:
                records.append([
                    (t1-t0)/1e6,
                    (t2-t1)/1e6
                ])

    arr = np.asarray(records)

    if len(arr):
        print("\n=== Transfer + Training ===")
        print(f"Transfer: {arr[:,0].mean():.2f} ms")
        print(f"Training: {arr[:,1].mean():.2f} ms")




import time
import numpy as np

def profile_dataloader(loader, epochs=3):
    for epoch in range(epochs):
        t_init = time.perf_counter_ns()
        iterator = iter(loader)
        init_ms = (time.perf_counter_ns() - t_init) / 1e6

        times = []

        while True:
            t0 = time.perf_counter_ns()
            try:
                batch = next(iterator)
            except StopIteration:
                break
            t1 = time.perf_counter_ns()

            ms = (t1 - t0) / 1e6
            assert ms >= 0, "Invalid timing"
            times.append(ms)

        print(f"\nEpoch {epoch+1}")
        print(f"Iterator init: {init_ms:.2f} ms")
        print(f"Number of batches: {len(times)}")

        for i, ms in enumerate(times[:15]):
            print(f"Batch {i:3d}: {ms:8.2f} ms")

        if times:
            print(f"Mean: {np.mean(times):.2f} ms")
            print(f"Median: {np.median(times):.2f} ms")
            print(f"P95: {np.percentile(times,95):.2f} ms")



print("Batches:", len(train_loader))
print("Workers:", train_loader.num_workers)
print("Persistent:", train_loader.persistent_workers)
print("Prefetch:", train_loader.prefetch_factor)