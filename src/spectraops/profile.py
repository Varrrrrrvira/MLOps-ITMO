"""Measure CPU execution and memory allocations during a training step."""

from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from spectraops.model import make_model
from spectraops.train import tensors


def main() -> None:
    torch.set_num_threads(1)
    x, y = tensors("data/train.csv")
    model = make_model()
    opt = torch.optim.Adam(model.parameters())
    with profile(
        activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True
    ) as prof:
        for _ in range(5):
            opt.zero_grad()
            torch.nn.functional.mse_loss(model(x[:32]), y[:32]).backward()
            opt.step()
    result = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/profile.txt").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
