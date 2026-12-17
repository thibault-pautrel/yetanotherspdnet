"""
Time of one training step (forward, backward, SGD) of SPDNet with each batch norm, on simulated covariances, one after
the other on the same machine: median over --steps steps, after 10 steps of warm-up.

The times of the runs of study.py come from different machines: only these ones compare the arms.
The full bias has its own d x d eigendecomposition, the Kronecker one (-kron) has none.

Usage: python timing.py [--devices cpu cuda] [--channels 64] [--sizes 8 20 32 48] [--batches 32 128] > timing.csv
       python timing.py --report timing_*.csv      median over the files, one per job
"""

import argparse
import csv
import platform
import time

import numpy as np
import torch
from models import REALIGN_EVERY, Net
from study import STUDIES
from train import HP


ARMS = STUDIES["main"] + tuple(f"{kind}-{g}-kron" for kind in ("LW", "ADA", "SQRT", "SQRTR") for g in ("AI", "SKL"))


def seconds_per_step(arm, n_channels, size, batch, device, steps):
    torch.manual_seed(0)
    Z = torch.randn(batch, n_channels, 4 * n_channels, dtype=torch.float64, device=device)
    X, y = Z @ Z.mT / Z.shape[-1], torch.arange(batch, device=device) % 4
    model = Net(arm, n_channels, 4, HP | {"sizes": [size]}).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
    times = []
    for _ in range(10 + steps):
        start = time.perf_counter()
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(X, None), y)
        loss.backward()
        optimizer.step()
        loss.item()
        if device != "cpu":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    # mean over the period of SQRTR, then median
    times = np.array(times[10:])[: steps // REALIGN_EVERY * REALIGN_EVERY].reshape(-1, REALIGN_EVERY)
    return np.median(times.mean(1))


def report(paths):
    """table of the ms per step, one row per arm"""
    times, machines = {}, set()
    for path in paths:
        with open(path) as f:
            for row in csv.DictReader(f):
                machines.add(row["machine"])
                column = (row["device"], int(row["q"]), int(row["batch"]))
                times.setdefault(row["arm"], {}).setdefault(column, []).append(float(row["ms_per_step"]))
    columns = sorted({column for row in times.values() for column in row})
    print(f"ms per step, median over {len(paths)} files ({', '.join(sorted(machines))})")
    print(" " * 16 + "".join(f"{f'{device} q={q}':>12s}" for device, q, _ in columns))
    print(" " * 16 + "".join(f"{f'batch {batch}':>12s}" for *_, batch in columns))
    for arm, row in times.items():
        print(f"{arm:16s}" + "".join(f"{np.median(row[c]):12.1f}" if c in row else f"{'-':>12s}" for c in columns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--devices", nargs="*", default=["cpu"])
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--sizes", nargs="*", type=int, default=[8, 20, 32, 48])
    parser.add_argument("--batches", nargs="*", type=int, default=[32, 128])
    parser.add_argument("--arms", nargs="*", default=ARMS)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--report", nargs="+", metavar="CSV", help="table of these files, no measure")
    args = parser.parse_args()
    if args.report:
        report(args.report)
        raise SystemExit
    torch.set_num_threads(1)
    print("device,machine,q,d,batch,arm,ms_per_step")
    for device in args.devices:
        machine = platform.node() if device == "cpu" else torch.cuda.get_device_name()
        for size in args.sizes:
            for batch in args.batches:
                for arm in args.arms:
                    ms = 1e3 * seconds_per_step(arm, args.channels, size, batch, device, args.steps)
                    print(f"{device},{machine},{size},{size * (size + 1) // 2},{batch},{arm},{ms:.2f}", flush=True)
