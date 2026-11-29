"""Build data/cifar10k.npz: 10,000 train + 2,000 test images (class-balanced, seed 17).

Source: CIFAR-10 (Krizhevsky 2009) via torchvision. ~170 MB download once, ~30 MB output.
Run it in the pre-class setup, not during the lab.
"""
from __future__ import annotations

import numpy as np

from lab.common import DATA


def _balanced(y, per_class, rng):
    idx = [rng.choice(np.where(y == c)[0], per_class, replace=False) for c in range(10)]
    out = np.concatenate(idx)
    rng.shuffle(out)
    return out


def main() -> None:
    import torchvision
    out = DATA / "cifar10k.npz"
    if out.exists():
        print(f"ok: {out} already exists")
        return
    raw = DATA / "raw"
    tr = torchvision.datasets.CIFAR10(raw, train=True, download=True)
    te = torchvision.datasets.CIFAR10(raw, train=False, download=True)
    rng = np.random.default_rng(17)
    ytr, yte = np.array(tr.targets), np.array(te.targets)
    i_tr, i_te = _balanced(ytr, 1000, rng), _balanced(yte, 200, rng)
    np.savez_compressed(out, x_train=tr.data[i_tr], y_train=ytr[i_tr], x_test=te.data[i_te], y_test=yte[i_te])
    print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
