"""Tiny spawn-pool probe used by `run.py check local`.  FROZEN."""
import multiprocessing as mp


def f(x):
    return x * x


if __name__ == "__main__":
    mp.set_start_method("spawn")
    with mp.Pool(2) as p:
        print(sum(p.map(f, range(10))))
