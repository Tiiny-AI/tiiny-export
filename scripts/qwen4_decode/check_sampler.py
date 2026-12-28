import numpy as np
import torch
from tiiny_example.common.sampler import Sampler

from scripts.qwen4_decode.fast_decode import usable


def main():
    rng = np.random.default_rng(293)
    short = 0
    fallbacks = 0
    total = 0
    for k in [1, 2, 5, 12, 20]:
        for t in [0.01, 0.7, 1.2, 5.0]:
            for p in [0.1, 0.5, 0.95, 0.99999]:
                a = Sampler(t, k, p, seed=845)
                b = Sampler(t, k, p, seed=845)
                for i in range(128):
                    vocab = 248320 if i % 32 == 1 else 4096
                    x = rng.normal(0, 2, vocab).astype(np.float16)
                    if i % 5 == 0:
                        x = np.round(x, 1)
                    if i % 17 == 0:
                        x[:2] = 20
                    ids = np.argpartition(-x, 31)[:32].astype(np.int32)
                    ids = ids[np.argsort(-x[ids])]
                    y = x[ids]
                    want = int(a(torch.from_numpy(x)))
                    if usable(y, ids, b, vocab):
                        got = int(ids[int(b(torch.from_numpy(y)))])
                        b.generated_ids[-1] = got
                        short += 1
                    else:
                        got = int(b(torch.from_numpy(x)))
                        fallbacks += 1
                    total += 1
                    if want != got:
                        raise AssertionError((k, t, p, i, want, got))
                assert a.generated_ids == b.generated_ids
    print("native draws", total, "compact", short, "full", fallbacks, "mismatches", 0)


if __name__ == "__main__":
    main()
