"""Fit the Rust ranker on training-only replay rows. Never persist session text in weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tinygrad import Context, Tensor, TinyJit
from tinygrad.nn.optim import Adam


def main() -> None:
    rng = np.random.default_rng(317)
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=Path('target/eval'))
    directory = parser.parse_args().directory
    features, hits = zip(*map(json.loads, (directory / 'train.jsonl').read_text().splitlines()))
    x = np.asarray(features, dtype=np.float32)
    target = np.log1p(np.minimum(hits, 10)).astype(np.float32)
    target -= target.mean()
    hidden = Tensor(rng.normal(0, 0.25, (24, 11)).astype(np.float32))
    bias = Tensor.zeros(24).contiguous()
    output = Tensor(rng.normal(0, 0.1, 24).astype(np.float32))
    intercept = Tensor.zeros(1).contiguous()
    params = [hidden, bias, output, intercept]
    optimizer = Adam(params, lr=0.008)

    @TinyJit
    def step(batch: Tensor, labels: Tensor) -> Tensor:
        prediction = ((batch @ hidden.T + bias).relu() * output).sum(axis=1) + intercept
        loss = (prediction - labels).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.realize()

    with Context(TRAINING=1):
        for iteration in range(400):
            indices = rng.integers(len(x), size=256)
            loss = step(*(Tensor(a[indices]).realize() for a in (x, target)))
            if iteration % 100 == 0:
                print(iteration, loss.item())
    data = np.concatenate([p.numpy().reshape(-1) for p in params])
    if not np.isfinite(data).all():
        raise ValueError('invalid training result')
    packed = data.astype('<f4').tobytes()
    if len(packed) != 1252:
        raise ValueError('unexpected model shape')
    framed = b'PICMP002' + hashlib.sha256(packed).digest() + packed
    (directory / 'candidate.bin').write_bytes(framed)
    print('trained on', len(x), 'chunks')


if __name__ == '__main__':
    main()
