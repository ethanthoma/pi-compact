"""Fit the Rust ranker on training-only replay rows. Never persist session text in weights."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tinygrad import Context, Tensor, TinyJit
from tinygrad.nn.optim import Adam


def bucket(word: bytes) -> int:
    value = 2166136261
    for byte in word:
        value = ((value ^ byte) * 16777619) & 511
    return value


def vector(text: str) -> np.ndarray:
    result = np.zeros(512, dtype=np.float32)
    for word in re.findall(rb"[a-z0-9_]{3,}", text.encode().lower()):
        result[bucket(word)] += 1
        for index in range(min(len(word), 12) - 2):
            result[bucket(word[index:index + 3])] += 0.5
    return result


def main() -> None:
    rng = np.random.default_rng(317)
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=Path('target/eval'))
    directory = parser.parse_args().directory
    features, goals, chunks, hits = zip(*map(json.loads, (directory / 'train.jsonl').read_text().splitlines()))
    x = np.asarray(features, dtype=np.float32)
    queries = {g: vector(g) for g in set(goals)}
    query = np.stack([queries[g] for g in goals])
    chunk = np.stack([vector(c) for c in chunks])
    target = np.log1p(np.minimum(hits, 10)).astype(np.float32)
    target -= target.mean()
    hidden = Tensor(rng.normal(0, 0.25, (24, 11)).astype(np.float32))
    bias = Tensor.zeros(24).contiguous()
    output = Tensor(rng.normal(0, 0.1, 24).astype(np.float32))
    intercept = Tensor.zeros(1).contiguous()
    embedding = Tensor(rng.normal(0, 0.1, (512, 24)).astype(np.float32))
    params = [hidden, bias, output, intercept, embedding]
    optimizer = Adam(params, lr=0.008)

    def encode(data: Tensor) -> Tensor:
        raw = data @ embedding
        return raw / (raw.square().sum(axis=1, keepdim=True) + 1e-6).sqrt()

    @TinyJit
    def step(batch: Tensor, left: Tensor, right: Tensor, labels: Tensor) -> Tensor:
        prediction = ((batch @ hidden.T + bias).relu() * output).sum(axis=1) + intercept
        similarity = (encode(left) * encode(right)).sum(axis=1)
        loss = (prediction - labels).square().mean() + (similarity - labels).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.realize()

    with Context(TRAINING=1):
        for iteration in range(400):
            indices = rng.integers(len(x), size=256)
            loss = step(*(Tensor(a[indices]).realize() for a in (x, query, chunk, target)))
            if iteration % 100 == 0:
                print(iteration, loss.item())
    data = np.concatenate([p.numpy().reshape(-1) for p in params[:-1]])
    matrix = embedding.numpy()
    if not (np.isfinite(data).all() and np.isfinite(matrix).all() and np.abs(matrix).max() > 0):
        raise ValueError('invalid training result')
    quantized = np.rint(matrix * (127 / np.abs(matrix).max())).astype(np.int8)
    packed = data.astype('<f4').tobytes() + quantized.tobytes()
    if len(packed) != 13540:
        raise ValueError('unexpected model shape')
    framed = b'PICMP001' + hashlib.sha256(packed).digest() + packed
    (directory / 'candidate.bin').write_bytes(framed)
    print('trained on', len(x), 'chunks')


if __name__ == '__main__':
    main()
