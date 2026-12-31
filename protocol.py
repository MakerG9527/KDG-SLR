"""Manifest validation and sample-weighted evaluation, no GPU dependencies."""
import csv
from pathlib import Path


def descriptions(path, field):
    rows = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["id"])
            value = (row[field] or "").strip()
            if idx in rows or not value:
                raise ValueError(f"Duplicate ID or empty {field} for ID {idx}")
            rows[idx] = value
    if not rows or set(rows) != set(range(len(rows))):
        raise ValueError("Class IDs must be contiguous from zero")
    return [rows[i] for i in range(len(rows))]


def records(path, root, count, occupied):
    result = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        folder, length, label = line.rsplit(maxsplit=2)
        key = (Path(root) / folder).resolve()
        if key in occupied or int(length) < 1 or not 0 <= int(label) < count:
            raise ValueError(f"Repeated folder or invalid sample: {line}")
        occupied.add(key)
        result.append((key, int(length), int(label)))
    if not result:
        raise ValueError(f"Empty split: {path}")
    return result


def indices(length, frames=64):
    return [min(length - 1, (2*i+1)*length // (2*frames)) for i in range(frames)]


class Counts:
    def __init__(self):
        self.n = self.one = self.five = 0

    def update(self, predictions, labels):
        for top, y in zip(predictions, labels, strict=True):
            self.n += 1
            self.one += int(top[0] == y)
            self.five += int(y in top[:5])

    def report(self, expected):
        if not self.n or self.n != expected:
            raise ValueError(f"Expected {expected} samples, got {self.n}")
        return dict(samples=self.n, hits1=self.one, hits5=self.five,
                    top1=100*self.one/self.n, top5=100*self.five/self.n)
