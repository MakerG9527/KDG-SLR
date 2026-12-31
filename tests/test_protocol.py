import json
import tempfile
import unittest
from pathlib import Path

from protocol import Counts, descriptions, indices, records


class Protocol(unittest.TestCase):
    def test_partial_batch(self):
        counts = Counts()
        counts.update([[0, 1], [1, 0]], [0, 1])
        counts.update([[1, 0]], [0])
        self.assertAlmostEqual(counts.report(3)["top1"], 200/3)
        self.assertEqual(counts.report(3)["top5"], 100)
        with self.assertRaises(ValueError):
            counts.report(4)

    def test_frame_indices(self):
        for n in (1, 3, 64, 129):
            seq = indices(n)
            self.assertEqual(len(seq), 64)
            self.assertEqual(sorted(seq), seq)
            self.assertTrue(all(0 <= i < n for i in seq))
        self.assertEqual(indices(64), list(range(64)))

    def test_no_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root)/"labels.csv"
            f.write_text("id,gloss,description\n1,b,second\n0,a,first\n")
            self.assertEqual(descriptions(f, "description"), ["first", "second"])
            f.write_text("id,gloss,description\n0,a,\n")
            with self.assertRaises(ValueError):
                descriptions(f, "description")

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root)/"split.txt"
            f.write_text("a folder 3 2\n")
            occupied = set()
            records(f, root, 3, occupied)
            with self.assertRaises(ValueError):
                records(f, root, 3, occupied)

    def test_paper(self):
        c = json.loads(Path("configs/NationalCSL-DP/paper.json").read_text())
        self.assertEqual(sum(e for _, e in c["stages"]), 200)
        self.assertEqual(12*c["rank"]*(4+2+5+5)*768, 2359296)
