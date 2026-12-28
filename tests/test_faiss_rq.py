"""Check semantic IDs independently of the FAISS training procedure."""
import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

if importlib.util.find_spec("faiss"):
    from rq.rqkmeans_faiss import encode_with_rq


@unittest.skipUnless(importlib.util.find_spec("faiss"), "FAISS is optional")
class RQEncodingTests(unittest.TestCase):
    def check_encoding(self, bits, row, flat=False):
        levels = len(row)
        expected = np.array([row, row[::-1]], dtype=np.int32)
        width = (levels * bits + 7) // 8
        packed = b"".join(
            sum(int(code) << (level * bits) for level, code in enumerate(codes))
            .to_bytes(width, "little")
            for codes in expected
        )
        raw = np.frombuffer(packed, dtype=np.uint8)
        rq = SimpleNamespace(M=levels, compute_codes=lambda _: raw if flat else raw.reshape(2, width))
        actual = encode_with_rq(rq, np.zeros((2, 1)), 1 << bits, verbose=False)
        self.assertEqual(actual.dtype, np.int32)
        np.testing.assert_array_equal(actual, expected)

    def test_byte_aligned_levels(self):
        self.check_encoding(8, [0, 255, 13])
        self.check_encoding(16, [256, 0, 65535])

    def test_partial_byte_and_flat_buffers(self):
        self.check_encoding(9, [511, 1, 256])
        self.check_encoding(9, [511, 1, 256], flat=True)

    def test_level_crosses_bit_64(self):
        self.check_encoding(9, [0, 511, 12, 4, 128, 2, 1, 301])
