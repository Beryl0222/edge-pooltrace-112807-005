"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(events["blocks"][1][1][1] < tensors["left"].shape[1])
        self.assertTrue((tensors["right"] != tensors["replacement"]).any())
        self.assertTrue((tensors["confidence"] == 0).any() and (tensors["coverage"] == 0).any())
