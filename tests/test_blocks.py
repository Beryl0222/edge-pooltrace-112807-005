"""块采集协议与逻辑像素归属。"""
import unittest

import numpy

from overlap_pool import Block, BlockStore


def block(name, origin, version, priority, values, coverage=None):
    return Block(name, origin, version, priority, numpy.asarray(values, dtype=float), coverage)


class OwnershipTest(unittest.TestCase):
    def test_higher_priority_owns_pixel(self):
        store = BlockStore()
        store.submit(block("L", (0, 0), 1, 3, [[1, 1], [1, 1]]))
        store.submit(block("R", (0, 1), 1, 4, [[9, 9], [9, 9]]))
        self.assertEqual(store.owner(0, 1).block, "R")
        self.assertEqual(store.value(0, 1), 9.0)
        self.assertEqual(store.owner(0, 0).block, "L")

    def test_same_priority_newer_version_wins(self):
        store = BlockStore()
        store.submit(block("R", (0, 0), 1, 4, [[1.0]]))
        store.submit(block("R", (0, 0), 2, 4, [[2.0]]))
        self.assertEqual(store.value(0, 0), 2.0)

    def test_same_priority_and_version_breaks_tie_by_name(self):
        store = BlockStore()
        store.submit(block("A", (0, 0), 1, 1, [[1.0]]))
        store.submit(block("B", (0, 0), 1, 1, [[2.0]]))
        self.assertEqual(store.owner(0, 0).block, "B")

    def test_uncovered_pixel_does_not_mask_lower_priority(self):
        store = BlockStore()
        store.submit(block("L", (0, 0), 1, 3, [[1, 1], [1, 1]]))
        store.submit(
            block("R", (0, 1), 1, 5, [[9, 9], [9, 9]], [[False, False], [False, False]])
        )
        self.assertEqual(store.owner(0, 1).block, "L")
        self.assertEqual(store.value(0, 1), 1.0)

    def test_missing_pixel_keeps_uncovered_semantics(self):
        store = BlockStore()
        store.submit(block("L", (0, 0), 1, 1, [[1.0]]))
        self.assertIsNone(store.owner(0, 1))
        self.assertIsNone(store.value(0, 1))
        self.assertFalse(store.footprint(0, 1))

    def test_nan_is_missing_observation(self):
        store = BlockStore()
        store.submit(block("L", (0, 0), 1, 1, [[numpy.nan]]))
        source = store.owner(0, 0)
        self.assertIsNotNone(source)
        self.assertTrue(numpy.isnan(store.source_value(source)))

    def test_same_version_reread_is_noop(self):
        store = BlockStore()
        first = store.submit(block("R", (0, 0), 1, 4, [[1.0]]))
        second = store.submit(block("R", (0, 0), 1, 4, [[1.0]]))
        self.assertTrue(first.changed)
        self.assertFalse(second.changed)
        self.assertFalse(second.replaced)

    def test_same_version_different_content_rejected(self):
        store = BlockStore()
        store.submit(block("R", (0, 0), 1, 4, [[1.0]]))
        with self.assertRaises(ValueError):
            store.submit(block("R", (0, 0), 1, 4, [[2.0]]))

    def test_version_regression_rejected(self):
        store = BlockStore()
        store.submit(block("R", (0, 0), 2, 4, [[1.0]]))
        with self.assertRaises(ValueError):
            store.submit(block("R", (0, 0), 1, 4, [[1.0]]))

    def test_old_version_resolves_and_can_be_evicted(self):
        store = BlockStore(history_limit=1)
        store.submit(block("R", (0, 0), 1, 4, [[1.0]]))
        store.submit(block("R", (0, 0), 2, 4, [[2.0]]))
        self.assertIsNotNone(store.resolve("R", 1))
        store.submit(block("R", (0, 0), 3, 4, [[3.0]]))
        self.assertIsNone(store.resolve("R", 1))
        self.assertIsNotNone(store.resolve("R", 2))

    def test_explicit_eviction(self):
        store = BlockStore(history_limit=4)
        store.submit(block("R", (0, 0), 1, 4, [[1.0]]))
        store.submit(block("R", (0, 0), 2, 4, [[2.0]]))
        self.assertTrue(store.evict("R", 1))
        self.assertFalse(store.evict("R", 1))
        self.assertIsNone(store.resolve("R", 1))

    def test_coverage_shape_checked(self):
        with self.assertRaises(ValueError):
            Block("A", (0, 0), 1, 1, numpy.ones((2, 2)), numpy.ones((3, 3)))


if __name__ == "__main__":
    unittest.main()
