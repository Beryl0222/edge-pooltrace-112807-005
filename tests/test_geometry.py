"""窗口几何：组合窗口、步长、膨胀、显式填充。"""
import unittest

import numpy

from overlap_pool import WindowGrid


class GeometryTest(unittest.TestCase):
    def test_sample_grid_matches_protocol(self):
        grid = WindowGrid((4, 6), (2, 3), (1, 2), (1, 1), (1, 0, 1, 2))
        self.assertEqual(grid.output_shape, (4, 4))
        self.assertEqual(grid.y_origins, (-1, 0, 1, 2))
        self.assertEqual(grid.x_origins, (-1, 1, 3, 5))

    def test_dilation_changes_extent(self):
        grid = WindowGrid((9, 9), (3, 3), (1, 1), (2, 2), (0, 0, 0, 0))
        self.assertEqual(grid.effective_extent, (5, 5))
        self.assertEqual(grid.output_shape, (5, 5))
        taps = list(grid.taps((0, 0)))
        self.assertEqual(taps[0], (0, 0))
        self.assertEqual(taps[-1], (4, 4))

    def test_padding_places_negative_origins(self):
        grid = WindowGrid((3, 3), (1, 1), (1, 1), (1, 1), (2, 1, 1, 2))
        self.assertEqual(grid.y_origins, (-2, -1, 0, 1, 2, 3))
        self.assertEqual(grid.x_origins, (-1, 0, 1, 2, 3, 4))
        self.assertFalse(grid.in_image(-1, 0))
        self.assertTrue(grid.in_image(0, 0))

    def test_zero_stride_rejected(self):
        with self.assertRaises(ValueError):
            WindowGrid((3, 3), (2, 2), (0, 1))

    def test_index_of_origin_roundtrip(self):
        grid = WindowGrid((4, 6), (2, 3), (1, 2), (1, 1), (1, 0, 1, 2))
        for window in grid.indices():
            self.assertEqual(grid.index_of_origin(grid.origin(window)), window)
        self.assertIsNone(grid.index_of_origin((0, 0)))
        self.assertIsNone(grid.index_of_origin((99, 99)))

    def test_windows_covering_excludes_virtual_padding(self):
        grid = WindowGrid((4, 6), (2, 3), (1, 2), (1, 1), (1, 0, 1, 2))
        self.assertEqual(grid.windows_covering(-1, 0), ())
        self.assertEqual(grid.windows_covering(0, 99), ())
        self.assertIn((0, 0), grid.windows_covering(0, 1))
        self.assertIn((1, 0), grid.windows_covering(0, 1))

    def test_adjacency_is_symmetric(self):
        grid = WindowGrid((4, 6), (2, 3), (1, 2), (1, 1), (1, 0, 1, 2))
        self.assertNotIn((0, 0), grid.adjacent_windows((0, 0)))
        for window in grid.indices():
            for other in grid.adjacent_windows(window):
                self.assertIn(window, grid.adjacent_windows(other))
                self.assertTrue(
                    set(grid.taps(window)) & set(grid.taps(other))
                    or any(
                        grid.in_image(y, x)
                        and set(grid.windows_covering(y, x)) & {window, other}
                        for y, x in grid.taps(window)
                    )
                )

    def test_intersecting_rect_matches_bruteforce(self):
        grid = WindowGrid((4, 6), (2, 3), (1, 2), (2, 1), (1, 0, 1, 2))
        for rect in [(0, 0, 3, 5), (1, 1, 1, 1), (3, 5, 3, 5), (-5, -5, -1, -1)]:
            brute = tuple(
                window
                for window in grid.indices()
                if any(
                    rect[0] <= y <= rect[2]
                    and rect[1] <= x <= rect[3]
                    and grid.in_image(y, x)
                    for y, x in grid.taps(window)
                )
            )
            self.assertEqual(
                set(grid.windows_intersecting_rect(*rect)), set(brute)
            )


if __name__ == "__main__":
    unittest.main()
