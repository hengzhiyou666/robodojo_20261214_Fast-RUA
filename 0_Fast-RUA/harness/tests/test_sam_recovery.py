"""SAM3 empty-search retries, independent of the GPU and the robot."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from rua_harness.vision.sam3_client import Sam3Unavailable, Segment
from rua_harness.vision.sam_recovery import recover_text


def detection(mask, score=.8):
    # Deliberately omit the optional size and give an inaccurate box.
    return Segment(mask, score, (0, 0, 0, 0))


def foreground(rgb, **kwargs):
    return [detection(rgb[:, :, 0] > 0)]


class SamRecoveryTests(TestCase):
    def setUp(self):
        self.rgb = np.zeros((61, 91, 3), np.uint8)

    def recover(self, segment=foreground, **options):
        return recover_text(self.rgb, "red part", segment, min_score=.25, **options)

    def test_maps_complete_outline_back_to_original_image(self):
        self.rgb[50:55, 72:79, 0] = 1
        before = self.rgb.copy()
        segment = Mock(side_effect=foreground)
        item, = self.recover(segment)
        self.assertEqual(segment.call_count, 4)
        for call in segment.call_args_list:
            self.assertEqual(call.args[0].shape, (41, 61, 3))
            self.assertTrue(call.args[0].flags.c_contiguous)
            self.assertEqual(call.kwargs, dict(text="red part", min_score=.25, max_masks=8))
        self.assertEqual(item.box, (72, 50, 78, 54))
        self.assertEqual(item.area, 35)
        np.testing.assert_array_equal(item.mask, before[:, :, 0] > 0)
        np.testing.assert_array_equal(self.rgb, before)

    def test_one_identity_for_multiple_views_keeps_best_outline(self):
        self.rgb[25:33, 39:46, 0] = 1
        scores = iter([.6, .9, .4, .7])

        def find(rgb, **kwargs):
            return [detection(rgb[:, :, 0] > 0, next(scores))]

        item, = self.recover(find)
        self.assertEqual(item.score, .9)
        self.assertEqual(item.box, (39, 25, 45, 32))

    def test_disjoint_instances_ordered_and_limited(self):
        self.rgb[5:9, 6:12, 0] = 1
        self.rgb[50:57, 70:75, 0] = 2

        def find(rgb, **kwargs):
            return [detection(rgb[:, :, 0] > 0, .4 * rgb[:, :, 0].max())]

        both = self.recover(find)
        self.assertEqual([s.area for s in both], [35, 24])
        self.assertEqual(self.recover(find, max_masks=1)[0].box, both[0].box)

    def test_ambiguous_nested_detections_discarded(self):
        self.rgb[5:15, 6:16, 0] = 1
        self.rgb[8:12, 9:13, 0] = 2

        def find(rgb, **kwargs):
            return [detection(rgb[:, :, 0] > 0), detection(rgb[:, :, 0] > 1, .99)]

        self.assertEqual(self.recover(find), [])

    def test_partial_observation_not_merged_into_better_view(self):
        self.rgb[7:14, 52:68, 0] = 1
        item, = self.recover()
        self.assertEqual(item.box, (52, 7, 67, 13))
        self.assertEqual(item.area, 112)

    def test_rejects_truncation_outer_border_small_or_excessive_area(self):
        for region in (np.s_[9:15, 0:10], np.s_[5:10, 5:7], np.s_[3:39, 3:55]):
            with self.subTest(region=region):
                self.rgb.fill(0)
                self.rgb[region] = 1
                self.assertEqual(self.recover(), [])

    def test_rejects_occluded_object_and_skips_blind_crops(self):
        self.rgb[5:9, 6:16, 0] = 1
        blind = np.zeros(self.rgb.shape[:2], bool)
        blind[5:7, 6:16] = True
        self.assertEqual(self.recover(blind=blind), [])
        blind[6] = False
        self.assertEqual(self.recover(blind=blind)[0].area, 40)
        blind[:] = True
        segment = Mock()
        self.assertEqual(self.recover(segment, blind=blind), [])
        segment.assert_not_called()

    def test_rejects_bad_masks_and_scores(self):
        self.rgb[5:9, 6:16, 0] = 1

        def find(rgb, **kwargs):
            valid = rgb[:, :, 0] > 0
            return [detection(valid[:-1]), detection(valid.astype(np.uint8)),
                    detection(valid, .24), detection(valid, np.nan)]

        self.assertEqual(self.recover(find), [])

    def test_empty_result_and_invalid_inputs(self):
        segment = Mock(return_value=[])
        self.assertEqual(self.recover(segment, max_masks=0), [])
        segment.assert_not_called()
        self.assertEqual(self.recover(segment, max_masks=999), [])
        self.assertEqual(segment.call_count, 4)
        self.assertEqual(segment.call_args.kwargs["max_masks"], 8)
        with self.assertRaises(ValueError):
            self.recover(blind=np.zeros((10, 10), bool))
        with self.assertRaises(ValueError):
            recover_text(self.rgb[:, :, 0], "part", segment, min_score=.2)
        with self.assertRaises(ValueError):
            recover_text(self.rgb, "", segment, min_score=.2)
        with self.assertRaises(ValueError):
            recover_text(self.rgb, "part", segment, min_score=-.1)

    def test_service_failure_is_not_a_miss(self):
        segment = Mock(side_effect=Sam3Unavailable("offline"))
        with self.assertRaises(Sam3Unavailable):
            self.recover(segment)
        segment.assert_called_once()
