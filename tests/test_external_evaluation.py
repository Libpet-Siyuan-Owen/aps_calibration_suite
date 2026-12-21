import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v05 import v02_scene
from v05.v02_batch import SLOTS, sides_for


def pair_metric():
    return dict(quality='PASS', matched_planes=3, expected_faces=3,
                corner_distance_m=0.01, normal_error_deg=1.0,
                solve_weighted={'available': True})


def make_row(slot):
    sides = sides_for(slot)
    pairs = {}
    for first, second in ((sides[0], sides[1]), (sides[0], sides[2]), (sides[1], sides[2])):
        pairs[f'{first}-{second}'] = pair_metric()
    sensors = {
        side: dict(summary=dict(quality='PASS', plane_count=3,
                                max_right_angle_deviation_deg=0.0,
                                max_plane_rms_m=0.001), faces=[])
        for side in sides
    }
    return dict(slot=slot, sensors=sensors, pairs=pairs, frames={})


class FakeSettings:
    def __init__(self, request, **params):
        self.request = request

    def validate(self):
        return None


class ExternalEvaluationTests(unittest.TestCase):
    def test_external_evaluation_persists_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report_path = root / 'report'
            report_path.mkdir()
            source = root / 'candidate.yaml'
            source.write_text('sensor_kit_base_link: {}\n', encoding='utf-8')
            cases = {
                slot: (f'{slot}.bag', np.zeros((3, 2)), sides_for(slot))
                for slot in SLOTS
            }
            for name, _, _ in cases.values():
                (report_path.parent / name).mkdir()

            initial = [make_row(slot) for slot in SLOTS]
            report = v02_scene.SceneReport.__new__(v02_scene.SceneReport)
            report.path = report_path
            report.data = {'params': {}, 'initial': initial}
            report.cases = cases
            calls = []

            def fake_evaluate(request, settings, progress, cancelled):
                calls.append(request.extrinsics)
                row = make_row(Path(request.bag).stem)
                return SimpleNamespace(stats={}), None, row['sensors'], row['pairs']

            report._source_info = lambda slot, bag_path, sides: dict(
                frames={side: side for side in sides}, edges=[])
            report._mount_changes = staticmethod(lambda edges, frames, bounds, sides, extrinsics: {
                side: ([0.0, 0.0, 0.0], 0.0) for side in sides
            })

            with patch.object(v02_scene, 'ViewerSettings', FakeSettings), \
                    patch.object(v02_scene, 'evaluate_request', fake_evaluate):
                first = report.evaluate_external(source)
                second = report.evaluate_external(source)

            self.assertEqual(len(calls), len(SLOTS))
            self.assertEqual(first['cache_key'], second['cache_key'])
            self.assertTrue(Path(first['_directory'], 'evaluation.json').is_file())
            self.assertTrue(Path(first['_yaml_path']).is_file())
            self.assertEqual(len(first['rows']), len(SLOTS))
            self.assertEqual(len(report.external_evaluations()), 1)

    def test_nested_report_resolves_parent_bags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested_report = root / 'eval_subdir' / 'FLRT_V05_result_report_test'
            nested_report.mkdir(parents=True)
            bag_dir = root / 'front_left_top_F'
            bag_dir.mkdir()
            report = v02_scene.SceneReport.__new__(v02_scene.SceneReport)
            report.path = nested_report
            self.assertEqual(report._resolve_bag_path('front_left_top_F'), bag_dir)


if __name__ == '__main__':
    unittest.main()
