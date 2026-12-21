"""Unit tests for in-memory Airy Mod-4 desawtooth estimation, target_eval, and GUI sync."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from calib import pipeline, target_eval
from calib.channel_bias import (
    apply_mod4_bias,
    bias_meters_by_sensor,
    estimate_mod4_from_points,
    format_mod4_summary,
)
from gui import state as gui_state


def _synthetic_tilted_plane(true_bias_mm, *, seed=0):
    """Generate a 96-channel tilted plane cloud with known Mod-4 radial bias."""
    rng = np.random.default_rng(seed)
    normal = np.array([0.18, -0.12, 0.976], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    offset = 1.65  # plane: normal @ p + offset = 0  => z ~ -1.69 m

    xyz_parts = []
    ch_parts = []
    bias_m = np.asarray(true_bias_mm, dtype=np.float64) * 1e-3
    # Create dense azimuth rays across 96 channels (elevation from -45 deg to -8 deg)
    elevs = np.linspace(np.deg2rad(-48.0), np.deg2rad(-12.0), 96)
    azims = np.linspace(np.deg2rad(-75.0), np.deg2rad(75.0), 160)
    for ch, el in enumerate(elevs):
        cos_el, sin_el = np.cos(el), np.sin(el)
        rays = np.column_stack((cos_el * np.cos(azims), cos_el * np.sin(azims), np.full_like(azims, sin_el)))
        denom = rays @ normal
        valid = np.abs(denom) > 0.36
        rays = rays[valid]
        denom = denom[valid]
        r_true = -offset / denom
        keep = (r_true > 0.6) & (r_true < 5.5)
        rays = rays[keep]
        r_true = r_true[keep]
        noise = rng.normal(0.0, 0.0012, size=len(r_true))
        r_meas = r_true + bias_m[ch % 4] + noise
        xyz_parts.append(rays * r_meas[:, None])
        ch_parts.append(np.full(len(r_meas), ch, dtype=np.int64))
    return np.concatenate(xyz_parts), np.concatenate(ch_parts)


def _synthetic_trihedron(corner, size=0.65, step=0.015, seed=0):
    """Build a synthetic 3-face orthogonal corner reflector point cloud + channels."""
    rng = np.random.default_rng(seed)
    grid = np.arange(0.02, size, step)
    u, v = np.meshgrid(grid, grid, indexing="ij")
    u, v = u.ravel(), v.ravel()
    c = np.asarray(corner, dtype=np.float64)
    faces = [
        np.column_stack((c[0] + u, c[1] + v, np.full_like(u, c[2]))),
        np.column_stack((c[0] + u, np.full_like(u, c[1]), c[2] + v)),
        np.column_stack((np.full_like(u, c[0]), c[1] + u, c[2] + v)),
    ]
    pts = np.concatenate(faces) + rng.normal(0.0, 0.0005, size=(3 * len(u), 3))
    channels = (np.arange(len(pts), dtype=np.int64) % 96)
    return pts, channels


class Mod4ChannelBiasTests(unittest.TestCase):
    def test_recovers_known_mod4_sawtooth_within_half_mm_and_zero_mean(self):
        true_bias = np.array([-12.0, -2.0, +6.0, +8.0])
        xyz, ch = _synthetic_tilted_plane(true_bias, seed=42)
        est = estimate_mod4_from_points(xyz, ch)
        self.assertTrue(est["applied"])
        self.assertEqual(est["status"], "applied")
        self.assertGreaterEqual(est["n_blocks"], 10)
        recovered = np.asarray(est["mod4_mm"])
        self.assertAlmostEqual(float(recovered.mean()), 0.0, places=9)
        self.assertLess(float(np.max(np.abs(recovered - true_bias))), 0.5)
        self.assertAlmostEqual(est["ptp_mm"], 20.0, delta=0.8)

        # Applying recovered bias removes the radial sawtooth cleanly
        corr = apply_mod4_bias(xyz, ch, np.asarray(est["applied_mod4_mm"]) * 1e-3)
        est_after = estimate_mod4_from_points(corr, ch)
        self.assertFalse(est_after["applied"])
        self.assertLess(est_after["ptp_mm"], 1.0)

    def test_clean_lidar_below_6mm_ptp_is_untouched(self):
        small_bias = np.array([-1.5, -0.5, +0.5, +1.5])  # ptp = 3.0 mm < 6.0 mm
        xyz, ch = _synthetic_tilted_plane(small_bias, seed=7)
        est = estimate_mod4_from_points(xyz, ch)
        self.assertFalse(est["applied"])
        self.assertEqual(est["status"], "clean")
        self.assertLess(est["ptp_mm"], 6.0)
        self.assertEqual(est["applied_mod4_mm"], [0.0, 0.0, 0.0, 0.0])

        bias_m = bias_meters_by_sensor({"sensors": {"front": est}}, enabled=True)["front"]
        np.testing.assert_array_equal(bias_m, np.zeros(4))
        corr = apply_mod4_bias(xyz, ch, bias_m)
        np.testing.assert_array_equal(corr, xyz)

    def test_clip_at_20mm(self):
        huge_bias = np.array([-26.0, -4.0, +4.0, +26.0])
        xyz, ch = _synthetic_tilted_plane(huge_bias, seed=11)
        est = estimate_mod4_from_points(xyz, ch, clip_mm=20.0)
        self.assertTrue(est["applied"])
        self.assertLessEqual(float(np.max(np.abs(est["applied_mod4_mm"]))), 20.0)

    def test_target_eval_and_scene_toggle_mod4_consistency(self):
        corner = np.array([2.2, 2.4, -0.35])
        top_pts, top_ch = _synthetic_trihedron(corner, seed=1)
        left_clean, left_ch = _synthetic_trihedron(corner, seed=2)
        # Inject strong 24 mm ptp Mod-4 radial sawtooth into Airy left sensor
        saw_mm = np.array([-12.0, -2.0, +6.0, +8.0])
        r = np.linalg.norm(left_clean, axis=1)
        left_saw = left_clean * ((r + (saw_mm[left_ch % 4] * 1e-3)) / r)[:, None]

        mod4_info = {
            "sensors": {
                "front": {"mod4_mm": [0.0, 0.0, 0.0, 0.0], "applied_mod4_mm": [0.0, 0.0, 0.0, 0.0],
                          "ptp_mm": 1.2, "n_blocks": 16, "applied": False, "status": "clean"},
                "left": {"mod4_mm": saw_mm.tolist(), "applied_mod4_mm": saw_mm.tolist(),
                         "ptp_mm": 20.0, "n_blocks": 17, "applied": True, "status": "applied"},
                "right": {"mod4_mm": [0.0, 0.0, 0.0, 0.0], "applied_mod4_mm": [0.0, 0.0, 0.0, 0.0],
                          "ptp_mm": 2.1, "n_blocks": 16, "applied": False, "status": "clean"},
            },
            "any_applied": True,
        }
        roi = dict(x_min=1.9, x_max=3.1, y_min=2.1, y_max=3.3, z_min=-0.6, z_max=0.6)
        extrinsics = {"calibrated": {s: np.eye(4) for s in ("front", "left", "right", "top")}}
        clouds = {"left": left_saw, "top": top_pts}
        channels = {"left": left_ch, "top": top_ch}

        with TemporaryDirectory() as tmp:
            scene_dir = Path(tmp) / "scene_1"
            res_on = target_eval.evaluate_segment_target(
                clouds, extrinsics, segment_id=1, output_dir=scene_dir, roi_override=roi,
                channels_native=channels, mod4_desawtooth=mod4_info, enable_mod4_desawtooth=True,
            )
            self.assertTrue(res_on["mod4_desawtooth"]["enabled"])
            self.assertTrue(res_on["mod4_desawtooth"]["any_applied"])
            p_on = res_on["candidates"]["calibrated"]["free_reextract"]["pairs"]["left-top"]
            rms_on = max(p_on["reference_to_source_point_to_plane_rms_m"], p_on["source_to_reference_point_to_plane_rms_m"])

            # Toggle OFF on the same exported scene without rereading MCAP
            res_off = target_eval.reload_and_reevaluate_scene(scene_dir, enable_mod4_desawtooth=False)
            self.assertFalse(res_off["mod4_desawtooth"]["enabled"])
            self.assertFalse(res_off["mod4_desawtooth"]["any_applied"])
            p_off = res_off["candidates"]["calibrated"]["free_reextract"]["pairs"]["left-top"]
            rms_off = max(p_off["reference_to_source_point_to_plane_rms_m"], p_off["source_to_reference_point_to_plane_rms_m"])
            self.assertLess(rms_on, rms_off)

            # Toggle back ON recovers exact compensated metric
            res_back = target_eval.reload_and_reevaluate_scene(scene_dir, enable_mod4_desawtooth=True)
            p_back = res_back["candidates"]["calibrated"]["free_reextract"]["pairs"]["left-top"]
            rms_back = max(p_back["reference_to_source_point_to_plane_rms_m"], p_back["source_to_reference_point_to_plane_rms_m"])
            self.assertAlmostEqual(rms_back, rms_on, places=9)

            # GUI state formatting matches expected labels
            summary_on = format_mod4_summary(mod4_info, enabled=True)
            self.assertIn("left 20.0 mm [已补偿]", summary_on)
            self.assertIn("front 1.2 mm [clean <6 mm]", summary_on)
            fake_report = {"target_eval": {"mod4_desawtooth": res_on["mod4_desawtooth"]}}
            gui_mod4 = gui_state.build_mod4_info(fake_report)
            self.assertTrue(gui_mod4["enabled"])
            self.assertEqual(len(gui_mod4["rows"]), 3)

    def test_pipeline_cli_mod4_flag(self):
        default_args = pipeline.parse_args(["/tmp/bag"])
        self.assertTrue(default_args.enable_mod4_desawtooth)
        off_args = pipeline.parse_args(["/tmp/bag", "--no-mod4-desawtooth"])
        self.assertFalse(off_args.enable_mod4_desawtooth)
        on_args = pipeline.parse_args(["/tmp/bag", "--mod4-desawtooth"])
        self.assertTrue(on_args.enable_mod4_desawtooth)


if __name__ == "__main__":
    unittest.main()
