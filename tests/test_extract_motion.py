"""TF graph and motion extraction for an IMU mounted inside a LiDAR."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from autoware_vehicle_msgs.msg import VelocityReport
from geometry_msgs.msg import TransformStamped
import numpy as np
from rclpy.serialization import serialize_message
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu, PointCloud2
from tf2_msgs.msg import TFMessage
import yaml

from calib import extract_motion as motion, pipeline
from calib.calibrate_flat_ground import FRAMES, TOPICS, VEL_TOPIC, mat_to_pose, pose_to_mat

KIT = motion.KIT
FRONT = FRAMES["front"]
AIRY_IMU = "rslidar_airy_front_imu"


def pose(xyz, angles):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


def stamped_tf(parent, child, matrix):
    edge = TransformStamped(child_frame_id=child)
    edge.header.frame_id = parent
    edge.transform.translation.x, edge.transform.translation.y, edge.transform.translation.z = matrix[:3, 3]
    rotation = edge.transform.rotation
    rotation.x, rotation.y, rotation.z, rotation.w = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return edge


class MotionFrameTests(unittest.TestCase):
    def setUp(self):
        self.front = pose([.4, .2, -.3], [.1, 0., .2])
        self.mount = pose([.05, .01, .08], [0., -.3, .1])
        self.base = pose([0., 0., 1.6], [0., .03, 0.])
        self.edges = {
            ("base_link", "base_mount"): self.base,
            ("base_mount", KIT): np.eye(4),
            **{(KIT, frame): np.eye(4) for frame in FRAMES.values()},
            (KIT, FRONT): self.front,
            (FRONT, AIRY_IMU): self.mount,
        }
        self.frame = AIRY_IMU
        self.rates = [1., 2., 3.]

    def messages(self, bag, topics):
        if "/tf_static" in topics:
            transforms = [stamped_tf(*key, matrix) for key, matrix in self.edges.items()]
            yield "/tf_static", serialize_message(TFMessage(transforms=transforms))
        for i in range(100):
            sec, nanosec = divmod(i * 40_000_000, 1_000_000_000)
            if VEL_TOPIC in topics:
                wheel = VelocityReport()
                wheel.header.stamp.sec, wheel.header.stamp.nanosec = sec, nanosec
                yield VEL_TOPIC, serialize_message(wheel)
            if motion.IMU in topics and self.frame is not None:
                imu = Imu()
                imu.header.stamp.sec, imu.header.stamp.nanosec = sec, nanosec
                imu.header.frame_id = self.frame
                imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = self.rates
                yield motion.IMU, serialize_message(imu)
        top_topic = next(topic for topic, lidar in TOPICS.items() if lidar == "top")
        if top_topic in topics:
            for i in range(1, 18):
                msg = PointCloud2()
                msg.header.frame_id = FRAMES["top"]
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(i * 200_000_000, 1_000_000_000)
                yield top_topic, serialize_message(msg)

    def test_resolve_tf_composes_forward_and_inverse(self):
        np.testing.assert_allclose(motion.resolve_tf(self.edges, KIT, FRONT), self.front)
        expected = self.front @ self.mount
        np.testing.assert_allclose(motion.resolve_tf(self.edges, KIT, AIRY_IMU), expected)
        np.testing.assert_allclose(motion.resolve_tf(self.edges, AIRY_IMU, KIT), np.linalg.inv(expected))

    def test_resolve_tf_rejects_unreachable_and_conflicting_paths(self):
        with self.assertRaisesRegex(ValueError, "不可达.*missing"):
            motion.resolve_tf(self.edges, KIT, "missing")
        self.edges[KIT, AIRY_IMU] = self.front @ self.mount
        np.testing.assert_allclose(motion.resolve_tf(self.edges, KIT, AIRY_IMU), self.front @ self.mount)
        self.edges[KIT, AIRY_IMU] = np.eye(4)
        with self.assertRaisesRegex(ValueError, f"冲突路径.*{AIRY_IMU}"):
            motion.resolve_tf(self.edges, KIT, AIRY_IMU)

    def test_motion_data_detects_frame_and_rotates_gyro_with_prior(self):
        with patch.object(motion, "messages", side_effect=self.messages):
            data = motion.motion_data(Path("unused"))
        self.assertEqual(data.imu_frame, AIRY_IMU)
        self.assertEqual((len(data.wheels), len(data.gyro)), (100, 100))
        np.testing.assert_allclose(data.imu_prior, self.front @ self.mount)
        np.testing.assert_allclose(data.gyro[:, 1:4],
                                   np.tile(data.imu_prior[:3, :3] @ self.rates, (100, 1)))

    def test_imu_gap_remains_fatal(self):
        def interrupted(bag, topics):
            imu_count = 0
            for topic, data in self.messages(bag, topics):
                if topic == motion.IMU:
                    imu_count += 1
                    if imu_count in (6, 7):  # 120 ms between the surviving samples
                        continue
                yield topic, data

        with (patch.object(motion, "messages", side_effect=interrupted),
              self.assertRaisesRegex(ValueError, "IMU 数据间隔超过 100 ms")):
            motion.motion_data(Path("sample"))

    def test_motion_data_rejects_empty_or_mixed_imu_frame_ids(self):
        self.frame = ""
        with patch.object(motion, "messages", side_effect=self.messages):
            with self.assertRaisesRegex(ValueError, "frame_id 为空"):
                motion.motion_data(Path("unused"))

        def mixed_frames(bag, topics):
            self.frame = AIRY_IMU
            for topic, data in self.messages(bag, topics):
                yield topic, data
                if topic == motion.IMU:
                    self.frame = "other_imu"

        with patch.object(motion, "messages", side_effect=mixed_frames):
            with self.assertRaisesRegex(ValueError, "frame_id 不一致.*other_imu"):
                motion.motion_data(Path("unused"))

    def test_extract_inherits_calibrated_front_mount_for_prior_and_gyro(self):
        new_front = pose([.7, -.2, .1], [0., .1, -.4])
        lidar_yaml = {frame: mat_to_pose(self.edges[KIT, frame]) for frame in FRAMES.values()}
        lidar_yaml[FRONT] = mat_to_pose(new_front)
        points = np.zeros((1, 3))
        offsets = np.zeros(1)
        expected = new_front @ self.mount
        with (TemporaryDirectory() as directory,
              patch.object(motion, "messages", side_effect=self.messages),
              patch.object(motion, "unpack_timed_pc2", return_value=(points, offsets)),
              patch.object(motion, "fit_ground_plane", return_value=None),
              patch.object(motion, "extract_planar_patches", return_value=(points, points)),
              patch.object(motion, "register", return_value=(np.eye(4), 500, .001)),
              patch.object(motion, "deskew_points", return_value=points) as deskew):
            bag = Path(directory)
            relative = bag / "lidars.yaml"
            relative.write_text(yaml.safe_dump({KIT: lidar_yaml}))
            output = bag / "motion.npz"
            for pure in (True, False):
                with self.subTest(pure=pure):
                    deskew.reset_mock()
                    motion.extract(bag, output, relative, pure=pure)
                    with np.load(output, allow_pickle=False) as data:
                        self.assertEqual(data["imu_frame"].item(), AIRY_IMU)
                        np.testing.assert_allclose(data["imu_prior"], expected)
                        gyro = self.rates if pure else expected[:3, :3] @ self.rates
                        np.testing.assert_allclose(data["gyro"][0, 1:4], gyro)
                    if not pure:
                        np.testing.assert_allclose(deskew.call_args_list[0].args[2], gyro)

    def test_factory_geometry_detects_imu_and_defaults_when_topic_is_absent(self):
        with patch.object(motion, "messages", side_effect=self.messages):
            frame, imu, base = pipeline._factory_geometry(Path("unused"))
            self.assertEqual(frame, AIRY_IMU)
            np.testing.assert_allclose(pose_to_mat(imu), self.front @ self.mount)
            np.testing.assert_allclose(pose_to_mat(base), self.base)
            self.frame = None
            self.edges[KIT, "imu_link"] = np.eye(4)
            frame, imu, _ = pipeline._factory_geometry(Path("unused"))
            self.assertEqual(frame, "imu_link")
            np.testing.assert_allclose(pose_to_mat(imu), np.eye(4))


class UnpackTimedPc2Tests(unittest.TestCase):
    @staticmethod
    def _make_cloud(offsets_ns):
        from sensor_msgs.msg import PointField

        n = len(offsets_ns)
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("time_stamp", "<u4")])
        buf = np.zeros(n, dtype=dtype)
        buf["x"] = 2.0
        buf["y"] = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        buf["z"] = 0.5
        buf["time_stamp"] = np.asarray(offsets_ns, dtype=np.uint32)
        msg = PointCloud2()
        msg.header.frame_id = "rslidar_airy_right"
        msg.height = 1
        msg.width = n
        msg.is_bigendian = False
        msg.point_step = dtype.itemsize
        msg.row_step = dtype.itemsize * n
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="time_stamp", offset=12, datatype=PointField.UINT32, count=1),
        ]
        msg.data = buf.tobytes()
        return msg

    def test_drops_sparse_timestamp_glitches_and_rejects_widespread_outliers(self):
        from calib.align_relative_3d import unpack_timed_pc2

        clean_ns = np.linspace(0, 95_000_000, 100, dtype=np.uint32)
        pts, offsets = unpack_timed_pc2(self._make_cloud(clean_ns), 18.0)
        self.assertEqual(len(pts), 100)
        self.assertLessEqual(float(offsets.max()), 0.1)

        glitched_ns = clean_ns.copy()
        glitched_ns[-2:] = 1_100_000_000  # 2% +1s UDP recovery glitch
        pts, offsets = unpack_timed_pc2(self._make_cloud(glitched_ns), 18.0)
        self.assertEqual(len(pts), 98)
        self.assertLessEqual(float(offsets.max()), 0.25)

        corrupt_ns = clean_ns.copy()
        corrupt_ns[-10:] = 1_100_000_000  # 10% widespread anomaly must still fail
        with self.assertRaises(ValueError):
            unpack_timed_pc2(self._make_cloud(corrupt_ns), 18.0)


class TimeSeriesSanitizeTests(unittest.TestCase):
    def test_recovers_rare_minor_reordering_and_rejects_severe_corruption(self):
        t = np.arange(500, dtype=np.float64) * 0.002
        data = np.column_stack([t, np.arange(500, dtype=np.float64)])
        np.testing.assert_array_equal(motion._sanitize_time_series(data), data)

        # Single 0.21 ms adjacent backstep (matching aps006 Airy IMU glitch) + one duplicate stamp.
        glitched = data.copy()
        glitched[200, 0] = glitched[199, 0] - 0.00021
        glitched[300, 0] = glitched[299, 0]
        cleaned = motion._sanitize_time_series(glitched)
        self.assertEqual(len(cleaned), 499)
        self.assertTrue(np.all(np.diff(cleaned[:, 0]) > 0))

        # Large backstep (> 20 ms) must still be rejected.
        big_jump = data.copy()
        big_jump[200, 0] = big_jump[199, 0] - 0.05
        with self.assertRaises(ValueError):
            motion._sanitize_time_series(big_jump)

        # Widespread reordering (> 0.5%) must still be rejected.
        many = data.copy()
        for idx in range(50, 70, 2):
            many[idx, 0], many[idx + 1, 0] = many[idx + 1, 0], many[idx, 0]
        with self.assertRaises(ValueError):
            motion._sanitize_time_series(many)
