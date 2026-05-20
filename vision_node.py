#!/usr/bin/env python3

import os
import math
import threading
import numpy as np
import cv2
import rclpy
import tf2_geometry_msgs

from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Point, PointStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import Float32
from cv_bridge import CvBridge
from ultralytics import YOLO
from ament_index_python.packages import get_package_share_directory
from tf2_ros import Buffer, TransformListener, TransformException


class VisionNode(Node):
    def __init__(self):
        super().__init__("vision_node")

        self.bridge = CvBridge()

        self.rgb_topic = "/zed/zed_node/rgb/color/rect/image"
        self.depth_topic = "/zed/zed_node/depth/depth_registered"
        self.camera_info_topic = "/zed/zed_node/rgb/color/rect/camera_info"

        self.target_camera_topic = "/vision/cart_target_camera"
        self.target_base_topic = "/vision/cart_target_base"
        self.target_ground_topic = "/vision/cart_target_ground"
        self.marker_topic = "/vision/cart_target_marker"
        self.cart_yaw_topic = "/vision/cart_yaw_deg"

        self.base_frame = "base_link"

        self.window_name = "ZED YOLOv8 Cart + ArUco"
        self.show_debug_window = True

        self.process_hz = 5.0
        self.process_period_sec = 1.0 / self.process_hz
        self.max_rgb_depth_dt_sec = 0.20

        self.yolo_imgsz = 416
        self.conf_thres = 0.4

        self.roi_ratio_w = 0.25
        self.roi_ratio_h = 0.25
        self.roi_center_y_ratio = 0.45

        self.depth_min_m = 0.2
        self.depth_max_m = 20.0

        self.accept_min_m = 0.2
        self.accept_max_m = 10.0
        self.max_distance_jump_m = 2.5

        self.ema_alpha = 0.4
        self.filtered_distance_m = None

        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.camera_matrix = None
        self.dist_coeffs = None
        self.camera_info_received = False

        self.latest_rgb_msg = None
        self.latest_depth_msg = None
        self.latest_lock = threading.Lock()

        self.processing = False
        self.last_tf_warn_time = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.enable_aruco = True
        self.aruco_id_to_cart_base_yaw_deg = {
            1: 0.0,
            3: 90.0,
            0: 180.0,
            2: 270.0,
        }

        self.aruco_marker_length_m = 0.20
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)

        try:
            self.aruco_params = cv2.aruco.DetectorParameters()
        except Exception:
            self.aruco_params = cv2.aruco.DetectorParameters_create()

        self.use_aruco_detector = hasattr(cv2.aruco, "ArucoDetector")
        if self.use_aruco_detector:
            self.aruco_detector = cv2.aruco.ArucoDetector(
                self.aruco_dict, self.aruco_params
            )
        else:
            self.aruco_detector = None

        package_share_dir = get_package_share_directory("vision")
        self.model_path = os.path.join(package_share_dir, "models", "cart_1400.pt")

        if not os.path.exists(self.model_path):
            self.get_logger().error(f"YOLO model not found: {self.model_path}")
            raise FileNotFoundError(f"YOLO model not found: {self.model_path}")

        self.get_logger().info(f"Loading YOLO model from: {self.model_path}")
        self.model = YOLO(self.model_path)

        try:
            self.model.to("cuda")
            self.get_logger().info("YOLO model moved to CUDA.")
        except Exception:
            self.get_logger().warn("CUDA not available for YOLO. Using default device.")

        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )

        self.rgb_sub = self.create_subscription(
            Image,
            self.rgb_topic,
            self.rgb_callback,
            qos_profile_sensor_data,
        )

        self.depth_sub = self.create_subscription(
            Image,
            self.depth_topic,
            self.depth_callback,
            qos_profile_sensor_data,
        )

        self.target_camera_pub = self.create_publisher(
            PointStamped, self.target_camera_topic, 10
        )

        self.target_base_pub = self.create_publisher(
            PointStamped, self.target_base_topic, 10
        )

        self.target_ground_pub = self.create_publisher(
            PointStamped, self.target_ground_topic, 10
        )

        self.marker_pub = self.create_publisher(Marker, self.marker_topic, 10)

        self.cart_yaw_pub = self.create_publisher(Float32, self.cart_yaw_topic, 10)

        self.process_timer = self.create_timer(
            self.process_period_sec,
            self.process_latest_frame,
        )

        self.gui_timer = self.create_timer(
            1.0 / 30.0,
            self.gui_spin_once,
        )

        if self.show_debug_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        self.get_logger().info("vision_node started.")
        self.get_logger().info(f"RGB topic        : {self.rgb_topic}")
        self.get_logger().info(f"Depth topic      : {self.depth_topic}")
        self.get_logger().info(f"CameraInfo topic : {self.camera_info_topic}")
        self.get_logger().info(f"Camera 3D topic  : {self.target_camera_topic}")
        self.get_logger().info(f"Base 3D topic    : {self.target_base_topic}")
        self.get_logger().info(f"Ground 2D topic  : {self.target_ground_topic}")
        self.get_logger().info(f"Marker topic     : {self.marker_topic}")
        self.get_logger().info(f"Cart yaw topic   : {self.cart_yaw_topic}")
        self.get_logger().info(f"Target base frame: {self.base_frame}")
        self.get_logger().info(f"Processing rate  : {self.process_hz:.1f} Hz")
        self.get_logger().info(f"YOLO imgsz       : {self.yolo_imgsz}")
        self.get_logger().info(f"Debug window     : {self.show_debug_window}")
        self.get_logger().info("Cart yaw mapping : ID1=0, ID3=90, ID0=180, ID2=270")
        self.get_logger().info(
            "Mode: latest-frame timer processing, no message_filters"
        )

    def rgb_callback(self, msg: Image):
        with self.latest_lock:
            self.latest_rgb_msg = msg

    def depth_callback(self, msg: Image):
        with self.latest_lock:
            self.latest_depth_msg = msg

    def camera_info_callback(self, msg: CameraInfo):
        self.fx = float(msg.k[0])
        self.fy = float(msg.k[4])
        self.cx = float(msg.k[2])
        self.cy = float(msg.k[5])

        self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)

        if len(msg.d) > 0:
            self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape(-1, 1)
        else:
            self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)

        if not self.camera_info_received:
            self.camera_info_received = True
            self.get_logger().info(
                f"Camera intrinsics received: fx={self.fx:.3f}, fy={self.fy:.3f}, "
                f"cx={self.cx:.3f}, cy={self.cy:.3f}"
            )

    def process_latest_frame(self):
        if self.processing:
            return

        self.processing = True

        try:
            with self.latest_lock:
                rgb_msg = self.latest_rgb_msg
                depth_msg = self.latest_depth_msg

            if rgb_msg is None or depth_msg is None:
                return

            if not self.is_stamp_close(rgb_msg, depth_msg):
                return

            try:
                frame = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
            except Exception as e:
                self.get_logger().error(f"Failed to convert RGB image: {e}")
                return

            try:
                depth = self.bridge.imgmsg_to_cv2(
                    depth_msg, desired_encoding="passthrough"
                )
            except Exception as e:
                self.get_logger().error(f"Failed to convert depth image: {e}")
                return

            depth_m = self.depth_to_meters(depth)
            if depth_m is None:
                self.get_logger().error("Depth image conversion to meters failed.")
                return

            try:
                results = self.model(
                    frame,
                    imgsz=self.yolo_imgsz,
                    verbose=False,
                )
            except Exception as e:
                self.get_logger().error(f"YOLO inference failed: {e}")
                return

            annotated = frame.copy()
            best_candidate = None
            best_score = -1.0

            if len(results) > 0:
                result = results[0]

                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item())

                        if cls_id != 0:
                            continue

                        if conf < self.conf_thres:
                            continue

                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                        w = max(0, x2 - x1)
                        h = max(0, y2 - y1)
                        area = w * h
                        score = area * conf

                        if score > best_score:
                            best_score = score
                            best_candidate = (x1, y1, x2, y2, conf)

            if best_candidate is not None:
                x1, y1, x2, y2, conf = best_candidate

                roi_box = self.compute_depth_roi(
                    x1, y1, x2, y2, depth_m.shape[1], depth_m.shape[0]
                )

                if roi_box is not None:
                    rx1, ry1, rx2, ry2 = roi_box

                    roi_cx = int((rx1 + rx2) * 0.5)
                    roi_cy = int((ry1 + ry2) * 0.5)

                    raw_distance_m = self.compute_roi_depth(depth_m, rx1, ry1, rx2, ry2)

                    accepted_distance_m = None

                    if raw_distance_m is not None:
                        if self.is_distance_reasonable(raw_distance_m):
                            accepted_distance_m = raw_distance_m

                    if accepted_distance_m is not None:
                        self.filtered_distance_m = self.apply_ema(accepted_distance_m)

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (255, 0, 0), 2)

                    label = f"cart {conf:.2f}"
                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                    if self.filtered_distance_m is not None:
                        dist_label = f"depth={self.filtered_distance_m:.2f} m"
                        cv2.putText(
                            annotated,
                            dist_label,
                            (x1, max(y1 - 35, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 0, 0),
                            2,
                            cv2.LINE_AA,
                        )

                    if (
                        self.filtered_distance_m is not None
                        and self.camera_info_received
                    ):
                        x_cam, y_cam, z_cam = self.pixel_to_camera_3d(
                            roi_cx, roi_cy, self.filtered_distance_m
                        )
                        self.publish_target_points(rgb_msg, x_cam, y_cam, z_cam)

                    if self.enable_aruco and self.camera_info_received:
                        aruco_result = self.detect_aruco_in_bbox(frame, x1, y1, x2, y2)

                        if aruco_result is not None:
                            (
                                marker_id,
                                marker_corners_full,
                                marker_yaw_deg,
                                cart_yaw_deg,
                            ) = aruco_result

                            cart_yaw_deg = self.normalize_angle_360(cart_yaw_deg)

                            yaw_msg = Float32()
                            yaw_msg.data = float(cart_yaw_deg)
                            self.cart_yaw_pub.publish(yaw_msg)

                            cv2.polylines(
                                annotated,
                                [marker_corners_full.astype(np.int32)],
                                isClosed=True,
                                color=(0, 165, 255),
                                thickness=2,
                            )

                            aruco_label = (
                                f"aruco id={marker_id} "
                                f"cart_yaw={cart_yaw_deg:.1f} deg"
                            )
                            cv2.putText(
                                annotated,
                                aruco_label,
                                (x1, min(y2 + 25, annotated.shape[0] - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 165, 255),
                                2,
                                cv2.LINE_AA,
                            )

            if self.show_debug_window:
                cv2.imshow(self.window_name, annotated)

        finally:
            self.processing = False

    def gui_spin_once(self):
        if not self.show_debug_window:
            return

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            self.get_logger().info("Pressed q. Shutting down...")
            cv2.destroyAllWindows()
            rclpy.shutdown()

    def is_stamp_close(self, rgb_msg: Image, depth_msg: Image):
        rgb_t = self.stamp_to_sec(rgb_msg.header.stamp)
        depth_t = self.stamp_to_sec(depth_msg.header.stamp)

        if rgb_t <= 0.0 or depth_t <= 0.0:
            return True

        dt = abs(rgb_t - depth_t)

        if dt > self.max_rgb_depth_dt_sec:
            self.get_logger().warn(f"RGB/depth timestamp gap too large: {dt:.3f} sec")
            return False

        return True

    def stamp_to_sec(self, stamp):
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def detect_aruco_in_bbox(self, frame, x1, y1, x2, y2):
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        if self.use_aruco_detector:
            corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, self.aruco_dict, parameters=self.aruco_params
            )

        if ids is None or len(corners) == 0:
            return None

        best_idx = -1
        best_area = -1.0

        for i, c in enumerate(corners):
            pts = c.reshape(-1, 2)
            area = cv2.contourArea(pts.astype(np.float32))
            if area > best_area:
                best_area = area
                best_idx = i

        if best_idx < 0:
            return None

        marker_id = int(ids[best_idx][0])

        corners_crop = corners[best_idx].reshape(4, 2).astype(np.float32)
        corners_full = corners_crop.copy()
        corners_full[:, 0] += x1
        corners_full[:, 1] += y1

        half = self.aruco_marker_length_m / 2.0
        obj_points = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float32,
        )

        img_points = corners_full.astype(np.float32)

        ok, rvec, tvec = cv2.solvePnP(
            obj_points,
            img_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )

        if not ok:
            ok, rvec, tvec = cv2.solvePnP(
                obj_points,
                img_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )

        if not ok:
            return None

        marker_yaw_deg = self.rvec_to_yaw_deg(rvec)
        cart_yaw_deg = self.compute_cart_yaw_360(marker_id, marker_yaw_deg)

        if cart_yaw_deg is None:
            return None

        return marker_id, corners_full, marker_yaw_deg, cart_yaw_deg

    def normalize_angle_360(self, angle_deg: float):
        angle = float(angle_deg) % 360.0

        if angle < 0.0:
            angle += 360.0

        return angle

    def compute_cart_yaw_360(self, marker_id: int, marker_yaw_deg: float):
        if marker_id not in self.aruco_id_to_cart_base_yaw_deg:
            return None

        base_yaw_deg = self.aruco_id_to_cart_base_yaw_deg[marker_id]
        cart_yaw_deg = self.normalize_angle_360(base_yaw_deg + marker_yaw_deg)

        return cart_yaw_deg

    def rvec_to_yaw_deg(self, rvec):
        R, _ = cv2.Rodrigues(rvec)
        z_axis = R[:, 2]
        yaw_rad = math.atan2(z_axis[0], z_axis[2])
        yaw_deg = math.degrees(yaw_rad)
        return yaw_deg

    def publish_target_points(
        self, rgb_msg: Image, x_cam: float, y_cam: float, z_cam: float
    ):
        camera_msg = PointStamped()
        camera_msg.header = rgb_msg.header
        camera_msg.point.x = float(x_cam)
        camera_msg.point.y = float(y_cam)
        camera_msg.point.z = float(z_cam)

        self.target_camera_pub.publish(camera_msg)

        source_frame = camera_msg.header.frame_id

        try:
            if not self.tf_buffer.can_transform(
                self.base_frame,
                source_frame,
                Time(),
                timeout=Duration(seconds=0.002),
            ):
                self.warn_tf_limited(
                    f"TF not available: {source_frame} -> {self.base_frame}"
                )
                return

            base_msg = self.tf_buffer.transform(
                camera_msg,
                self.base_frame,
                timeout=Duration(seconds=0.005),
            )

            base_msg.header.stamp = camera_msg.header.stamp
            self.target_base_pub.publish(base_msg)

            ground_msg = PointStamped()
            ground_msg.header = base_msg.header
            ground_msg.point.x = float(base_msg.point.x)
            ground_msg.point.y = float(base_msg.point.y)
            ground_msg.point.z = 0.0

            self.target_ground_pub.publish(ground_msg)
            self.publish_target_marker(base_msg, ground_msg)

        except TransformException as e:
            self.warn_tf_limited(
                f"Failed to transform target point from "
                f"{camera_msg.header.frame_id} to {self.base_frame}: {e}"
            )

    def publish_target_marker(self, base_msg: PointStamped, ground_msg: PointStamped):
        sphere = Marker()
        sphere.header = base_msg.header
        sphere.ns = "cart_target"
        sphere.id = 0
        sphere.type = Marker.SPHERE
        sphere.action = Marker.ADD
        sphere.pose.position.x = float(base_msg.point.x)
        sphere.pose.position.y = float(base_msg.point.y)
        sphere.pose.position.z = float(base_msg.point.z)
        sphere.pose.orientation.w = 1.0
        sphere.scale.x = 0.15
        sphere.scale.y = 0.15
        sphere.scale.z = 0.15
        sphere.color.r = 0.0
        sphere.color.g = 1.0
        sphere.color.b = 0.0
        sphere.color.a = 1.0
        sphere.lifetime.sec = 0
        sphere.lifetime.nanosec = 300000000

        ground_sphere = Marker()
        ground_sphere.header = ground_msg.header
        ground_sphere.ns = "cart_target"
        ground_sphere.id = 1
        ground_sphere.type = Marker.SPHERE
        ground_sphere.action = Marker.ADD
        ground_sphere.pose.position.x = float(ground_msg.point.x)
        ground_sphere.pose.position.y = float(ground_msg.point.y)
        ground_sphere.pose.position.z = 0.05
        ground_sphere.pose.orientation.w = 1.0
        ground_sphere.scale.x = 0.18
        ground_sphere.scale.y = 0.18
        ground_sphere.scale.z = 0.05
        ground_sphere.color.r = 1.0
        ground_sphere.color.g = 0.5
        ground_sphere.color.b = 0.0
        ground_sphere.color.a = 1.0
        ground_sphere.lifetime.sec = 0
        ground_sphere.lifetime.nanosec = 300000000

        line = Marker()
        line.header = ground_msg.header
        line.ns = "cart_target"
        line.id = 2
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.scale.x = 0.03
        line.color.r = 0.0
        line.color.g = 0.7
        line.color.b = 1.0
        line.color.a = 1.0
        line.lifetime.sec = 0
        line.lifetime.nanosec = 300000000

        p0 = Point()
        p0.x = 0.0
        p0.y = 0.0
        p0.z = 0.03

        p1 = Point()
        p1.x = float(ground_msg.point.x)
        p1.y = float(ground_msg.point.y)
        p1.z = 0.03

        line.points.append(p0)
        line.points.append(p1)

        text = Marker()
        text.header = ground_msg.header
        text.ns = "cart_target"
        text.id = 3
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = float(ground_msg.point.x)
        text.pose.position.y = float(ground_msg.point.y)
        text.pose.position.z = 0.35
        text.pose.orientation.w = 1.0
        text.scale.z = 0.25
        text.color.r = 1.0
        text.color.g = 1.0
        text.color.b = 1.0
        text.color.a = 1.0
        text.text = f"x={ground_msg.point.x:.2f} m, y={ground_msg.point.y:.2f} m"
        text.lifetime.sec = 0
        text.lifetime.nanosec = 300000000

        self.marker_pub.publish(sphere)
        self.marker_pub.publish(ground_sphere)
        self.marker_pub.publish(line)
        self.marker_pub.publish(text)

    def warn_tf_limited(self, text: str):
        now = self.get_clock().now()

        if self.last_tf_warn_time is None:
            self.last_tf_warn_time = now
            self.get_logger().warn(text)
            return

        elapsed = (now - self.last_tf_warn_time).nanoseconds * 1e-9

        if elapsed >= 1.0:
            self.last_tf_warn_time = now
            self.get_logger().warn(text)

    def pixel_to_camera_3d(self, u: int, v: int, z: float):
        x_cam = (float(u) - self.cx) * float(z) / self.fx
        y_cam = (float(v) - self.cy) * float(z) / self.fy
        z_cam = float(z)
        return x_cam, y_cam, z_cam

    def depth_to_meters(self, depth):
        if depth is None:
            return None

        if depth.dtype == np.float32 or depth.dtype == np.float64:
            return depth.astype(np.float32)

        if depth.dtype == np.uint16:
            return depth.astype(np.float32) / 1000.0

        try:
            return depth.astype(np.float32)
        except Exception:
            return None

    def compute_depth_roi(self, x1, y1, x2, y2, img_w, img_h):
        bw = x2 - x1
        bh = y2 - y1

        if bw <= 0 or bh <= 0:
            return None

        cx = int((x1 + x2) * 0.5)
        cy = int(y1 + bh * self.roi_center_y_ratio)

        roi_w = max(6, int(bw * self.roi_ratio_w))
        roi_h = max(6, int(bh * self.roi_ratio_h))

        rx1 = max(0, cx - roi_w // 2)
        ry1 = max(0, cy - roi_h // 2)
        rx2 = min(img_w - 1, cx + roi_w // 2)
        ry2 = min(img_h - 1, cy + roi_h // 2)

        if rx2 <= rx1 or ry2 <= ry1:
            return None

        return rx1, ry1, rx2, ry2

    def compute_roi_depth(self, depth_m, x1, y1, x2, y2):
        roi = depth_m[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        values = roi.reshape(-1)

        valid = values[np.isfinite(values)]
        valid = valid[(valid > self.depth_min_m) & (valid < self.depth_max_m)]

        if valid.size < 10:
            return None

        median = float(np.median(valid))

        lower = median - 0.5
        upper = median + 0.5
        refined = valid[(valid >= lower) & (valid <= upper)]

        if refined.size >= 10:
            median = float(np.median(refined))

        if math.isnan(median) or math.isinf(median):
            return None

        return median

    def is_distance_reasonable(self, distance_m):
        if distance_m < self.accept_min_m or distance_m > self.accept_max_m:
            return False

        if self.filtered_distance_m is not None:
            if abs(distance_m - self.filtered_distance_m) > self.max_distance_jump_m:
                return False

        return True

    def apply_ema(self, current_distance_m):
        if self.filtered_distance_m is None:
            return current_distance_m

        return (
            self.ema_alpha * current_distance_m
            + (1.0 - self.ema_alpha) * self.filtered_distance_m
        )

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = VisionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
