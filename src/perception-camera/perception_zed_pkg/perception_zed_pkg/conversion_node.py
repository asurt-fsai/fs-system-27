import math

import rclpy
from rclpy.node import Node
from zed_msgs.msg import ObjectsStamped
from asurt_msgs.msg import LandmarkArray, Landmark
from visualization_msgs.msg import MarkerArray, Marker

# Constants for cone types
BLUE_CONE = 0
YELLOW_CONE = 1
ORANGE_CONE = 2
LARGE_CONE = 3
CONE_TYPE_UNKNOWN = 4

MARKER_COLORS = {
    BLUE_CONE: (0.0, 0.0, 1.0),
    YELLOW_CONE: (1.0, 1.0, 0.0),
    LARGE_CONE: (0.5, 0.5, 0.5),
    ORANGE_CONE: (1.0, 0.65, 0.0),
    CONE_TYPE_UNKNOWN: (1.0, 1.0, 1.0),
}


class Zed_to_Landmark(Node):
    def __init__(self):
        super().__init__('Zed_to_landmark')
        self.subscription = self.create_subscription(
            ObjectsStamped,
            '/zed/zed_node/obj_det/objects',
            self.listener_callback,
            10,
        )
        # Publisher will send a LandmarkArray message containing all detected landmarks
        self.landmarks_publisher = self.create_publisher(LandmarkArray, '/perception_landmarks', 10)

        # Publisher for MarkerArray visualization
        self.marker_publisher = self.create_publisher(MarkerArray, '/perception_markers', 10)

        self.message_count = 0
        self.dropped_invalid = 0
        self.dropped_tracking = 0

    @staticmethod
    def _classify_label(raw_label):
        """Map ZED object label string to an `asurt_msgs/Landmark` cone type constant."""
        label = (raw_label or '').lower()
        if 'blue' in label:
            return BLUE_CONE
        if 'yellow' in label:
            return YELLOW_CONE
        # Check 'large' before 'orange' so 'large_orange' maps to LARGE_CONE
        if 'large' in label:
            return LARGE_CONE
        if 'orange' in label:
            return ORANGE_CONE
        return CONE_TYPE_UNKNOWN

    def listener_callback(self, msg):
        # Convert each detected object to Landmark format and publish a LandmarkArray
        landmark_array = LandmarkArray()
        landmark_array.header = msg.header

        # Create MarkerArray for visualization
        marker_array = MarkerArray()

        # Delete all previous markers first
        delete_all = Marker()
        delete_all.header = msg.header
        delete_all.id = 255
        delete_all.action = Marker.DELETEALL
        marker_array.markers.append(delete_all)

        for idx, obj in enumerate(msg.objects):
            # Only keep actively tracked OK (1) detections (skip OFF=0, SEARCHING=2, TERMINATED=3 ghosts)
            if getattr(obj, 'tracking_available', False):
                if int(getattr(obj, 'label_id', -1)) == -1 or int(getattr(obj, 'tracking_state', 0)) != 1:
                    self.dropped_tracking += 1
                    continue

            # Read 3D position (geometry_msgs/Point)
            try:
                x = float(obj.position[0])
                y = float(obj.position[1])
                z = float(obj.position[2])
            except (IndexError, TypeError, ValueError):
                self.dropped_invalid += 1
                continue

            # Reject invalid NaN/Inf/(0,0,0) detections before publishing landmarks or markers
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                self.dropped_invalid += 1
                continue
            if x == 0.0 and y == 0.0 and z == 0.0:
                self.dropped_invalid += 1
                continue

            cone_type = self._classify_label(obj.label)

            # Build `asurt_msgs/Landmark` message
            lm = Landmark()
            lm.position.x = x
            lm.position.y = y
            lm.position.z = z
            lm.type = cone_type
            lm.identifier = int(getattr(obj, 'label_id', 0))
            lm.probability = float(getattr(obj, 'confidence', 0.0)) / 100.0
            landmark_array.landmarks.append(lm)

            # Convert to marker and add to marker array
            marker_array.markers.append(
                self._build_marker(msg.header, idx, x, y, z, cone_type)
            )

        self.landmarks_publisher.publish(landmark_array)
        self.marker_publisher.publish(marker_array)

        self.message_count += 1
        self.get_logger().info(
            f'Published LandmarkArray and MarkerArray from message {self.message_count}, '
            f'total landmarks stored: {len(landmark_array.landmarks)}'
            + (f' (dropped invalid: {self.dropped_invalid})' if self.dropped_invalid else '')
            + (f' (dropped searching/non-OK: {self.dropped_tracking})' if self.dropped_tracking else '')
        )

    @staticmethod
    def _build_marker(header, marker_id, x, y, z, cone_type):
        """Convert a detected cone into a visualization_msgs/Marker message."""
        marker = Marker()
        marker.header = header
        marker.id = marker_id
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD

        # Position
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = z

        # Orientation (upright cylinder, no rotation)
        marker.pose.orientation.w = 1.0

        # Scale
        marker.scale.x = 0.4
        marker.scale.y = 0.4
        marker.scale.z = 0.7

        # Color based on cone type
        r, g, b = MARKER_COLORS.get(cone_type, (1.0, 1.0, 1.0))
        marker.color.r = r
        marker.color.g = g
        marker.color.b = b
        marker.color.a = 1.0  # Alpha
        return marker


def main(args=None):
    rclpy.init(args=args)
    node = Zed_to_Landmark()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Node interrupted by user.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
