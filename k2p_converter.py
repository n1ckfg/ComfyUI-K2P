import xml.etree.ElementTree as ET
import xml.dom.minidom

import torch

# DWPose index → KinectToPin joint name
# DWPose uses standard OpenPose 18-point ordering
K2P_JOINT_MAP = [
    ("head", 0),           # Nose
    ("neck", 1),           # Neck
    ("torso", None),       # midpoint(RHip=8, LHip=11)
    ("l_shoulder", 5),     # Left Shoulder
    ("l_elbow", 6),        # Left Elbow
    ("l_hand", 7),         # Left Wrist
    ("r_shoulder", 2),     # Right Shoulder
    ("r_elbow", 3),        # Right Elbow
    ("r_hand", 4),         # Right Wrist
    ("l_hip", 11),         # Left Hip
    ("l_knee", 12),        # Left Knee
    ("l_foot", 13),        # Left Ankle
    ("r_hip", 8),          # Right Hip
    ("r_knee", 9),         # Right Knee
    ("r_foot", 10),        # Right Ankle
]

CONFIDENCE_THRESHOLD = 0.3


def _parse_keypoints(pose_keypoints_2d):
    """Parse flat [x1,y1,c1, x2,y2,c2, ...] array into list of (x, y, confidence) tuples."""
    kps = []
    for i in range(0, len(pose_keypoints_2d), 3):
        kps.append((pose_keypoints_2d[i], pose_keypoints_2d[i + 1], pose_keypoints_2d[i + 2]))
    return kps


def _sample_depth(depth_frame, norm_x, norm_y):
    """Sample depth value from a single depth frame at normalized [0,1] coordinates.

    depth_frame: torch.Tensor of shape (H, W, C)
    Returns float depth value.
    """
    h, w = depth_frame.shape[0], depth_frame.shape[1]
    px = min(int(norm_x * w), w - 1)
    py = min(int(norm_y * h), h - 1)
    px = max(px, 0)
    py = max(py, 0)
    return depth_frame[py, px, 0].item()


def convert_to_k2p_xml(pose_keypoints, depth_tensor, fps=24, depth_scale=200.0):
    """Convert DWPose keypoints + depth map to KinectToPin XML string.

    Args:
        pose_keypoints: list of dicts from DWPose (POSE_KEYPOINT type).
            Each dict has "people", "canvas_width", "canvas_height".
        depth_tensor: torch.Tensor of shape (B, H, W, C) — depth maps.
        fps: frames per second for the output.
        depth_scale: scale factor written to the XML header.

    Returns:
        Pretty-printed XML string in KinectToPin format.
    """
    num_frames = len(pose_keypoints)
    num_depth = depth_tensor.shape[0]
    if num_frames != num_depth:
        raise ValueError(
            f"Frame count mismatch: {num_frames} pose frames vs {num_depth} depth frames"
        )

    canvas_h = pose_keypoints[0]["canvas_height"]
    canvas_w = pose_keypoints[0]["canvas_width"]

    root = ET.Element("MotionCapture")
    root.set("height", str(canvas_h))
    root.set("width", str(canvas_w))
    root.set("fps", str(fps))
    root.set("numFrames", str(num_frames))
    root.set("depth", str(depth_scale))
    root.set("dialogueFile", "none")

    for frame_idx in range(num_frames):
        frame_data = pose_keypoints[frame_idx]
        depth_frame = depth_tensor[frame_idx]  # (H, W, C)
        people = frame_data.get("people", [])

        frame_el = ET.SubElement(root, "MocapFrame")
        frame_el.set("index", str(frame_idx))

        for person_idx, person in enumerate(people):
            skeleton_el = ET.SubElement(frame_el, "Skeleton")
            skeleton_el.set("id", str(person_idx))
            joints_el = ET.SubElement(skeleton_el, "Joints")

            raw_kps = person.get("pose_keypoints_2d", [])
            kps = _parse_keypoints(raw_kps)

            for joint_name, dwpose_idx in K2P_JOINT_MAP:
                joint_el = ET.SubElement(joints_el, joint_name)

                if dwpose_idx is not None:
                    # Single keypoint
                    if dwpose_idx < len(kps) and kps[dwpose_idx][2] >= CONFIDENCE_THRESHOLD:
                        px, py, _ = kps[dwpose_idx]
                        norm_x = px / canvas_w if canvas_w > 0 else 0.0
                        norm_y = py / canvas_h if canvas_h > 0 else 0.0
                        z = _sample_depth(depth_frame, norm_x, norm_y) * depth_scale
                        joint_el.set("x", f"{norm_x:.4f}")
                        joint_el.set("z", f"{z:.4f}")
                        joint_el.set("y", f"{norm_y:.4f}")
                    else:
                        joint_el.set("x", "0.0")
                        joint_el.set("z", "0.0")
                        joint_el.set("y", "0.0")
                else:
                    # Torso = midpoint of RHip (8) and LHip (11)
                    r_hip_idx, l_hip_idx = 8, 11
                    r_ok = r_hip_idx < len(kps) and kps[r_hip_idx][2] >= CONFIDENCE_THRESHOLD
                    l_ok = l_hip_idx < len(kps) and kps[l_hip_idx][2] >= CONFIDENCE_THRESHOLD
                    if r_ok and l_ok:
                        mx = (kps[r_hip_idx][0] + kps[l_hip_idx][0]) / 2.0
                        my = (kps[r_hip_idx][1] + kps[l_hip_idx][1]) / 2.0
                        norm_x = mx / canvas_w if canvas_w > 0 else 0.0
                        norm_y = my / canvas_h if canvas_h > 0 else 0.0
                        z = _sample_depth(depth_frame, norm_x, norm_y) * depth_scale
                        joint_el.set("x", f"{norm_x:.4f}")
                        joint_el.set("z", f"{z:.4f}")
                        joint_el.set("y", f"{norm_y:.4f}")
                    else:
                        joint_el.set("x", "0.0")
                        joint_el.set("z", "0.0")
                        joint_el.set("y", "0.0")

    rough_xml = ET.tostring(root, encoding="unicode", xml_declaration=False)
    dom = xml.dom.minidom.parseString(rough_xml)
    pretty = dom.toprettyxml(indent="  ", encoding="ISO-8859-1")
    return pretty.decode("ISO-8859-1")
