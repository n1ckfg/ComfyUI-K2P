import os

import folder_paths

from .k2p_converter import convert_to_k2p_xml


class KeypointsToPinNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "pose_keypoints": ("POSE_KEYPOINT",),
                "depth_images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "K2P"}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "depth_scale": ("FLOAT", {"default": 200.0, "min": 0.1, "max": 10000.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "export_k2p"
    OUTPUT_NODE = True
    CATEGORY = "K2P"

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""

    def export_k2p(self, pose_keypoints, depth_images, filename_prefix, fps, depth_scale):
        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, filename_prefix = \
            folder_paths.get_save_image_path(
                filename_prefix,
                self.output_dir,
                pose_keypoints[0]["canvas_width"],
                pose_keypoints[0]["canvas_height"],
            )

        xml_str = convert_to_k2p_xml(pose_keypoints, depth_images, fps, depth_scale)

        file = f"{filename}_{counter:05}.xml"
        filepath = os.path.join(full_output_folder, file)
        with open(filepath, "w", encoding="ISO-8859-1") as f:
            f.write(xml_str)

        return {}


NODE_CLASS_MAPPINGS = {
    "KeypointsToPinNode": KeypointsToPinNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KeypointsToPinNode": "Keypoints to Pin (K2P)",
}
