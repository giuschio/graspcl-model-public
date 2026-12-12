"""Run grasp inference on aligned images of a single-view scene.

The depth image uses uint16 millimetres, and nonzero segmentation pixels select
where grasps may be sampled. Keep the support table in the images so the CL
module can use the complete scene for collision checking.
"""

import argparse
import numpy as np
import open3d as o3d

from pathlib import Path
from types import SimpleNamespace

from grasp_learning_cl.cl_module_probabilistic import ContinualLearningModule
from grasp_learning_cl.perception_utils import cloud_from_image_data
from grasp_learning_cl.visualization import visualize_scene_pcd

def load_image(path):
    image = o3d.io.read_image(str(path))
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError(f"Failed to load image: {path}")
    return array


def main():
    parser = argparse.ArgumentParser(description="Run CL inference from aligned PNG images.")
    parser.add_argument("image_folder", type=Path)
    parser.add_argument("--cl_module_path", default="data/corl_adapted_model_rw/bootstrapped")
    parser.add_argument("--grasp_score_threshold", type=float, default=0.0)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    rgb = load_image(args.image_folder / "rgb.png")  # uint8 RGB or RGBA
    depth_encoded = load_image(args.image_folder / "depth.png")  # uint16 millimetres
    segmentation = load_image(args.image_folder / "segmentation.png")  # nonzero = selected
    camera_matrix = np.loadtxt(args.image_folder / "intrinsics.txt")  # 3x3 pinhole matrix
    if segmentation.ndim == 3:
        segmentation = segmentation[..., 0]
    assert rgb.ndim == 3 and rgb.shape[2] in (3, 4), "rgb.png must be RGB or RGBA"
    assert rgb.shape[:2] == depth_encoded.shape == segmentation.shape, "input images must have the same resolution"

    rgb = rgb[..., :3]
    depth = depth_encoded.astype(np.float32) / 1000.0  # uint16 millimetres to metres
    segmentation = segmentation != 0
    height, width = depth.shape
    intrinsics = SimpleNamespace(
        width=width, 
        height=height,
        fx=camera_matrix[0, 0], 
        fy=camera_matrix[1, 1],
        cx=camera_matrix[0, 2], 
        cy=camera_matrix[1, 2],
    )
    image_data = {
        "depth_img": depth, 
        "rgb_img": rgb,
        "intrinsics": intrinsics,
    }
    pointcloud = cloud_from_image_data(image_data, max_distance=1.5)
    if pointcloud is None:
        raise RuntimeError("Fewer than 50 valid points survived point-cloud processing")
    points = np.asarray(pointcloud.points)
    pixels_x = np.rint(intrinsics.fx * points[:, 0] / points[:, 2] + intrinsics.cx).astype(int)
    pixels_y = np.rint(intrinsics.fy * points[:, 1] / points[:, 2] + intrinsics.cy).astype(int)
    pixels_x = np.clip(pixels_x, 0, width - 1)
    pixels_y = np.clip(pixels_y, 0, height - 1)
    segmentation_mask = segmentation[pixels_y, pixels_x]

    cl_module = ContinualLearningModule.load_inplace(args.cl_module_path, device="cuda")
    grasps = cl_module.predict(
        pointcloud_w_table=pointcloud,
        object_type="unknown",
        grasp_score_threshold=args.grasp_score_threshold,
        segmentation_mask=segmentation_mask,
    )
    print(f"predicted_grasps={len(grasps)}")
    if grasps:
        print(f"best_score={grasps[0].get('score')}")
    if args.visualize:
        visualize_scene_pcd(pointcloud, grasps[:100], color_key="score")


if __name__ == "__main__":
    main()
