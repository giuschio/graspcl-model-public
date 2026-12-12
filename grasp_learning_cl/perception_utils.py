"""Minimal RGB-D point-cloud construction used by image inference."""

from copy import deepcopy

import numpy as np
import open3d as o3d


def _project_frame(image_data, max_distance):
    intrinsics = image_data["intrinsics"]
    depth = np.asarray(image_data["depth_img"], dtype=np.float32)
    color = np.asarray(image_data["rgb_img"])
    expected_shape = (intrinsics.height, intrinsics.width)
    if depth.shape != expected_shape or color.shape != (*expected_shape, 3):
        raise ValueError("Image dimensions must match intrinsics")
    ys, xs = np.indices((intrinsics.height, intrinsics.width))
    rays = np.stack(
        ((xs - intrinsics.cx) / intrinsics.fx,
         (ys - intrinsics.cy) / intrinsics.fy,
         np.ones_like(xs)), axis=-1,
    )
    valid = np.isfinite(depth) & (depth > 0)
    if max_distance is not None:
        valid &= depth * np.linalg.norm(rays, axis=-1) <= max_distance

    pointcloud = o3d.geometry.PointCloud()
    pointcloud.points = o3d.utility.Vector3dVector(rays[valid] * depth[valid, None])
    pointcloud.colors = o3d.utility.Vector3dVector(
        np.clip(color[valid], 0, 255).astype(float) / 255.0
    )
    return pointcloud


def _remove_outliers(pointcloud, voxel_size):
    pointcloud = deepcopy(pointcloud)
    if len(pointcloud.points) > 20:
        pointcloud, _ = pointcloud.remove_statistical_outlier(20, 2.0)
    if len(pointcloud.points):
        pointcloud, _ = pointcloud.remove_radius_outlier(12, 3 * voxel_size)
    return pointcloud


def cloud_from_image_data(
    image_data, 
    voxelization_size=0.002,
    lower_bounds=None, 
    upper_bounds=None, 
    max_distance=1.5,
):
    """Build a cleaned, colored camera-frame point cloud from one RGB-D view."""
    pointcloud = _project_frame(image_data, max_distance)
    if lower_bounds is not None and upper_bounds is not None:
        bounds = o3d.geometry.AxisAlignedBoundingBox(lower_bounds, upper_bounds)
        pointcloud = pointcloud.crop(bounds)
    if len(pointcloud.points) < 50:
        return None

    pointcloud = _remove_outliers(pointcloud, voxelization_size)
    if len(pointcloud.points) < 50:
        return None
    pointcloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=3.5 * voxelization_size, max_nn=600
        )
    )
    pointcloud.normalize_normals()
    pointcloud.orient_normals_towards_camera_location(np.zeros(3))
    pointcloud = pointcloud.voxel_down_sample(voxelization_size)
    return pointcloud if len(pointcloud.points) >= 50 else None
