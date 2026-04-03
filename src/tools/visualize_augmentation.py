import argparse
import importlib
import os
from typing import Callable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.dataset.new_kitti_locations import NewKittiLocations
from src.model.utils.radar_augmentation import random_rotation_augmentation
from vod.frame import FrameDataLoader, FrameTransformMatrix, homogeneous_transformation


CLASSES = ["Car", "Pedestrian", "Cyclist"]
LABEL_MAPPING = {
    "class": 0,
    "bbox3d_dimensions": slice(8, 11),
    "bbox3d_location": slice(11, 14),
    "bbox3d_rotation": 14,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize radar augmentation (points, voxels, pillars).")
    parser.add_argument("--data-root", type=str, default="data/view_of_delft", help="Dataset root path.")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--sweep", type=int, default=5, choices=[1, 3, 5])
    parser.add_argument("--index", type=int, default=0, help="Index in split txt file.")
    parser.add_argument("--frame-id", type=str, default="", help="Optional frame id override.")
    parser.add_argument("--rotation-min", type=float, default=-np.pi / 4)
    parser.add_argument("--rotation-max", type=float, default=np.pi / 4)
    parser.add_argument("--flip-prob-y", type=float, default=0.1)
    parser.add_argument(
        "--bbox-frame",
        type=str,
        default="radar",
        choices=["radar", "lidar"],
        help="Coordinate frame used for GT boxes before plotting.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic augmentation.")
    parser.add_argument("--max-points", type=int, default=8000, help="Optional subsample for plotting speed.")
    parser.add_argument("--max-cells", type=int, default=20000, help="Max voxel/pillar cells to plot.")
    parser.add_argument(
        "--view",
        type=str,
        default="all",
        choices=["points", "voxels", "pillars", "all"],
        help="Representation to visualize.",
    )

    # Built-in reference voxelization settings (used if --voxelizer-fn is not provided).
    parser.add_argument("--voxel-size", type=float, nargs=3, default=[0.16, 0.16, 4.0], help="Voxel size (x y z).")
    parser.add_argument(
        "--point-cloud-range",
        type=float,
        nargs=6,
        default=[0.0, -40.0, -3.0, 70.4, 40.0, 1.0],
        help="Point cloud range [x_min y_min z_min x_max y_max z_max].",
    )

    # Optional hook to your exact model voxelizer, format: module.submodule:function_name
    # Expected callable signature: fn(points: np.ndarray, args: argparse.Namespace) -> dict
    # dict should contain at least:
    #   - 'voxel_coords': (N,3) or (N,4) int array; if (N,4), first dim is batch idx
    #   - optional 'voxel_num_points': (N,) int
    # coord order interpreted by --coord-order
    parser.add_argument("--voxelizer-fn", type=str, default="", help="Optional model voxelizer entrypoint.")
    parser.add_argument(
        "--coord-order",
        type=str,
        default="xyz",
        choices=["xyz", "zyx"],
        help="Order of voxel_coords if using --voxelizer-fn.",
    )

    parser.add_argument("--output", type=str, default="outputs/augmentation_viz.png", help="Output image path.")
    return parser.parse_args()


def load_frame_ids(data_root, split):
    split_file = os.path.join(data_root, "lidar", "ImageSets", f"{split}.txt")
    with open(split_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines()]


def load_points_and_boxes(data_root, sweep, frame_id, split, bbox_frame):
    vod_kitti_locations = NewKittiLocations(root_dir=data_root, sweep=sweep)
    vod_frame_data = FrameDataLoader(kitti_locations=vod_kitti_locations, frame_number=frame_id)
    local_transforms = FrameTransformMatrix(vod_frame_data)

    points = vod_frame_data.radar_data.copy()
    if bbox_frame == "lidar":
        points_homo = np.ones((points.shape[0], 4), dtype=np.float32)
        points_homo[:, :3] = points[:, :3]
        points_lidar = homogeneous_transformation(points_homo, local_transforms.t_lidar_radar)
        points[:, :3] = points_lidar[:, :3]

    boxes = []
    if split != "test":
        raw_labels = vod_frame_data.raw_labels
        for raw_label in raw_labels:
            label = raw_label.split(" ")
            if label[LABEL_MAPPING["class"]] not in CLASSES:
                continue

            bbox3d_loc_camera = np.array(label[LABEL_MAPPING["bbox3d_location"]], dtype=np.float32)
            trans_homo_cam = np.ones((1, 4), dtype=np.float32)
            trans_homo_cam[:, :3] = bbox3d_loc_camera
            if bbox_frame == "radar":
                bbox3d_loc_sensor = homogeneous_transformation(trans_homo_cam, local_transforms.t_radar_camera)
            else:
                bbox3d_loc_sensor = homogeneous_transformation(trans_homo_cam, local_transforms.t_lidar_camera)

            bbox3d_locs = np.array(bbox3d_loc_sensor[0, :3], dtype=np.float32)
            bbox3d_dims = np.array(label[LABEL_MAPPING["bbox3d_dimensions"]], dtype=np.float32)[[2, 1, 0]]
            bbox3d_rot = np.array([label[LABEL_MAPPING["bbox3d_rotation"]]], dtype=np.float32)
            boxes.append(np.concatenate([bbox3d_locs, bbox3d_dims, bbox3d_rot], axis=0))

    bboxes = np.zeros((0, 7), dtype=np.float32) if len(boxes) == 0 else np.stack(boxes, axis=0).astype(np.float32)
    return points, bboxes


def get_box_corners_bev(box):
    x, y, _, l, w, _, yaw = box
    corners = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]], dtype=np.float32)
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]], dtype=np.float32)
    corners = corners @ rot.T
    corners[:, 0] += x
    corners[:, 1] += y
    return corners


def draw_boxes(ax, bboxes):
    for box in bboxes:
        corners = get_box_corners_bev(box)
        loop = np.vstack([corners, corners[0:1]])
        ax.plot(loop[:, 0], loop[:, 1], c="crimson", linewidth=1.0)
        center = np.array([box[0], box[1]], dtype=np.float32)
        heading = center + np.array([np.cos(box[6]), np.sin(box[6])], dtype=np.float32) * (box[3] * 0.5)
        ax.plot([center[0], heading[0]], [center[1], heading[1]], c="darkorange", linewidth=1.0)


def plot_points_bev(ax, points, bboxes, title, max_points):
    vis_points = points
    if points.shape[0] > max_points:
        idx = np.random.choice(points.shape[0], size=max_points, replace=False)
        vis_points = points[idx]
    ax.scatter(vis_points[:, 0], vis_points[:, 1], s=0.6, c="steelblue", alpha=0.6)
    draw_boxes(ax, bboxes)
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)


def plot_cells_bev(ax, centers_xy, counts, bboxes, title, max_cells):
    if centers_xy.shape[0] == 0:
        ax.set_title(f"{title} (empty)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)
        return

    vis_centers = centers_xy
    vis_counts = counts
    if centers_xy.shape[0] > max_cells:
        idx = np.random.choice(centers_xy.shape[0], size=max_cells, replace=False)
        vis_centers = centers_xy[idx]
        vis_counts = counts[idx]

    sc = ax.scatter(
        vis_centers[:, 0],
        vis_centers[:, 1],
        c=np.log1p(vis_counts),
        s=9,
        marker="s",
        cmap="viridis",
        alpha=0.8,
        linewidths=0.0,
    )
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label="log(1 + #points)")
    draw_boxes(ax, bboxes)
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)


def load_callable(spec: str) -> Optional[Callable]:
    if not spec:
        return None
    module_name, fn_name = spec.split(":")
    mod = importlib.import_module(module_name)
    return getattr(mod, fn_name)


def voxelize_reference(points: np.ndarray, voxel_size: np.ndarray, pc_range: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xyz = points[:, :3]
    mins = pc_range[:3]
    maxs = pc_range[3:]

    mask = np.all((xyz >= mins) & (xyz < maxs), axis=1)
    xyz = xyz[mask]
    if xyz.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.int32), np.zeros((0,), dtype=np.int32)

    coords = np.floor((xyz - mins) / voxel_size).astype(np.int32)  # (N, 3) in xyz index order
    unique_coords, inverse = np.unique(coords, axis=0, return_inverse=True)
    counts = np.bincount(inverse).astype(np.int32)
    return unique_coords, counts


def voxel_centers_from_coords(coords: np.ndarray, voxel_size: np.ndarray, pc_range: np.ndarray, coord_order: str):
    mins = pc_range[:3]
    if coords.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)

    c = coords
    if c.shape[1] == 4:
        c = c[:, 1:]  # drop batch index

    if coord_order == "zyx":
        c = c[:, [2, 1, 0]]

    centers = (c.astype(np.float32) + 0.5) * voxel_size.reshape(1, 3) + mins.reshape(1, 3)
    return centers


def get_voxels_and_pillars(points: np.ndarray, args):
    voxel_size = np.array(args.voxel_size, dtype=np.float32)
    pc_range = np.array(args.point_cloud_range, dtype=np.float32)

    custom_fn = load_callable(args.voxelizer_fn)
    if custom_fn is None:
        voxel_coords, voxel_counts = voxelize_reference(points, voxel_size, pc_range)
        voxel_centers = voxel_centers_from_coords(voxel_coords, voxel_size, pc_range, coord_order="xyz")
    else:
        out = custom_fn(points, args)
        voxel_coords = np.asarray(out["voxel_coords"], dtype=np.int32)
        voxel_counts = np.asarray(out.get("voxel_num_points", np.ones((voxel_coords.shape[0],), dtype=np.int32)))
        voxel_centers = voxel_centers_from_coords(voxel_coords, voxel_size, pc_range, coord_order=args.coord_order)

    # Pillars = collapse voxels along z => unique XY cells
    if voxel_centers.shape[0] == 0:
        pillar_centers_xy = np.zeros((0, 2), dtype=np.float32)
        pillar_counts = np.zeros((0,), dtype=np.int32)
    else:
        xy = voxel_centers[:, :2]
        # Quantize back to XY indices to merge exact same pillar cells
        mins_xy = pc_range[:2]
        vs_xy = voxel_size[:2]
        xy_idx = np.floor((xy - mins_xy) / vs_xy).astype(np.int32)
        uniq_xy, inv_xy = np.unique(xy_idx, axis=0, return_inverse=True)
        pillar_counts = np.bincount(inv_xy, weights=voxel_counts).astype(np.int32)
        pillar_centers_xy = (uniq_xy.astype(np.float32) + 0.5) * vs_xy.reshape(1, 2) + mins_xy.reshape(1, 2)

    return voxel_centers[:, :2], voxel_counts, pillar_centers_xy, pillar_counts


def main():
    args = parse_args()

    frame_ids = load_frame_ids(args.data_root, args.split)
    if args.frame_id:
        frame_id = args.frame_id
    else:
        if args.index < 0 or args.index >= len(frame_ids):
            raise IndexError(f"index {args.index} is out of range for split '{args.split}' with {len(frame_ids)} samples")
        frame_id = frame_ids[args.index]

    points, bboxes = load_points_and_boxes(args.data_root, args.sweep, frame_id, args.split, args.bbox_frame)

    np.random.seed(args.seed)
    points_aug, bboxes_aug = random_rotation_augmentation(
        points,
        bboxes,
        split=args.split,
        rotation_range=(args.rotation_min, args.rotation_max),
        keep_original=False,
        flip_prob_y=args.flip_prob_y,
    )

    vox_xy, vox_counts, pil_xy, pil_counts = get_voxels_and_pillars(points, args)
    vox_xy_aug, vox_counts_aug, pil_xy_aug, pil_counts_aug = get_voxels_and_pillars(points_aug, args)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    reps = ["points", "voxels", "pillars"] if args.view == "all" else [args.view]
    fig, axes = plt.subplots(len(reps), 2, figsize=(14, 5 * len(reps)), constrained_layout=True)
    if len(reps) == 1:
        axes = np.array([axes])

    for r, rep in enumerate(reps):
        if rep == "points":
            plot_points_bev(axes[r, 0], points, bboxes, f"Original points | frame {frame_id}", args.max_points)
            plot_points_bev(axes[r, 1], points_aug, bboxes_aug, "Augmented points", args.max_points)
        elif rep == "voxels":
            plot_cells_bev(axes[r, 0], vox_xy, vox_counts, bboxes, "Original voxels (BEV)", args.max_cells)
            plot_cells_bev(axes[r, 1], vox_xy_aug, vox_counts_aug, bboxes_aug, "Augmented voxels (BEV)", args.max_cells)
        elif rep == "pillars":
            plot_cells_bev(axes[r, 0], pil_xy, pil_counts, bboxes, "Original pillars (BEV)", args.max_cells)
            plot_cells_bev(axes[r, 1], pil_xy_aug, pil_counts_aug, bboxes_aug, "Augmented pillars (BEV)", args.max_cells)

    fig.suptitle(
        f"Rotation=({args.rotation_min:.2f},{args.rotation_max:.2f}), flip_prob_y={args.flip_prob_y}, "
        f"seed={args.seed}, bbox_frame={args.bbox_frame}, view={args.view}",
        fontsize=10,
    )
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"Saved augmentation visualization to: {args.output}")


if __name__ == "__main__":
    main()
