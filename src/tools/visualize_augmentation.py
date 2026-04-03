import argparse
import os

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
    parser = argparse.ArgumentParser(description="Visualize radar augmentation (points + boxes).")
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

    if len(boxes) == 0:
        bboxes = np.zeros((0, 7), dtype=np.float32)
    else:
        bboxes = np.stack(boxes, axis=0).astype(np.float32)

    return points, bboxes


def get_box_corners_bev(box):
    x, y, _, l, w, _, yaw = box
    corners = np.array([
        [l / 2, w / 2],
        [l / 2, -w / 2],
        [-l / 2, -w / 2],
        [-l / 2, w / 2],
    ], dtype=np.float32)
    rot = np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw), np.cos(yaw)],
    ], dtype=np.float32)
    corners = corners @ rot.T
    corners[:, 0] += x
    corners[:, 1] += y
    return corners


def plot_bev(ax, points, bboxes, title, max_points):
    ax.set_facecolor("black")

    if points.shape[0] > max_points:
        sample_idx = np.random.choice(points.shape[0], size=max_points, replace=False)
        vis_points = points[sample_idx]
    else:
        vis_points = points

    ax.scatter(vis_points[:, 0], vis_points[:, 1], s=0.6, c="#00BFFF", alpha=0.7)

    for box in bboxes:
        corners = get_box_corners_bev(box)
        loop = np.vstack([corners, corners[0:1]])
        ax.plot(loop[:, 0], loop[:, 1], c="#7CFC00", linewidth=1.2)
        center = np.array([box[0], box[1]], dtype=np.float32)
        heading = center + np.array([np.cos(box[6]), np.sin(box[6])], dtype=np.float32) * (box[3] * 0.5)
        ax.plot([center[0], heading[0]], [center[1], heading[1]], c="#FFA500", linewidth=1.2)

    ax.set_title(title, color="white")
    ax.set_xlabel("x (m)", color="white")
    ax.set_ylabel("y (m)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="white", alpha=0.15)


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

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    fig.patch.set_facecolor("black")
    plot_bev(axes[0], points, bboxes, f"Original | frame {frame_id}", args.max_points)
    plot_bev(axes[1], points_aug, bboxes_aug, f"Augmented | split={args.split}", args.max_points)
    fig.suptitle(
        f"Rotation range=({args.rotation_min:.2f}, {args.rotation_max:.2f}), "
        f"flip_prob_y={args.flip_prob_y}, seed={args.seed}, bbox_frame={args.bbox_frame}",
        fontsize=10,
        color="white",
    )
    fig.savefig(args.output, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"Saved augmentation visualization to: {args.output}")


if __name__ == "__main__":
    main()
