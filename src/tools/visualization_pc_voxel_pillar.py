import os
import tempfile
import pickle
from datetime import datetime
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np 
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import OrderedDict

from vod.evaluation import Evaluation
#from vod.configuration import KittiLocations
from vod.frame import FrameDataLoader, FrameTransformMatrix, homogeneous_transformation
from src.dataset.new_kitti_locations import NewKittiLocations
from src.dataset import ViewOfDelft, collate_vod_batch

import lightning as L
import torch.distributed as dist

from src.ops import Voxelization
from src.model.voxel_encoders import PillarFeatureNet
from src.model.middle_encoders import PointPillarsScatter


class VisualizationPillar(L.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        voxel_size = self.cfg.get('voxel_size', [0.16, 0.16, 4.0])
        point_cloud_range = self.cfg.get('point_cloud_range', [0.0, -40.0, -3.0, 70.4, 40.0, 1.0])
        max_num_points = self.cfg.get('max_num_points', self.cfg.get('max_num_points_per_voxel', 32))
        max_voxels = self.cfg.get('max_num_voxels', 20000)

        self.voxelization = Voxelization(
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
            max_num_points=max_num_points,
            max_voxels=max_voxels,
        )
        self.voxel_layer = self.voxelization

        self.pillar_feature_net = PillarFeatureNet(
            in_channels=self.cfg.get('num_input_features', 8),
            feat_channels=self.cfg.get('pillar_feature_net_filters', (64,)),
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
        )

        self.point_pillars_scatter = PointPillarsScatter(
            in_channels=self.cfg.get('pillar_feature_net_filters', [64])[-1],
            output_shape=self.cfg.get('point_pillars_scatter_output_shape', [496, 432])
        )

    def voxelize(self, points):
        voxel_dict = dict()
        voxels, coors, num_points = [], [], []
        voxel_doppler = []
        for i, res in enumerate(points):
            voxel_out = self.voxel_layer(res.cuda())
            if isinstance(voxel_out, tuple) and len(voxel_out) == 4:
                res_voxels, res_coors, res_num_points, res_voxel_doppler = voxel_out
                voxel_doppler.append(res_voxel_doppler)
            else:
                res_voxels, res_coors, res_num_points = voxel_out
            res_coors = F.pad(res_coors, (1, 0), mode='constant', value=i)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)

        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors = torch.cat(coors, dim=0)

        voxel_dict['voxels'] = voxels
        voxel_dict['num_points'] = num_points
        voxel_dict['coors'] = coors
        if len(voxel_doppler) > 0:
            voxel_dict['voxel_doppler'] = torch.cat(voxel_doppler, dim=0)

        return voxel_dict

    def load_single_dataset_sample(self, split='train', sweep=None, sample_idx=0):
        """
        Load one sample from ViewOfDelft using the project DataLoader pipeline.

        Returns:
            dict: A collated batch with one element (keys: pts, gt_labels_3d,
                  gt_bboxes_3d, metas).
        """
        data_root = self.cfg.get('data_root', 'data/view_of_delft')
        sweep_value = self.cfg.get('sweep', 5) if sweep is None else sweep

        # Instantiate locations explicitly to ensure sweep/path setup is valid.
        _ = NewKittiLocations(root_dir=data_root, sweep=sweep_value)

        dataset = ViewOfDelft(data_root=data_root, split=split, sweep=sweep_value)
        if len(dataset) == 0:
            raise RuntimeError(f"No samples found for split='{split}' in {data_root}.")

        if sample_idx < 0 or sample_idx >= len(dataset):
            raise IndexError(
                f"sample_idx={sample_idx} is out of range for split='{split}' "
                f"with dataset length={len(dataset)}."
            )

        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_vod_batch,
        )

        for idx, batch in enumerate(loader):
            if idx == sample_idx:
                return batch

        raise RuntimeError(
            f"Could not load sample_idx={sample_idx} from split='{split}'."
        )

    def load_single_raw_sample(self, split='train', sweep=None, sample_idx=0):
        """Load one non-augmented sample directly from FrameDataLoader."""
        data_root = self.cfg.get('data_root', 'data/view_of_delft')
        sweep_value = self.cfg.get('sweep', 5) if sweep is None else sweep

        split_file = os.path.join(data_root, 'lidar', 'ImageSets', f'{split}.txt')
        with open(split_file, 'r', encoding='utf-8') as f:
            frame_ids = [line.strip() for line in f.readlines()]

        if len(frame_ids) == 0:
            raise RuntimeError(f"No frame ids found in {split_file}.")

        if sample_idx < 0 or sample_idx >= len(frame_ids):
            raise IndexError(
                f"sample_idx={sample_idx} is out of range for split='{split}' "
                f"with dataset length={len(frame_ids)}."
            )

        frame_id = frame_ids[sample_idx]
        vod_kitti_locations = NewKittiLocations(root_dir=data_root, sweep=sweep_value)
        vod_frame_data = FrameDataLoader(kitti_locations=vod_kitti_locations, frame_number=frame_id)
        local_transforms = FrameTransformMatrix(vod_frame_data)

        radar_data = vod_frame_data.radar_data.copy()
        if radar_data.shape[0] > 0:
            radar_homo = np.ones((radar_data.shape[0], 4), dtype=np.float32)
            radar_homo[:, :3] = radar_data[:, :3]
            radar_lidar = homogeneous_transformation(radar_homo, local_transforms.t_lidar_radar)
            radar_data[:, :3] = radar_lidar[:, :3]

        gt_bboxes_3d_list = []
        if split != 'test':
            for raw_label in vod_frame_data.raw_labels:
                label = raw_label.split(' ')
                if label[0] not in ViewOfDelft.CLASSES:
                    continue

                bbox3d_loc_camera = np.array(label[11:14], dtype=np.float32)
                trans_homo_cam = np.ones((1, 4), dtype=np.float32)
                trans_homo_cam[:, :3] = bbox3d_loc_camera
                bbox3d_loc_lidar = homogeneous_transformation(trans_homo_cam, local_transforms.t_lidar_camera)

                bbox3d_locs = np.array(bbox3d_loc_lidar[0, :3], dtype=np.float32)
                bbox3d_dims = np.array(label[8:11], dtype=np.float32)[[2, 1, 0]]
                bbox3d_rot = np.array([label[14]], dtype=np.float32)
                gt_bboxes_3d_list.append(np.concatenate([bbox3d_locs, bbox3d_dims, bbox3d_rot], axis=0))

        if gt_bboxes_3d_list:
            gt_bboxes_3d = np.stack(gt_bboxes_3d_list, axis=0)
        else:
            gt_bboxes_3d = np.zeros((0, 7), dtype=np.float32)

        return dict(
            pts=[torch.tensor(radar_data, dtype=torch.float32)],
            gt_bboxes_3d=[gt_bboxes_3d],
            metas=[dict(num_frame=frame_id)],
        )

    def save_bev_pointcloud_image(
        self,
        output_path=None,
        split='train',
        sweep=None,
        sample_idx=0,
        max_points=8000,
        draw_boxes=True,
        use_augmented_sample=False,
    ):
        """Render a single dataset sample as a BEV scatter plot and save it to disk."""
        if use_augmented_sample:
            batch = self.load_single_dataset_sample(split=split, sweep=sweep, sample_idx=sample_idx)
        else:
            batch = self.load_single_raw_sample(split=split, sweep=sweep, sample_idx=sample_idx)

        points = batch['pts'][0].detach().cpu().numpy()
        points_xy = points[:, :2]
        points_z = points[:, 2]

        if points_xy.shape[0] > max_points:
            choice = np.random.choice(points_xy.shape[0], size=max_points, replace=False)
            points_xy = points_xy[choice]
            points_z = points_z[choice]

        bboxes = None
        if draw_boxes and len(batch['gt_bboxes_3d']) > 0:
            bbox_container = batch['gt_bboxes_3d'][0]
            if hasattr(bbox_container, 'tensor'):
                bboxes = bbox_container.tensor.detach().cpu().numpy()
            else:
                bboxes = np.asarray(bbox_container)
            if bboxes.size > 0:
                valid = np.any(np.abs(bboxes[:, 3:6]) > 1e-6, axis=1)
                bboxes = bboxes[valid]

        output_path = output_path or os.path.join(
            self.cfg.get('output_dir', 'outputs'),
            f'bev_sample_{split}_{sample_idx}.png',
        )
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        fig, ax = plt.subplots(figsize=(10, 10))
        sc = ax.scatter(
            points_xy[:, 0],
            points_xy[:, 1],
            c=points_z,
            s=1.0,
            cmap='viridis',
            alpha=0.7,
            linewidths=0.0,
        )
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label='z (m)')

        if bboxes is not None and bboxes.shape[0] > 0:
            for box in bboxes:
                x, y, _, length, width, _, yaw = box
                corners = np.array(
                    [[length / 2, width / 2], [length / 2, -width / 2], [-length / 2, -width / 2], [-length / 2, width / 2]],
                    dtype=np.float32,
                )
                rot = np.array(
                    [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]],
                    dtype=np.float32,
                )
                corners = corners @ rot.T
                corners[:, 0] += x
                corners[:, 1] += y
                loop = np.vstack([corners, corners[0:1]])
                ax.plot(loop[:, 0], loop[:, 1], c='crimson', linewidth=1.0)

        ax.set_title(f'BEV point cloud | split={split} | sample={sample_idx}')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_xlim(0, 30)
        ax.set_ylim(-10, 10)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)

        return output_path