import numpy as np

def random_rotation_augmentation(points, bboxes, split='train', rotation_range=(-np.pi/4, np.pi/4),
                                 keep_original=False, flip_prob_y=0.0):
    """
    Randomly rotate and flip point cloud and bounding boxes around the z-axis.
    
    Args:
        points: np.ndarray of shape (N, C), with first 3 columns [x, y, z]
        bboxes: np.ndarray of shape (M, 7) with columns [x, y, z, l, w, h, rotation]
        split: dataset split. One of ['train', 'val', 'test']
        rotation_range: tuple (min_angle, max_angle) for random rotation in radians
        keep_original: if True, return both original and augmented samples; else return only augmented
        flip_prob_y: probability of flipping along y-axis (0.0 to 1.0)
    
    Returns:
        If keep_original=False:
            points_aug: augmented point cloud of shape (N, C)
            bboxes_aug: augmented bounding boxes of shape (M, 7)
        If keep_original=True:
            points_stacked: stacked original and augmented point clouds of shape (k*N, C)
            bboxes_stacked: stacked original and augmented bounding boxes of shape (2*M, 7)
    """
    assert split in ['train', 'val', 'test'], (
        f"Invalid split: {split}. Must be one of ['train', 'val', 'test']"
    )
    assert 0.0 <= flip_prob_y <= 1.0, "flip_prob_y must be between 0.0 and 1.0"

    points_aug = points.copy()
    bboxes_aug = bboxes.copy()
    points_flip = points.copy()
    bboxes_flip = bboxes.copy()
    points_aug_flip = points.copy()
    bboxes_aug_flip = bboxes.copy()

    if split != 'train':
        return points_aug, bboxes_aug
    
    # Sample a random rotation angle
    theta = np.random.uniform(rotation_range[0], rotation_range[1])
    
    # Create 2D rotation matrix for the xy-plane
    rot_matrix = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)]
    ])
    
    # Rotate point cloud xy coordinates (keep z and intensity unchanged)
    points_aug[:, :2] = points_aug[:, :2] @ rot_matrix.T

    # Apply random flips to point cloud
    flip_y = np.random.rand() < flip_prob_y
    
    if flip_y:
        points_flip[:, 1] = -points_flip[:, 1]
        points_aug_flip[:, 1] = -points_aug[:, 1]

    # Rotate and flip bounding boxes for all splits.
    if bboxes_aug.size > 0:
        # Rotate bounding box center xy coordinates (keep z unchanged), add rotation angle to box rotation parameter
        bboxes_aug[:, :2] = bboxes_aug[:, :2] @ rot_matrix.T
        bboxes_aug[:, 6] = bboxes_aug[:, 6] + theta
        
        # Apply flips to augmented and original bounding boxes
        if flip_y:
            bboxes_aug_flip[:, 1] = -bboxes_aug[:, 1]
            bboxes_aug_flip[:, 6] = np.pi - bboxes_aug[:, 6]
            bboxes_flip[:, 1] = -bboxes_flip[:, 1]
            bboxes_flip[:, 6] = np.pi - bboxes_flip[:, 6]
    
    if keep_original:
        if flip_y:
            points_stacked = np.vstack([points, points_aug, points_flip, points_aug_flip])
            bboxes_stacked = np.vstack([bboxes, bboxes_aug, bboxes_flip, bboxes_aug_flip])
        else:
            points_stacked = np.vstack([points, points_aug])
            bboxes_stacked = np.vstack([bboxes, bboxes_aug])
        return points_stacked, bboxes_stacked
    else:
        if flip_y:
            return points_aug_flip, bboxes_aug_flip
        return points_aug, bboxes_aug