import numpy as np

def random_rotation_augmentation(points, bboxes, labels=None, split='train',
                                 rotation_range=(-np.pi/4, np.pi/4),
                                 keep_original=False, flip_prob_y=0.0):
    """
    Randomly rotate and flip point cloud and bounding boxes around the z-axis.
    
    Args:
        points: np.ndarray of shape (N, 4) with columns [x, y, z, intensity]
        bboxes: np.ndarray of shape (M, 7) with columns [x, y, z, l, w, h, rotation]
        labels: optional np.ndarray of shape (M,), class labels for bboxes
        split: dataset split. One of ['train', 'val', 'test']
        rotation_range: tuple (min_angle, max_angle) for random rotation in radians
        keep_original: if True, return both original and augmented samples; else return only augmented
        flip_prob_y: probability of flipping along y-axis (0.0 to 1.0)
    
    Returns:
        If keep_original=False:
            points_aug: augmented point cloud of shape (N, 4)
            bboxes_aug: augmented bounding boxes of shape (M, 7)
            labels_aug: (optional) labels matching bboxes_aug
        If keep_original=True:
            points_stacked: stacked original and augmented point clouds of shape (2*N, 4)
            bboxes_stacked: stacked original and augmented bounding boxes of shape (2*M, 7)
            labels_stacked: (optional) labels repeated to match bboxes_stacked
        If split='val' or 'test':
            no augmentation is applied and original points and bboxes are returned.
    """
    assert split in ['train', 'val', 'test'], (
        f"Invalid split: {split}. Must be one of ['train', 'val', 'test']"
    )
    assert 0.0 <= flip_prob_y <= 1.0, "flip_prob_y must be between 0.0 and 1.0"

    points_aug = points.copy()
    bboxes_aug = bboxes.copy()
    points_flip = points.copy()
    bboxes_flip = bboxes.copy()

    if labels is not None:
        labels_aug = np.array(labels, copy=True)
        if bboxes.shape[0] == 0:
            # Accept either empty labels or a legacy dummy label and normalize to empty.
            assert labels_aug.shape[0] in (0, 1), (
                f"labels length ({labels_aug.shape[0]}) must be 0 or 1 when there are no boxes"
            )
            labels_aug = labels_aug[:0]
        else:
            assert labels_aug.shape[0] == bboxes.shape[0], (
                f"labels length ({labels_aug.shape[0]}) must match number of boxes ({bboxes.shape[0]})"
            )
    else:
        labels_aug = None

    if split != 'train':
        if labels_aug is not None:
            return points_aug, bboxes_aug, labels_aug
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

    points_aug_flip = points_aug.copy()
    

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
        
        bboxes_aug_flip = bboxes_aug.copy()
        # Apply flips to augmented and original bounding boxes
        if flip_y:
            bboxes_aug_flip[:, 1] = -bboxes_aug[:, 1]
            bboxes_aug_flip[:, 6] = np.pi - bboxes_aug[:, 6]
            bboxes_flip[:, 1] = -bboxes_flip[:, 1]
            bboxes_flip[:, 6] = np.pi - bboxes_flip[:, 6]
    
    # If keep_original is True, stack original and augmented samples together; otherwise return only augmented samples.
    if keep_original:
        if flip_y:
            points_stacked = np.vstack([points, points_aug, points_flip, points_aug_flip])
            bboxes_stacked = np.vstack([bboxes, bboxes_aug, bboxes_flip, bboxes_aug_flip])
            if labels_aug is not None:
                labels_stacked = np.concatenate([labels_aug, labels_aug, labels_aug, labels_aug])
        else:
            points_stacked = np.vstack([points, points_aug])
            bboxes_stacked = np.vstack([bboxes, bboxes_aug])
            if labels_aug is not None:
                labels_stacked = np.concatenate([labels_aug, labels_aug])

        if labels_aug is not None:
            return points_stacked, bboxes_stacked, labels_stacked
        return points_stacked, bboxes_stacked
    else:
        if flip_y:
            if labels_aug is not None:
                return points_aug_flip, bboxes_aug_flip, labels_aug
            return points_aug_flip, bboxes_aug_flip
        if labels_aug is not None:
            return points_aug, bboxes_aug, labels_aug
        return points_aug, bboxes_aug