"""Gaussian layout transforms missing from older SAM-3D package snapshots."""

import copy

import torch
from pytorch3d.transforms import matrix_to_quaternion, quaternion_multiply


def _safe_copy_gaussian(gaussian):
    try:
        return copy.deepcopy(gaussian)
    except RuntimeError as error:
        if "deepcopy" not in str(error) or "graph leaves" not in str(error):
            raise
        result = copy.copy(gaussian)
        for name, value in gaussian.__dict__.items():
            if torch.is_tensor(value):
                value = value.detach().clone() if value.requires_grad else value.clone()
            else:
                value = copy.deepcopy(value)
            setattr(result, name, value)
        return result


def get_gs_transformed(gaussian, transform, scale_factor, device):
    result = _safe_copy_gaussian(gaussian)
    initial_positions = result.get_xyz
    result.from_xyz(transform.transform_points(initial_positions.unsqueeze(0))[0])
    if scale_factor is not None:
        scale = torch.as_tensor(
            scale_factor, dtype=result._scaling.dtype, device=result._scaling.device
        )
        result._scaling = result._scaling + torch.log(scale.expand_as(result._scaling))
    linear = transform.get_matrix()[0, :3, :3]
    pure_rotation = linear / linear.norm(dim=0).clamp_min(1e-12)[None, :]
    transform_quaternion = matrix_to_quaternion(pure_rotation[None])
    current_rotations = result.get_rotation
    result.from_rotation(
        quaternion_multiply(transform_quaternion.expand_as(current_rotations), current_rotations)
    )
    return result, initial_positions


def flip_coords_pytorch3d_to_opencv(gaussian):
    positions = gaussian.get_xyz.clone()
    positions[:, :2] *= -1
    gaussian.from_xyz(positions)
    current_rotations = gaussian.get_rotation
    coordinate_flip = torch.tensor(
        [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=current_rotations.dtype,
        device=current_rotations.device,
    )
    flip_quaternion = matrix_to_quaternion(coordinate_flip[None])
    gaussian.from_rotation(
        quaternion_multiply(flip_quaternion.expand_as(current_rotations), current_rotations)
    )
    return gaussian
