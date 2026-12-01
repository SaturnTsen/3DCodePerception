"""Measure one executable run against its target: the raw values of the requested metrics."""
from pathlib import Path

import numpy as np
from PIL import Image

from reward.config import RewardServiceConfig
from reward.encoders.dinov3 import Dinov3Encoder
from reward.encoders.uni3d import Uni3DEncoder
from reward.metrics.chamfer import NORMALIZATIONS, chamfer_distance
from reward.metrics.view_similarity import view_similarity
from reward.types import Dinov3Metrics, MeasuredMetric, Metrics
from reward.utils import sample_surface


def measure(
    dinov3: Dinov3Encoder, uni3d: Uni3DEncoder, config: RewardServiceConfig,
    mesh_file: Path, render_files: list[Path], feats: Path, requested: list[MeasuredMetric],
) -> Metrics:
    """Compare the exported mesh and rendered views of a run with the target feats.

    feats is the file written by reward/target_feats.py with the same encoders,
    sampling settings, and views. Only the requested metrics are computed; the
    others are None. The mesh has passed the checks of blender/export_mesh.py.
    """
    metrics = Metrics(executability=1, chamfer=None, dinov3=None, uni3d=None, uni3d_image=None)
    with np.load(mesh_file, allow_pickle=False) as mesh, np.load(feats, allow_pickle=False) as target:
        vertices, faces = mesh['vertices'], mesh['faces']
        if 'chamfer' in requested:
            points = sample_surface(vertices, faces, config.chamfer.samples, config.chamfer.seed)
            metrics.chamfer = {
                name: chamfer_distance(points, target['chamfer_points'], name) for name in NORMALIZATIONS}
        if 'dinov3' in requested:
            images: list[Image.Image] = [Image.open(path) for path in render_files]
            for image in images:
                image.load()
            metrics.dinov3 = Dinov3Metrics(**view_similarity(dinov3.encode(images), target['dinov3']))
        if 'uni3d' in requested or 'uni3d_image' in requested:
            embedding = uni3d.encode_points(
                sample_surface(vertices, faces, config.uni3d.points, config.uni3d.seed))
            if 'uni3d' in requested:
                metrics.uni3d = float(embedding @ target['uni3d'])
            if 'uni3d_image' in requested:
                metrics.uni3d_image = float(embedding @ target['clip_image'])
    return metrics
