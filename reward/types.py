"""Data shared by the reward service and its client rl/reward.py.

rl/ may import this module only; it depends on nothing else in reward/.
"""
from typing import Literal, get_args

from pydantic import BaseModel, Field

# Outcome of running the generated code, not the HTTP status of the request.
# ok: ran and measured; execution_error: the script raised or exited before the mesh
# export; timeout: the script or rendering exceeded its limit; invalid_geometry:
# reward/blender/export_mesh.py rejected the geometry.
RunStatus = Literal['ok', 'execution_error', 'timeout', 'invalid_geometry']
ChamferNormalization = Literal['rms_radius', 'max_radius']
# Dataset split of the prompt a response answers.
Split = Literal['train', 'val']
# Metrics the service computes on request; executability is always returned.
MeasuredMetric = Literal['chamfer', 'dinov3', 'uni3d', 'uni3d_image']
MetricName = Literal['executability', 'chamfer', 'dinov3', 'uni3d', 'uni3d_image']
METRIC_NAMES: tuple[MetricName, ...] = get_args(MetricName)


class Dinov3Metrics(BaseModel):
    """Mean cosine similarity of the rendered views with the reference images."""

    view_paired: float
    best_assignment: float


class Metrics(BaseModel):
    """Metric values of one run.

    executability is 1 when run_status is ok and 0 otherwise. The other fields are raw
    values against the target: chamfer distance under each normalization, DINOv3 view
    similarity, and the Uni3D cosine similarity of the generated point cloud with the
    target point cloud (uni3d) and with the first reference image (uni3d_image). They
    are None when the run is not executable or the metric was not requested.
    """

    executability: Literal[0, 1]
    chamfer: dict[ChamferNormalization, float] | None
    dinov3: Dinov3Metrics | None
    uni3d: float | None
    uni3d_image: float | None


class RunRequest(BaseModel):
    """Body of POST /run.

    run_id names the training run; the service keeps the files of each request under
    runs_dir/<run_id>/, so it must be a plain directory name. response is the raw model
    output, kept for inspection; code is the script extracted from it and executed.
    metrics names the metrics to compute when the code runs. split and round choose the
    subdirectory: train/epoch_<round>/ for training, where round is the epoch counted from 0,
    and val/step_<round>/ for validation, where round is the global step it ran at.
    """

    run_id: str = Field(pattern=r'^[A-Za-z0-9_-][A-Za-z0-9._-]*$')
    split: Split
    round: int = Field(ge=0)
    object_id: str
    response: str
    code: str
    metrics: list[MeasuredMetric]


class RunResponse(BaseModel):
    """Answer of POST /run."""

    run_status: RunStatus
    metrics: Metrics
    seconds: dict[str, float]
    log: str
