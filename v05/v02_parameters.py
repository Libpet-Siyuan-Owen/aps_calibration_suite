"""Processing defaults shared by batch calibration and report replay."""
PARAMS = dict(
    plane_threshold=.02, plane_min_inliers=20, plane_max_planes=3,
    plane_max_iterations=100, plane_min_angle=80., plane_min_span=0., plane_max_span=2.,
    analysis_voxel=.02, filter_radius=.06, filter_min_neighbors=5,
)

from dataclasses import dataclass
import numpy as np
from .lidar_cube_core import AccumulationRequest

@dataclass
class ViewerSettings:
    request: AccumulationRequest
    plane_threshold: float
    plane_min_inliers: int
    plane_max_planes: int
    plane_max_iterations: int
    plane_min_angle: float
    plane_min_span: float
    plane_max_span: float
    analysis_voxel: float
    filter_radius: float
    filter_min_neighbors: int

    def validate(self):
        self.request.validate()
        validate_params({k:getattr(self,k) for k in PARAMS})

def validate_params(params):
    for key, label in (('analysis_voxel','体素'),('filter_radius','滤波半径'),('filter_min_neighbors','邻域最少点数')):
        if not (np.isfinite(params[key]) and params[key] > 0):
            raise ValueError(f'{label}必须大于零。')
    if not all(np.isfinite(v) for v in params.values()) or not (params['plane_threshold']>0 and params['plane_min_inliers']>=3 and params['plane_max_planes']==3 and params['plane_max_iterations']>0 and 0<params['plane_min_angle']<90 and 0<=params['plane_min_span']<params['plane_max_span']):
        raise ValueError('请检查拟合参数；三面体需要 3 个面，最小跨度应小于最大跨度。')
