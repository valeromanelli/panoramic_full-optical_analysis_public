"""Calibrated 4-camera geometry. Coordinates: (frame, row=y, column=x), 3D in metres.

.camset 'ext' matrices are WORLD->CAMERA, confirmed against rig_config.json.
The legacy stack preprocessing shifts pixels; those shifts are compensated
in at_shapes() so world-to-camera poses stay physically unchanged. GUI transposition
is only for display.
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CalibratedCameraModel:
    name: str
    K: np.ndarray
    extrinsic: np.ndarray
    distortion: np.ndarray
    resolution: tuple[int, int]  # width, height

    @property
    def R(self):
        return self.extrinsic[:3, :3]

    @property
    def t(self):
        return self.extrinsic[:3, 3]

    @property
    def center(self):
        return -self.R.T @ self.t

    def scaled(self, shape_hw: tuple[int, int]):
        """Camera model corresponding to an already-resized native-ROI image.

        OpenCV pixel-centre convention is retained with a half-pixel shift.
        Cropping is NOT supported without explicit full-resolution ROI origin.
        """
        h, w = map(int, shape_hw)
        W, H = self.resolution
        sx, sy = w / W, h / H
        K = self.K.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        K[0, 1] *= sx
        return CalibratedCameraModel(self.name, K, self.extrinsic, self.distortion, (w, h))

    def shifted_pixels(self, dx, dy):
        """Return the model for an image warped by pure pixel translation.

        If cv2.warpAffine shifts data +dx/+dy, its projection must shift by the
        same amount. Extrinsics, focal lengths and distortion stay unchanged.
        """
        K = self.K.copy()
        K[0, 2] += float(dx)
        K[1, 2] += float(dy)
        return CalibratedCameraModel(self.name, K, self.extrinsic,
                                self.distortion, self.resolution)

    def project(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        pc = xyz @ self.R.T + self.t
        z = pc[:, 2]
        if np.any(self.distortion != 0):
            uv, _ = cv2.projectPoints(xyz, cv2.Rodrigues(self.R)[0],
                                      self.t, self.K, self.distortion)
            return uv.reshape(-1, 2), z
        uvw = pc @ self.K.T
        safe_z = np.where(abs(z) < 1e-12, np.nan, z)
        return uvw[:, :2] / safe_z[:, None], z

    def ray(self, pixel_xy):
        uv = np.asarray(pixel_xy, dtype=float).reshape(1, 1, 2)
        und = cv2.undistortPoints(uv, self.K, self.distortion)[0, 0]
        direction = self.R.T @ np.array([und[0], und[1], 1.0])
        return self.center, direction / np.linalg.norm(direction)


class MultiCameraCalibration:
    def __init__(self, cameras, camset_path=None, rig_config_path=None):
        self.cameras = tuple(cameras)
        self.camset_path = str(camset_path) if camset_path else None
        self.rig_config_path = str(rig_config_path) if rig_config_path else None
        self.processing_translations = None
        self.processing_shapes_hw = None
        self.mask_refinement_report = None
        if [c.name for c in cameras] != ['CAM1', 'CAM2', 'CAM3', 'CAM4']:
            raise ValueError('Camera labels must be CAM1..CAM4 in this order')

    @classmethod
    def load(cls, camset_path, rig_config_path=None):
        with open(camset_path, encoding='utf-8') as f:
            data = json.load(f)
        if 'cams' not in data:
            raise ValueError('Invalid camset: missing cams')
        cameras = []
        for name in ('CAM1', 'CAM2', 'CAM3', 'CAM4'):
            d = data['cams'][name]
            K = np.asarray(d['int'], dtype=np.float64)
            E = np.asarray(d['ext'], dtype=np.float64)
            dist = np.asarray(d.get('dst', [0]*5), dtype=np.float64)
            res = tuple(map(int, d['res']))
            if K.shape != (3, 3) or E.shape != (4, 4) or np.linalg.det(E[:3, :3]) < 0.99:
                raise ValueError(f'Invalid matrix for {name}')
            if not np.allclose(E[3], [0, 0, 0, 1], atol=1e-9):
                raise ValueError(f'Invalid homogeneous transform for {name}')
            if not np.allclose(E[:3,:3].T @ E[:3,:3], np.eye(3), atol=1e-4):
                raise ValueError(f'Non-orthogonal rotation for {name}')
            if len(res) != 2 or min(res) <= 0:
                raise ValueError(f'Invalid sensor resolution for {name}')
            cameras.append(CalibratedCameraModel(name, K, E, dist, res))
        rig = cls(cameras, camset_path, rig_config_path)
        if rig_config_path:
            rig.validate_relative_poses(rig_config_path)
        return rig

    def validate_relative_poses(self, rig_path, atol_translation=1e-5, atol_rotation=1e-4):
        data = json.loads(Path(rig_path).read_text(encoding='utf-8'))
        if isinstance(data, list):
            data = data[0]
        poses = {Path(item['image_prefix']).parts[0]: item for item in data['cameras']}
        E_ref_inv = np.linalg.inv(self.cameras[0].extrinsic)
        for camera in self.cameras[1:]:
            entry = poses[camera.name]
            quat = entry['cam_from_rig_rotation']  # WXYZ
            R = Rotation.from_quat([quat[1],quat[2],quat[3],quat[0]]).as_matrix()
            T = camera.extrinsic @ E_ref_inv
            if not np.allclose(T[:3, :3], R, atol=atol_rotation):
                raise ValueError(f'Rig quaternion inconsistent for {camera.name}')
            if not np.allclose(T[:3, 3], entry['cam_from_rig_translation'], atol=atol_translation):
                raise ValueError(f'Rig translation inconsistent for {camera.name}')
        self.rig_config_path = str(rig_path)

    def validate_acquisition(self, stacks):
        """The source images MUST correspond to the calibrated native ROI.
        Binning is allowed later; unrecorded cropping is not.
        """
        if len(stacks) != 4:
            raise ValueError('Expected four TIFF stacks')
        for cam, stack in zip(self.cameras, stacks):
            if stack.ndim != 3:
                raise ValueError(f'{cam.name}: expected (frames,height,width)')
            if stack.shape[1:] != (cam.resolution[1], cam.resolution[0]):
                raise ValueError(f'{cam.name}: acquired {stack.shape[1:]} but calibrated '
                                 f'{cam.resolution[1]}x{cam.resolution[0]}. '
                                 'Do not resize/crop silently: provide matching ROI calibration.')

    def clear_processing_translations(self):
        """Drop previous experiment's legacy image registration."""
        self.processing_translations = None
        self.processing_shapes_hw = None
        self.mask_refinement_report = None

    def set_processing_translations(self, translations, shapes_hw):
        """Record the exact legacy translations applied by translate_stack.

        Input translations are (dx,dy) in the *binned* stack pixel space.
        This does not change original calibration or camera extrinsics.
        """
        xy = np.asarray(translations, dtype=np.float64)
        if xy.shape != (4, 2) or not np.all(np.isfinite(xy)):
            raise ValueError('Expected finite translations: 4 x (dx,dy)')
        if len(shapes_hw) != 4:
            raise ValueError('Expected four image shapes for registration')
        shapes = [tuple(int(v) for v in hw) for hw in shapes_hw]
        if any(len(hw) != 2 or min(hw) <= 0 for hw in shapes):
            raise ValueError('Invalid image dimensions for registration')
        self.processing_translations = xy.copy()
        self.processing_shapes_hw = tuple(shapes)

    def at_shapes(self, shapes_hw):
        if len(shapes_hw) != 4:
            raise ValueError('Expected four shapes')
        active = [cam.scaled(shape) for cam, shape in zip(self.cameras, shapes_hw)]
        if self.processing_translations is not None:
            # In the calibrated workflow these shapes equal the binned frames.
            # Scale saved translations if a derived image is resized later.
            result = []
            for cam, shape, reference, trans in zip(active, shapes_hw,
                    self.processing_shapes_hw, self.processing_translations):
                sy = int(shape[0]) / reference[0]
                sx = int(shape[1]) / reference[1]
                result.append(cam.shifted_pixels(trans[0] * sx, trans[1] * sy))
            return result
        return active

    def to_metadata(self):
        return {'geometry_mode': 'calibrated', 'units': 'metre',
                'camset': self.camset_path, 'rig_config': self.rig_config_path,
                'native_image_order': '(time,row,column)',
                'projection': 'WORLD_to_CAM extrinsics',
                'image_orientation': 'legacy stack translations; no pixel mirror in output',
                'processing_translation_xy_pixels': (
                    self.processing_translations.tolist()
                    if self.processing_translations is not None else None),
                'processing_reference_shapes_hw': (
                    [list(x) for x in self.processing_shapes_hw]
                    if self.processing_shapes_hw is not None else None),
                'segmentation': ('legacy paired create_masks + align_masks_apex; ' 
                                 'calibrated multi-view ray consistency for final masks'),
                'mask_refinement': self.mask_refinement_report,
                'spike_removal': 'original after translate_stack, before mask'}

# Legacy class names retained for compatibility with existing callers.
CalibratedRig = MultiCameraCalibration
CalibratedCamera = CalibratedCameraModel
