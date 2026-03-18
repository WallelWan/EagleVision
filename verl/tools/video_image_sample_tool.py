import json
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import numpy as np
from PIL import Image

from .base_tool import BaseTool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def compute_bev_similarity(
    query_pos: np.ndarray,
    query_angle_deg: float,
    frame_positions: np.ndarray,
    frame_angles_deg: np.ndarray,
    sigma_p: float = 1.0,
    beta: float = 2.0,
) -> np.ndarray:
    pos_diff = frame_positions - query_pos.reshape(1, 2)
    dist_sq = np.sum(pos_diff ** 2, axis=1)

    angle_diff = query_angle_deg - frame_angles_deg
    angle_diff = (angle_diff + 180.0) % 360.0 - 180.0

    similarities = np.exp(
        -0.5 * (dist_sq / (sigma_p ** 2) + (beta * angle_diff) ** 2)
    )

    return similarities


class VideoImageSampleTool(BaseTool):

    DEFAULT_RESIZE = (320, 240)

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict: dict[str, dict] = {}

        self.sigma_p = config.get("sigma_p", 1.0)
        self.beta = config.get("beta", 2.0)
        self.tau_s = config.get("tau_s", 0.0)
        self.alpha_s = config.get("alpha_s", 0.1)

        self.resize_width = config.get("resize_width", self.DEFAULT_RESIZE[0])
        self.resize_height = config.get("resize_height", self.DEFAULT_RESIZE[1])
        logger.info(
            f"Initialized VideoImageSampleTool: sigma_p={self.sigma_p}, "
            f"beta={self.beta}, tau_s={self.tau_s}"
        )

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())

        create_kwargs = kwargs.get("create_kwargs", {})
        if create_kwargs:
            kwargs.update(create_kwargs)

        extra_info = kwargs.get("extra_info")
        if extra_info is None:
            raise ValueError("Missing required 'extra_info' parameter in kwargs")

        required_fields = ["base_data_path", "scene_name", "meta_json_path", "image_dir_path"]
        for field in required_fields:
            if field not in extra_info:
                raise ValueError(f"Missing required field '{field}' in extra_info")

        meta_json_path = os.path.join(
            extra_info["base_data_path"], extra_info["scene_name"], extra_info["meta_json_path"]
        )
        image_dir_path = os.path.join(
            extra_info["base_data_path"], extra_info["scene_name"], extra_info["image_dir_path"]
        )

        if not os.path.exists(meta_json_path):
            raise FileNotFoundError(f"BEV metadata not found: {meta_json_path}")
        if not os.path.exists(image_dir_path):
            raise FileNotFoundError(f"Image directory not found: {image_dir_path}")

        with open(meta_json_path, "r") as f:
            meta_json = json.load(f)

        frame_positions = []
        frame_angles_deg = []
        frame_ids = []
        frame_names = []
        for meta_data in meta_json:
            pos = meta_data["bev_cam_pos"]
            direction = meta_data["bev_cam_dir"]
            angle_rad = np.arctan2(direction[1], direction[0])
            angle_deg = np.rad2deg(angle_rad)
            frame_positions.append(pos)
            frame_angles_deg.append(angle_deg)
            frame_ids.append(int(meta_data["file"][:-4]))
            frame_names.append(meta_data["file"])

        self._instance_dict[instance_id] = {
            "extra_info": extra_info,
            "image_dir_path": image_dir_path,
            "frame_positions": np.array(frame_positions),
            "frame_angles_deg": np.array(frame_angles_deg),
            "frame_ids": frame_ids,
            "frame_names": frame_names,
        }

        return instance_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        camera = parameters.get("camera")
        if camera is None or len(camera) != 3:
            return (
                ToolResponse(text="Error: 'camera' parameter must be a list of 3 numbers [x, y, r]."),
                0.0,
                {"success": False},
            )

        if instance_id not in self._instance_dict:
            return (
                ToolResponse(text=f"Error: instance {instance_id} not found."),
                0.0,
                {"success": False},
            )

        instance_data = self._instance_dict[instance_id]

        try:
            query_pos = np.array([camera[0], camera[1]])
            query_angle_deg = float(camera[2])

            similarities = compute_bev_similarity(
                query_pos=query_pos,
                query_angle_deg=query_angle_deg,
                frame_positions=instance_data["frame_positions"],
                frame_angles_deg=instance_data["frame_angles_deg"],
                sigma_p=self.sigma_p,
                beta=self.beta,
            )

            best_idx = int(np.argmax(similarities))
            best_score = float(similarities[best_idx])

            if best_score < self.tau_s:
                return (
                    ToolResponse(
                        text=(
                            f"Error: No frame sufficiently matches the queried pose "
                            f"(x={camera[0]}, y={camera[1]}, r={camera[2]}). "
                            f"Best similarity score {best_score:.4f} is below threshold {self.tau_s}. "
                            f"Please try different camera parameters."
                        )
                    ),
                    -self.alpha_s,
                    {"success": False, "best_score": best_score, "below_threshold": True},
                )

            frame_name = instance_data["frame_names"][best_idx]
            frame_id = instance_data["frame_ids"][best_idx]
            image_path = os.path.join(instance_data["image_dir_path"], frame_name)

            if not os.path.exists(image_path):
                return (
                    ToolResponse(text=f"Error: Frame image not found at {image_path}"),
                    0.0,
                    {"success": False},
                )

            image = Image.open(image_path)
            image = image.resize((self.resize_width, self.resize_height))

            scene_name = instance_data["extra_info"]["scene_name"]
            response_text = (
                f"Sampled video frame based on camera parameters "
                f"(x={camera[0]}, y={camera[1]}, r={camera[2]}). "
                f"Similarity score: {best_score:.4f}, "
                f"frame ID: {frame_id}, scene: {scene_name}."
            )

            logger.info(
                f"[VideoImageSampleTool] query=({camera[0]}, {camera[1]}, {camera[2]}), "
                f"score={best_score:.4f}, frame={frame_id}, scene={scene_name}"
            )

            return (
                ToolResponse(image=[image], text=response_text),
                0.0,
                {"success": True, "frame_id": frame_id, "similarity": best_score},
            )

        except Exception as e:
            logger.error(f"Error in VideoImageSampleTool.execute: {e}")
            return (
                ToolResponse(text=f"Error: {str(e)}"),
                0.0,
                {"success": False, "error": str(e)},
            )

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)
