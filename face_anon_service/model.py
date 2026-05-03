import sys
import time
from pathlib import Path
from typing import Dict, Any

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import face_alignment

from diffusers import AutoencoderKL, DDPMScheduler
from diffusers.utils import load_image
from transformers import CLIPImageProcessor, CLIPVisionModel


class FaceAnonModel:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.pipe = None
        self.face_alignment = None

    def load(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        official_repo = repo_root / "vendor" / "face_anon_simple"

        if not official_repo.exists():
            raise FileNotFoundError(
                f"Missing official repo at {official_repo}. "
                "Run: git clone https://github.com/hanweikung/face_anon_simple.git vendor/face_anon_simple"
            )

        sys.path.insert(0, str(official_repo))

        from src.diffusers.models.referencenet.referencenet_unet_2d_condition import ReferenceNetModel
        from src.diffusers.models.referencenet.unet_2d_condition import UNet2DConditionModel
        from src.diffusers.pipelines.referencenet.pipeline_referencenet import StableDiffusionReferenceNetPipeline

        face_model_id = "hkung/face-anon-simple"
        clip_model_id = "openai/clip-vit-large-patch14"
        sd_model_id = "runwayml/stable-diffusion-v1-5"

        unet = UNet2DConditionModel.from_pretrained(
            face_model_id,
            subfolder="unet",
            use_safetensors=True,
        )

        referencenet = ReferenceNetModel.from_pretrained(
            face_model_id,
            subfolder="referencenet",
            use_safetensors=True,
        )

        conditioning_referencenet = ReferenceNetModel.from_pretrained(
            face_model_id,
            subfolder="conditioning_referencenet",
            use_safetensors=True,
        )

        vae = AutoencoderKL.from_pretrained(
            sd_model_id,
            subfolder="vae",
            use_safetensors=True,
        )

        scheduler = DDPMScheduler.from_pretrained(
            sd_model_id,
            subfolder="scheduler",
        )

        feature_extractor = CLIPImageProcessor.from_pretrained(clip_model_id)
        image_encoder = CLIPVisionModel.from_pretrained(clip_model_id)

        self.pipe = StableDiffusionReferenceNetPipeline(
            unet=unet,
            referencenet=referencenet,
            conditioning_referencenet=conditioning_referencenet,
            vae=vae,
            feature_extractor=feature_extractor,
            image_encoder=image_encoder,
            scheduler=scheduler,
        ).to(self.device)

        self.face_alignment = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D,
            face_detector="sfd",
            device=self.device,
        )

    def anonymize(
        self,
        input_path: Path,
        output_path: Path,
        steps: int = 25,
        degree: float = 1.25,
        seed: int = 1,
    ) -> Dict[str, Any]:
        if self.pipe is None or self.face_alignment is None:
            self.load()

        from utils.anonymize_faces_in_image import anonymize_faces_in_image

        start = time.perf_counter()

        original_image = load_image(str(input_path))
        generator = torch.manual_seed(seed)

        anon_image = anonymize_faces_in_image(
            image=original_image,
            face_alignment=self.face_alignment,
            pipe=self.pipe,
            generator=generator,
            face_image_size=512,
            num_inference_steps=steps,
            guidance_scale=4.0,
            anonymization_degree=degree,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        anon_image.save(output_path)

        elapsed_ms = (time.perf_counter() - start) * 1000

        return {
            "status": "ok",
            "input": str(input_path),
            "output": str(output_path),
            "device": self.device,
            "steps": steps,
            "degree": degree,
            "elapsedMs": round(elapsed_ms, 2),
        }

