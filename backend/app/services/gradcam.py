from __future__ import annotations

import base64
from io import BytesIO
from typing import Tuple

import cv2  # type: ignore[import-not-found]
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from app.models.visual_model import VisualCNN, get_eval_transform


def generate_gradcam_base64(
    model: VisualCNN,
    face_image: Image.Image,
    device: torch.device = torch.device("cpu"),
    alpha: float = 0.45,
) -> str:
    """Compute a Grad-CAM heatmap overlay for a face image and return a base64 PNG data URI."""
    model.eval()
    target_layer = model.get_gradcam_target_layer()

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inp, out):
        activations.append(out.detach())

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    try:
        pil_rgb = face_image.convert("RGB").resize((224, 224))
        input_tensor = get_eval_transform()(pil_rgb).unsqueeze(0).to(device)
        input_tensor.requires_grad_(True)

        logits = model(input_tensor)
        fake_score = logits[0, 1]  # Class 1 = FAKE
        model.zero_grad()
        fake_score.backward()

        acts = activations[0]       # [1, C, H, W]
        grads = gradients[0]        # [1, C, H, W]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros((224, 224), dtype=np.float32)

        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        orig_np = np.asarray(pil_rgb, dtype=np.uint8)

        overlay = np.uint8((1.0 - alpha) * orig_np + alpha * heatmap_rgb)
        buf = BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64_str}"
    finally:
        fh.remove()
        bh.remove()
