import torch
import segmentation_models_pytorch as smp
import numpy as np
from typing import Tuple

def load_model(weights_path: str, device: torch.device = None) -> Tuple[torch.nn.Module, torch.device]:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Загрузка модели на {device}")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=1,
        classes=1,
        activation=None,
    )
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint.get('state_dict', checkpoint)

    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k[6:] if k.startswith('model.') else k
        new_state_dict[new_key] = v

    model.load_state_dict(new_state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, device

def predict_mask(model: torch.nn.Module, tile: np.ndarray, device: torch.device,
                 threshold: float = 0.5) -> np.ndarray:
    tensor = torch.from_numpy(tile.astype(np.float32) / 255.0)
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        prob = torch.sigmoid(logits)
        mask = (prob > threshold).float().squeeze().cpu().numpy()
    return mask