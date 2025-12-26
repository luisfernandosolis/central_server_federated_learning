"""
Utilidades compartidas para el servidor
"""
import torch
import io
import base64

def base64_to_state_dict(base64_string: str) -> dict:
    """Convierte string base64 a state_dict de PyTorch"""
    decoded = base64.b64decode(base64_string)
    buffer = io.BytesIO(decoded)
    return torch.load(buffer, map_location='cpu')

def state_dict_to_base64(state_dict: dict) -> str:
    """Convierte state_dict de PyTorch a string base64"""
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')