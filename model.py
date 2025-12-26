import torch
import torch.nn as nn
import io
import base64

# 1. Definición de la Red (La misma para todos)
class IrisNet(nn.Module):
    def __init__(self):
        super(IrisNet, self).__init__()
        self.fc1 = nn.Linear(4, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 2. Funciones de Serialización (Tensores <-> String Base64)
# Esto es necesario para enviar el modelo por HTTP JSON
def state_dict_to_base64(state_dict):
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')

def base64_to_state_dict(base64_string):
    decoded = base64.b64decode(base64_string)
    buffer = io.BytesIO(decoded)
    return torch.load(buffer)