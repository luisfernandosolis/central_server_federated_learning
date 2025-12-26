from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Dict, Optional, Set
import torch
import torch.nn as nn
import io
import base64
from collections import defaultdict
import logging
import requests
import asyncio
import time
from model import IrisNet, state_dict_to_base64, base64_to_state_dict
import httpx

# Configuración
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Federated Learning Central Server")

# Configuración del servidor
MAX_CLIENTS = 4
EPOCHS_PER_ROUND = 5
NUM_ROUNDS = 5

# Estado del servidor
registered_clients: Dict[str, dict] = {}  # {client_id: {url, status, num_samples}}
current_round = 0
round_participants: Dict[int, Set[str]] = defaultdict(set)  # {round: set of client_ids}
client_parameters: Dict[int, Dict[str, dict]] = defaultdict(dict)  # {round: {client_id: {state_dict, num_samples}}}
aggregated_model: Optional[dict] = None
round_config: Dict[int, dict] = {}  # {round: {participants, epochs, status}}

# Inicializar modelo global
def initialize_global_model():
    """Inicializa el modelo global"""
    model = IrisNet()
    return model.state_dict()

# Inicializar modelo al arrancar
aggregated_model = initialize_global_model()

# Modelos de datos
class ClientRegistration(BaseModel):
    client_id: str
    client_url: str
    num_samples: int

class ClientParameters(BaseModel):
    client_id: str
    parameters: str  # Base64 encoded state_dict
    round_number: int
    num_samples: Optional[int] = 1

class StartRoundRequest(BaseModel):
    round_number: int
    participant_ids: List[str]  # IDs de clientes que participarán
    epochs: Optional[int] = None

class UpdateGlobalParamsRequest(BaseModel):
    parameters: str  # Base64 encoded
    round_number: int

# Funciones de serialización
def base64_to_state_dict(base64_string: str) -> dict:
    """Convierte string base64 a state_dict de PyTorch"""
    try:
        decoded = base64.b64decode(base64_string)
        buffer = io.BytesIO(decoded)
        return torch.load(buffer, map_location='cpu')
    except Exception as e:
        logger.error(f"Error decodificando parámetros: {e}")
        raise HTTPException(status_code=400, detail=f"Error decodificando parámetros: {str(e)}")

def state_dict_to_base64(state_dict: dict) -> str:
    """Convierte state_dict de PyTorch a string base64"""
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')

def federated_averaging(client_params: Dict[str, dict], client_samples: Dict[str, int]) -> dict:
    """
    Realiza Federated Averaging (FedAvg) de los parámetros de los clientes.
    """
    if not client_params:
        raise ValueError("No hay parámetros para agregar")
    
    # Calcular pesos basados en número de muestras
    total_samples = sum(client_samples.values())
    weights = {client_id: samples / total_samples 
               for client_id, samples in client_samples.items()}
    
    # Inicializar el modelo agregado con los parámetros del primer cliente
    aggregated = {}
    first_client = list(client_params.keys())[0]
    
    for key in client_params[first_client].keys():
        aggregated[key] = client_params[first_client][key].clone() * weights[first_client]
    
    # Agregar los parámetros de los demás clientes
    for client_id, state_dict in client_params.items():
        if client_id == first_client:
            continue
        
        for key in state_dict.keys():
            if key in aggregated:
                aggregated[key] += state_dict[key] * weights[client_id]
            else:
                logger.warning(f"Clave {key} no encontrada en modelo agregado")
    
    return aggregated

# Endpoints del servidor
@app.get("/")
async def root():
    """Endpoint raíz"""
    return {
        "message": "Servidor Central de Aprendizaje Federado",
        "status": "activo",
        "max_clients": MAX_CLIENTS,
        "registered_clients": len(registered_clients),
        "current_round": current_round
    }

@app.post("/register-client")
async def register_client(client: ClientRegistration):
    """
    Registra un cliente en el servidor.
    Paso 1: Los clientes se conectan y registran.
    """
    if len(registered_clients) >= MAX_CLIENTS:
        raise HTTPException(
            status_code=400, 
            detail=f"Máximo de clientes ({MAX_CLIENTS}) alcanzado"
        )
    
    if client.client_id in registered_clients:
        raise HTTPException(
            status_code=400,
            detail=f"Cliente {client.client_id} ya está registrado"
        )
    
    registered_clients[client.client_id] = {
        "url": client.client_url,
        "status": "registered",
        "num_samples": client.num_samples
    }
    
    logger.info(f"Cliente {client.client_id} registrado en {client.client_url}")
    logger.info(f"Total de clientes registrados: {len(registered_clients)}/{MAX_CLIENTS}")
    
    return {
        "message": f"Cliente {client.client_id} registrado exitosamente",
        "client_id": client.client_id,
        "total_clients": len(registered_clients)
    }

@app.get("/clients")
async def get_clients():
    """Obtiene la lista de clientes registrados"""
    return {
        "total": len(registered_clients),
        "max_clients": MAX_CLIENTS,
        "clients": [
            {
                "client_id": client_id,
                "url": info["url"],
                "status": info["status"],
                "num_samples": info["num_samples"]
            }
            for client_id, info in registered_clients.items()
        ]
    }

@app.post("/start-round")
async def start_round(request: StartRoundRequest, background_tasks: BackgroundTasks):
    """
    Inicia una ronda de entrenamiento federado.
    Paso 2: Envía parámetros globales a todos los clientes participantes.
    Paso 3: Inicia el entrenamiento en los clientes.
    """
    global current_round
    
    # Validar que todos los clientes participantes estén registrados
    missing_clients = set(request.participant_ids) - set(registered_clients.keys())
    if missing_clients:
        raise HTTPException(
            status_code=400,
            detail=f"Clientes no registrados: {list(missing_clients)}"
        )
    
    if len(request.participant_ids) == 0:
        raise HTTPException(
            status_code=400,
            detail="Debe haber al menos un cliente participante"
        )
    
    # Actualizar ronda actual
    current_round = request.round_number
    epochs = request.epochs if request.epochs else EPOCHS_PER_ROUND
    
    # Configurar ronda
    round_participants[current_round] = set(request.participant_ids)
    round_config[current_round] = {
        "participants": request.participant_ids,
        "epochs": epochs,
        "status": "starting",
        "parameters_received": 0,
        "expected_parameters": len(request.participant_ids)
    }
    
    # Limpiar parámetros de la ronda anterior
    if current_round > 1:
        old_round = current_round - 1
        if old_round in client_parameters:
            del client_parameters[old_round]
    
    logger.info(f"Iniciando ronda {current_round} con {len(request.participant_ids)} clientes")
    
    # Ejecutar en background: enviar parámetros globales e iniciar entrenamiento
    background_tasks.add_task(
        execute_round,
        current_round,
        request.participant_ids,
        epochs
    )
    
    return {
        "message": f"Ronda {current_round} iniciada",
        "round_number": current_round,
        "participants": request.participant_ids,
        "epochs": epochs
    }

async def execute_round(round_number: int, participant_ids: List[str], epochs: int):
    """
    Ejecuta una ronda completa:
    1. Envía parámetros globales a todos los participantes
    2. Inicia entrenamiento en todos los participantes
    3. Espera a recibir todos los parámetros
    4. Realiza agregación
    """
    global aggregated_model
    
    round_config[round_number]["status"] = "sending_global_params"
    
    # Paso 2: Enviar parámetros globales a todos los participantes
    logger.info(f"Enviando parámetros globales a {len(participant_ids)} clientes...")
    global_params_base64 = state_dict_to_base64(aggregated_model)
    
    async with httpx.AsyncClient(timeout=10.0) as client:
        for client_id in participant_ids:
            client_url = registered_clients[client_id]["url"]
            try:
                response = await client.post(
                    f"{client_url}/update-parameters",
                    json={
                        "parameters": global_params_base64,
                        "round_number": round_number
                    }
                )
                if response.status_code == 200:
                    logger.info(f"✓ Parámetros globales enviados a {client_id}")
                else:
                    logger.error(f"✗ Error enviando parámetros a {client_id}: {response.text}")
            except Exception as e:
                logger.error(f"✗ Error comunicándose con {client_id}: {e}")
        
        # Paso 3: Iniciar entrenamiento en todos los participantes
        logger.info(f"Iniciando entrenamiento en {len(participant_ids)} clientes...")
        round_config[round_number]["status"] = "training"
        
        for client_id in participant_ids:
            client_url = registered_clients[client_id]["url"]
            try:
                response = await client.post(
                    f"{client_url}/train",
                    json={
                        "round_number": round_number,
                        "epochs": epochs
                    }
                )
                if response.status_code == 200:
                    logger.info(f"✓ Entrenamiento iniciado en {client_id}")
                else:
                    logger.error(f"✗ Error iniciando entrenamiento en {client_id}: {response.text}")
            except Exception as e:
                logger.error(f"✗ Error comunicándose con {client_id}: {e}")
    
    # Paso 4: Esperar a recibir parámetros de todos los participantes
    logger.info(f"Esperando parámetros de {len(participant_ids)} clientes...")
    round_config[round_number]["status"] = "waiting_parameters"
    
    max_wait_time = 600  # 10 minutos máximo
    start_time = time.time()
    check_interval = 2  # Verificar cada 2 segundos
    
    while time.time() - start_time < max_wait_time:
        received = len(client_parameters.get(round_number, {}))
        expected = len(participant_ids)
        
        if received >= expected:
            logger.info(f"✓ Todos los parámetros recibidos ({received}/{expected})")
            break
        
        await asyncio.sleep(check_interval)
        logger.info(f"Esperando... ({received}/{expected} parámetros recibidos)")
    
    # Verificar si recibimos todos los parámetros
    received = len(client_parameters.get(round_number, {}))
    expected = len(participant_ids)
    
    if received < expected:
        logger.warning(f"⚠ Solo se recibieron {received}/{expected} parámetros. Continuando con agregación...")
    
    # Paso 5: Realizar agregación (FedAvg)
    if received > 0:
        logger.info("Realizando agregación FedAvg...")
        round_config[round_number]["status"] = "aggregating"
        
        client_state_dicts = {
            client_id: data['state_dict']
            for client_id, data in client_parameters[round_number].items()
        }
        client_samples = {
            client_id: data['num_samples']
            for client_id, data in client_parameters[round_number].items()
        }
        
        aggregated_model = federated_averaging(client_state_dicts, client_samples)
        
        logger.info(f"✓ Agregación completada para ronda {round_number}")
        round_config[round_number]["status"] = "completed"
    else:
        logger.error("No se recibieron parámetros para agregar")
        round_config[round_number]["status"] = "failed"

@app.post("/upload-parameters")
async def upload_parameters(params: ClientParameters):
    """
    Recibe parámetros de un cliente después de entrenar.
    Paso 4: Los clientes envían sus parámetros entrenados.
    """
    global aggregated_model
    
    # Validar que el cliente está participando en esta ronda
    if params.round_number not in round_participants:
        raise HTTPException(
            status_code=400,
            detail=f"Ronda {params.round_number} no existe o no está activa"
        )
    
    if params.client_id not in round_participants[params.round_number]:
        raise HTTPException(
            status_code=400,
            detail=f"Cliente {params.client_id} no está participando en la ronda {params.round_number}"
        )
    
    # Decodificar parámetros
    try:
        state_dict = base64_to_state_dict(params.parameters)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error decodificando parámetros: {str(e)}")
    
    # Almacenar parámetros del cliente
    client_parameters[params.round_number][params.client_id] = {
        'state_dict': state_dict,
        'num_samples': params.num_samples
    }
    
    received = len(client_parameters[params.round_number])
    expected = len(round_participants[params.round_number])
    
    logger.info(f"Parámetros recibidos de {params.client_id} para ronda {params.round_number}")
    logger.info(f"Progreso: {received}/{expected} clientes")
    
    return {
        "message": "Parámetros recibidos exitosamente",
        "round_number": params.round_number,
        "received": received,
        "expected": expected
    }

@app.get("/round-status/{round_number}")
async def get_round_status(round_number: int):
    """Obtiene el estado de una ronda"""
    if round_number not in round_config:
        raise HTTPException(status_code=404, detail=f"Ronda {round_number} no existe")
    
    config = round_config[round_number]
    received = len(client_parameters.get(round_number, {}))
    
    return {
        "round_number": round_number,
        "status": config["status"],
        "participants": config["participants"],
        "epochs": config["epochs"],
        "parameters_received": received,
        "expected_parameters": config["expected_parameters"]
    }

@app.get("/global-parameters")
async def get_global_parameters():
    """Obtiene los parámetros globales actuales"""
    if aggregated_model is None:
        raise HTTPException(
            status_code=404,
            detail="No hay parámetros globales disponibles"
        )
    
    return {
        "parameters": state_dict_to_base64(aggregated_model),
        "round_number": current_round
    }

@app.post("/reset")
async def reset_server():
    """Resetea el servidor"""
    global registered_clients, current_round, round_participants
    global client_parameters, aggregated_model, round_config
    
    registered_clients.clear()
    current_round = 0
    round_participants.clear()
    client_parameters.clear()
    round_config.clear()
    aggregated_model = initialize_global_model()
    
    logger.info("Servidor reseteado")
    return {"message": "Servidor reseteado exitosamente"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)