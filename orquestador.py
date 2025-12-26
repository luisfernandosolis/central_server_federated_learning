"""
Orquestador para ejecutar el aprendizaje federado completo.
Ejecuta todas las rondas de forma secuencial.
"""
import requests
import time
import asyncio

SERVER_URL = "http://localhost:8000"
NUM_ROUNDS = 10
EPOCHS_PER_ROUND = 5

# Configuración de participantes por ronda
# Puedes cambiar esto para que diferentes clientes participen en cada ronda
PARTICIPANTS = ["client_01", "client_02", "client_03"]  # Puedes usar menos clientes

def check_server():
    """Verifica que el servidor esté disponible"""
    try:
        response = requests.get(f"{SERVER_URL}/", timeout=2)
        return response.status_code == 200
    except:
        return False

def check_clients_registered():
    """Verifica cuántos clientes están registrados"""
    try:
        response = requests.get(f"{SERVER_URL}/clients", timeout=2)
        if response.status_code == 200:
            data = response.json()
            return data["total"], data["clients"]
        return 0, []
    except:
        return 0, []

def wait_for_round_completion(round_number: int, timeout=600):
    """Espera a que una ronda se complete"""
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(f"{SERVER_URL}/round-status/{round_number}", timeout=2)
            if response.status_code == 200:
                status = response.json()
                if status["status"] == "completed":
                    return True
                elif status["status"] == "failed":
                    return False
            time.sleep(2)
        except:
            time.sleep(2)
    return False

def main():
    print("="*60)
    print("Orquestador de Aprendizaje Federado")
    print("="*60)
    
    # Verificar servidor
    if not check_server():
        print("✗ Error: Servidor no disponible")
        return
    
    print("✓ Servidor disponible")
    
    # Verificar clientes registrados
    total, clients = check_clients_registered()
    print(f"\nClientes registrados: {total}")
    for client in clients:
        print(f"  - {client['client_id']}: {client['url']} ({client['num_samples']} muestras)")
    
    if total == 0:
        print("\n⚠ No hay clientes registrados. Asegúrate de que los clientes estén ejecutándose.")
        return
    
    # Validar participantes
    client_ids = [c["client_id"] for c in clients]
    valid_participants = [p for p in PARTICIPANTS if p in client_ids]
    
    if len(valid_participants) == 0:
        print(f"\n✗ Error: Ninguno de los participantes {PARTICIPANTS} está registrado")
        return
    
    print(f"\nParticipantes en esta sesión: {valid_participants}")
    print(f"Rondas a ejecutar: {NUM_ROUNDS}")
    print(f"Épocas por ronda: {EPOCHS_PER_ROUND}")
    print("\n" + "="*60)
    
    # Ejecutar rondas
    for round_num in range(1, NUM_ROUNDS + 1):
        print(f"\n{'='*60}")
        print(f"RONDA {round_num}/{NUM_ROUNDS}")
        print(f"{'='*60}")
        
        try:
            # Iniciar ronda
            response = requests.post(
                f"{SERVER_URL}/start-round",
                json={
                    "round_number": round_num,
                    "participant_ids": valid_participants,
                    "epochs": EPOCHS_PER_ROUND
                },
                timeout=30  # Aumentar a 30 segundos para dar más margen
            )
            
            if response.status_code != 200:
                print(f"✗ Error iniciando ronda: {response.text}")
                break
            
            print(f"✓ Ronda {round_num} iniciada")
            
            # Esperar a que complete
            print("Esperando a que la ronda complete...")
            if wait_for_round_completion(round_num):
                print(f"✓ Ronda {round_num} completada exitosamente")
            else:
                print(f"⚠ Ronda {round_num} no completó en el tiempo esperado")
            
            # Mostrar estado
            status_response = requests.get(f"{SERVER_URL}/round-status/{round_num}", timeout=2)
            if status_response.status_code == 200:
                status = status_response.json()
                print(f"  Estado: {status['status']}")
                print(f"  Parámetros recibidos: {status['parameters_received']}/{status['expected_parameters']}")
            
            # Pausa entre rondas
            if round_num < NUM_ROUNDS:
                time.sleep(2)
        
        except KeyboardInterrupt:
            print("\n\n⚠ Entrenamiento interrumpido por el usuario")
            break
        except Exception as e:
            print(f"\n✗ Error en ronda {round_num}: {e}")
            break
    
    print("\n" + "="*60)
    print("Entrenamiento federado completado!")
    print("="*60)

if __name__ == "__main__":
    main()