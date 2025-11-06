from ultralytics import YOLO
import cv2
import winsound
import pyttsx3
import os

# --- Configurações ---
MODEL_PATH = "yolo11x.pt"
SOURCE = 0
TRIGGER_COUNT = 15  # nº de frames seguidos para disparar

# Mapeamento classe -> arquivo de som (.wav)
SOUNDS = {
    "person": "sounds/person_alert.wav",
    "cell phone": "sounds/phone_alert.wav",
    "car": "sounds/car_alert.wav",
}

# --- Inicializa TTS (fallback) ---
tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 150)
tts_engine.setProperty("volume", 1.0)

def speak_text(text: str):
    """Fala texto em voz alta (fallback)."""
    try:
        tts_engine.say(text)
        tts_engine.runAndWait()
    except Exception as e:
        print("Erro no TTS:", e)

def play_sound_for_label(label: str):
    """Toca o som correspondente à classe detectada."""
    fpath = SOUNDS.get(label)
    if fpath and os.path.isfile(fpath):
        try:
            winsound.PlaySound(fpath, winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception as e:
            print(f"Erro tocando {fpath}:", e)
            speak_text(f"Alerta: {label}")
    else:
        speak_text(f"Detectado {label}")

# --- Carrega modelo ---
model = YOLO(MODEL_PATH)

# --- Inicia a predição ---
results = model.predict(source=SOURCE, show=True, stream=True)

# Dicionário de contadores independentes
# Exemplo: {"person": 7, "cell phone": 12}
counts = {}

for result in results:
    boxes = result.boxes
    names = result.names

    if boxes is not None and len(boxes) > 0:
        try:
            cls_ids = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else boxes.cls
        except Exception:
            cls_ids = [int(b.cls[0]) if hasattr(b, "cls") else 0 for b in boxes]

        # Pega todas as classes detectadas neste frame
        detected_labels = [names[int(c)] for c in cls_ids]

        # Atualiza contadores
        for label in detected_labels:
            counts[label] = counts.get(label, 0) + 1

            # Quando atingir 15 frames consecutivos, dispara som
            if counts[label] == TRIGGER_COUNT:
                print(f"🚨 {TRIGGER_COUNT} frames seguidos com '{label}' — disparando alerta!")
                play_sound_for_label(label)
                counts[label] = 0  # reseta só o contador dessa classe

        # Reseta contadores das classes que não apareceram neste frame
        for label in list(counts.keys()):
            if label not in detected_labels:
                counts[label] = 0

        print("Detectados:", detected_labels)

    else:
        # Nenhum objeto detectado no frame → zera todos os contadores
        for label in list(counts.keys()):
            counts[label] = 0

    # Fecha com 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Encerrando por solicitação do usuário.")
        break

cv2.destroyAllWindows()
