import torch
import soundfile as sf
import os
import requests
from qwen_tts import Qwen3TTSModel

def download_file(url, filename):
    if os.path.exists(filename):
        return filename
    print(f"Descargando audio de referencia desde {url}...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with open(filename, 'wb') as f:
            f.write(response.content)
        return filename
    except Exception as e:
        print(f"Error al descargar: {e}")
        return None

def main():
    # Verificar si CUDA (GPU) está disponible
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Usando dispositivo: {device}")

    if device == "cuda":
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            print("GPU detectada pero no se pudo obtener el nombre.")
    else:
        print("Advertencia: Ejecutando en CPU. La generación será lenta.")

    # Cargar Modelo Base para Clonación (Zero-Shot)
    # Este modelo permite clonar una voz a partir de un clip corto (3-10 seg).
    model_name = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    print(f"Cargando {model_name}...")

    # Intentar usar flash-attention si hay GPU y está instalado
    attn_impl = None
    if device == "cuda":
        try:
            import flash_attn
            attn_impl = "flash_attention_2"
        except ImportError:
            print("Nota: flash-attn no está instalado. Usando implementación por defecto.")

    try:
        # Cargar el modelo Base
        base_model = Qwen3TTSModel.from_pretrained(
            model_name,
            device_map="auto",
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation=attn_impl,
        )

        print("¡Modelo de Clonación de Voz Cargado!")

        # --- Clonación de Voz (Zero-Shot) ---

        # 1. Definir audio de referencia y su texto descriptivo
        # Puedes reemplazar esto con tu propio archivo local
        ref_audio_path = "sample_ref.wav"
        ref_audio_text = "Hola, esta es una prueba de mi voz... el objetivo es ver si este modelo puede realmente clonar mi voz."

        if not os.path.exists(ref_audio_path):
            # Intentar descargar un ejemplo si no existe el archivo
            ref_url = "https://github.com/alarcon7a/youtube-tutorial-sources/raw/main/Notebooks/TTS/sample_ref.wav"
            downloaded = download_file(ref_url, ref_audio_path)
            if not downloaded:
                print("\nNo se encontró archivo de referencia.")
                print("Por favor, coloca un archivo 'sample_ref.wav' en este directorio")
                print("o cambia 'ref_audio_path' en el script.")
                return

        print(f"Clonando voz desde referencia: {ref_audio_path}")

        # 2. Crear estructura del prompt de clonación (extrae características del audio)
        voice_clone_prompt = base_model.create_voice_clone_prompt(
            ref_audio=ref_audio_path,
            ref_text=ref_audio_text
        )

        # 3. Generar audio con la voz clonada
        target_text = "Esto es lo que sucede cuando clonas una voz con Qwen3-TTS. El parecido es bastante asombroso, ¿no?"
        print(f"Generando habla para el texto: '{target_text}'")

        wavs, sr = base_model.generate_voice_clone(
            text=target_text,
            language="Spanish",
            voice_clone_prompt=voice_clone_prompt
        )

        # Guardar resultado
        output_path = "output_cloned.wav"
        sf.write(output_path, wavs[0], sr)

        print(f"\n¡Éxito! Audio clonado guardado en: {output_path}")
        print("Puedes descargar este archivo para escucharlo.")

    except Exception as e:
        print(f"\nError durante la ejecución: {e}")
        print("Asegúrate de tener suficiente VRAM (si usas GPU) o RAM, y conexión a internet.")

if __name__ == "__main__":
    main()
