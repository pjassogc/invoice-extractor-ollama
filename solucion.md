# Extracción de Facturas con Ollama + qwen3-vl:2b

Guía paso a paso para construir un extractor de datos estructurados desde imágenes de facturas usando un modelo visión-lenguaje local.

---

## 1. Prerrequisitos

- **Python 3.10+** instalado
- **Ollama** instalado: https://ollama.com/download
  - macOS/Linux: `curl -fsSL https://ollama.com/install.sh | sh`
  - Windows: descarga el instalador desde la web

Verifica que Ollama está corriendo:
```bash
ollama --version
```

---

## 2. Setup del entorno

```bash
# Clona el repositorio (o entra al directorio del proyecto)
cd MLLM

# Crea y activa un entorno virtual
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

# Instala las dependencias
pip install -r requirements.txt

# Copia el archivo de configuración
cp .env.example .env
```

El archivo `.env` ya tiene valores por defecto. Solo cámbia `OLLAMA_HOST` si Ollama corre en otra máquina.

---

## 3. Descargar el modelo

```bash
ollama pull qwen3-vl:2b
```

Esto descarga ~2 GB. Una vez descargado, el modelo queda disponible localmente sin necesidad de internet.

---

## 4. Crear `main.py`

Crea el archivo `main.py` en la raíz del proyecto añadiendo los bloques a continuación **en orden**.

### Bloque 1 — Importaciones y configuración

```python
import base64
import json
import os
from dotenv import load_dotenv
import ollama
from pydantic import BaseModel

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen3-vl:2b")
```

### Bloque 2 — Modelos Pydantic

Define la estructura de datos que esperas extraer. Pydantic validará automáticamente que la respuesta del modelo sea coherente.

```python
class ItemFactura(BaseModel):
    descripcion: str
    cantidad: float
    precio_unitario: float
    total: float

class FacturaData(BaseModel):
    numero_factura: str
    fecha: str
    proveedor: str
    cliente: str
    items: list[ItemFactura]
    subtotal: float
    iva: float
    total: float
```

### Bloque 3 — Codificación de la imagen

Los modelos de visión reciben imágenes como cadenas base64.

```python
def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
```

### Bloque 4 — Prompt y función principal

El prompt es clave: pide explícitamente JSON y proporciona la estructura exacta que quieres.

```python
PROMPT = """Extrae todos los datos de esta factura y devuelve ÚNICAMENTE un JSON válido con esta estructura exacta:
{
  "numero_factura": "...",
  "fecha": "...",
  "proveedor": "...",
  "cliente": "...",
  "items": [{"descripcion": "...", "cantidad": 0.0, "precio_unitario": 0.0, "total": 0.0}],
  "subtotal": 0.0,
  "iva": 0.0,
  "total": 0.0
}
No incluyas texto adicional, solo el JSON."""

def extract_invoice(image_path: str) -> FacturaData:
    client = ollama.Client(host=OLLAMA_HOST)
    image_b64 = encode_image(image_path)

    response = client.chat(
        model=MODEL_NAME,
        messages=[{
            "role": "user",
            "content": PROMPT,
            "images": [image_b64]
        }]
    )

    content = response.message.content
    # Extraer bloque JSON si el modelo añade markdown
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()

    data = json.loads(content)
    return FacturaData(**data)
```

### Bloque 5 — Punto de entrada

```python
if __name__ == "__main__":
    IMAGE_PATH = "factura_ejemplo.jpg"

    print(f"Procesando factura: {IMAGE_PATH}")
    factura = extract_invoice(IMAGE_PATH)
    print("\n--- Datos extraídos ---")
    print(factura.model_dump_json(indent=2))
```

---

## 5. Ejecutar

Con el entorno virtual activado y Ollama corriendo:

```bash
python main.py
```

---

## 6. Resultado esperado

```json
{
  "numero_factura": "FAC-2024-0042",
  "fecha": "15/03/2024",
  "proveedor": "ACME SOLUCIONES S.L.",
  "cliente": "TechCorp España S.A.",
  "items": [
    {
      "descripcion": "Licencia Software Anual",
      "cantidad": 2.0,
      "precio_unitario": 450.0,
      "total": 900.0
    },
    {
      "descripcion": "Soporte Técnico Premium",
      "cantidad": 1.0,
      "precio_unitario": 1200.0,
      "total": 1200.0
    }
  ],
  "subtotal": 3025.0,
  "iva": 635.25,
  "total": 3660.25
}
```

> **Nota:** Los valores exactos pueden variar según lo que el modelo logre leer de la imagen. Si hay errores de parseo, revisa que el modelo esté descargado correctamente con `ollama list`.

---

## Posibles errores y soluciones

| Error | Causa probable | Solución |
|-------|---------------|----------|
| `ConnectionError` | Ollama no está corriendo | Ejecuta `ollama serve` |
| `JSONDecodeError` | El modelo no devolvió JSON puro | Ajusta el prompt o añade reintentos |
| `ValidationError` de Pydantic | Campos faltantes o tipo incorrecto | Revisa la respuesta raw con `print(content)` |
| `model not found` | Modelo no descargado | `ollama pull qwen3-vl:2b` |
