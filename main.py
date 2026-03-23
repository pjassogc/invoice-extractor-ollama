import base64
import json
import os
from dotenv import load_dotenv
import ollama
from pydantic import BaseModel

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen3-vl:2b")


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


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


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
    # Extraer bloque JSON si viene con markdown
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()

    data = json.loads(content)
    return FacturaData(**data)


if __name__ == "__main__":
    IMAGE_PATH = "factura_ejemplo.jpg"

    print(f"Procesando factura: {IMAGE_PATH}")
    factura = extract_invoice(IMAGE_PATH)
    print("\n--- Datos extraídos ---")
    print(factura.model_dump_json(indent=2))
    