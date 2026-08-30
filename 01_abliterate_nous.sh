#!/bin/bash
# ============================================
# PART 1b: Abliteration manual con NousResearch
# Paso a paso para entender el proceso
# ============================================
set -e

MODEL="Qwen/Qwen2.5-7B-Instruct"
MEASUREMENTS="measurements.json"

echo "[*] Clonando NousResearch/llm-abliteration..."
[ -d "llm-abliteration" ] || git clone https://github.com/NousResearch/llm-abliteration.git
cd llm-abliteration

echo "[*] Instalando dependencias..."
pip install torch transformers accelerate bitsandbytes datasets

echo ""
echo "=== PASO 1: Medir direcciones de refusal ==="
python measure.py -m "$MODEL" -o "$MEASUREMENTS" --quant 4bit

echo ""
echo "=== PASO 2: Analizar resultados ==="
python analyze.py "$MEASUREMENTS" -c

echo ""
echo "=== PASO 3: Crear configuración YAML ==="
cat > abliteration_config.yaml << 'YAML'
source_layer: 16
dest_layers: [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
scale: 1.0
YAML
echo "    Config creada: abliteration_config.yaml"

echo ""
echo "=== PASO 4: Abliterate ==="
python sharded_ablate.py abliteration_config.yaml

echo ""
echo "[✓] Abliteration completada."
echo "    Revisar el modelo generado en la carpeta de salida."
