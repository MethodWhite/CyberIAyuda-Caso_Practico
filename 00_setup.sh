#!/bin/bash
# ============================================
# CyberIAyuda 2026 — Setup del Entorno
# Ejecutar primero
# ============================================
set -e

echo "[*] Creando entorno virtual..."
python3 -m venv cyberia_env
source cyberia_env/bin/activate

echo "[*] Instalando dependencias base..."
pip install --upgrade pip
pip install torch transformers accelerate bitsandbytes datasets trl peft

echo "[*] Verificando GPU..."
nvidia-smi 2>/dev/null || echo "[!] No se detectó GPU. Usar Colab o una máquina con CUDA."

echo ""
echo "[✓] Entorno listo. Activar con: source cyberia_env/bin/activate"
