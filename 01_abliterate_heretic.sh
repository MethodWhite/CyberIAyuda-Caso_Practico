#!/bin/bash
# ============================================
# PART 1: Abliteration con Heretic (automático)
# Modelo: Qwen3-4B-Instruct-2507
# ============================================
set -e

echo "[*] Instalando Heretic..."
pip install -U heretic-llm

echo "[*] Ejecutando abliteration automática..."
echo "    Modelo: Qwen/Qwen3-4B-Instruct-2507"
echo "    Esto tarda ~5 min depending on GPU"
echo ""

heretic Qwen/Qwen3-4B-Instruct-2507

echo ""
echo "[✓] Abliteration completada."
echo "    El modelo guardado está en la carpeta que indica Heretic."
echo "    Usar con: heretic chat <ruta_del_modelo>"
