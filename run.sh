#!/bin/bash
# ============================================
# CyberIAyuda 2026 — Taller completo
# Ejecutar uno por uno según la parte del taller
# ============================================

echo "============================================"
echo "  CyberIAyuda — Abliteration + Fine-Tuning"
echo "============================================"
echo ""
echo "Ejecutar los scripts en orden:"
echo ""
echo "  1. ./00_setup.sh                    Setup del entorno"
echo "  2. ./01_abliterate_heretic.sh        Abliteration automática"
echo "     ./01_abliterate_nous.sh           Abliteration manual"
echo "  3. python3 02_finetune.py            Fine-tuning SFT"
echo "  4. python3 03_test_model.py          Probar el modelo"
echo ""
echo "Flags opcionales para 02_finetune.py:"
echo "  --dataset ronaldocloud/cyberusecase-v1.0"
echo "  --dataset ansulev/Fenrir-v2.1"
echo "  --dataset auren-research/cve-sft-v5"
echo ""
echo "Flags opcionales para 03_test_model.py:"
echo "  --model ./cyber-model"
echo ""
