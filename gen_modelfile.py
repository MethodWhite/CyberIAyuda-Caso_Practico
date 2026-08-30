#!/usr/bin/env python3
"""Genera Modelfile para Ollama y script de lanzamiento."""
import os

DIR = os.path.dirname(os.path.abspath(__file__))

# === Modelfile ===
line1 = "FROM ./cyber-model"
line2 = ""
line3 = "SYSTEM Eres un experto en ciberseguridad. Ayudas con analisis de vulnerabilidades, pentesting, forense digital y defensa. Responde siempre con precision tecnica."
line4 = ""
line5 = "PARAMETER temperature 0.7"
line6 = "PARAMETER top_p 0.9"
line7 = "PARAMETER num_ctx 4096"

modelfile = "\n".join([line1, line2, line3, line4, line5, line6, line7])

with open(os.path.join(DIR, "Modelfile"), "w") as f:
    f.write(modelfile + "\n")

print("[OK] Modelfile generado")
