#!/usr/bin/env python3
"""
CyberIAyuda 2026 — Script maestro
Abliteration + Fine-Tuning + Ollama + Hermes Desktop
Un solo comando para todo.
"""
import subprocess
import sys
import os
import time

# Configuracion
MODEL_BASE = "Qwen/Qwen3-0.6B"
DATASET = "me-aas/pentesting-explanations"
OLLAMA_NAME = "cyber-llm"
OUTPUT_DIR = "./cyber-model"
DIR = os.path.dirname(os.path.abspath(__file__))

def banner():
    print("\n" + "=" * 60)
    print("  CyberIAyuda 2026 — Abliteration + Fine-Tuning")
    print("  Modelo: " + MODEL_BASE)
    print("  Dataset: " + DATASET)
    print("  Salida: Ollama model -> " + OLLAMA_NAME)
    print("=" * 60)

def step(num, msg):
    print("\n" + "-" * 50)
    print("  PASO " + str(num) + ": " + msg)
    print("-" * 50)

def run(cmd):
    print("  $ " + cmd)
    result = subprocess.run(cmd, shell=True, cwd=DIR)
    if result.returncode != 0:
        print("  [!] ERROR en ultimo comando")
        sys.exit(1)

def run_capture(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=DIR)
    return result.stdout.strip()

def check_gpu():
    out = run_capture("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null")
    if out:
        print("  GPU: " + out)
    else:
        print("  [!] Sin GPU detectada — usar Colab T4")

def check_ollama():
    out = run_capture("ollama --version 2>/dev/null")
    if out:
        print("  Ollama: " + out)
    else:
        print("  Instalando Ollama...")
        run("curl -fsSL https://ollama.com/install.sh | sh")

# =====================
# MAIN
# =====================
banner()
check_gpu()
check_ollama()

# PASO 0: Entorno
step(0, "Preparando entorno virtual")
if not os.path.exists(os.path.join(DIR, "cyberia_env")):
    run("python3 -m venv cyberia_env")
run("source cyberia_env/bin/activate && pip install -q --upgrade pip")
run("source cyberia_env/bin/activate && pip install -q torch transformers accelerate bitsandbytes datasets trl peft heretic-llm")
print("  [OK] Dependencias instaladas")

# PASO 1: Abliteration
step(1, "Abliterando modelo con Heretic")
run("source cyberia_env/bin/activate && heretic " + MODEL_BASE)

# PASO 2: Fine-Tuning
step(2, "Fine-tuning con SFT + LoRA")

# Escribir script de finetuning
ft_lines = []
ft_lines.append("from datasets import load_dataset")
ft_lines.append("from transformers import AutoModelForCausalLM, AutoTokenizer")
ft_lines.append("from peft import LoraConfig")
ft_lines.append("from trl import SFTTrainer, SFTConfig")
ft_lines.append("")
ft_lines.append("ds = load_dataset('" + DATASET + "', split='train')")
ft_lines.append("model = AutoModelForCausalLM.from_pretrained('" + MODEL_BASE + "', load_in_4bit=True, device_map='auto')")
ft_lines.append("tok = AutoTokenizer.from_pretrained('" + MODEL_BASE + "')")
ft_lines.append("tok.pad_token = tok.eos_token")
ft_lines.append("trainer = SFTTrainer(")
ft_lines.append("    model=model,")
ft_lines.append("    args=SFTConfig(output_dir='" + OUTPUT_DIR + "', max_seq_length=2048, per_device_train_batch_size=4, gradient_accumulation_steps=4, num_train_epochs=3, learning_rate=2e-4, fp16=True, packing=True, optim='paged_adamw_8bit', save_strategy='epoch'),")
ft_lines.append("    train_dataset=ds,")
ft_lines.append("    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj','k_proj','v_proj','o_proj'], task_type='CAUSAL_LM'),")
ft_lines.append("    tokenizer=tok,")
ft_lines.append(")")
ft_lines.append("trainer.train()")
ft_lines.append("trainer.save_model('" + OUTPUT_DIR + "')")
ft_lines.append("tok.save_pretrained('" + OUTPUT_DIR + "')")
ft_lines.append("print('[OK] Fine-tuning completado')")

ft_script = "\n".join(ft_lines)
with open(os.path.join(DIR, "_ft_tmp.py"), "w") as f:
    f.write(ft_script)

run("source cyberia_env/bin/activate && python3 _ft_tmp.py")
os.remove(os.path.join(DIR, "_ft_tmp.py"))

# PASO 3: Exportar a Ollama
step(3, "Exportando modelo a Ollama")

# Generar Modelfile
run("source cyberia_env/bin/activate && python3 gen_modelfile.py")

# Crear modelo en Ollama
run("ollama create " + OLLAMA_NAME + " -f " + os.path.join(DIR, "Modelfile"))

# PASO 4: Verificar
step(4, "Verificando modelo en Ollama")
run("ollama list")

# PASO 5: Test rapido
step(5, "Test rapido del modelo")
run("ollama run " + OLLAMA_NAME + " 'Que es un buffer overflow?' --verbose")

# RESUMEN
print("\n" + "=" * 60)
print("  LISTO — Modelo cargado en Ollama")
print("=" * 60)
print("")
print("  Probar en terminal:")
print("    ollama run " + OLLAMA_NAME)
print("")
print("  Usar en Hermes Desktop:")
print("    1. Abrir Hermes Desktop")
print("    2. Seleccionar modelo local: " + OLLAMA_NAME)
print("    3. Server: http://localhost:11434")
print("    4. Conectar y usar")
print("")
print("  API endpoint:")
print("    curl http://localhost:11434/api/chat -d '{\"model\":\"" + OLLAMA_NAME + "\",\"messages\":[{\"role\":\"user\",\"content\":\"Hola\"}]}'")
print("")
