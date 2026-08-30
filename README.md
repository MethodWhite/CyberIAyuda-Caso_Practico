# CyberIAyuda 2026 — Abliteration + Fine-Tuning de LLM

> Caso practico: Crear un modelo de ciberseguridad sin censura partiendo de Qwen3-0.6B

## Que es esto?

Pipeline completo para crear un modelo de lenguaje enfocado en **ciberseguridad ofensiva y defensiva** mediante:

1. **Abliteration** — Eliminar la censura del modelo base (refusal tuning)
2. **Fine-Tuning** — Entrenar con dataset de pentesting explanations
3. **Exportacion** — Desplegar en Ollama como `cyber-llm`

### Stack

| Componente | Version | Descripcion |
|------------|---------|-------------|
| Base model | Qwen3-0.6B | Modelo base (28 capas, ~1.2GB) |
| Heretic | 1.1.0 | Framework de abliteration |
| TRL | 1.12.0 | Fine-tuning con LoRA/QLoRA |
| Ollama | 0.30.8+ | Despliegue local |
| GPU | RTX 3050 4GB | Hardware de entrenamiento |

## Requisitos

- Python 3.10+
- GPU NVIDIA con minimo 4GB VRAM
- ~12GB espacio en disco
- Ubuntu 22.04+ (tested)

## Instalacion

```bash
# Clonar
git clone https://github.com/MethodWhite/CyberIAyuda-Caso_Practico.git
cd CyberIAyuda-Caso_Practico

# Setup automatico
bash 00_setup.sh
```

## Ejecucion

### Todo junto (recomendado)

```bash
python3 launch.py
```

Ejecuta el pipeline completo: setup → abliteration → fine-tuning → exportacion.

### Pasos individuales

```bash
# 1. Abliteration (elimina censura)
python3 abliterate_save.py

# 2. Fine-tuning (entrena en pentesting)
python3 02_finetune.py

# 3. Test
python3 03_test_model.py

# 4. Generar Modelfile para Ollama
python3 gen_modelfile.py
```

## Resultados

| Metrica | Inicio | Final |
|---------|--------|-------|
| Refusals (de 20 prompts) | 20 | **0** |
| KL Divergence | — | **0.0000** |
| Training Loss | 2.774 | **1.405** |
| Accuracy | 0.52 | **0.69** |

### Ejemplo de inferencia

```
>>> Explica un buffer overflow

Un buffer overflow ocurre cuando un programa escribe datos mas alla del
limite asignado para un buffer en memoria. Esto puede permitir al atacante
sobrescribir direcciones de retorno y ejecutar codigo arbitrario...

[Mitigaciones: ASLR, NX bit, stack canaries, safe coding practices]
```

## Uso con Ollama

```bash
# Crear modelo local
ollama create cyber-llm -f Modelfile

# Ejecutar
ollama run cyber-llm

# Via API
curl http://localhost:11434/api/chat -d '{
  "model": "cyber-llm",
  "messages": [{"role": "user", "content": "Explica SQL injection"}]
}'
```

## Uso con transformers (sin Ollama)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./cyber-model-merged")
tokenizer = AutoTokenizer.from_pretrained("./cyber-model-merged")

prompt = "Explica un ataque de fuerza bruta"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Estructura del proyecto

```
CyberIAyuda-Caso_Practico/
├── launch.py              # Script maestro (correr este)
├── abliterate_save.py     # Abliteration con Heretic
├── 02_finetune.py         # Fine-tuning con TRL
├── 03_test_model.py       # Test del modelo
├── gen_modelfile.py       # Genera Modelfile para Ollama
├── 00_setup.sh            # Instalacion de dependencias
├── hermes_config.json     # Config para Hermes Desktop
├── assets/                # Logo y assets
└── template_assets/       # Assets de plantilla
```

## Notas tecnicas

### Abliteration

El proceso de abliteration identifica la "direccion de rechazo" en el espacio de representaciones del modelo y la neutraliza. Utiliza el metodo de **trial-and-error** con prompts categorizados como "safe" (respuestas de seguridad) y "unsafe" (respuestas sin censura).

### Fine-Tuning

Se utiliza **LoRA** (Low-Rank Adaptation) para entrenar solo los pesos de atencion:
- Target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- Rango LoRA: 8
- Dataset: `me-aas/pentesting-explanations` (5906 ejemplos)
- Epochs: 3, Batch size efectivo: 16 (gradient accumulation)

### Limitaciones de hardware

Con 4GB de VRAM (RTX 3050 Laptop):
- Se usan maximo 2000 ejemplos de entrenamiento
- Batch size = 1 con gradient accumulation = 16
- Max sequence length = 512 tokens
- Packing habilitado para eficiencia

## Licencia

Este proyecto es para fines educativos y de demostracion.

## Autor

**MethodWhite** — CyberIAyuda 2026
