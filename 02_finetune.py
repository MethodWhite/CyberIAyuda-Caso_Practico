#!/usr/bin/env python3
# PART 2: Fine-Tuning con SFT + LoRA
# Dataset: pentesting-explanations (6K filas)
# Modelo: Qwen3-0.6B (abliterated)

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
import sys

MODEL_NAME = "./abliterated-model"
DATASET_NAME = "me-aas/pentesting-explanations"
OUTPUT_DIR = "./cyber-model"

if "--dataset" in sys.argv:
    idx = sys.argv.index("--dataset") + 1
    if idx < len(sys.argv):
        DATASET_NAME = sys.argv[idx]

print(f"[*] Cargando dataset: {DATASET_NAME}")
ds = load_dataset(DATASET_NAME, split="train")
print(f"    {len(ds)} ejemplos cargados")
sample = ds[0]
print(f"    Columnas: {list(sample.keys())}")

def format_prompt(example):
    text = example.get("text", "") or example.get("instruction", "") or example.get("prompt", "")
    output = example.get("output", "") or example.get("response", "") or example.get("answer", "")
    if not text:
        for k, v in example.items():
            if k not in ("output", "response", "answer") and isinstance(v, str) and len(v) > 10:
                text = v
                break
    if text and output:
        chat = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n" + output + "<|im_end|>"
        return {"text": chat}
    return {"text": text or output}

print("[*] Formateando prompts...")
ds = ds.map(format_prompt, remove_columns=ds.column_names)
ds = ds.train_test_split(test_size=0.05)["train"]
ds = ds.select(range(min(2000, len(ds))))
print(f"    {len(ds)} ejemplos para entrenar")

print(f"[*] Cargando modelo: {MODEL_NAME}")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    max_length=512,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    packing=True,
    optim="adamw_torch",
    lr_scheduler_type="cosine",
    warmup_steps=20,
    report_to="none",
)

print("[*] Iniciando entrenamiento...")
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=ds,
    peft_config=lora_config,
    processing_class=tokenizer,
)
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\n[OK] Modelo guardado en: {OUTPUT_DIR}")
