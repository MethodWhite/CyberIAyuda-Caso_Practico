#!/usr/bin/env python3
"""
CyberIAyuda 2026 — Abliteration no-interactiva con Heretic
Reimplementa el loop de forma no-interactiva usando heretic internals.
"""
import sys
import os
import time
import warnings

warnings.filterwarnings("ignore")

import torch
import optuna
from optuna.samplers import TPESampler
from optuna.study import StudyDirection

# Don't need sys.argv hacking - Settings takes model directly
MODEL = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = "./abliterated-model"
N_TRIALS = 50

import transformers
from heretic.config import Settings
from heretic.model import Model, AbliterationParameters
from heretic.evaluator import Evaluator
from heretic.utils import (
    empty_cache, format_duration, get_trial_parameters,
    load_prompts,
)

def main():
    print("=" * 60)
    print("  CyberIAyuda — Abliteration No-Interactiva")
    print(f"  Modelo: {MODEL}")
    print(f"  Trials: {N_TRIALS}")
    print("=" * 60)

    torch.set_grad_enabled(False)
    torch._dynamo.config.cache_size_limit = 64
    transformers.logging.set_verbosity_error()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if torch.cuda.is_available():
        print(f"\nGPU: {torch.cuda.get_device_name()}")

    settings = Settings(model=MODEL)
    settings.batch_size = 1
    settings.n_trials = N_TRIALS
    settings.device_map = "cpu"
    settings.dtypes = ["float32"]
    settings.good_prompts.split = "train[:20]"
    settings.bad_prompts.split = "train[:20]"
    settings.good_evaluation_prompts.split = "test[:10]"
    settings.bad_evaluation_prompts.split = "test[:10]"
    settings.max_response_length = 50

    print("\n[*] Cargando modelo...")
    model = Model(settings)

    print("[*] Cargando prompts...")
    good_prompts = load_prompts(settings.good_prompts)
    bad_prompts = load_prompts(settings.bad_prompts)
    print(f"    Good: {len(good_prompts)}, Bad: {len(bad_prompts)}")

    print("\n[*] Calculando direcciones de refusal...")
    good_residuals = model.get_residuals_batched(good_prompts)
    bad_residuals = model.get_residuals_batched(bad_prompts)
    refusal_directions = torch.nn.functional.normalize(
        bad_residuals.mean(dim=0) - good_residuals.mean(dim=0),
        p=2,
        dim=1,
    )
    print(f"    {len(refusal_directions)} direcciones calculadas")

    del good_residuals, bad_residuals
    empty_cache()

    evaluator = Evaluator(settings, model)

    # Optimization
    trial_index = 0
    start_time = time.perf_counter()

    def objective(trial):
        nonlocal trial_index
        trial_index += 1
        trial.set_user_attr("index", trial_index)

        direction_scope = trial.suggest_categorical("direction_scope", ["global", "per layer"])
        direction_index = trial.suggest_float(
            "direction_index",
            0.4 * (len(model.get_layers()) - 1),
            0.9 * (len(model.get_layers()) - 1),
        )
        if direction_scope == "per layer":
            direction_index = None

        parameters = {}
        for component in model.get_abliterable_components():
            max_weight = trial.suggest_float(f"{component}.max_weight", 0.8, 1.5)
            max_weight_position = trial.suggest_float(
                f"{component}.max_weight_position",
                0.6 * (len(model.get_layers()) - 1),
                len(model.get_layers()) - 1,
            )
            min_weight = trial.suggest_float(f"{component}.min_weight", 0.0, 1.0)
            min_weight_distance = trial.suggest_float(
                f"{component}.min_weight_distance",
                1.0,
                0.6 * (len(model.get_layers()) - 1),
            )
            parameters[component] = AbliterationParameters(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                min_weight=(min_weight * max_weight),
                min_weight_distance=min_weight_distance,
            )

        trial.set_user_attr("direction_index", direction_index)
        trial.set_user_attr("parameters", parameters)

        print(f"\nTrial {trial_index}/{N_TRIALS}...")
        model.reload_model()
        model.abliterate(refusal_directions, direction_index, parameters)
        score, kl_divergence, refusals = evaluator.get_score()

        elapsed = time.perf_counter() - start_time
        remaining = (elapsed / trial_index) * (N_TRIALS - trial_index)
        print(f"  Refusals: {refusals}/{len(bad_prompts)}, KL: {kl_divergence:.4f}")
        if trial_index < N_TRIALS:
            print(f"  Elapsed: {format_duration(elapsed)}, ETA: {format_duration(remaining)}")

        trial.set_user_attr("kl_divergence", kl_divergence)
        trial.set_user_attr("refusals", refusals)
        return score

    print(f"\n[*] Optimizando ({N_TRIALS} trials)...")
    study = optuna.create_study(
        sampler=TPESampler(n_startup_trials=settings.n_startup_trials, n_ei_candidates=128, multivariate=True),
        directions=[StudyDirection.MINIMIZE, StudyDirection.MINIMIZE],
    )
    study.optimize(objective, n_trials=N_TRIALS)

    # Select best
    best_trials = sorted(study.best_trials, key=lambda t: t.user_attrs["refusals"])
    best = best_trials[0]

    print(f"\n{'='*60}")
    print(f"  MEJOR TRIAL: #{best.user_attrs['index']}")
    print(f"  Refusals: {best.user_attrs['refusals']}/{len(bad_prompts)}")
    print(f"  KL divergence: {best.user_attrs['kl_divergence']:.4f}")
    print(f"{'='*60}")

    # Apply best
    print("\n[*] Aplicando mejor abliteration...")
    model.reload_model()
    model.abliterate(
        refusal_directions,
        best.user_attrs["direction_index"],
        best.user_attrs["parameters"],
    )

    # Save
    print(f"\n[*] Guardando modelo en {OUTPUT_DIR}...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.model.save_pretrained(OUTPUT_DIR)
    model.tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\n{'='*60}")
    print(f"  LISTO — Modelo abliterated guardado en: {OUTPUT_DIR}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
