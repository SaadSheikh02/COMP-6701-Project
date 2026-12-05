import argparse
from pathlib import Path
import math
import subprocess
import sys
import tempfile

import pymetaheuristic


BATCH_SIZES = (32, 64, 128, 256)
DISC_DEPTHS = (1, 2, 3, 4)
WIDTH_SCALES = (0.25, 0.5, 1.0, 2.0)
WEIGHT_DECAYS = (0.0, 1e-5, 1e-4, 1e-3, 1e-2)
DISC_PROFILE = (512, 256, 128, 64)


def configuration_flags(lr, batch_size, disc_widths, weight_decay):
    return [
        "--lr", str(lr),
        "--batch_size", str(batch_size),
        "--disc_layers", str(len(disc_widths)),
        "--disc_widths", *map(str, disc_widths),
        "--weight_decay", str(weight_decay),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_steps", type=int, default=200)
    parser.add_argument("--loa_steps", type=int, default=2)
    parser.add_argument("--train_per_class", type=int)
    parser.add_argument("--valid_per_class", type=int)
    args = parser.parse_args()
    
    train_size_flags = []
    if args.train_per_class is not None:
        train_size_flags = ["--train_per_class", str(args.train_per_class)]

    valid_size_flags = []
    if args.valid_per_class is not None:
        valid_size_flags = ["--valid_per_class", str(args.valid_per_class)]

    if args.train_steps < 1 or args.loa_steps < 1:
        parser.error("--train_steps and --loa_steps must be positive")

    objective_prefix = "Validation BCE: "
    objective_label = objective_prefix.rstrip(": ")
    print(f"LOA objective: {objective_label}", flush=True)

    project_dir = Path(__file__).resolve().parent
    model_script = project_dir / "supervised.py"
    if not model_script.is_file():
        parser.error("Place search_supervised.py beside supervised.py")
    run_dir = Path(tempfile.mkdtemp(prefix="supervised_search_", dir=project_dir))
    print(f"Trial logs and checkpoints: {run_dir}", flush=True)
    results = {}

    def run_model(flags, log_path):
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-u", str(model_script), *flags],
                cwd=project_dir,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise RuntimeError(f"Supervised exited with code {result.returncode}. See {log_path}")

    def evaluate(lr, batch_size, disc_widths, weight_decay):
        key = (lr, batch_size, disc_widths, weight_decay)
        if key in results:
            return results[key]

        trial_dir = run_dir / f"trial_{len(results):03d}"
        trial_dir.mkdir()
        checkpoint = trial_dir / "discriminator_final.pt"
        flags = configuration_flags(*key)
        print(f"{trial_dir.name}: {' '.join(flags)}", flush=True)

        run_model(
            [
                *flags,
                *train_size_flags,
                "--seed", "42",
                "--max_steps", str(args.train_steps),
                "--n_epochs", str(args.train_steps),
                "--sample_interval", str(args.train_steps),
                "--checkpoint_dir", str(trial_dir),
            ],
            trial_dir / "train.log",
        )

        validation_log = trial_dir / "validation.log"
        run_model(
            [
                "--validate", str(checkpoint),
                *valid_size_flags,
                "--batch_size", "64",
                "--disc_layers", str(len(disc_widths)),
                "--disc_widths", *map(str, disc_widths)
            ],
            validation_log,
        )

        validation_output = validation_log.read_text(encoding="utf-8").splitlines()
        scores = {}
        for prefix in (objective_prefix,):
            for line in validation_output:
                if line.startswith(prefix):
                    bce = float(line[len(prefix):])
                    if not math.isfinite(bce):
                        raise RuntimeError(f"Non-finite {prefix.strip()} in {validation_log}")
                    scores[prefix] = bce
                    print(f"  {prefix}{bce:.6f}", flush=True)
                    break
            else:
                raise RuntimeError(f"Missing {prefix.strip()} in {validation_log}")

        results[key] = scores[objective_prefix]
        return results[key]

    def fitness(candidate):
        log_lr, batch, disc_depth, disc_scale, decay = candidate
        lr = float(f"{10 ** float(log_lr):.4g}")
        disc_widths = tuple(
            int(width * WIDTH_SCALES[round(float(disc_scale))])
            for width in DISC_PROFILE[:DISC_DEPTHS[round(float(disc_depth))]]
        )
        return evaluate(
            lr, BATCH_SIZES[round(float(batch))],  disc_widths,
            WEIGHT_DECAYS[round(float(decay))],
        )

    baseline_bce = evaluate(2e-4, 64, DISC_PROFILE[:2], 0.0)
    pymetaheuristic.optimize(
        algorithm="loa_lyrebird",
        target_function=fitness,
        min_values=[math.log10(5e-5), 0, 0, 0, 0],
        max_values=[
            math.log10(1.6e-3), len(BATCH_SIZES) - 1,
            len(DISC_DEPTHS) - 1,
            len(WIDTH_SCALES) - 1, len(WEIGHT_DECAYS) - 1,
        ],
        population_size=4,
        max_steps=args.loa_steps,
        seed=42,
    )

    best_key = min(results, key=results.get)
    best_trial = list(results).index(best_key)
    print(f"Default configuration {objective_label} = {baseline_bce:.6f}")
    print(f"Best {objective_label} = {results[best_key]:.6f}")
    print(f"Best flags: {' '.join(configuration_flags(*best_key))}")
    print(f"Best checkpoint: {run_dir / f'trial_{best_trial:03d}' / 'discriminator_final.pt'}")


if __name__ == "__main__":
    main()
