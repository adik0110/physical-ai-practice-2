"""Запуск серии отдельными процессами освобождает память GPU между опытами."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from experiments import EXPERIMENTS, HYPOTHESIS, train_command

def run(command, log):
    with open(log, "w") as stream:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            print(line, end="", flush=True)
        if process.wait():
            raise RuntimeError(f"Ошибка запуска; полный лог: {log}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=[e["name"] for e in EXPERIMENTS])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["PYTHONUNBUFFERED"] = "1"
    selected = [e for e in EXPERIMENTS if not args.only or e["name"] == args.only]
    if args.dry_run:
        for exp in selected:
            print(" ".join(train_command(exp)))
        return
    subprocess.run([sys.executable, "-c", "import torch,jax; assert torch.cuda.is_available() and any(d.platform == 'gpu' for d in jax.devices()), 'В Colab выберите T4 GPU'"], check=True)
    Path("logs").mkdir(exist_ok=True)
    plan = Path("logs/plan.json")
    if not plan.exists():
        plan.write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),
                                       experiments=EXPERIMENTS, hypothesis=HYPOTHESIS),
                                  ensure_ascii=False, indent=2))
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    Path("logs/packages.txt").write_text(freeze)
    for exp in selected:
        folder = Path("logs") / exp["name"]
        folder.mkdir(exist_ok=True)
        if not (folder / "training_result.json").exists():
            if list(folder.glob("model_*.pt")):
                raise RuntimeError(f"Незавершённое обучение в {folder}. Сохраните эту папку под другим именем перед повтором. Seed автоматически не меняется.")
            run(train_command(exp, sys.executable), folder / "train.log")
        models = list(folder.glob("model_*.pt"))
        checkpoint = max(models, key=lambda p: int(p.stem.split("_")[-1]))
        if not (folder / "evaluation.json").exists():
            run([sys.executable, "evaluate.py", "--checkpoint", str(checkpoint), "--episodes", "10"],
                folder / "inference.log")
        subprocess.run([sys.executable, "report.py"], check=True)

if __name__ == "__main__":
    main()
