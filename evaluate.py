"""10 одинаковых тестовых эпизодов, JSON и видео первого эпизода."""
import argparse
import json
from pathlib import Path
import jax
import numpy as np
import torch
from mujoco_playground import registry
from config import ENV_NAME
from device_utils import apply_mjx_overrides_to_playground_cfg, default_torch_device
from inference import build_runner, rollout_single_episode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    folder = Path(args.checkpoint).parent
    torch.manual_seed(42)
    device = default_torch_device(None)
    runner = build_runner(args.checkpoint, device)
    policy = runner.get_inference_policy(device=device)
    cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    env = registry.load(ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    rows = []
    video_error = None
    for ep in range(args.episodes):
        trajectory, reward, grasp, success, distance = rollout_single_episode(
            env, policy, jax.random.PRNGKey(42 + ep), cfg.episode_length,
            isinstance(env.observation_size, dict), reset, step)
        if not np.isfinite([reward, distance]).all():
            raise RuntimeError("Non-finite evaluation result")
        row = dict(episode=ep + 1, seed=42 + ep, reward=reward,
                   grasped=bool(grasp), success=bool(success), final_distance_m=distance)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if ep == 0:
            try:
                import imageio.v2 as iio
                with iio.get_writer(str(folder / "preview.mp4"), fps=1 / env.dt / 4) as writer:
                    for start in range(0, len(trajectory), 80):
                        for frame in env.render(trajectory[start:start+80:4], height=360, width=480):
                            writer.append_data(frame)
            except Exception as exc:
                video_error = str(exc)
                print("Видео не записано:", exc, flush=True)
        del trajectory
    result = dict(checkpoint=str(args.checkpoint), threshold_m=0.05,
                  successes=sum(r["success"] for r in rows), episodes=rows,
                  video_error=video_error)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(f"SR: {result['successes']}/{len(rows)}", flush=True)

if __name__ == "__main__":
    main()
