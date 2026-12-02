# Команды выполненных экспериментов

Все команды выполняются из корня проекта в окружении с CUDA. В Colab тот же код вызывается из ячейки обучения.

## baseline

Изменение награды: `—`.

```bash
python3 train.py --exp_name baseline --num_envs 4096 --max_iters 1001 --seed 1 --device cuda:0
```

## max_iters_500

Изменение награды: `—`.

```bash
python3 train.py --exp_name max_iters_500 --num_envs 4096 --max_iters 500 --seed 1 --device cuda:0
```

## box_target_strong

Изменение награды: `env_cfg.reward_config.scales.box_target = 40.0`.

```bash
python3 train.py --exp_name box_target_strong --num_envs 4096 --max_iters 1001 --seed 1 --device cuda:0 --box_target 40.0
```

## qpos_strong

Изменение награды: `env_cfg.reward_config.scales.robot_target_qpos = 30.0`.

```bash
python3 train.py --exp_name qpos_strong --num_envs 4096 --max_iters 1000 --seed 1 --device cuda:0 --robot_target_qpos 30.0
```

## box_target_weak

Изменение награды: `env_cfg.reward_config.scales.box_target = 4.0`.

```bash
python3 train.py --exp_name box_target_weak --num_envs 4096 --max_iters 1000 --seed 1 --device cuda:0 --box_target 4.0
```

Для проверки последнего чекпоинта: `python3 evaluate.py --checkpoint logs/ИМЯ/model_НОМЕР.pt --episodes 10`.

Новые результаты сохраняйте отдельно от приложенных логов. `report.py` собирает численную таблицу; текстовый разбор находится в README.md.
