"""План записан до запуска; каждый опыт отличается одним параметром."""
EXPERIMENTS = [
    dict(name="baseline", overrides={}, change="—"),
    dict(name="max_iters_500", overrides={"max_iters": 500}, change="—"),
    dict(name="box_target_strong", overrides={"box_target": 40.0},
         change="env_cfg.reward_config.scales.box_target = 40.0"),
    dict(name="qpos_strong", overrides={"robot_target_qpos": 30.0},
         change="env_cfg.reward_config.scales.robot_target_qpos = 30.0"),
    dict(name="box_target_weak", overrides={"box_target": 4.0},
         change="env_cfg.reward_config.scales.box_target = 4.0"),
]
HYPOTHESIS = """Если уменьшить box_target с 8.0 до 4.0, то ожидается снижение
финального mean_reward и SR относительно baseline, поскольку доставка куба
будет приносить меньшую награду относительно подхода к кубу и сохранения позы.
Проверка по mean_reward: значение строго ниже baseline; по SR: успешных
эпизодов меньше, чем у baseline, при одинаковых seed 42–51. Равенство SR
не подтверждает ожидаемое снижение. Снижение mean_reward само по себе
не доказывает ухудшения поведения: изменилась функция награды.
Один seed обучения и 10 эпизодов дают предварительный, а не статистически
надёжный вывод. Остальные параметры совпадают с baseline."""

def train_command(exp, python="python3"):
    args = [python, "train.py", "--exp_name", exp["name"],
            "--num_envs", "4096", "--max_iters", str(exp["overrides"].get("max_iters", 1001)),
            "--seed", "1", "--device", "cuda:0"]
    for key, value in exp["overrides"].items():
        if key != "max_iters":
            args += ["--" + key, str(value)]
    return args
