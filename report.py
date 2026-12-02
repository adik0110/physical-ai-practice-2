"""Таблица и график только из измеренных результатов; пропуски не заполняются."""
import json
from pathlib import Path
from experiments import EXPERIMENTS, HYPOTHESIS, train_command

def load(path):
    return json.loads(path.read_text()) if path.exists() else None

def collect(root):
    result = []
    for exp in EXPERIMENTS:
        folder = root / "logs" / exp["name"]
        training = load(folder / "training_result.json")
        evaluation = load(folder / "evaluation.json")
        curve = []
        if folder.exists() and list(folder.glob("events.out.tfevents.*")):
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
            tags = events.Tags()["scalars"]
            tag = next((t for t in ("Train/mean_reward", "Train/mean_reward/time") if t in tags), None)
            if tag == "Train/mean_reward":
                curve = [(e.step, e.value) for e in events.Scalars(tag)]
            elif training:
                raise RuntimeError(f"Нет Train/mean_reward в {folder}; доступны {tags}")
        row = dict(**exp, training=training, evaluation=evaluation, curve=curve,
                   mean_reward=curve[-1][1] if curve and training else None)
        result.append(row)
    return result

def render(rows):
    base = rows[0]
    text = ["# Практика 2 — результаты измерений", "",
            "SR — число эпизодов из 10 с расстоянием до цели < 0,05 м в конце эпизода. "
            "mean_reward взят с последней итерации TensorBoard, а не из инференса. "
            "Δ SR указан в процентных пунктах. Время — вызов runner.learn, включая его компиляцию.", "",
            "| Опыт | Изменение в коде (эквивалент CLI) | Команда запуска | mean_reward | SR | Время, мин | Δ reward | Δ SR, п.п. | Наблюдение |",
            "|---|---|---|---:|---|---:|---:|---:|---|"]
    def fmt(x):
        return "не измерено" if x is None else f"{x:.2f}"
    for row in rows:
        ev, tr = row["evaluation"], row["training"]
        reward = row["mean_reward"]
        delta = reward - base["mean_reward"] if reward is not None and base["mean_reward"] is not None else None
        sr = f"{ev['successes']}/{len(ev['episodes'])}" if ev else "не измерено"
        dsr = (100 * ev['successes']/len(ev['episodes']) - 100 * base['evaluation']['successes']/len(base['evaluation']['episodes'])) if ev and base['evaluation'] else None
        note = "нет инференса"
        if ev:
            grasps = sum(e['grasped'] for e in ev['episodes'])
            note = f"По метрикам: поднял куб в {grasps} эпизодах, доставил в {ev['successes']}. Видео: logs/{row['name']}/preview.mp4; визуальная оценка ещё нужна."
        text.append(f"| {row['name']} | `{row['change']}` | `{' '.join(train_command(row))}` | {fmt(reward)} | {sr} | {fmt(tr['elapsed_seconds']/60 if tr else None)} | {fmt(delta)} | {fmt(dsr)} | {note} |")
    text += ["", "## Сравнение", ""]
    if all(r['evaluation'] and r['mean_reward'] is not None for r in rows[:4]):
        bsr = base['evaluation']['successes']
        strongest = max(rows[1:4], key=lambda r: abs(r['evaluation']['successes']-bsr))
        text += [f"Среди трёх заданных модификаций наибольшее абсолютное изменение SR: {strongest['name']} "
                 f"({bsr}/10 → {strongest['evaluation']['successes']}/10; при равенстве выбран первый опыт). "
                 "Сокращение числа итераций меняет объём обучения при той же награде. "
                 "box_target_strong меняет приоритет доставки куба, а qpos_strong — сохранения стартовой позы. "
                 "Численные награды опытов с разными весами не являются общей шкалой качества поведения. "
                 "Для сравнения выполнения задачи используется SR; при 10 эпизодах результат предварительный."]
    else:
        text += ["Сравнительный вывод пока невозможен: не завершены четыре заданных опыта."]
    text += ["", "## Собственный эксперимент", "", HYPOTHESIS, ""]
    own = rows[-1]
    if own['evaluation'] and base['evaluation'] and own['mean_reward'] is not None and base['mean_reward'] is not None:
        text += [f"Ожидание снижения mean_reward: {'подтвердилось' if own['mean_reward'] < base['mean_reward'] else 'не подтвердилось'}. "
                 f"Ожидание снижения SR: {'подтвердилось' if own['evaluation']['successes'] < base['evaluation']['successes'] else 'не подтвердилось'}. "
                 "Изменение награды следует трактовать с учётом уменьшения коэффициента; "
                 "SR проверяет доставку независимо от этого коэффициента. Причинный механизм требует также просмотра видео и повторов на других seed."]
    else:
        text += ["Гипотеза зафиксирована до обучения; подтверждение пока не проверено."]
    text += ["", "## Ограничения", "", "Программа не выдаёт ожидаемое поведение за наблюдаемое. "
             "Просмотрите preview.mp4 и дополните наблюдения. NaN или незавершённый запуск не считаются результатом обучения. "
             "Старый my_first_run из практики 1 не включён в эту серию: он продолжался с другим seed."]
    return "\n".join(text) + "\n"

def main():
    root = Path(__file__).resolve().parent
    rows = collect(root)
    (root / "REPORT.md").write_text(render(rows))
    (root / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    if any(r['curve'] for r in rows):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 6))
        for r in rows:
            if r['curve']:
                x, y = zip(*r['curve'])
                ax.plot(x, y, label=r['name'], alpha=.8)
        ax.set(xlabel='Iteration', ylabel='Train/mean_reward', title='Reward curves (reward scales differ across experiments)')
        ax.legend()
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(root / 'reward_curves.png', dpi=160)
        plt.close(fig)
    print(root / "REPORT.md")

if __name__ == '__main__':
    main()
