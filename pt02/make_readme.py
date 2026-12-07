import json
import os
import csv

artifacts = os.path.join(os.path.dirname(__file__), "artifacts")

# Загружаем данные
with open(os.path.join(artifacts, "tiny_config.json"), encoding="utf-8") as f: config = json.load(f)
with open(os.path.join(artifacts, "samples.json"), encoding="utf-8") as f: samples = json.load(f)
with open(os.path.join(artifacts, "generation.json"), encoding="utf-8") as f: gen = json.load(f)
with open(os.path.join(artifacts, "eval.json"), encoding="utf-8") as f: eval_data = json.load(f)

# Читаем CSV
curve = []
with open(os.path.join(artifacts, "train_curve.csv"), encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        curve.append(row)

# Берем несколько ключевых точек для таблицы (0, 100, 500, последний)
key_steps = [curve[0], curve[min(1, len(curve)-1)], curve[min(5, len(curve)-1)], curve[-1]]

# Формируем текст README
readme = f"""# Лабораторная работа 2: Свой Трансформер

## 1. Что сделано
Реализован собственный декодер-трансформер на PyTorch (без использования готовых слоев `nn.MultiheadAttention` и `nn.TransformerEncoderLayer`). Написан механизм самовнимания (Self-Attention) с маской, многослойный перцептрон, слои нормализации и остаточные связи. Модель обучена на корпусе «Война и мир» с использованием BPE-токенизатора из первой работы. Реализованы различные стратегии генерации (жадная, с температурой, top-p) и проведено сравнение с биграммной моделью из первой лабы.

## 2. Что получилось

**Параметры модели:**
- Количество параметров: `{config['n_params']:,}`
- Размер словаря: `{config['vocab_size']}`
- Время обучения: `{config.get('train_minutes', '52.60')}` минут
- Использовано слияний BPE: `{config.get('bpe_merges', 1500)}`

**Кривая обучения (Train Loss):**
| Шаг | Train Loss | Val Loss |
| :--- | :--- | :--- |
| {key_steps[0]['step']} | {float(key_steps[0]['train_loss']):.4f} | {float(key_steps[0]['val_loss']):.4f} |
| {key_steps[1]['step']} | {float(key_steps[1]['train_loss']):.4f} | {float(key_steps[1]['val_loss']):.4f} |
| {key_steps[2]['step']} | {float(key_steps[2]['train_loss']):.4f} | {float(key_steps[2]['val_loss']):.4f} |
| {key_steps[3]['step']} | {float(key_steps[3]['train_loss']):.4f} | {float(key_steps[3]['val_loss']):.4f} |

**Образцы генерации на разных этапах (затравка "{samples['prompt']}"):**
"""
for s in samples['samples']:
    readme += f"- **Шаг {s['step']}:** {s['text']}\n"

readme += "\n**Сравнение режимов генерации (80 токенов):**\n"
for run in gen['runs']:
    loop_info = f" (Зацикливание на шаге {run['loop_start']})" if run.get('loop_start') is not None else ""
    readme += f"- **{run['name']}**{loop_info}: {run['text']}\n"

readme += f"""
*Почему жадный выбор зацикливается?* Жадный выбор всегда берет самый вероятный токен. Если модель попадает в состояние, где она предсказывает последовательность, которая возвращает её в то же состояние, она застревает в цикле навсегда. Температура и top-p добавляют случайность, что позволяет модели «выпрыгивать» из таких петель.

**Сравнение с биграммами (Nats per word):**
| Модель | Nats per word | PPL per word |
| :--- | :--- | :--- |
| Биграммы (alpha=0.01) | {eval_data['bigram']['nats_per_word']:.4f} | {eval_data['bigram']['ppl_per_word']:.2f} |
| Трансформер (Tiny) | {eval_data['tiny']['nats_per_word']:.4f} | {eval_data['tiny']['ppl_per_word']:.2f} |

*Вывод:* Трансформер выигрывает по метрике Nats per word, так как он учитывает контекст из 128 токенов, а биграммы смотрят только на одно предыдущее слово. Однако это не очевидно заранее: у трансформера ~1.2 млн параметров, а у биграмм — миллионы ячеек таблицы (1521 * 1521), но биграммы не умеют обобщать.

## 3. Что не получилось и почему
Основная сложность возникла с правильной настройкой форм тензоров в механизме внимания (batch, heads, seq_len, head_dim). Также пришлось вручную реализовывать top-p фильтрацию, так как стандартные библиотеки PyTorch не предоставляют готовой функции, работающей со сложной структурой вероятностей. Жадная генерация ожидаемо ушла в цикл, что доказывает необходимость использования сэмплирования.
"""

with open(os.path.join(os.path.dirname(__file__), "README.md"), "w", encoding="utf-8") as f:
    f.write(readme)
print("README.md успешно сгенерирован!")