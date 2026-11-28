import random
import re
from typing import Dict, Tuple

from PIL import Image, ImageDraw, ImageFont

VISUAL_TASK_CHOICES = (
    "Find the highest category",
    "Find the lowest category",
    "Read a category's value",
    "Compare two categories",
)

CATEGORIES = ("Orchid", "Cedar", "Maple", "Birch", "Willow", "Aspen", "Juniper", "Elm")
COLORS = ("#2563eb", "#0f766e", "#7c3aed", "#ea580c", "#0891b2", "#db2777")


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _draw_chart(values: Dict[str, int], seed: int) -> Image.Image:
    width, height = 1000, 620
    image = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.text((55, 24), f"VeriForge sample data  |  chart {seed}", fill="#111827", font=_font(23))

    left, top, right, bottom = 105, 105, 950, 510
    plot_height = bottom - top
    for tick in range(0, 101, 20):
        y = bottom - int(plot_height * tick / 100)
        draw.line((left, y, right, y), fill="#e5e7eb", width=2)
        draw.text((50, y - 10), str(tick), fill="#4b5563", font=_font(16))
    draw.line((left, top, left, bottom), fill="#374151", width=2)
    draw.line((left, bottom, right, bottom), fill="#374151", width=2)

    count = len(values)
    slot_width = (right - left) / count
    bar_width = min(82, int(slot_width * 0.62))
    for index, (category, value) in enumerate(values.items()):
        center = left + slot_width * (index + 0.5)
        bar_top = bottom - int(plot_height * value / 100)
        x0 = int(center - bar_width / 2)
        x1 = x0 + bar_width
        draw.rounded_rectangle(
            (x0, bar_top, x1, bottom - 1),
            radius=7,
            fill=COLORS[index % len(COLORS)],
        )
        value_label = str(value)
        label_bounds = draw.textbbox((0, 0), value_label, font=_font(17))
        label_width = label_bounds[2] - label_bounds[0]
        draw.text(
            (center - label_width / 2, bar_top - 27),
            value_label,
            fill="#111827",
            font=_font(17),
        )
        category_bounds = draw.textbbox((0, 0), category, font=_font(15))
        category_width = category_bounds[2] - category_bounds[0]
        draw.text(
            (center - category_width / 2, bottom + 12),
            category,
            fill="#374151",
            font=_font(15),
        )
    draw.text((left, 565), "Value", fill="#4b5563", font=_font(15))
    return image


def generate_visual_task(task_type: str, seed: int) -> dict:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("The visual-task seed must be an integer.")
    if task_type not in VISUAL_TASK_CHOICES:
        raise ValueError(f"Unknown visual question: {task_type}")

    rng = random.Random(seed)
    categories = rng.sample(CATEGORIES, 5)
    sampled_values = rng.sample(range(15, 100, 5), len(categories))
    values = dict(zip(categories, sampled_values))
    ordered_values = list(values.items())

    if task_type == "Find the highest category":
        answer = max(values, key=values.get)
        question = "Which category has the highest value?"
        answer_type = "category"
    elif task_type == "Find the lowest category":
        answer = min(values, key=values.get)
        question = "Which category has the lowest value?"
        answer_type = "category"
    elif task_type == "Read a category's value":
        category = rng.choice(categories)
        answer = str(values[category])
        question = f"What value is shown for {category}?"
        answer_type = "number"
    else:
        first, second = rng.sample(categories, 2)
        answer = first if values[first] > values[second] else second
        question = f"Which category has the higher value: {first} or {second}?"
        answer_type = "category"

    return {
        "task_id": f"VIS-{seed}-{task_type.lower().replace(' ', '-')}",
        "seed": seed,
        "kind": task_type,
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
        "values": values,
        "image": _draw_chart(dict(ordered_values), seed),
    }


def verify_visual_answer(task: dict, response: str) -> Tuple[bool, str]:
    if not response or not response.strip():
        return False, "Enter an answer before checking the task."

    expected = str(task["answer"])
    if task["answer_type"] == "number":
        numbers = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", response)
        correct = any(float(number) == float(expected) for number in numbers)
    else:
        normalized = re.sub(r"[^a-z0-9]+", " ", response.casefold()).strip()
        correct = re.search(rf"\b{re.escape(expected.casefold())}\b", normalized) is not None

    if correct:
        return True, f"Correct. Verified answer: {expected}"
    return False, f"Not correct. Verified answer: {expected}"
