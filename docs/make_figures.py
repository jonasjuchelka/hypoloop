"""Builds the X-ray figures for the README from local files (Pillow only, a few seconds).

Inputs (all local, none are committed):
  datatest/grid_pneumothorax.png    written by datatest/01_check_data.py
  datatest/feasibility_neurons.png  written by datatest/03_feasibility.py
  out/grids/n<neuron>.png           written by pipeline/05_name.py
  out/concepts.json                 written by pipeline/05_name.py (optional, for the names)
Outputs: docs/img/dataset.jpg, docs/img/concept_n<neuron>.jpg, docs/img/early_neuron.jpg

Run from the repo root:  python docs/make_figures.py
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "img")
TILE = 224
BG, FG, MUTED, RED = (17, 17, 17), (240, 240, 240), (160, 160, 160), (230, 57, 70)

# Names from the run, used if out/concepts.json is missing.
NAMES = {360: "Asymmetric lung opacity or pleural abnormality",
         445: "Low contrast, washed-out gray image"}
CONCEPTS = [360, 445]

FONTS = ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
         "/Library/Fonts/Arial.ttf", "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
BOLD = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] + FONTS


def font(size, bold=False):
    for path in (BOLD if bold else FONTS):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def need(path):
    if not os.path.exists(path):
        sys.exit(f"missing {os.path.relpath(path, ROOT)}; run the stage that writes it first")
    return Image.open(path).convert("RGB")


def save(img, name):
    path = os.path.join(IMG, name)
    img.save(path, quality=88, optimize=True)
    print(f"wrote docs/img/{name}  {img.width}x{img.height}  {os.path.getsize(path) // 1024} KB")


def dataset():
    """32 NIH X-rays: top 16 pneumothorax, bottom 16 no finding, split with labels."""
    g = need(os.path.join(ROOT, "datatest", "grid_pneumothorax.png"))
    w, half = g.width, 2 * TILE
    head, gap = 100, 36
    c = Image.new("RGB", (w, 2 * (head + half) + gap), BG)
    d = ImageDraw.Draw(c)
    for k, (label, note, color) in enumerate([("Pneumothorax", "16 X-rays from NIH ChestX-ray14", RED),
                                              ("No finding", "16 X-rays from the same dataset", FG)]):
        y = k * (head + half + gap)
        d.text((6, y + 22), label, font=font(56, bold=True), fill=color)
        d.text((6 + d.textlength(label, font=font(56, bold=True)) + 24, y + 38), note, font=font(38), fill=MUTED)
        c.paste(g.crop((0, k * half, w, (k + 1) * half)), (0, y + head))
    save(c, "dataset.jpg")


def concept(j, names):
    """One neuron as Claude saw it: 16 X-rays where it fires most, 16 where it is silent."""
    g = need(os.path.join(ROOT, "out", "grids", f"n{j}.png"))
    side = 4 * TILE                      # pipeline/05_name.py: two 4x4 panels, 40 px header, 24 px gap
    on, off = g.crop((0, 40, side, 40 + side)), g.crop((side + 24, 40, 2 * side + 24, 40 + side))
    head, sub, gap = 104, 80, 24
    c = Image.new("RGB", (2 * side + gap, head + sub + side), BG)
    d = ImageDraw.Draw(c)
    d.text((6, 22), f"Neuron {j}", font=font(54, bold=True), fill=FG)
    x = 6 + d.textlength(f"Neuron {j}", font=font(54, bold=True)) + 24
    d.text((x, 36), f"Claude: “{names.get(j, '?')}”", font=font(38), fill=MUTED)
    d.text((6, head + 14), "Fires most", font=font(46, bold=True), fill=RED)
    d.text((side + gap + 6, head + 14), "Silent", font=font(46, bold=True), fill=FG)
    c.paste(on, (0, head + sub))
    c.paste(off, (side + gap, head + sub))
    save(c, f"concept_n{j}.jpg")


def early_neuron():
    """Row 2 of the first feasibility run: the 8 X-rays one neuron fired on most."""
    g = need(os.path.join(ROOT, "datatest", "feasibility_neurons.png"))
    row = g.crop((0, TILE, g.width, 2 * TILE))
    head = 100
    c = Image.new("RGB", (g.width, head + TILE), BG)
    d = ImageDraw.Draw(c)
    d.text((6, 22), "First test run", font=font(54, bold=True), fill=FG)
    d.text((6 + d.textlength("First test run", font=font(54, bold=True)) + 24, 36),
           "top 8 X-rays of a pneumothorax neuron", font=font(38), fill=MUTED)
    c.paste(row, (0, head))
    save(c, "early_neuron.jpg")


def main():
    os.makedirs(IMG, exist_ok=True)
    names = dict(NAMES)
    path = os.path.join(ROOT, "out", "concepts.json")
    if os.path.exists(path):
        names.update({int(c["neuron"]): c["name"] for c in json.load(open(path)) if c.get("name")})
    dataset()
    for j in CONCEPTS:
        concept(j, names)
    early_neuron()


if __name__ == "__main__":
    main()
