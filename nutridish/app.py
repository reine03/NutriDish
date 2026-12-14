"""NutriDish prototype: photo -> model -> recipe card (Gradio)."""
import os
import random
import numpy as np
import pandas as pd
import gradio as gr
from PIL import Image

MODEL_PATH = "model.keras"
LABELS_PATH = "labels.txt"
IMG_SIZE = (224, 224)
CONF_THRESHOLD = 0.60          # below this we ask for a new photo
NOT_INGREDIENT = "not_an_ingredient"

recipes = pd.read_csv("recipes.csv")

# ---- load model (falls back to demo mode so the UI can be tested) ----
model, DEMO = None, True
if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)
    DEMO = False
if os.path.exists(LABELS_PATH):
    labels = [l.strip() for l in open(LABELS_PATH) if l.strip()]
else:
    labels = ["cabbage", "carrot", "egg", NOT_INGREDIENT, "potato", "tomato"]


def predict(img: Image.Image):
    if DEMO:  # no trained model yet: random guess, for UI testing only
        probs = np.random.dirichlet(np.ones(len(labels)) * 0.3)
        return probs
    x = np.array(img.convert("RGB").resize(IMG_SIZE), dtype="float32")
    x = np.expand_dims(x, 0)       # train.py puts preprocessing inside the model
    return model.predict(x, verbose=0)[0]


def recipe_cards(ingredient):
    md = ""
    for _, r in recipes[recipes.ingredient == ingredient].iterrows():
        md += (f"### {r.dish}\n**Rough cost per serving:** about ₱{r.cost_php}\n\n"
               f"**Ingredients:** {r.ingredients}\n\n**Steps:** {r.steps}\n\n---\n")
    return md


def run(img):
    if img is None:
        return "Please upload or take a photo first.", ""
    probs = predict(img)
    i = int(np.argmax(probs))
    label, conf = labels[i], float(probs[i])
    banner = "⚠️ DEMO MODE: no trained model found, so this result is random.\n\n" if DEMO else ""
    if label == NOT_INGREDIENT or conf < CONF_THRESHOLD:
        return (banner + f"Not sure what this is (best guess: {label.replace('_', ' ')}, "
                f"{conf:.0%}). Please retake the photo of one ingredient on a plain background."), ""
    return banner + f"**{label.capitalize()}** ({conf:.0%} confident)", recipe_cards(label)


with gr.Blocks(title="NutriDish") as demo:
    gr.Markdown("# 🥗 NutriDish\nTake a photo of a tomato, egg, potato, carrot or cabbage "
                "and get Filipino home dish ideas with a rough cost per serving.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", sources=["upload", "webcam"], label="Ingredient photo")
            btn = gr.Button("What can I cook?", variant="primary")
        with gr.Column():
            out_label = gr.Markdown(label="Result")
            out_recipes = gr.Markdown(label="Recipes")
    btn.click(run, inp, [out_label, out_recipes])

if __name__ == "__main__":
    demo.launch()
