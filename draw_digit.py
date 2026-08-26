"""
draw_digit.py   (OPTIONAL BONUS - the fun part!)
------------------------------------------------
Opens a small window where YOU draw a digit with your mouse, and the model
guesses what you drew.

What this file does:
  1. Opens a black drawing box (like a tiny paint program).
  2. You draw a digit (0-9) with your mouse.
  3. Click "Predict" and the model tells you what it thinks you drew.
  4. Click "Clear" to try again.

Run it with:   python draw_digit.py
(You must run train_model.py first so 'digit_model.joblib' exists.)

Note: this uses 'tkinter', which comes built into Python, and 'Pillow' for
turning your drawing into an image the model understands.
"""

import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import joblib
import numpy as np
import os

# How big the drawing window is on screen (in pixels).
CANVAS_SIZE = 280   # 280 is exactly 10x the 28x28 that MNIST uses, which helps.


class DigitDrawer:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        root.title("Draw a digit (0-9)")

        # The visible drawing area.
        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black")
        self.canvas.grid(row=0, column=0, columnspan=3, padx=5, pady=5)

        # A hidden Pillow image we draw onto at the same time, so we can later
        # shrink it to 28x28 and feed it to the model. "L" = grayscale.
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        # When you hold the mouse and move, call self.paint.
        self.canvas.bind("<B1-Motion>", self.paint)

        # Buttons.
        tk.Button(root, text="Predict", command=self.predict).grid(
            row=1, column=0, sticky="ew", padx=5, pady=5)
        tk.Button(root, text="Clear", command=self.clear).grid(
            row=1, column=1, sticky="ew", padx=5, pady=5)
        tk.Button(root, text="Quit", command=root.quit).grid(
            row=1, column=2, sticky="ew", padx=5, pady=5)

        # A label to show the result.
        self.result = tk.Label(root, text="Draw a digit, then click Predict",
                               font=("Arial", 16))
        self.result.grid(row=2, column=0, columnspan=3, pady=5)

    def paint(self, event):
        # Draw a fat white dot wherever the mouse is (white on black, like MNIST).
        r = 10  # brush radius
        x, y = event.x, event.y
        self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=0)
        self.result.config(text="Draw a digit, then click Predict")

    def predict(self):
        # 1. Shrink our drawing down to 28x28, the size the model expects.
        img = self.image.resize((28, 28), Image.LANCZOS)

        # 2. Turn it into 784 numbers, same format as MNIST training data.
        arr = np.array(img).reshape(1, 784)

        # If the drawing is empty, don't bother.
        if arr.sum() == 0:
            self.result.config(text="Please draw something first!")
            return

        # 3. Ask the model.
        guess = self.model.predict(arr)[0]
        self.result.config(text=f"I think you drew: {guess}")


def main():
    if not os.path.exists("digit_model.joblib"):
        print("Could not find 'digit_model.joblib'.")
        print("Please run 'python train_model.py' first to create it.")
        return

    model = joblib.load("digit_model.joblib")
    root = tk.Tk()
    DigitDrawer(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
