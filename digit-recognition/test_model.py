"""
test_model.py
-------------
STEP 2 of the project: use the trained model to make predictions and SEE them.

What this file does:
  1. Loads the model you saved in train_model.py.
  2. Grabs a few real MNIST test images.
  3. Asks the model what digit each image is.
  4. Shows the images in a window with the model's guess on top, so you can
     see with your own eyes whether it got them right.

Run it with:   python test_model.py
(You must run train_model.py first, so that 'digit_model.joblib' exists.)
"""

from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import joblib
import numpy as np
import os


def main():
    # ---- 1. Make sure the model exists -------------------------------------
    if not os.path.exists("digit_model.joblib"):
        print("Could not find 'digit_model.joblib'.")
        print("Please run 'python train_model.py' first to create it.")
        return

    # ---- 2. Load the trained model -----------------------------------------
    print("Loading the trained model...")
    model = joblib.load("digit_model.joblib")

    # ---- 3. Load some images to test on ------------------------------------
    print("Loading a few test images...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist.data
    y = mnist.target.astype(np.uint8)

    # Pick 10 images from near the end of the dataset (the model was not
    # trained specifically to memorise these particular ones).
    sample_images = X[-10:]     # the last 10 images (each is 784 numbers)
    true_labels = y[-10:]       # their correct answers

    # ---- 4. Ask the model to predict ---------------------------------------
    predictions = model.predict(sample_images)

    # ---- 5. Show the pictures with the predictions -------------------------
    # We make a grid of 2 rows x 5 columns = 10 little pictures.
    plt.figure(figsize=(10, 5))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        # Each image is a flat list of 784 numbers; reshape back to 28x28 to
        # display it as an actual picture.
        image = sample_images[i].reshape(28, 28)
        plt.imshow(image, cmap="gray")
        # Green title if correct, red if wrong.
        correct = predictions[i] == true_labels[i]
        color = "green" if correct else "red"
        plt.title(f"Guess: {predictions[i]}", color=color)
        plt.axis("off")

    plt.tight_layout()
    print("Showing predictions. Close the window to finish.")
    # Save the picture too, so you have it even if the pop-up window is tricky.
    plt.savefig("predictions.png", dpi=100)
    print("Also saved the result as 'predictions.png'.")
    plt.show()


if __name__ == "__main__":
    main()
