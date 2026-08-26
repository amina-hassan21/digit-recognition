"""
train_model.py
--------------
STEP 1 of the project: teach the computer to recognise handwritten digits.

What this file does, in plain English:
  1. Downloads the famous MNIST dataset (70,000 tiny pictures of handwritten
     digits 0-9, each 28x28 pixels).
  2. Splits it into a "training" set (used to teach the model) and a
     "testing" set (used to check how well it learned).
  3. Trains a scikit-learn model (a Random Forest) on the training set.
  4. Checks the accuracy on the testing set.
  5. Saves the trained model to a file called "digit_model.joblib" so the
     other scripts can use it without training all over again.

You only need to run this ONCE. After that the saved model is reused.
Run it with:   python train_model.py
"""

# ---- 1. Import the tools we need -------------------------------------------
# These come from the libraries you installed with requirements.txt.
from sklearn.datasets import fetch_openml      # to download MNIST
from sklearn.ensemble import RandomForestClassifier  # our machine-learning model
from sklearn.model_selection import train_test_split  # to split data
from sklearn.metrics import accuracy_score     # to measure how good we are
import joblib                                  # to save the trained model
import numpy as np


def main():
    # ---- 2. Load the data --------------------------------------------------
    # The first time you run this, it downloads ~15 MB and caches it, so the
    # next runs are fast. `as_frame=False` gives us plain NumPy arrays, which
    # are easier for a beginner to reason about.
    print("Downloading MNIST data (only slow the first time)...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)

    X = mnist.data          # the images: 70,000 rows, each with 784 numbers
    y = mnist.target        # the correct answers: '0','1',...'9' as text

    # The labels come as text like '5'. Turn them into whole numbers.
    y = y.astype(np.uint8)

    # Each image is stored as a flat list of 784 pixel brightness values
    # (28 x 28 = 784). Each value is 0 (black) to 255 (white).
    print(f"Loaded {X.shape[0]} images, each with {X.shape[1]} pixels.")

    # ---- 3. Split into training and testing sets ---------------------------
    # We teach the model on 60,000 images and secretly hold back 10,000
    # images to test it on data it has never seen. random_state makes the
    # split the same every time so your results are repeatable.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=10000, random_state=42
    )
    print(f"Training on {len(X_train)} images, testing on {len(X_test)}.")

    # ---- 4. Create and train the model -------------------------------------
    # A Random Forest is a bunch of "decision trees" that vote on the answer.
    # It is a great beginner model: accurate, and it needs no fancy setup.
    # n_estimators = how many trees. More = a bit better but slower.
    # n_jobs=-1 tells it to use all your CPU cores so training is faster.
    print("Training the model... (this can take 1-2 minutes, please wait)")
    model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)   # <-- this line is where the "learning" happens

    # ---- 5. Check how well it learned --------------------------------------
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nDone! Accuracy on unseen test images: {accuracy * 100:.2f}%")

    # ---- 6. Save the trained model to disk ---------------------------------
    # This writes a file so test_model.py and draw_digit.py can load the
    # already-trained model instead of training again.
    joblib.dump(model, "digit_model.joblib")
    print("Saved the trained model to 'digit_model.joblib'.")


# This standard Python line means: only run main() when you execute this file
# directly (python train_model.py), not when another file imports it.
if __name__ == "__main__":
    main()
