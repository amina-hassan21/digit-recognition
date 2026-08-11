# Handwritten Digit Recognition (MNIST) — Beginner Mini Project

This is the project from the CodeWithHarry video, built with **scikit-learn**.
You train a computer to look at a picture of a handwritten number (0–9) and
tell you which digit it is. On the standard MNIST test images this model gets
about **96–97% correct**.

You do **not** need to be good at math. Just follow the steps below in order.

---

## 1. The big idea (read this once, it's short)

Computers don't "see" images — they see numbers. Every MNIST picture is
28 pixels wide by 28 pixels tall = **784 tiny squares**. Each square holds a
brightness number from 0 (black) to 255 (white). So one image = a list of 784
numbers.

We show a model tens of thousands of these number-lists together with the
correct answer ("this one is a 7", "this one is a 2"...). The model finds
patterns. Then, when we give it a **new** image it has never seen, it uses
those patterns to guess the digit. That "showing examples so it learns" step
is called **training**.

The model we use is a **Random Forest** — imagine a big committee of simple
yes/no question-askers ("decision trees") that each vote on the answer, and
the majority vote wins. It's beginner-friendly and needs no complicated setup.

---

## 2. What's in this folder (where everything lives)

```
digit-recognition/
├── train_model.py     <- Run FIRST. Trains the model, saves it to a file.
├── test_model.py      <- Run SECOND. Shows the model's guesses on real images.
├── draw_digit.py      <- OPTIONAL fun bonus. Draw a digit, model guesses it.
├── requirements.txt   <- The list of libraries to install.
├── predictions.png    <- An example of what test_model.py produces.
└── README.md          <- This file.
```

After you run `train_model.py`, a **new** file appears here automatically:

```
└── digit_model.joblib <- The trained "brain". Created for you. Don't edit it.
```

Keep all these files together in the **same folder**. That's the whole
"where to put what" — one folder, all files side by side.

---

## 3. Setup (do this once)

### Step A — Install Python
If you don't already have it, download Python from https://www.python.org/downloads/
(version 3.9 or newer). During install on Windows, **tick the box that says
"Add Python to PATH"**.

Check it worked by opening a terminal / command prompt and typing:
```
python --version
```
(If `python` doesn't work, try `python3`.)

### Step B — Open a terminal *inside this folder*
- **Windows:** open the `digit-recognition` folder in File Explorer, click the
  address bar, type `cmd`, press Enter.
- **Mac:** right-click the folder → "New Terminal at Folder".
- **VS Code (any OS):** open the folder, then Terminal → New Terminal.

### Step C — Install the libraries
In that terminal, run:
```
pip install -r requirements.txt
```
This installs scikit-learn (the machine learning), matplotlib (for showing
pictures), numpy (for the number-lists), joblib (to save the model) and
Pillow (for the drawing bonus). Wait for it to finish.

---

## 4. Run the project

### Step 1 — Train the model
```
python train_model.py
```
- The first time, it downloads the MNIST data (~15 MB — needs internet, only
  slow once).
- Then it trains. This takes roughly **30 seconds to 2 minutes** depending on
  your computer. It's normal for it to look "frozen" while it thinks.
- When it finishes you'll see something like `Accuracy on unseen test images:
  96.7%` and it creates the `digit_model.joblib` file.

### Step 2 — See it work
```
python test_model.py
```
A window pops up with 10 real handwritten digits and the model's guess above
each one (green = correct, red = wrong). It also saves that picture as
`predictions.png`. Close the window when done.

### Step 3 (optional) — Draw your own digit
```
python draw_digit.py
```
A little black box opens. Draw a digit with your mouse, click **Predict**, and
the model guesses what you drew. Click **Clear** to try again.
Tip: draw big and roughly centered, like the training images.

**That's the whole project. You did it.** 🎉

---

## 5. What each line group actually does

You don't need to memorize this, but here's the map so nothing feels magic.

**In `train_model.py`:**
- `fetch_openml("mnist_784")` → downloads the 70,000 images.
- `train_test_split(...)` → keeps 60,000 images to learn from and hides 10,000
  to test on. Testing on hidden images is how we know it truly learned instead
  of just memorizing.
- `RandomForestClassifier(...)` → creates the model (the committee of trees).
- `model.fit(X_train, y_train)` → **this single line is "the learning".**
- `accuracy_score(...)` → grades the model on the hidden images.
- `joblib.dump(model, "digit_model.joblib")` → saves the trained brain to disk.

**In `test_model.py`:**
- `joblib.load(...)` → loads the saved brain (no re-training needed).
- `model.predict(...)` → the model makes its guesses.
- `matplotlib` → draws the images with the guesses on top.

**In `draw_digit.py`:**
- `tkinter` → the little drawing window.
- your drawing is shrunk to 28×28 and turned into 784 numbers, then
  `model.predict(...)` guesses it — exactly the same format as the training
  images.

---

## 6. If something goes wrong

- **`ModuleNotFoundError: No module named 'sklearn'`** → you skipped the install.
  Run `pip install -r requirements.txt` again in this folder.
- **`python` is not recognized** → try `python3` instead of `python` (and
  `pip3` instead of `pip`).
- **"Could not find digit_model.joblib"** → run `python train_model.py` first;
  the test and draw scripts need the file it creates.
- **The download step fails / no internet** → MNIST needs to download once.
  Connect to the internet and run `train_model.py` again. After it succeeds
  once, it's cached and works offline.
- **The drawing model guesses wrong a lot** → that's expected sometimes; draw
  the digit large, centered, and with a thick stroke, similar to the MNIST
  training style.

---

## 7. Want to go further? (ideas to make it "yours")

- Change `n_estimators=100` to `200` in `train_model.py` and see if accuracy
  goes up (it trains a bit slower).
- Swap the model: try `from sklearn.neighbors import KNeighborsClassifier` and
  `model = KNeighborsClassifier()` to compare a different algorithm.
- Print a confusion matrix to see which digits get mixed up (e.g. 4 vs 9).
- These make great talking points when you present the mini project.
