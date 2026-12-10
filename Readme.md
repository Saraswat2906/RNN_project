# IMDB Movie Review Sentiment Classification using SimpleRNN

A TensorFlow/Keras `SimpleRNN` binary classifier that labels movie reviews as positive or negative, served through a Streamlit web application.

**Live Application:** [IMDB Sentiment Analyzer](https://rnnproject-gqwssg6yvytmjc3yg8mrdf.streamlit.app/)

---

## Overview

Movie reviews are unstructured text of varying length, and a feedforward network cannot use word order. Sentiment often depends on that order, for example negation and modifiers.

This project trains a recurrent model on the Keras IMDB dataset, limited to the top 10,000 words and fixed to 500 tokens per review. An `Embedding` layer feeds a `SimpleRNN` layer, which feeds a sigmoid output.

The trained model is exported to `model_record/weights/simple_rnn_imdb.h5` and deployed as a Streamlit app. It accepts free-text input and returns a sentiment label and raw probability score.

---

## Architecture and Workflow

```text
IMDB dataset (keras.datasets.imdb, num_words=10000)
        |
        v
pad_sequences (maxlen=500)
        |
        v
Sequential: Input(500) -> Embedding(10000, 128) -> SimpleRNN(128, relu) -> Dense(1, sigmoid)
        |
        |--> Callbacks: EarlyStopping, ModelCheckpoint, CSVLogger
        |--> Best weights (model_record/weights/best_wt.keras)
        |--> Exported model (model_record/weights/simple_rnn_imdb.h5)
        v
Streamlit Web App (app.py) -> Streamlit Community Cloud
```

---

## Repository Structure

```text
.
├── .gitignore
├── app.py                          # Streamlit app for real-time sentiment inference
├── embedding.ipynb                 # Standalone demo of one-hot encoding and Embedding layer output
├── Prediction.ipynb                # Loads the saved model and tests single-review inference
├── simplernn.ipynb                 # Data loading, padding, SimpleRNN training and export
├── Readme.md                       # Project documentation
└── model_record/
    ├── training_logs/
    │   └── training_log.csv        # Per-epoch metrics written by CSVLogger
    └── weights/
        ├── best_wt.keras           # Best checkpoint by val_loss
        └── simple_rnn_imdb.h5      # Exported model used for inference
```


---

## Implementation Details

### Training (`simplernn.ipynb`)

- Loads IMDB with `max_features=10000` and pads or truncates every review to `max_len=500` with `pad_sequences`.
- Builds a `Sequential` model: `Input(shape=(max_len,))`, `Embedding(max_features, 128)`, `SimpleRNN(128, activation='relu')`, `Dense(1, activation='sigmoid')`.
- Compiles with `optimizer='adam'`, `loss='binary_crossentropy'`, `metrics=['accuracy']`. Seed is set with `tf.keras.utils.set_random_seed(42)`.
- Trains for up to 100 epochs with `batch_size=32` and `validation_split=0.2`.
- Reloads `best_wt.keras` and saves it as `simple_rnn_imdb.h5`.

### Callbacks (`simplernn.ipynb`)

- `EarlyStopping`: monitors `val_loss`, `patience=30`, `restore_best_weights=True`.
- `ModelCheckpoint`: writes `model_record/weights/best_wt.keras`, `save_best_only=True` on `val_loss`.
- `CSVLogger`: appends epoch metrics to `model_record/training_logs/training_log.csv`.

### Standalone Inference (`Prediction.ipynb`)

- Loads `model_record/weights/simple_rnn_imdb.h5` and the IMDB `word_index`.
- `preprocess_text` lowercases and splits the review, maps each word with `word_index.get(word, 2) + 3`, and pads to 500 tokens.
- `predict_sentiment` returns `Positive` if the score is above 0.5, otherwise `Negative`, along with the raw score.

### Embedding Demo (`embedding.ipynb`)

- Encodes 7 sample sentences with `one_hot` (`voc_size=10000`) and pads to `sent_length=8`.
- Passes them through an untrained `Embedding(voc_size, 10)` model to show the output shape per token.
- Independent of the sentiment model. Used for learning and reference only.

### Web Application (`app.py`)

- Loads the model from `model_record/weights/simple_rnn_imdb.h5` and builds `word_index` from `imdb.get_word_index()`.
- Takes review text in a `text_area`. The `classify` button runs preprocessing and prediction.
- Displays the sentiment label and the prediction score.

---
## Application Interface

| Element          | Type        | Behavior                                         |
|------------------|-------------|--------------------------------------------------|
| `Movie Review`   | `text_area` | Free-text review input                           |
| `classify`       | Button      | Runs preprocessing and prediction                |
| `Sentiment`      | Output      | `Positive` if score > 0.5, otherwise `Negative`  |
| `Prediction Score` | Output    | Raw sigmoid output in the range 0 to 1           |

---

## Local Setup and Installation

The repository does not include a `requirements.txt`. Install the imported packages directly.

1. Clone the repository:

```bash
git clone <https://github.com/Saraswat2906/imdb-sentiment-simplernn.git>
cd <imdb-sentiment-simplernn>
```

2. Install dependencies:

```bash
pip install tensorflow numpy streamlit
```

3. Run the app locally from the project root:

```bash
streamlit run app.py
```

4. (Optional) Retrain the model:
   - Run `simplernn.ipynb` end to end. It creates `model_record/weights/` and `model_record/training_logs/` and exports `simple_rnn_imdb.h5`.
   - Run `Prediction.ipynb` to test inference on a single review.

---

## Engineering Notes

- **Train/serve consistency:** Inference must use `max_len=500`, the same `word_index`, and the same index offset (`+3`) that the Keras IMDB loader applies at training time.
- **Working directory:** Model paths are relative. Run `app.py` and the notebooks from the project root.
- **Deployment artifact:** The deployed app needs `model_record/weights/simple_rnn_imdb.h5` committed to the repository.
- **Dependencies:** Add a `requirements.txt` with pinned versions so Streamlit Community Cloud and local runs load the `.h5` file identically.

---

## Known Limitations

- `opt` (`Adam`, `learning_rate=0.01`, `clipnorm=1.0`) is defined in `simplernn.ipynb` but never used. `model.compile` receives the string `'adam'`, so default settings and no gradient clipping apply.
- Unknown words map to index 5 (`word_index.get(word, 2) + 3`), not the OOV index 2. They collide with a real vocabulary word.
- Words with an index of 10000 or more are not clipped at inference, which can exceed the `Embedding` input range.
- Preprocessing uses `lower().split()` only. Punctuation attached to a word (for example `great.`) prevents a vocabulary match.
- `SimpleRNN` with `relu` is prone to unstable gradients on 500-step sequences. Consider `LSTM` or `GRU` for better accuracy.
- Empty input is not validated in `app.py`. `decode_review` and `predict_sentiment` are defined but unused there, so the prediction logic is duplicated.
- The model is never evaluated on `X_test`. Reported metrics come only from the validation split.
- The commented-out resume-training block in `simplernn.ipynb` is dead code and can be removed.

---

## Evaluation

### Streamlit Output

![Streamlit Output](image.png)

### Project Flow
![Project Flow](image-1.png)
