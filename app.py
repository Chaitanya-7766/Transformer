import streamlit as st
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Transformer - Text Classifier", layout="centered")
st.title("🔀 Transformer (Built from Scratch)")
st.markdown("A minimal Transformer encoder built with Keras, classifying text sentiment.")

texts = [
    "i love this product it is amazing", "absolutely wonderful experience",
    "best purchase i have ever made", "this is fantastic and great quality",
    "i am very happy with this",
    "this is terrible and awful", "worst experience of my life",
    "i hate this product so much", "completely disappointed and unhappy",
    "this is a waste of money",
]
labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
label_map = {1: "😊 Positive", 0: "😞 Negative"}

MAX_LEN = 10
VOCAB_SIZE = 1000
EMBED_DIM = 32

# ----------------------------------------------------------------------
# 1. Dataset Preview
# ----------------------------------------------------------------------
st.header("📊 Dataset Preview")
st.markdown("The Transformer is trained on this small labeled dataset of sentences:")
df = pd.DataFrame({"Sentence": texts, "Label": [label_map[l] for l in labels]})
st.dataframe(df, use_container_width=True)


class TransformerBlock(keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, **kwargs):
        super().__init__(**kwargs)
        self.att = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            keras.layers.Dense(ff_dim, activation="relu"),
            keras.layers.Dense(embed_dim),
        ])
        self.norm1 = keras.layers.LayerNormalization()
        self.norm2 = keras.layers.LayerNormalization()

    def call(self, inputs):
        attn_output = self.att(inputs, inputs)
        out1 = self.norm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        return self.norm2(out1 + ffn_output)


# ----------------------------------------------------------------------
# 2. Model Training
# ----------------------------------------------------------------------
st.header("🏋️ Model Training")


@st.cache_resource
def train_model():
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    seqs = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(seqs, maxlen=MAX_LEN, padding="post")

    inputs = keras.Input(shape=(MAX_LEN,))
    embed = keras.layers.Embedding(VOCAB_SIZE, EMBED_DIM)(inputs)
    transformer_out = TransformerBlock(EMBED_DIM, num_heads=2, ff_dim=32)(embed)
    pooled = keras.layers.GlobalAveragePooling1D()(transformer_out)
    output = keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = keras.Model(inputs, output)

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    history = model.fit(padded, np.array(labels), epochs=40, verbose=0)
    return model, tokenizer, history.history["accuracy"][-1]


with st.spinner("Training Transformer encoder..."):
    model, tokenizer, train_acc = train_model()

st.success(f"Transformer model trained successfully! Final training accuracy: {train_acc * 100:.2f}%")


def predict(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
    pred = model.predict(padded, verbose=0)[0][0]
    label = label_map[1] if pred > 0.5 else label_map[0]
    confidence = pred if pred > 0.5 else 1 - pred
    return label, confidence


# ----------------------------------------------------------------------
# 3. Output - Old Data vs New Data Comparison
# ----------------------------------------------------------------------
st.header("🔮 Output")
st.markdown("Compare a prediction on an **existing dataset sentence** (old data) with a prediction on **your own sentence** (new data).")

old_text = st.selectbox("Pick a sentence from the training dataset:", texts, index=0)
new_text = st.text_area("Enter your own new sentence:", "i really love this amazing product")

if st.button("Compare Predictions"):
    old_label, old_conf = predict(old_text)
    new_label, new_conf = predict(new_text)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📁 Old Data (Dataset)")
        st.write(f"**Sentence:** {old_text}")
        st.write(f"**Prediction:** {old_label}")
        st.write(f"**Confidence:** {old_conf:.2f}")
    with col2:
        st.subheader("🆕 New Data (Your Input)")
        st.write(f"**Sentence:** {new_text}")
        st.write(f"**Prediction:** {new_label}")
        st.write(f"**Confidence:** {new_conf:.2f}")
