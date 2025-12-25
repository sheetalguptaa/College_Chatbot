import json
import random
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder

# Flask app
app = Flask(__name__)

# Load intents
with open("intents.json") as file:
    data = json.load(file)

sentences = []
labels = []
responses = {}

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        sentences.append(pattern)
        labels.append(intent["tag"])
    responses[intent["tag"]] = intent["responses"]

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(sentences)
sequences = tokenizer.texts_to_sequences(sentences)
padded_sequences = pad_sequences(sequences, padding="post")

# Label encoding
encoder = LabelEncoder()
encoded_labels = encoder.fit_transform(labels)

# Model
model = Sequential()
model.add(Embedding(input_dim=1000, output_dim=16, input_length=padded_sequences.shape[1]))
model.add(LSTM(32))
model.add(Dense(len(set(labels)), activation="softmax"))

model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.fit(padded_sequences, encoded_labels, epochs=200, verbose=0)

# Chatbot response function
def chatbot_response(text):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, padding="post", maxlen=padded_sequences.shape[1])
    prediction = model.predict(pad, verbose=0)
    tag = encoder.inverse_transform([np.argmax(prediction)])
    return random.choice(responses[tag[0]])

# Routes
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json["message"]
    reply = chatbot_response(user_msg)
    return jsonify({"response": reply})

if __name__ == "__main__":
    app.run(debug=True)
