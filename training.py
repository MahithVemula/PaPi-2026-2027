#loads libraries
import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import os
from PIL import Image
from numpy import asarray, array, append
dir = {0: "train", 1: "val", 2: "test"}
x_text, x_val, x_train, y_test, y_val, y_train = array([])
for i in range(3):
    if dir[i]=="train":
        p_train = Path(r"")
            for file in p_train.iterdir():
                img = Image.open(file)
                arr = asarray(img)
                append(x_train, arr)
                
                



#add script to search through training and testing data, use cv2 to convert to np arrays, add to x_train and x_test
x_train = np.array([])
x_test= np.array([])
y_train = np.array([])
y_test = np.array([])

ytrain_definition={"Key": 1, "Mobile phone": 2, "Headphones": 3}#remotes, 

x_train, x_test = x_train/255.0, x_test/255.0

model = Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape = (32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation = "relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(5, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

history = model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test))

model.save("image_classifier.keras")
