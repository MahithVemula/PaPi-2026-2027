#imports libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from pathlib import Path
from PIL import Image
from numpy import asarray, array, append
#sets up variables
dir = {0: "train", 1: "val", 2: "test"}
x_train = []
x_val=[]
x_test=[]
y_train = array([])
y_test = array([])
y_val = array([])
#appends data for keys
for i in range(3):
    if dir[i]=="train":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/Keys/train/data")
        for file in p_train.iterdir():
            with Image.open(file) as img:
                arr = asarray(img.convert("RGB").resize((32, 32)))
            x_train.append(arr)
            y_train = append(y_train, 1)
    elif dir[i]=="val":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/Keys/validation/data")
        for file in p_train.iterdir():
            with Image.open(file) as img:
                arr = asarray(img.convert("RGB").resize((32, 32)))
            x_val.append(arr)
            y_val = append(y_val, 1)
    elif dir[i]=="test":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/Keys/test/data")
        for file in p_train.iterdir():
            with Image.open(file) as img:
                arr = asarray(img.convert("RGB").resize((32, 32)))
            x_test.append(arr)
            y_test = append(y_test, 1)
#appends data for glasses
for i in range(3):
    if dir[i]=="train":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/Glasses/train/data")
        for file in p_train.iterdir():
            with Image.open(file) as img:
                arr = asarray(img.convert("RGB").resize((32, 32)))
            x_train.append(arr)
            y_train = append(y_train, 0)
    elif dir[i]=="val":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/Glasses/validation/data")
        for file in p_train.iterdir():
            with Image.open(file) as img:
                arr = asarray(img.convert("RGB").resize((32, 32)))
            x_val.append(arr)
            y_val = append(y_val, 0)
    elif dir[i]=="test":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/Glasses/test/data")
        for file in p_train.iterdir():
            with Image.open(file) as img:
                arr = asarray(img.convert("RGB").resize((32, 32)))
            x_test.append(arr)
            y_test = append(y_test, 0)
#normalises data
x_train = array(x_train, dtype="float32") / 255.0
x_val = array(x_val, dtype="float32") / 255.0
x_test = array(x_test, dtype="float32") / 255.0
#builds CNN
model = Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape = (32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation = "relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(2, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])#compiles CNN
history = model.fit(x_train, y_train, epochs=len(y_train), validation_data=(x_val, y_val))#fits it using training data
#saves CNN image classifier
model.save("image_classifier.keras")

from tensorflow import keras
model = keras.models.load_model("image_classifier.keras") #imports .keras file
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2) #tests it using testing data
print(f"Test accuracy: {test_acc * 100:.2f}%")

