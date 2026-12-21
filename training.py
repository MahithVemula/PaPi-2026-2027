#loads libraries
import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from PIL import Image
from numpy import asarray, array, append
dir = {0: "train", 1: "val", 2: "test"}
x_train = array([])
x_val=array([])
x_test=array([])
y_train = array([])
y_test = array([])
y_val = array([])
for i in range(3): #iterates through train/validation/test data split
    if dir[i]=="train":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/train/data")
        for file in p_train.iterdir():
            img = Image.open(file)
            arr = asarray(img)
            x_train = append(x_train, arr)#appends image array to x_variables
            y_train = append(y_train, "Key")
    elif dir[i]=="val":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/validation/data")
        for file in p_train.iterdir():
            img = Image.open(file)
            arr = asarray(img)
            x_val = append(x_val, arr)
            y_val = append(y_val, "Key")#appends class to y_variables
    elif dir[i]=="test":
        p_train = Path(r"/home/mahithvemula/Documents/Coding Projects/PAPI2026/data/test/data")
        for file in p_train.iterdir():
            img = Image.open(file)
            arr = asarray(img)
            x_test = append(x_test, arr)
            y_test = append(y_test, "Key")
#for testing purposes
print(x_val)
print(x_train)
print(y_test)
print(y_train)
                
                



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
