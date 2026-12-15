#loads libraries
import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import fiftyone.zoo as foz
import warnings
warnings.filterwarnings("ignore")

#loads dataset
import fiftyone.zoo as foz
#loading datasets in 70:20:10 split
try:
    dataset_train = foz.load_zoo_dataset(
        "open-images-v7",
        split="train",
        label_types=["detections"],
        classes=["Key"],
        max_samples=70,
        shuffle=True
    )
except:
    print("DONE")
try:
    dataset_validation = foz.load_zoo_dataset(
        "open-images-v7",
        split="validation",
        label_types=["detections"],
        classes=["Key"],
        max_samples=20,
        shuffle=True
    )  
except:
    print("DONE")
try:
    dataset_test = foz.load_zoo_dataset(
        "open-images-v7",
        split="test",
        label_types=["detections"],
        classes=["Key"],
        max_samples=10,
        shuffle=True
    )
except:
    print("DONE")
print("Dataset loaded")#for conformation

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
