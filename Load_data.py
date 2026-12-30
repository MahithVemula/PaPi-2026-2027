#loads dataset
import fiftyone.zoo as foz
#loading datasets in 70:20:10 split
try:
    dataset_train = foz.load_zoo_dataset(
        "open-images-v7",
        split="train",
        label_types=["detections"],
        classes=["Glasses"],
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
        classes=["Glasses"],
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
        classes=["Glasses"],
        max_samples=10,
        shuffle=True
    )
except:
    print("DONE")
print("Dataset loaded")#for conformation
