import os
import pandas as pd

# dataset_path = "C:\Users\Vaishnavi\Downloads\Sign-Language-Recognition-master\Sign-Language-Recognition-master\dataset\train_set"
# dataset_path = r"C:\Users\Vaishnavi\Downloads\Sign-Language-Recognition-master\Sign-Language-Recognition-master\dataset\train_set"
dataset_path = "C:\\Users\\Vaishnavi\\Downloads\\Sign-Language-Recognition-master\\Sign-Language-Recognition-master\\dataset\\train_set"

data = []

for label in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, label)
    if os.path.isdir(class_path):
        for img in os.listdir(class_path):
            data.append([os.path.join(label, img), label])

df = pd.DataFrame(data, columns=["filename", "label"])
df.to_csv("sign_mnist_train.csv", index=False)
