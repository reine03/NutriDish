"""Train the NutriDish classifier. Folder layout:
dataset/train/<class>/*.jpg, dataset/val/<class>/*.jpg, dataset/test/<class>/*.jpg
Class folders: tomato, egg, potato, carrot, cabbage, not_an_ingredient"""
import tensorflow as tf

IMG, BATCH, EPOCHS, LR = (224, 224), 16, 10, 1e-3   # record these in your report
ds = lambda s, shuffle: tf.keras.utils.image_dataset_from_directory(
    f"dataset/{s}", image_size=IMG, batch_size=BATCH, shuffle=shuffle)
train, val, test = ds("train", True), ds("val", False), ds("test", False)
names = train.class_names
open("labels.txt", "w").write("\n".join(names))

base = tf.keras.applications.MobileNetV2(input_shape=IMG + (3,), include_top=False, weights="imagenet")
base.trainable = False
model = tf.keras.Sequential([
    tf.keras.layers.Input(IMG + (3,)),
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.Rescaling(1 / 127.5, offset=-1),   # MobileNetV2 preprocessing, inside the model
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(len(names), activation="softmax"),
])
model.compile(tf.keras.optimizers.Adam(LR), "sparse_categorical_crossentropy", ["accuracy"])
hist = model.fit(train, validation_data=val, epochs=EPOCHS)
print("Test accuracy:", model.evaluate(test)[1])
model.save("model.keras")

import matplotlib.pyplot as plt   # training curve for the report
plt.plot(hist.history["accuracy"], label="train"); plt.plot(hist.history["val_accuracy"], label="val")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.savefig("training_curve.png", dpi=150)
