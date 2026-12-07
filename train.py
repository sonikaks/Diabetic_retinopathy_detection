import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models

# -------------------------------------------------------
# SETTINGS
# -------------------------------------------------------
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10

TRAIN_PATH = "data/train"
VAL_PATH = "data/val"

# -------------------------------------------------------
# LOAD DATASET
# -------------------------------------------------------
print("Loading datasets...\n")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,      # IMPORTANT for confusion matrix
    label_mode="int"
)

class_names = train_ds.class_names
print("Classes:", class_names, "\n")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# -------------------------------------------------------
# BUILD MODEL
# -------------------------------------------------------
print("Building CNN Model...\n")

base_model = EfficientNetB0(
    weights=None,
    include_top=False,
    input_shape=IMAGE_SIZE + (3,)
)
base_model.trainable = True

model = models.Sequential([
    layers.Rescaling(1/255),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------------------------------
# TRAINING
# -------------------------------------------------------
print("\n================ TRAINING STARTED ================\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
)

print("\n================ TRAINING COMPLETED ================\n")

# -------------------------------------------------------
# ACCURACY & LOSS PLOTS
# -------------------------------------------------------
acc     = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss     = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(10, 4))

# Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Train Acc')
plt.plot(epochs_range, val_acc, label='Val Acc')
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

# Loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Train Loss')
plt.plot(epochs_range, val_loss, label='Val Loss')
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# -------------------------------------------------------
# CONFUSION MATRIX
# -------------------------------------------------------
print("\nGenerating predictions for Confusion Matrix...\n")

y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(labels.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

cm = confusion_matrix(y_true, y_pred)
cr = classification_report(y_true, y_pred, target_names=class_names)

print("============== CONFUSION MATRIX ==============\n")
print(cm)

print("\n============== CLASSIFICATION REPORT ==============\n")
print(cr)

# -------------------------------------------------------
# CONFUSION MATRIX PLOT
# -------------------------------------------------------
plt.figure(figsize=(7, 6))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45)
plt.yticks(tick_marks, class_names)

thresh = cm.max() / 2
for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, cm[i, j],
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()

print("\nDone.\n")
