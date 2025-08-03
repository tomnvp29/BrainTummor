import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras import layers, models
from tensorflow.keras.metrics import Precision, Recall
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import gc
import tensorflow.keras.backend as K
import cv2
# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Kiểm tra GPU
print("GPU available:", tf.config.list_physical_devices('GPU'))

# Tải dữ liệu
data = np.load("processed_data.npz", allow_pickle=True)
x_train = tf.keras.applications.efficientnet.preprocess_input(data['x_train'])
x_val = tf.keras.applications.efficientnet.preprocess_input(data['x_val'])
x_test = tf.keras.applications.efficientnet.preprocess_input(data['x_test'])
y_train = to_categorical(data['y_train'])
y_val = to_categorical(data['y_val'])
y_test = to_categorical(data['y_test'])
class_names = data['label_classes']

# Tính trọng số lớp
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced', classes=np.unique(np.argmax(y_train, axis=1)),
                                     y=np.argmax(y_train, axis=1))
class_weights = dict(enumerate(class_weights))

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)


# CBAM Block
def cbam_block(inputs, reduction_ratio=0.5):
    channels = inputs.shape[-1]
    """Chanel Attention"""
    avg_pool = layers.GlobalAveragePooling2D()(inputs)
    max_pool = layers.GlobalMaxPooling2D()(inputs)

    shared_dense1 = layers.Dense(int(channels * reduction_ratio), activation='relu')
    shared_dense2 = layers.Dense(channels, activation='relu')
    avg_out = shared_dense2(shared_dense1(avg_pool))
    max_out = shared_dense2(shared_dense1(max_pool))

    attn = layers.Activation('sigmoid')(layers.Add()([avg_out, max_out]))
    attn = layers.Reshape((1, 1, channels))(attn)

    scale = layers.Multiply()([inputs, attn])
    """Spatial Attention"""
    spatial = layers.Conv2D(1, kernel_size=1, activation='sigmoid', use_bias=False)(scale)
    return layers.Multiply()([scale, spatial])

# Mô hình Encoder-Decoder
def EncoderDecoder_CBAM():
    # Encoder: EfficientNetB0
    base = EfficientNetB0(include_top=False, input_shape=(224, 224, 3))
    for layer in base.layers[:50]:  # Đóng băng 50 tầng đầu
        layer.trainable = False
    print(f"Số layer của EfficientNetB0: {len(base.layers)}")
    # Lấy output của encoder
    x = base.output  # Shape: (7, 7, 1280) for EfficientNetB0

    # CBAM sau encoder
    x = cbam_block(x)

    # Decoder: Tăng kích thước không gian bằng Conv2DTranspose
    x = layers.Conv2DTranspose(512, (3, 3), strides=(2, 2), padding='same', activation='relu')(
        x)  # Shape: (14, 14, 512)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)
    x = layers.Conv2DTranspose(128, (3, 3), strides=(2, 2), padding='same', activation='relu')(
        x)  # Shape: (28, 28, 128)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)

    # CBAM sau decoder
    x = cbam_block(x)

    # Phân loại
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.7)(x)  # Thêm dropout để tránh overfitting
    output = layers.Dense(units=4, activation='softmax')(x)

    return models.Model(inputs=base.input, outputs=output)


# Biên dịch mô hình
K.clear_session()
gc.collect()
model = EncoderDecoder_CBAM()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='categorical_crossentropy',
              metrics=['accuracy', Precision(), Recall()])

# Callback
callbacks = [
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-5),
    EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
]

# Huấn luyện
history = model.fit(
    datagen.flow(x_train, y_train), batch_size=16,
    epochs=25,
    validation_data=(x_val, y_val),
    class_weight=class_weights,
    callbacks=callbacks
)

# Đánh giá
loss, acc, prec, rec = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}")
y_pred = np.argmax(model.predict(x_test), axis=1)
y_true = np.argmax(y_test, axis=1)
print(classification_report(y_true, y_pred, target_names=class_names))


# Vẽ biểu đồ
def plot_training_history(history):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()


plot_training_history(history)
plot_confusion_matrix(y_true, y_pred, class_names)