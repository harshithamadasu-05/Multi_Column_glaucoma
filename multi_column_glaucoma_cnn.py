import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Flatten,
    Dense,
    Dropout,
    concatenate,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping


def build_multi_column_model(input_shape=(256, 256, 3)):
    """Build a multi-column CNN for binary glaucoma detection."""
    inp = Input(shape=input_shape)

    def column_block(x, filters, kernel_size):
        x = Conv2D(filters, kernel_size, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        x = Conv2D(filters * 2, kernel_size, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        x = Conv2D(filters * 2, kernel_size, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        return Flatten()(x)

    col1 = column_block(inp, 32, (3, 3))
    col2 = column_block(inp, 32, (5, 5))
    col3 = column_block(inp, 32, (7, 7))

    merged = concatenate([col1, col2, col3])
    x = Dense(512, activation='relu')(merged)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.4)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=inp, outputs=output)
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )
    return model


def get_data_generators(
    train_dir,
    val_dir,
    test_dir=None,
    target_size=(256, 256),
    batch_size=32,
):
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_data = train_gen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
    )
    val_data = val_gen.flow_from_directory(
        val_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
    )

    test_data = None
    if test_dir is not None:
        test_data = val_gen.flow_from_directory(
            test_dir,
            target_size=target_size,
            batch_size=1,
            class_mode='binary',
            shuffle=False,
        )

    return train_data, val_data, test_data


def plot_history(history, output_dir=None):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='train')
    plt.plot(history.history['val_accuracy'], label='val')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'training_history.png'))
    else:
        plt.show()


def main():
    # Update these folder paths for your dataset
    train_dir = r'path\to\train'
    val_dir = r'path\to\val'
    test_dir = r'path\to\test'

    model = build_multi_column_model(input_shape=(256, 256, 3))
    model.summary()

    train_data, val_data, test_data = get_data_generators(
        train_dir,
        val_dir,
        test_dir=test_dir,
        target_size=(256, 256),
        batch_size=32,
    )

    checkpoint = ModelCheckpoint(
        'multi_column_glaucoma_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
    )
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        train_data,
        epochs=60,
        validation_data=val_data,
        callbacks=[checkpoint, early_stop],
    )

    plot_history(history, output_dir='plots')

    if test_data is not None:
        test_loss, test_acc = model.evaluate(test_data)
        print(f'Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}')


if __name__ == '__main__':
    main()
