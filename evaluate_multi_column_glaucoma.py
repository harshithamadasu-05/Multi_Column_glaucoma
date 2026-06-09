import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def plot_confusion_matrix(cm, classes, title='Confusion Matrix', cmap=plt.cm.Blues, output_path=None):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    fmt = 'd'
    thresh = cm.max() / 2.0
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment='center',
                 color='white' if cm[i, j] > thresh else 'black')

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
    else:
        plt.show()
    plt.close()


def evaluate_model(model_path, test_dir, target_size=(256, 256), batch_size=1, output_dir='eval_outputs'):
    os.makedirs(output_dir, exist_ok=True)

    model = load_model(model_path)
    print('Loaded model:', model_path)
    model.summary()

    datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_generator = datagen.flow_from_directory(
        test_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False,
    )

    y_true = []
    y_pred = []
    y_prob = []

    steps = test_generator.n // test_generator.batch_size
    if test_generator.n % test_generator.batch_size != 0:
        steps += 1

    for _ in range(steps):
        x_batch, y_batch = test_generator.next()
        predictions = model.predict(x_batch)
        prob = predictions.ravel().tolist()
        pred_label = [int(round(p)) for p in prob]
        y_true.extend(y_batch.astype(int).ravel().tolist())
        y_pred.extend(pred_label)
        y_prob.extend(prob)

    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=['normal', 'glaucoma'])

    print('Confusion Matrix:\n', cm)
    print('Accuracy:', acc)
    print('Classification Report:\n', report)

    with open(os.path.join(output_dir, 'evaluation_report.txt'), 'w') as f:
        f.write(f'Model: {model_path}\n')
        f.write(f'Test directory: {test_dir}\n')
        f.write(f'Number of test images: {len(y_true)}\n')
        f.write(f'Accuracy: {acc:.4f}\n\n')
        f.write('Confusion Matrix:\n')
        f.write(np.array2string(cm))
        f.write('\n\n')
        f.write('Classification Report:\n')
        f.write(report)

    plot_confusion_matrix(
        cm,
        classes=['normal', 'glaucoma'],
        title='Glaucoma Test Confusion Matrix',
        output_path=os.path.join(output_dir, 'confusion_matrix.png'),
    )

    return {
        'confusion_matrix': cm,
        'accuracy': acc,
        'classification_report': report,
        'true_labels': y_true,
        'predictions': y_pred,
        'probabilities': y_prob,
    }


if __name__ == '__main__':
    # Update these paths to your model and test folder structure
    model_file = r'path\to\multi_column_glaucoma_best.h5'
    test_folder = r'path\to\test'

    results = evaluate_model(model_file, test_folder)
    print('Evaluation finished. Results saved in eval_outputs/')
