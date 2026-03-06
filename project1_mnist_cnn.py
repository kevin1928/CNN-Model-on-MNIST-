
# ========================
# Configuration
# ========================
USE_TENSORFLOW = False  # Set to True if you have TensorFlow installed

# ========================
# 1. Import Libraries
# ========================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Try TensorFlow, fall back to scikit-learn
if USE_TENSORFLOW:
    try:
        from tensorflow import keras
        from tensorflow.keras import layers, models
        from tensorflow.keras.datasets import mnist
        from tensorflow.keras.utils import to_categorical
        USING_TF = True
        print("✅ Using TensorFlow/Keras CNN")
    except ImportError:
        USING_TF = False
        print("⚠️  TensorFlow not available. Using scikit-learn Neural Network.")
else:
    USING_TF = False

if not USING_TF:
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    print("🔧 Using scikit-learn MLPClassifier (Neural Network)")


# ========================
# 2. Load and Explore Data
# ========================
def load_and_explore_data():
    """Load the MNIST dataset and display basic statistics."""
    print("\n" + "=" * 60)
    print("  Loading MNIST Dataset")
    print("=" * 60)

    if USING_TF:
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
    else:
        print("  📥 Downloading MNIST from OpenML (this may take a moment)...")
        mnist_data = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
        X = mnist_data.data.astype('float32')
        y = mnist_data.target.astype('int')

        # Split into train/test (same split as original MNIST)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=10000, random_state=42, stratify=y
        )

        # Reshape for visualization (scikit-learn uses flat arrays)
        X_train_images = X_train.reshape(-1, 28, 28)
        X_test_images = X_test.reshape(-1, 28, 28)

    print(f"\n📊 Dataset Statistics:")
    print(f"  Training Samples  : {len(X_train)}")
    print(f"  Testing Samples   : {len(X_test)}")
    if USING_TF:
        print(f"  Image Size        : {X_train.shape[1]}x{X_train.shape[2]} pixels")
    else:
        print(f"  Feature Dimensions: {X_train.shape[1]} (28x28 flattened)")
    print(f"  Number of Classes : {len(np.unique(y_train))} (digits 0-9)")

    if USING_TF:
        return X_train, y_train, X_test, y_test
    else:
        return X_train, y_train, X_test, y_test, X_train_images, X_test_images


# ========================
# 3. Visualize Sample Data
# ========================
def visualize_samples(images, labels, num_samples=16):
    """Display a grid of sample training images."""
    print("\n📷 Displaying sample images...")

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.suptitle('Sample MNIST Handwritten Digits', fontsize=16, fontweight='bold')

    for i, ax in enumerate(axes.flat):
        idx = np.random.randint(0, len(images))
        img = images[idx] if len(images[idx].shape) == 2 else images[idx].reshape(28, 28)
        ax.imshow(img, cmap='gray')
        ax.set_title(f'Label: {labels[idx]}', fontsize=12)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('mnist_sample_images.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✅ Sample images saved as 'mnist_sample_images.png'")


def plot_class_distribution(y_train, y_test):
    """Plot the distribution of classes in training and test sets."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Class Distribution in MNIST Dataset', fontsize=14, fontweight='bold')

    unique, counts = np.unique(y_train, return_counts=True)
    ax1.bar(unique, counts, color='steelblue', edgecolor='black')
    ax1.set_xlabel('Digit')
    ax1.set_ylabel('Count')
    ax1.set_title('Training Set Distribution')
    ax1.set_xticks(range(10))

    unique, counts = np.unique(y_test, return_counts=True)
    ax2.bar(unique, counts, color='coral', edgecolor='black')
    ax2.set_xlabel('Digit')
    ax2.set_ylabel('Count')
    ax2.set_title('Test Set Distribution')
    ax2.set_xticks(range(10))

    plt.tight_layout()
    plt.savefig('mnist_class_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✅ Class distribution saved as 'mnist_class_distribution.png'")


# ========================
# 4. Preprocess Data
# ========================
def preprocess_data_sklearn(X_train, y_train, X_test, y_test):
    """Normalize and scale features for scikit-learn."""
    print("\n⚙️  Preprocessing Data...")

    # Normalize pixel values to [0, 1]
    X_train = X_train / 255.0
    X_test = X_test / 255.0

    # Standard scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"  ✅ Pixel values normalized to [0, 1]")
    print(f"  ✅ Standard scaling applied")
    print(f"  ✅ Training shape: {X_train_scaled.shape}")

    return X_train_scaled, y_train, X_test_scaled, y_test, scaler


def preprocess_data_tensorflow(X_train, y_train, X_test, y_test):
    """Normalize images and one-hot encode labels for TensorFlow."""
    print("\n⚙️  Preprocessing Data...")

    X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

    y_train_encoded = to_categorical(y_train, num_classes=10)
    y_test_encoded = to_categorical(y_test, num_classes=10)

    print(f"  ✅ Images reshaped to: {X_train.shape}")
    print(f"  ✅ Labels one-hot encoded: {y_train_encoded.shape}")

    return X_train, y_train_encoded, X_test, y_test_encoded


# ========================
# 5. Build & Train Model
# ========================
def build_and_train_sklearn(X_train, y_train):
    """
    Build and train a Multi-Layer Perceptron (Neural Network) classifier.
    
    Architecture:
        - Input: 784 features (28x28 pixels)
        - Hidden Layer 1: 256 neurons (ReLU)
        - Hidden Layer 2: 128 neurons (ReLU)
        - Hidden Layer 3: 64 neurons (ReLU)
        - Output: 10 classes (digits 0-9)
    """
    print("\n🏗️  Building MLP Neural Network Model...")
    print("   Architecture: 784 → 256 → 128 → 64 → 10")

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        alpha=0.0001,          # L2 regularization
        batch_size=128,
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=50,
        random_state=42,
        verbose=True,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5
    )

    print("\n🚀 Training the Neural Network...")
    print("-" * 60)

    model.fit(X_train, y_train)

    print(f"\n  ✅ Training complete!")
    print(f"  ✅ Best validation score: {model.best_validation_score_:.4f}")
    print(f"  ✅ Iterations: {model.n_iter_}")

    return model


def build_cnn_tensorflow():
    """Build a CNN model with TensorFlow/Keras."""
    print("\n🏗️  Building CNN Model...")

    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    return model


# ========================
# 6. Plot Training History
# ========================
def plot_training_history_sklearn(model):
    """Plot the training loss curve for scikit-learn model."""
    print("\n📈 Plotting training history...")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(model.loss_curve_, label='Training Loss', linewidth=2, color='blue')
    if hasattr(model, 'validation_scores_'):
        ax2 = ax.twinx()
        ax2.plot(model.validation_scores_, label='Validation Accuracy',
                 linewidth=2, color='orange', linestyle='--')
        ax2.set_ylabel('Validation Accuracy', color='orange')
        ax2.legend(loc='upper right')

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss', color='blue')
    ax.set_title('MLP Neural Network Training History', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('mnist_training_history.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✅ Training history saved as 'mnist_training_history.png'")


# ========================
# 7. Evaluate the Model
# ========================
def evaluate_model(model, X_test, y_test, is_tensorflow=False):
    """Evaluate the model on test data and display metrics."""
    print("\n📊 Evaluating Model on Test Data...")
    print("=" * 60)

    if is_tensorflow:
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"\n  🎯 Test Accuracy : {test_accuracy * 100:.2f}%")
        print(f"  📉 Test Loss     : {test_loss:.4f}")
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        y_true = np.argmax(y_test, axis=1)
    else:
        test_accuracy = model.score(X_test, y_test)
        print(f"\n  🎯 Test Accuracy : {test_accuracy * 100:.2f}%")
        y_pred = model.predict(X_test)
        y_true = y_test

    # Classification Report
    print(f"\n📋 Classification Report:")
    print("-" * 60)
    target_names = [f'Digit {i}' for i in range(10)]
    print(classification_report(y_true, y_pred, target_names=target_names))

    return y_pred, y_true


# ========================
# 8. Plot Confusion Matrix
# ========================
def plot_confusion_matrix(y_true, y_pred):
    """Plot a heatmap confusion matrix."""
    print("📊 Generating Confusion Matrix...")

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(10), yticklabels=range(10),
                linewidths=0.5, linecolor='gray')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix - MNIST Classification', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('mnist_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✅ Confusion matrix saved as 'mnist_confusion_matrix.png'")


# ========================
# 9. Predict on Sample Images
# ========================
def predict_samples(model, X_test, y_test, test_images=None, is_tensorflow=False, num_samples=10):
    """Display predictions on random test images."""
    print("\n🔮 Predictions on Random Test Images:")

    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    fig.suptitle('Model Predictions on Test Images', fontsize=14, fontweight='bold')

    indices = np.random.choice(len(X_test), num_samples, replace=False)

    for i, ax in enumerate(axes.flat):
        idx = indices[i]

        if is_tensorflow:
            img = X_test[idx].reshape(28, 28)
            prediction = model.predict(X_test[idx:idx+1], verbose=0)
            predicted_label = np.argmax(prediction)
            true_label = np.argmax(y_test[idx]) if len(y_test.shape) > 1 else y_test[idx]
            confidence = np.max(prediction) * 100
        else:
            if test_images is not None:
                img = test_images[idx]
            else:
                img = X_test[idx].reshape(28, 28)
            prediction = model.predict_proba(X_test[idx:idx+1])
            predicted_label = np.argmax(prediction)
            true_label = y_test[idx]
            confidence = np.max(prediction) * 100

        ax.imshow(img, cmap='gray')
        color = 'green' if predicted_label == true_label else 'red'
        ax.set_title(f'Pred: {predicted_label} (True: {true_label})\n'
                     f'Conf: {confidence:.1f}%',
                     fontsize=10, color=color, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('mnist_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✅ Predictions saved as 'mnist_predictions.png'")


# ========================
# 10. Per-Digit Accuracy
# ========================
def per_digit_accuracy(y_true, y_pred):
    """Show accuracy for each digit."""
    print("\n📊 Per-Digit Accuracy:")
    print("-" * 40)

    cm = confusion_matrix(y_true, y_pred)
    digit_acc = cm.diagonal() / cm.sum(axis=1)

    for i in range(10):
        bar = "█" * int(digit_acc[i] * 30)
        print(f"  Digit {i} : {digit_acc[i]*100:6.2f}% {bar}")

    print(f"\n  {'Average':8s} : {np.mean(digit_acc)*100:6.2f}%")


# ========================
# MAIN EXECUTION
# ========================
if __name__ == "__main__":
    print("╔" + "═" * 58 + "╗")
    print("║  MNIST Handwritten Digit Classification                 ║")
    if USING_TF:
        print("║  Method: Convolutional Neural Network (TensorFlow)      ║")
    else:
        print("║  Method: Multi-Layer Perceptron (scikit-learn)           ║")
    print("╚" + "═" * 58 + "╝")

    if USING_TF:
        # ---- TensorFlow Path ----
        X_train, y_train, X_test, y_test = load_and_explore_data()

        visualize_samples(X_train, y_train)
        plot_class_distribution(y_train, y_test)

        X_train_p, y_train_p, X_test_p, y_test_p = preprocess_data_tensorflow(
            X_train, y_train, X_test, y_test)

        model = build_cnn_tensorflow()

        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=3, restore_best_weights=True)
        history = model.fit(X_train_p, y_train_p, epochs=15, batch_size=128,
                            validation_split=0.1, callbacks=[early_stop], verbose=1)

        y_pred, y_true = evaluate_model(model, X_test_p, y_test_p, is_tensorflow=True)
        plot_confusion_matrix(y_true, y_pred)
        predict_samples(model, X_test_p, y_test_p, is_tensorflow=True)
        per_digit_accuracy(y_true, y_pred)
        model.save('mnist_cnn_model.h5')
        print(f"\n💾 Model saved as 'mnist_cnn_model.h5'")

    else:
        # ---- Scikit-learn Path ----
        X_train, y_train, X_test, y_test, X_train_images, X_test_images = \
            load_and_explore_data()

        visualize_samples(X_train_images, y_train)
        plot_class_distribution(y_train, y_test)

        X_train_p, y_train_p, X_test_p, y_test_p, scaler = \
            preprocess_data_sklearn(X_train, y_train, X_test, y_test)

        model = build_and_train_sklearn(X_train_p, y_train_p)

        plot_training_history_sklearn(model)

        y_pred, y_true = evaluate_model(model, X_test_p, y_test_p, is_tensorflow=False)

        plot_confusion_matrix(y_true, y_pred)

        predict_samples(model, X_test_p, y_test_p, test_images=X_test_images,
                         is_tensorflow=False, num_samples=10)

        per_digit_accuracy(y_true, y_pred)

    print("\n" + "=" * 60)
    print("✅ Project 1 Complete: MNIST Digit Classification")
    print("=" * 60)
