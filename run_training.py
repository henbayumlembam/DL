"""
Standalone script to run trash classification training.
This will download a sample dataset if needed and train the model.
"""
import os
import sys
from pathlib import Path
import subprocess
import urllib.request
import zipfile
import shutil

def download_sample_dataset(data_dir):
    """Download a sample trash classification dataset."""
    print("Downloading sample trash classification dataset...")
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Use a publicly available trash classification dataset
    # This is a simplified version - you can replace with your own dataset
    dataset_url = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
    
    zip_path = data_dir / "dataset.zip"
    
    try:
        print(f"Downloading from {dataset_url}...")
        urllib.request.urlretrieve(dataset_url, zip_path)
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        
        # Organize into train/val structure
        dataset_resized = data_dir / "dataset-resized"
        if dataset_resized.exists():
            train_dir = data_dir / "train"
            val_dir = data_dir / "val"
            train_dir.mkdir(exist_ok=True)
            val_dir.mkdir(exist_ok=True)
            
            # Move 80% to train, 20% to val for each class
            for class_dir in dataset_resized.iterdir():
                if class_dir.is_dir():
                    class_name = class_dir.name
                    train_class_dir = train_dir / class_name
                    val_class_dir = val_dir / class_name
                    train_class_dir.mkdir(exist_ok=True)
                    val_class_dir.mkdir(exist_ok=True)
                    
                    images = list(class_dir.glob("*"))
                    split_idx = int(len(images) * 0.8)
                    
                    for img in images[:split_idx]:
                        shutil.copy2(img, train_class_dir / img.name)
                    for img in images[split_idx:]:
                        shutil.copy2(img, val_class_dir / img.name)
            
            shutil.rmtree(dataset_resized)
        zip_path.unlink()
        print(f"Dataset ready at {data_dir}")
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nCreating a minimal dataset structure for demonstration...")
        # Create minimal structure
        for split in ['train', 'val']:
            split_dir = data_dir / split
            for class_name in ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']:
                class_dir = split_dir / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
                # Create a placeholder file
                (class_dir / ".gitkeep").touch()
        print(f"Created dataset structure at {data_dir}")
        print("Please add your images to the appropriate class folders.")
        return False

def main():
    # Set up paths
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data" / "trash_dataset"
    
    # Check if dataset exists
    if not (data_dir / "train").exists() or not any((data_dir / "train").iterdir()):
        print("Dataset not found. Setting up...")
        download_sample_dataset(data_dir)
    
    # Import and run training
    print("\n" + "="*50)
    print("Starting Training...")
    print("="*50 + "\n")
    
    # Change to project directory
    os.chdir(project_dir)
    
    # Import training code
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from datetime import datetime
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.preprocessing import image_dataset_from_directory
    from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
    from sklearn.preprocessing import label_binarize
    
    # Configuration
    data_root = Path(data_dir)
    image_size = (224, 224)
    batch_size = 32
    seed = 1337
    num_epochs = 20
    validation_split_when_no_val = 0.2
    use_prefetch = True
    
    # Output directories
    runs_dir = Path('runs') / datetime.now().strftime('%Y%m%d_%H%M%S')
    ckpt_dir = runs_dir / 'checkpoints'
    logs_dir = runs_dir / 'logs'
    models_dir = runs_dir / 'models'
    for d in [runs_dir, ckpt_dir, logs_dir, models_dir]:
        d.mkdir(parents=True, exist_ok=True)
    print(f'Run directory: {runs_dir}')
    
    # Load data
    print("\nLoading dataset...")
    has_val = (data_root / 'val').exists()
    has_test = (data_root / 'test').exists()
    
    if (data_root / 'train').exists():
        train_dir = data_root / 'train'
        if has_val:
            val_dir = data_root / 'val'
            train_ds = image_dataset_from_directory(
                train_dir,
                image_size=image_size,
                batch_size=batch_size,
                shuffle=True,
                seed=seed
            )
            val_ds = image_dataset_from_directory(
                val_dir,
                image_size=image_size,
                batch_size=batch_size,
                shuffle=False
            )
        else:
            train_ds = image_dataset_from_directory(
                train_dir,
                validation_split=validation_split_when_no_val,
                subset='training',
                seed=seed,
                image_size=image_size,
                batch_size=batch_size,
                shuffle=True
            )
            val_ds = image_dataset_from_directory(
                train_dir,
                validation_split=validation_split_when_no_val,
                subset='validation',
                seed=seed,
                image_size=image_size,
                batch_size=batch_size,
                shuffle=False
            )
    else:
        train_ds = image_dataset_from_directory(
            data_root,
            validation_split=validation_split_when_no_val,
            subset='training',
            seed=seed,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=True
        )
        val_ds = image_dataset_from_directory(
            data_root,
            validation_split=validation_split_when_no_val,
            subset='validation',
            seed=seed,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False
        )
    
    if has_test:
        test_ds = image_dataset_from_directory(
            data_root / 'test',
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False
        )
    else:
        test_ds = val_ds
    
    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f'Classes found: {class_names}')
    print(f'Number of classes: {num_classes}')
    
    # Configure datasets
    AUTOTUNE = tf.data.AUTOTUNE
    if use_prefetch:
        def configure(ds, training=False):
            options = tf.data.Options()
            options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA
            ds = ds.with_options(options)
            if training:
                ds = ds.shuffle(1000)
            return ds.cache().prefetch(buffer_size=AUTOTUNE)
        
        train_ds = configure(train_ds, training=True)
        val_ds = configure(val_ds)
        test_ds = configure(test_ds)
    
    # Build model
    print("\nBuilding model...")
    base_model = keras.applications.MobileNetV2(
        input_shape=image_size + (3,),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False
    
    preprocess_input = keras.applications.mobilenet_v2.preprocess_input
    
    data_augmentation = keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])
    
    inputs = keras.Input(shape=image_size + (3,))
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Callbacks
    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_dir / 'best.keras'),
        monitor='val_accuracy',
        save_best_only=True,
        save_weights_only=False
    )
    
    tb_cb = keras.callbacks.TensorBoard(log_dir=str(logs_dir), histogram_freq=1)
    early_cb = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
    
    # Train classifier head
    print("\n" + "="*50)
    print("Training classifier head...")
    print("="*50)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=num_epochs,
        callbacks=[checkpoint_cb, tb_cb, early_cb],
        verbose=1
    )
    
    # Fine-tune
    print("\n" + "="*50)
    print("Fine-tuning model...")
    print("="*50)
    base_model.trainable = True
    fine_tune_at = max(0, len(base_model.layers) - 40)
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    fine_epochs = max(5, num_epochs // 2)
    history_ft = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=fine_epochs,
        callbacks=[checkpoint_cb, tb_cb, early_cb],
        verbose=1
    )
    
    model.save(str(models_dir / 'final_model.keras'))
    print(f"\nModel saved to {models_dir / 'final_model.keras'}")
    
    # Plot training curves
    print("\nGenerating training graphs...")
    def plot_history(h, label_prefix='', save_path=None):
        acc = h.history.get('accuracy', [])
        val_acc = h.history.get('val_accuracy', [])
        loss = h.history.get('loss', [])
        val_loss = h.history.get('val_loss', [])
        
        epochs_range = range(1, len(acc) + 1)
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, acc, label=f'{label_prefix}train acc', marker='o')
        plt.plot(epochs_range, val_acc, label=f'{label_prefix}val acc', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.title('Training and Validation Accuracy')
        
        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, loss, label=f'{label_prefix}train loss', marker='o')
        plt.plot(epochs_range, val_loss, label=f'{label_prefix}val loss', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.title('Training and Validation Loss')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        plt.show()
    
    plot_history(history, 'head ', runs_dir / 'training_curves_head.png')
    plot_history(history_ft, 'ft ', runs_dir / 'training_curves_finetune.png')
    
    # Evaluation
    print("\nEvaluating model...")
    true_labels = []
    pred_labels = []
    pred_scores = []
    
    for batch_images, batch_labels in test_ds:
        probs = model.predict(batch_images, verbose=0)
        preds = np.argmax(probs, axis=1)
        true_labels.extend(batch_labels.numpy().tolist())
        pred_labels.extend(preds.tolist())
        pred_scores.extend(probs.tolist())
    
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    pred_scores = np.array(pred_scores)
    
    # Classification report
    print("\n" + "="*50)
    print("Classification Report:")
    print("="*50)
    report = classification_report(true_labels, pred_labels, target_names=class_names, digits=4)
    print(report)
    
    # Save report
    with open(runs_dir / 'classification_report.txt', 'w') as f:
        f.write(report)
    
    # Confusion Matrix
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(max(8, 0.8*len(class_names)+4), max(7, 0.8*len(class_names)+3)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(runs_dir / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
    print(f"Saved: {runs_dir / 'confusion_matrix.png'}")
    plt.show()
    
    # ROC Curves
    if num_classes > 2:
        y_true_bin = label_binarize(true_labels, classes=list(range(num_classes)))
    else:
        y_true_bin = np.eye(num_classes)[true_labels]
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], pred_scores[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    plt.figure(figsize=(10, 8))
    for i, name in enumerate(class_names):
        plt.plot(fpr[i], tpr[i], label=f'{name} (AUC={roc_auc[i]:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves by Class', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(runs_dir / 'roc_curves.png', dpi=150, bbox_inches='tight')
    print(f"Saved: {runs_dir / 'roc_curves.png'}")
    plt.show()
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    print(f"\nAll outputs saved to: {runs_dir}")
    print(f"- Model: {models_dir / 'final_model.keras'}")
    print(f"- Best checkpoint: {ckpt_dir / 'best.keras'}")
    print(f"- TensorBoard logs: {logs_dir}")
    print(f"- Graphs: {runs_dir / '*.png'}")
    print(f"\nTo view TensorBoard, run:")
    print(f"  tensorboard --logdir {logs_dir}")

if __name__ == "__main__":
    main()


