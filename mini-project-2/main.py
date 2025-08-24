import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.applications import ResNet50 # type: ignore
from tensorflow.keras.preprocessing import image # type: ignore
from tensorflow.keras.applications.resnet50 import preprocess_input # type: ignore
from tensorflow.keras.applications.resnet50 import preprocess_input # type: ignore
import os
import torch

# LwP Classifier Definition
class LwPClassifier:
    def __init__(self):
        self.prototypes = None  # Store prototypes
        self.labels = None      # Store class labels
    
    def fit(self, X, y):
        """Compute class prototypes for each label."""
        self.labels = np.unique(y)
        self.prototypes = np.array([X[y == label].mean(axis=0) for label in self.labels])
    
    def predict(self, X):
        """Predict labels using the nearest prototype."""
        distances = np.linalg.norm(X[:, np.newaxis] - self.prototypes, axis=2)
        return self.labels[np.argmin(distances, axis=1)]

# Pre-trained ResNet50 for Feature Extraction
feature_extractor = ResNet50(weights='imagenet', include_top=False, input_shape=(128,128, 3))
feature_extractor.trainable = False  # Freeze pre-trained layers

def extract_features(images):
    """Extract features using ResNet50."""
    images_resized = [image.smart_resize(img, (128, 128)) for img in images]  # Resize to 128 x 128
    images_resized = np.array(images_resized)  # Convert to numpy array
    images_preprocessed = preprocess_input(images_resized)  # Preprocess the images (mean subtraction, etc.)
    features = feature_extractor.predict(images_preprocessed)
    return features.reshape(features.shape[0], -1)  # Flatten features

def load_images_from_folder(folder_path):
    """Load images from a folder."""
    images = []
    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)
        img = image.load_img(img_path, target_size=(128,128))
        img = image.img_to_array(img)
        images.append(img)
    return images

# Function to train Task 1 using LwP
def train_task1_lwp(datasets, heldout_datasets):
    models = []  # To store LwP models
    accuracy_matrix = np.zeros((10, 10))  # Accuracy matrix
    
    # Step 1: Train initial model on D1
    D1_images = datasets[0][0]
    D1_features = extract_features(D1_images)
    D1_labels = np.array(datasets[0][1])  # Ensure labels are in numpy array format

    scaler = StandardScaler()
    D1_features = scaler.fit_transform(D1_features)
    
    lwp = LwPClassifier()
    lwp.fit(D1_features, D1_labels)
    models.append(lwp)

    heldout_images = heldout_datasets[0][0]
    heldout_features = extract_features(heldout_images)
    heldout_features = scaler.transform(heldout_features)
    heldout_labels = np.array(heldout_datasets[0][1])
            
    predictions = lwp.predict(heldout_features)
    accuracy = accuracy_score(heldout_labels, predictions)
    accuracy_matrix[0, 0] = accuracy

    # Iteratively train and update models using pseudo-labels
    for i in range(1, 10):
        # Load dataset Di
        images = datasets[i][0]
        features = extract_features(images)
        features = scaler.transform(features)

        # Generate pseudo-labels using the previous model
        pseudo_labels = models[-1].predict(features)
        
        # Train a new LwP model using pseudo-labels
        updated_lwp = LwPClassifier()
        updated_lwp.fit(features, pseudo_labels)
        models.append(updated_lwp)

        # Evaluate on held-out datasets
        for j in range(i + 1):
            heldout_images = heldout_datasets[j][0]
            heldout_features = extract_features(heldout_images)
            heldout_features = scaler.transform(heldout_features)
            heldout_labels = np.array(heldout_datasets[j][1])
            
            predictions = updated_lwp.predict(heldout_features)
            accuracy = accuracy_score(heldout_labels, predictions)
            accuracy_matrix[i, j] = accuracy

    return models, accuracy_matrix

def train_and_evaluate_task2(datasets, heldout_datasets, task1_final_model, beta=0.7):
    models = [task1_final_model]  # Start with the final model from Task 1
    accuracy_matrix = np.zeros((10, 20))  # Accuracy matrix for D_eval1 to D_eval20

    scaler = StandardScaler()  # Independent scaler for each dataset

    # Iteratively adapt the model for D11 to D20
    for i in range(10, 20):  # D11 to D20
        images, _ = datasets[i]
        features = extract_features(images)
        features = scaler.fit_transform(features)

        # Generate pseudo-labels using the previous model
        previous_model = models[-1]
        pseudo_labels = previous_model.predict(features)

        # Confidence filtering for pseudo-labels
        distances = np.linalg.norm(features[:, np.newaxis] - previous_model.prototypes, axis=2)
        min_distances = np.min(distances, axis=1)
        confidence_threshold = np.percentile(min_distances, 80)  # Keep top 80% confident
        confident_indices = min_distances <= confidence_threshold
        filtered_features = features[confident_indices]
        filtered_labels = pseudo_labels[confident_indices]

        # Update prototypes with weighted averaging
        updated_prototypes = []
        if previous_model.prototypes is not None:
            for idx, label in enumerate(previous_model.labels):
                if label in filtered_labels:
                    new_proto = filtered_features[filtered_labels == label].mean(axis=0)
                    old_proto = previous_model.prototypes[idx]
                    updated_proto = beta * old_proto + (1 - beta) * new_proto
                else:
                    updated_proto = previous_model.prototypes[idx]  # Keep the old prototype
                updated_prototypes.append(updated_proto)

        # Train a new LwP model with updated prototypes
        updated_model = LwPClassifier()
        updated_model.prototypes = np.array(updated_prototypes)
        updated_model.labels = previous_model.labels
        models.append(updated_model)

        # Evaluate the new model on current and previous held-out datasets
        for j in range(i + 1):  # Evaluate on D_eval1 to D_eval(i+1)
            heldout_images, heldout_labels = heldout_datasets[j]
            heldout_features = extract_features(heldout_images)
            heldout_features = scaler.transform(heldout_features)
            predictions = updated_model.predict(heldout_features)
            accuracy = accuracy_score(heldout_labels, predictions)
            accuracy_matrix[i-10, j] = accuracy

    return models, accuracy_matrix

# Define dataset directories
base_dir = "dataset"
part_one_train_dir = os.path.join(base_dir, "part_one_dataset", "train_data")
part_one_eval_dir = os.path.join(base_dir, "part_one_dataset", "eval_data")
# Define dataset directories for Task 2
part_two_train_dir = os.path.join(base_dir, "part_two_dataset", "train_data")
part_two_eval_dir = os.path.join(base_dir, "part_two_dataset", "eval_data")

# Helper function to load data from .tar.pth files
def load_data(file_path):
    data = torch.load(file_path)
    images = data.get('data')
    targets = data.get('targets')  # Get targets if they exist, else None
    return images, targets

# Load training datasets D1 to D10 (part one)
datasets_task1 = []
for i in range(1, 11):
    file_path = os.path.join(part_one_train_dir, f"{i}_train_data.tar.pth")
    data, targets = load_data(file_path)
    datasets_task1.append((data, targets))

# Load evaluation datasets D_eval1 to D_eval10 (part one)
heldout_datasets_task1 = []
for i in range(1, 11):
    file_path = os.path.join(part_one_eval_dir, f"{i}_eval_data.tar.pth")
    data, targets = load_data(file_path)
    heldout_datasets_task1.append((data, targets))

# Task 1: Train models using D1 to D10 and evaluate on D_eval1 to D_eval10
models_task1 , accuracy_matrix_task1 = train_task1_lwp(datasets_task1, heldout_datasets_task1)
print("Task 1 Accuracy Matrix:\n", accuracy_matrix_task1)

# Load training datasets D11 to D20 (part two)
datasets_task2 = []
for i in range(1, 11):  # Load D11 to D20
    file_path = os.path.join(part_two_train_dir, f"{i}_train_data.tar.pth")
    data, targets = load_data(file_path)
    datasets_task2.append((data, targets))

datasets_task_all = datasets_task1 + datasets_task2 

# Load evaluation datasets D_eval11 to D_eval20 (part two)
heldout_datasets_task2 = []
for i in range(1, 11):  # Load D_eval11 to D_eval20
    file_path = os.path.join(part_two_eval_dir, f"{i}_eval_data.tar.pth")
    data, targets = load_data(file_path)
    heldout_datasets_task2.append((data, targets))

heldout_datasets_all = heldout_datasets_task1 + heldout_datasets_task2  # Merged heldout datasets D_eval1 to D_eval20

# Use the final model from Task 1 as the starting model for Task 2
task1_final_model = models_task1[-1]  # This is f10 from Task 1

# Train Task 2 models and evaluate
models_task2, accuracy_matrix_task2 = train_and_evaluate_task2(
    datasets_task_all, heldout_datasets_all, task1_final_model
)

# Print the accuracy matrix for Task 2
print("Task 2 Accuracy Matrix:\n", accuracy_matrix_task2)



