import numpy as np # type: ignore
import pandas as pd # type: ignore
import random
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.linear_model import LogisticRegression # type: ignore
from sklearn.ensemble import RandomForestClassifier # type: ignore
from sklearn.linear_model import SGDClassifier # type: ignore
from sklearn.svm import SVC # type: ignore
import tensorflow as tf # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization, LeakyReLU # type: ignore
from tensorflow.keras.optimizers import AdamW # type: ignore
from tensorflow.keras.callbacks import EarlyStopping # type: ignore
from tensorflow.keras.regularizers import l2 # type: ignore
from tensorflow.keras import backend as K # type: ignore
from sklearn.preprocessing import StandardScaler # type: ignore
from sklearn.preprocessing import LabelEncoder # type: ignore
from sklearn.preprocessing import OneHotEncoder # type: ignore
from sklearn.metrics import accuracy_score # type: ignore
import matplotlib.pyplot as plt # type: ignore
from sklearn.feature_extraction.text import TfidfVectorizer # type: ignore
from sklearn.decomposition import PCA  # type: ignore
from sklearn.utils import shuffle # type: ignore

# Helper function to clean data
def clean_emoticon_data(emoticon_data):
    return [emoticon for emoticon in emoticon_data if emoticon.strip() != ""]

# Load emoticon dataset
train_emoticon_df = pd.read_csv("datasets/train/train_emoticon.csv")
train_emoticon_X = train_emoticon_df['input_emoticon'].tolist()
train_emoticon_Y = train_emoticon_df['label'].tolist()

test_emoticon_X = pd.read_csv("datasets/test/test_emoticon.csv")['input_emoticon'].tolist()

valid_emoticon_df = pd.read_csv("datasets/valid/valid_emoticon.csv")
valid_emoticon_X = valid_emoticon_df['input_emoticon'].tolist()
valid_emoticon_Y = valid_emoticon_df['label'].tolist()

# Clean emoticon data
train_emoticon_X = clean_emoticon_data(train_emoticon_X)
test_emoticon_X = clean_emoticon_data(test_emoticon_X)
valid_emoticon_X = clean_emoticon_data(valid_emoticon_X)

# Step 1: Split the training, testing, and validation emoticon strings into individual characters (each emoticon as a feature)
X_train_split = [list(seq) for seq in train_emoticon_X]  # Split training emoticon sequences
X_test_split = [list(seq) for seq in test_emoticon_X]  # Split testing emoticon sequences
X_val_split = [list(seq) for seq in valid_emoticon_X]  # Split validation emoticon sequences

# Convert splits to DataFrames for processing
X_train_split = pd.DataFrame(X_train_split)  # Convert to DataFrame for training
X_test_split = pd.DataFrame(X_test_split)  # Convert to DataFrame for testing
X_val_split = pd.DataFrame(X_val_split)  # Convert to DataFrame for validation

# Step 2: Apply Label Encoding to each column in the training and validation sets
label_encoders = []  # Store LabelEncoders for each column to apply the same encoding to test/validation sets

# Initialize an 'unknown' token for unseen characters
unknown_token = "UNK"

for col in X_train_split.columns:
    le = LabelEncoder()
    
    # Add unknown token to the classes
    X_train_split[col] = le.fit_transform(X_train_split[col])  # Fit and transform on training data
    
    # Handle unseen labels in test and validation sets
    test_emoticons_with_unknown = X_test_split[col].apply(lambda x: x if x in le.classes_ else unknown_token)
    val_emoticons_with_unknown = X_val_split[col].apply(lambda x: x if x in le.classes_ else unknown_token)

    # Update classes with the unknown token
    le.classes_ = np.append(le.classes_, unknown_token)

    # Now transform the test and validation sets
    X_test_split[col] = le.transform(test_emoticons_with_unknown)
    X_val_split[col] = le.transform(val_emoticons_with_unknown)

    label_encoders.append(le)  # Store the label encoder for future use

# Convert labels (y_train and y_val) to NumPy arrays
y_train = np.array(train_emoticon_Y)
y_val = np.array(valid_emoticon_Y)

# Initialize OneHotEncoder
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

# Fit the encoder on the training data and transform both training, test, and validation data
train_emoticon_X = encoder.fit_transform(X_train_split)
test_emoticon_X = encoder.transform(X_test_split)
valid_emoticon_X = encoder.transform(X_val_split)

# Load text sequence datasets
train_seq_df = pd.read_csv("datasets/train/train_text_seq.csv")
train_seq_X = train_seq_df['input_str'].tolist()
train_seq_Y = train_seq_df['label'].tolist()

test_seq_X = pd.read_csv("datasets/test/test_text_seq.csv")['input_str'].tolist()

valid_seq_df = pd.read_csv("datasets/valid/valid_text_seq.csv")
valid_seq_X = valid_seq_df['input_str'].tolist()
valid_seq_Y = valid_seq_df['label'].tolist()

# Convert the string features into a list of individual digits
train_seq_X = [list(map(int, list(seq))) for seq in train_seq_X]  # Convert strings to lists of integers
test_seq_X = [list(map(int, list(seq))) for seq in test_seq_X]
valid_seq_X = [list(map(int, list(seq))) for seq in valid_seq_X]

# One-hot encode the digitized features
encoder = OneHotEncoder(categories=[range(10)] * 50, sparse_output=False)  # 10 categories for each of the 50 digits
train_seq_X = encoder.fit_transform(train_seq_X)
test_seq_X = encoder.transform(test_seq_X)
valid_seq_X = encoder.transform(valid_seq_X)

# Load feature datasets
train_feat = np.load("datasets/train/train_feature.npz", allow_pickle=True)
train_feat_X = train_feat['features']
train_feat_Y = train_feat['label']

test_feat_X = np.load("datasets/test/test_feature.npz", allow_pickle=True)['features']

valid_feat = np.load("datasets/valid/valid_feature.npz", allow_pickle=True)
valid_feat_X = valid_feat['features']
valid_feat_Y = valid_feat['label']

# Reshape feature data from 3D to 2D
train_feat_X = train_feat_X.reshape(train_feat_X.shape[0], -1)
valid_feat_X = valid_feat_X.reshape(valid_feat_X.shape[0], -1)
test_feat_X = test_feat_X.reshape(test_feat_X.shape[0], -1)

# Reshape feature data from 3D to 2D
if train_feat_X.ndim == 3:
    train_feat_X = train_feat_X.reshape(train_feat_X.shape[0], -1)
if valid_feat_X.ndim == 3:
    valid_feat_X = valid_feat_X.reshape(valid_feat_X.shape[0], -1)
if test_feat_X.ndim == 3:
    test_feat_X = test_feat_X.reshape(test_feat_X.shape[0], -1)

# Combine all features for training the combined dataset
train_combined_X = np.concatenate([train_emoticon_X, train_feat_X, train_seq_X], axis=1)
valid_combined_X = np.concatenate([valid_emoticon_X, valid_feat_X, valid_seq_X], axis=1)
test_combined_X = np.concatenate([test_emoticon_X, test_feat_X, test_seq_X], axis=1)

# Dimensionality reduction using PCA on combined features
pca = PCA(n_components=100, random_state=42)
train_combined_X_pca = pca.fit_transform(train_combined_X)
valid_combined_X_pca = pca.transform(valid_combined_X)
test_combined_X_pca = pca.transform(test_combined_X)

train_combined_Y = train_emoticon_Y
valid_combined_Y = valid_emoticon_Y

# Set seeds for reproducibility
def set_seeds(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)

# Neural network creation function
def create_NN_model(X_train):
    model = Sequential()
    model.add(Input(shape=(X_train.shape[1],)))  # Input layer
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))  # Output layer (sigmoid for binary classification)
    
    return model

# Function to train and evaluate the neural network
def train_and_evaluate_NN(X_train, y_train, X_valid, y_valid, datasetName):
    percentages = [0.2, 0.4, 0.6, 0.8, 1.0]
    validation_accuracies = []
    best_accuracy = 0
    best_epoch = 0
    epoch_values = [100, 150, 200]  # Increased epochs to allow more training
    accuracies = []

    # Shuffle the training data to ensure randomness
    X_train, y_train = shuffle(X_train, y_train, random_state=42)
    
    for epochs in epoch_values:
        
        # Create a new instance of the improved model
        model = create_NN_model(X_train)
        
        # Compile the model with a tuned optimizer and learning rate
        model.compile(optimizer=AdamW(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
        
        # Early stopping with increased patience
        early_stop = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)
        
        epoch_accuracies = []
        for percentage in percentages:
            subset_size = int(percentage * len(X_train))
            
            # Create subsets of the training data
            X_train_subset = X_train[:subset_size]
            y_train_subset = y_train[:subset_size]
            
            # Convert the features and labels to NumPy arrays
            X_train_subset = np.array(X_train_subset)
            y_train_subset = np.array(y_train_subset).astype('float32')  # Convert labels to float32
            
            X_valid = np.array(X_valid)
            y_valid = np.array(y_valid).astype('float32')  # Convert labels to float32
            
            # Set seeds before training to ensure reproducibility
            set_seeds()
            
            # Train the model
            model.fit(
                X_train_subset,
                y_train_subset,
                epochs=epochs,
                batch_size=128,
                validation_data=(X_valid, y_valid),
                callbacks=[early_stop],
                verbose=0
            )
            
            # Predict probabilities on the validation set
            y_pred_probs = model.predict(X_valid)  # Get the predicted probabilities
            
            # Convert probabilities to binary labels (0 or 1)
            y_pred_labels = (y_pred_probs >= 0.5).astype(int)  # Convert to binary labels
            
            # Evaluate accuracy using binary predictions
            accuracy = accuracy_score(y_valid, y_pred_labels)
            epoch_accuracies.append(accuracy)
        
        # Weighted accuracy calculation
        temp = sum(epoch_accuracies[i] * (5 - i) for i in range(5))
        accuracies.append(temp)
        tf.keras.backend.clear_session()  # Clear session after each loop
    
    # Find best epoch
    for i in range(3):
        if accuracies[i] > best_accuracy:
            best_accuracy = accuracies[i]
            best_epoch = epoch_values[i]
    
    # Final model training with best epochs
    model = create_NN_model(X_train)
    
    # Compile the final model
    model.compile(optimizer=AdamW(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    
    early_stop = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)
    
    for percentage in percentages:
        subset_size = int(percentage * len(X_train))
        X_train_subset = X_train[:subset_size]
        y_train_subset = y_train[:subset_size]
        
        X_train_subset = np.array(X_train_subset)
        y_train_subset = np.array(y_train_subset).astype('float32')
        
        set_seeds()
        
        model.fit(
            X_train_subset,
            y_train_subset,
            epochs=best_epoch,
            batch_size=128,
            validation_data=(X_valid, y_valid),
            callbacks=[early_stop],
            verbose=0
        )
        
        # Predict probabilities on the validation set
        y_pred_probs = model.predict(X_valid)
        
        # Convert probabilities to binary labels (0 or 1)
        y_pred_labels = (y_pred_probs >= 0.5).astype(int)  # Binary labels conversion
        
        # Calculate validation accuracy using binary predictions
        accuracy = accuracy_score(y_valid, y_pred_labels)
        validation_accuracies.append(accuracy)
    
    # Plot validation accuracies
    plt.plot([int(p * 100) for p in percentages], validation_accuracies, marker='o', linestyle='-', color='b')
    plt.xlabel('Training Data Size (%)')
    plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy vs Training Data Size')
    plt.suptitle(f'Neural Network Model for {datasetName} dataset', fontsize=7)
    plt.show()
    
    return (validation_accuracies, model)

# Helper function to train the LR model on varying amounts of training data
def train_and_evaluate_LR(X_train, y_train, X_valid, y_valid, datasetName):
    percentages = [0.2, 0.4, 0.6, 0.8, 1.0]
    validation_accuracies = []
    iterations = [50, 100, 200, 500, 1000, 2000]
    best_accuracy = 0
    best_iter = 0
    iter_accuracies = []
    accuracies = []
    
    # Tune by training the model and checking validation accuracy
    for iter in iterations:
        model = LogisticRegression(max_iter=iter, class_weight='balanced')
        
        # Loop over different percentages of training data
        for percentage in percentages:
            # Determine the number of training examples to use
            size = int(len(X_train) * percentage)
            # Create subsets of the training data
            X_sub, y_sub = X_train[:size], y_train[:size]
            
            # Train the model
            model.fit(X_sub, y_sub)
            # Validation accuracy
            y_pred_valid = model.predict(X_valid)
            # Calculate accuracy on the validation set
            iter_accuracies.append(accuracy_score(y_valid, y_pred_valid))
            
        temp = sum(iter_accuracies[i]*(5-i) for i in range(5))
        accuracies.append(temp)
        
    for i in range(6):
        if accuracies[i] > best_accuracy:
            best_accuracy = accuracies[i]
            best_iter = iterations[i]
            
    model = LogisticRegression(max_iter=best_iter, class_weight='balanced')
    validation_accuracies = train_and_evaluate(model, X_train, y_train, X_valid, y_valid, datasetName)
    
    return (validation_accuracies, model)

# Helper function to train the model on varying amounts of training data
def train_and_evaluate(model, X_train, y_train, X_valid, y_valid, datasetName):
    percentages = [0.2, 0.4, 0.6, 0.8, 1.0]
    validation_accuracies = []
    for percentage in percentages:
        # Determine the number of training examples to use
        size = int(len(X_train) * percentage)
        # Create subsets of the training data
        X_sub, y_sub = X_train[:size], y_train[:size]
        
        # Train the model
        model.fit(X_sub, y_sub)
        
        # Validation accuracy
        y_pred_valid = model.predict(X_valid)
        validation_accuracies.append(accuracy_score(y_valid, y_pred_valid))
    
    # Plot validation accuracy vs training data size
    plt.plot([p * 100 for p in percentages], validation_accuracies, marker='o', linestyle='-', color='b')
    plt.xlabel('Training Data Size (%)')
    plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy vs Training Data Size')
    plt.suptitle(f'{model} for {datasetName} dataset', fontsize = 7)
    plt.show()
    
    return validation_accuracies

def compute_max_accuracies(lr_accuracies, svm_accuracies, rf_accuracies, nn_accuracies, name):
    # Calculate total accuracy of a model for a particular dataset as the product of accuracy for that percentage multiplied by its weight
    lr_accuracy = 0
    svm_accuracy = 0
    rf_accuracy = 0
    nn_accuracy = 0
    for i in range(5):
        lr_accuracy += lr_accuracies[i]*(5-i)
        svm_accuracy += svm_accuracies[i]*(5-i)
        rf_accuracy += rf_accuracies[i]*(5-i)
        nn_accuracy += nn_accuracies[i]*(5-i)
    
    # find the model with maximum accuracy
    accuracy = max(lr_accuracy, svm_accuracy, rf_accuracy, nn_accuracy)
    
    # Let labels for LR be 1, SVM be 2 and RF be 3
    if accuracy == lr_accuracy:
        print(f'For {name} dataset, the accuracies which was returned to be best for 20%, 40%, 60%, 80%, 100% are {lr_accuracies} respectively')
        return 1 
    elif accuracy == svm_accuracy:
        print(f'For {name} dataset, the accuracies which was returned to be best for 20%, 40%, 60%, 80%, 100% are {svm_accuracies} respectively')
        return 2
    elif accuracy == rf_accuracy:
        print(f'For {name} dataset, the accuracies which was returned to be best for 20%, 40%, 60%, 80%, 100% are {rf_accuracies} respectively')
        return 3
    else:
        print(f'For {name} dataset, the accuracies which was returned to be best for 20%, 40%, 60%, 80%, 100% are {nn_accuracies} respectively')
        return 4

def select_and_predict_model(name, accuracies, lr_model, svm_model, rf_model, nn_model, test_data):    
    # Find the model value
    model_value = accuracies
    # Select the best model based on model_value
    if model_value == 1:
        best_model = lr_model
    elif model_value == 2:
        best_model = svm_model
    elif model_value == 3:
        best_model = rf_model
    else:
        best_model = nn_model
    
    if best_model == nn_model:
        print(f'For {name} the best model is Neural Network')
        predictions = best_model.predict(test_data)
        return (predictions > 0.5).astype(int).flatten()
    else:
        print(f'For {name} the best model is {best_model}')
        return best_model.predict(test_data)

def save_predictions_to_file(predictions, filename):
    with open(filename, 'w') as f:
        for pred in predictions:
            f.write(f"{pred}\n")

if __name__ == '__main__':

    # Train separate models for individual datasets (without PCA)
    svmModel_emoticon = SGDClassifier(loss='hinge', max_iter=1000, tol=1e-3, class_weight='balanced', random_state=42)
    svmModel_feat = SGDClassifier(loss='hinge', max_iter=1000, tol=1e-3, class_weight='balanced', random_state=42)
    svmModel_seq = SGDClassifier(loss='hinge', max_iter=1000, tol=1e-3, class_weight='balanced', random_state=42)
    
    rfModel_emoticon = RandomForestClassifier(n_estimators=50, max_depth=5, max_features='sqrt', n_jobs=-1, class_weight='balanced', random_state=42)
    rfModel_feat = RandomForestClassifier(n_estimators=50, max_depth=5, max_features='sqrt', n_jobs=-1, class_weight='balanced', random_state=42)
    rfModel_seq = RandomForestClassifier(n_estimators=50, max_depth=5, max_features='sqrt', n_jobs=-1, class_weight='balanced', random_state=42)
    
    # Train and evaluate individual datasets
    lr_emoticon_accuracies, lrModel_emoticon = train_and_evaluate_LR(train_emoticon_X, train_emoticon_Y, valid_emoticon_X, valid_emoticon_Y, 'emoticons')
    lr_feat_accuracies, lrModel_feat = train_and_evaluate_LR(train_feat_X, train_feat_Y, valid_feat_X, valid_feat_Y, 'feature')
    lr_seq_accuracies, lrModel_seq = train_and_evaluate_LR(train_seq_X, train_seq_Y, valid_seq_X, valid_seq_Y, 'sequence')
    
    svm_emoticon_accuracies = train_and_evaluate(svmModel_emoticon, train_emoticon_X, train_emoticon_Y, valid_emoticon_X, valid_emoticon_Y, 'emoticons')
    svm_feat_accuracies = train_and_evaluate(svmModel_feat, train_feat_X, train_feat_Y, valid_feat_X, valid_feat_Y, 'feature')
    svm_seq_accuracies = train_and_evaluate(svmModel_seq, train_seq_X, train_seq_Y, valid_seq_X, valid_seq_Y, 'sequence')
    
    rf_emoticon_accuracies = train_and_evaluate(rfModel_emoticon, train_emoticon_X, train_emoticon_Y, valid_emoticon_X, valid_emoticon_Y, 'emoticons')
    rf_feat_accuracies = train_and_evaluate(rfModel_feat, train_feat_X, train_feat_Y, valid_feat_X, valid_feat_Y, 'feature')
    rf_seq_accuracies = train_and_evaluate(rfModel_seq, train_seq_X, train_seq_Y, valid_seq_X, valid_seq_Y, 'sequence')
    
    nn_emoticon_accuracies, nn_emoticon_model = train_and_evaluate_NN(train_emoticon_X, train_emoticon_Y, valid_emoticon_X, valid_emoticon_Y, 'emoticons')
    nn_feat_accuracies, nn_feat_model = train_and_evaluate_NN(train_feat_X, train_feat_Y, valid_feat_X, valid_feat_Y, 'feature')
    nn_seq_accuracies, nn_seq_model = train_and_evaluate_NN(train_seq_X, train_seq_Y, valid_seq_X, valid_seq_Y, 'sequence')
    
    # Train separate models for combined dataset (with PCA)
    svmModel_combined = SGDClassifier(loss='hinge', max_iter=1000, tol=1e-3, class_weight='balanced', random_state=42)
    rfModel_combined = RandomForestClassifier(n_estimators=50, max_depth=5, max_features='sqrt', n_jobs=-1, class_weight='balanced', random_state=42)
    
    lr_combined_accuracies, lrModel_combined = train_and_evaluate_LR(train_combined_X_pca, train_combined_Y, valid_combined_X_pca, valid_combined_Y, 'combined')
    svm_combined_accuracies = train_and_evaluate(svmModel_combined, train_combined_X_pca, train_combined_Y, valid_combined_X_pca, valid_combined_Y, 'combined')
    rf_combined_accuracies = train_and_evaluate(rfModel_combined, train_combined_X_pca, train_combined_Y, valid_combined_X_pca, valid_combined_Y, 'combined')
    nn_combined_accuracies, nn_combined_model = train_and_evaluate_NN(train_combined_X_pca, train_combined_Y, valid_combined_X_pca, valid_combined_Y, 'combined')
    
    # Compute the maximum accuracies
    accuracies_emoticon = compute_max_accuracies(lr_emoticon_accuracies, svm_emoticon_accuracies, rf_emoticon_accuracies, nn_emoticon_accuracies, 'emoticons')
    accuracies_feat = compute_max_accuracies(lr_feat_accuracies, svm_feat_accuracies, rf_feat_accuracies, nn_feat_accuracies, 'features')
    accuracies_seq = compute_max_accuracies(lr_seq_accuracies, svm_seq_accuracies, rf_seq_accuracies, nn_seq_accuracies, 'sequence')
    accuracies_combined = compute_max_accuracies(lr_combined_accuracies, svm_combined_accuracies, rf_combined_accuracies, nn_combined_accuracies, 'combined')
    
    # Select the best models and predict on the test dataset
    pred_emoticons = select_and_predict_model('Emoticon Dataset', accuracies_emoticon, lrModel_emoticon, svmModel_emoticon, rfModel_emoticon, nn_emoticon_model, test_emoticon_X)
    pred_feat = select_and_predict_model('Feature Dataset', accuracies_feat, lrModel_feat, svmModel_feat, rfModel_feat, nn_feat_model, test_feat_X)
    pred_text = select_and_predict_model('Text Seq Dataset', accuracies_seq, lrModel_seq, svmModel_seq, rfModel_seq, nn_seq_model, test_seq_X)
    pred_combined = select_and_predict_model("combined dataset", accuracies_combined, lrModel_combined, svmModel_combined, rfModel_combined, nn_combined_model, test_combined_X_pca)

    # Saving predictions
    save_predictions_to_file(pred_emoticons, "predictions/pred_emoticon.txt")
    save_predictions_to_file(pred_feat, "predictions/pred_feat.txt")
    save_predictions_to_file(pred_text, "predictions/pred_text.txt")
    save_predictions_to_file(pred_combined, "predictions/pred_combined.txt")