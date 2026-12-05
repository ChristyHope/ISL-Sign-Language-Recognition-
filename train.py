import os
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. SETUP CONFIGURATION
DATA_PATH = "./MP_Data"
WORDS = ['mother', 'father', 'good_morning', 'tomorrow']
label_map = {label: num for num, label in enumerate(WORDS)}

X, y = [], []

# Replace your loading section in train.py with this:
print("Loading and Normalizing INCLUDE Data...")
for word in WORDS:
    word_path = os.path.join(DATA_PATH, word)
    for npy_file in os.listdir(word_path):
        res = np.load(os.path.join(word_path, npy_file))
        
        # Calculate mathematical mean across frames
        mean_features = np.mean(res, axis=0)
        
        # Center the data: Subtract the mean and divide by standard deviation
        # This makes the person's distance from the camera irrelevant
        normalized_features = (mean_features - np.mean(mean_features)) / (np.std(mean_features) + 1e-5)
        
        X.append(normalized_features)
        y.append(label_map[word])

# 2. SPLIT AND TRAIN
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

knn = KNeighborsClassifier(n_neighbors=3, weights='distance')
knn.fit(X_train, y_train)

# 3. VERIFY ACCURACY
y_pred = knn.predict(X_test)
score = accuracy_score(y_test, y_pred) * 100
print(f"\n==========================================")
print(f"Distance Classifier Validation Accuracy: {score:.2f}%")
print(f"==========================================")

# 4. SAVE MODEL
with open('isl_knn_model.pkl', 'wb') as f:
    pickle.dump(knn, f)
print("Model saved successfully as 'isl_knn_model.pkl'!")
