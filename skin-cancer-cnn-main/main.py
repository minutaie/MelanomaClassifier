# excessive comments so i remember what i'm doing

# imports! 'as' declaration to make easier & more readable :)
import tensorflow as tf #  core deep learning framework used to build and train the cnn
import matplotlib.pyplot as plt # plotting training results 
import numpy as np #  math library for arrays and numerical operations
import os # access to operating system functionality like file paths
import cv2 # read and process individual test images
from sklearn.metrics import classification_report, confusion_matrix # detailed evaluation metrics
import seaborn as sns # enhanced data visualization

# Loading the dataset!

batch_size = 32 # size of batch used in each training round before updating weights
img_size = (224, 224) # size of said image

# loads images from the folders
# assigns labels based on folder namescles
# converts to tf.data.Dataset object for training
# resized to 224x224 pixels, batches of 32 


# train dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    "C:\\Users\\evgat\\archive\\melanoma_cancer_dataset\\train", image_size = img_size, batch_size = batch_size
)

# testing dataset
val_ds = tf.keras.utils.image_dataset_from_directory(
    "C:\\Users\\evgat\\archive\\melanoma_cancer_dataset\\test", image_size = img_size, batch_size = batch_size
)

# normalization
    # rescales pixel values from [0, 255] to [0.0, 1.0]
    # ensures all inputs are on same scale
    # neural networks lock in when inputs are normalized
normalization = tf.keras.layers.Rescaling(1./255) 

# augmentation
    # artificially expands dataset by creating modified copies of existing images
    # helps prevent overfitting to make model accurate to real world
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"), # mirrors image left/right
    tf.keras.layers.RandomRotation(0.1), # randomly rotates +/- 36 degrees
])

# apply normalization and augmentation
    # applies pre-processing to every image during training
    # training gets both, validation gets only normalization 

train_ds = train_ds.map(lambda x, y: (augmentation(normalization(x)), y))
val_ds = val_ds.map(lambda x, y: (normalization(x), y))


# building the model

model = tf.keras.Sequential()

#  Conv2D applies 32 filters with a kernel size of 3x3 to learn low-level features like edges
# Relu introduces non-linearity (activation function)
model.add(tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(224,224,3))) 
# Downsamples the feature maps, reducing computation and overfitting
model.add(tf.keras.layers.MaxPooling2D())

# Stacking more Conv layers helps the model learn complex features (like textures, shapes, etc.)

model.add(tf.keras.layers.Conv2D(64, 3, activation='relu')) 
model.add(tf.keras.layers.MaxPooling2D())

model.add(tf.keras.layers.Conv2D(128, 3, activation='relu'))
model.add(tf.keras.layers.MaxPooling2D())

# Converts the 3D output into a 1D vector
model.add(tf.keras.layers.Flatten())

# Fully connected layer with 128 neurons
model.add(tf.keras.layers.Dense(128, activation='relu'))

# 2 neurons: one for each class (benign, malignant)
# softmax for "benign" and "malignant"
model.add(tf.keras.layers.Dense(2, activation='softmax'))

# adam:  adaptive optimizer that’s fast and effective
# sparse_categorical_crossentropy
# tracks accuracy during training and validation
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# model.summary()

logdir = 'logs'
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir = logdir)
hist = model.fit(train_ds, epochs=20, validation_data=val_ds, callbacks=[tensorboard_callback])

fig = plt.figure()
plt.plot(hist.history['loss'], color='purple', label='loss')
plt.plot(hist.history['val_loss'], color='pink', label='val_loss')
fig.suptitle('Loss', fontsize=20)
plt.legend(loc="upper left")
plt.show()

fig = plt.figure()
plt.plot(hist.history['accuracy'], color='purple', label='accuracy')
plt.plot(hist.history['val_accuracy'], color='pink', label='val_accuracy')
fig.suptitle('Loss', fontsize=20)
plt.legend(loc="upper left")
plt.show()

pre = tf.keras.metrics.Precision()
re = tf.keras.metrics.Recall()
acc = tf.keras.metrics.BinaryAccuracy()

for batch in val_ds.as_numpy_iterator():
    X, y = batch
    yhat = tf.argmax(model.predict(X), axis=1)  # convert softmax probs -> class labels
    y = tf.cast(y, tf.int64)                    # Ensure label and pred dtypes match
    pre.update_state(y, yhat)
    re.update_state(y, yhat)
    acc.update_state(y, yhat)

print(f'Precision: {pre.result().numpy():.2f}, Recall: {re.result().numpy():.2f}, Accuracy: {acc.result().numpy():.2f}')


# model testing

IMG_SIZE = (224, 224)
class_names = train_ds.class_names  # Should be ['benign', 'malignant']

print(f"\nClass names: {class_names}")  # Verify the order!

# evaluation function

def evaluate_model(model, val_ds):
    """Calculate precision, recall, accuracy on validation set"""
    
    # Correct metrics for multi-class classification
    all_labels = []
    all_predictions = []
    
    for batch in val_ds.as_numpy_iterator():
        X, y = batch
        predictions = model.predict(X, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        
        all_labels.extend(y)
        all_predictions.extend(predicted_classes)
    
    # Convert to numpy arrays
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    
    # Print detailed metrics
    print("\n" + "="*50)
    print("VALIDATION SET PERFORMANCE")
    print("="*50)
    print(classification_report(all_labels, all_predictions, 
                                target_names=class_names, digits=4))
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_predictions)
    print("\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Benign  Malignant")
    print(f"Actual Benign    {cm[0][0]:4d}     {cm[0][1]:4d}")
    print(f"     Malignant   {cm[1][0]:4d}     {cm[1][1]:4d}")
    
    return all_labels, all_predictions

# Run evaluation
labels, predictions = evaluate_model(model, val_ds)


# predicting on new images

def predict_new_image(img_path, model, class_names=class_names):
    """Predict on a single new image"""
    
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        return None
    
    try:
        # Load and preprocess image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read image: {img_path}")
            return None
        
        # Resize and normalize
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Predict
        prediction = model.predict(img, verbose=0)
        predicted_class_idx = np.argmax(prediction)
        predicted_class = class_names[predicted_class_idx]
        confidence = prediction[0][predicted_class_idx]
        
        # Show both class probabilities
        benign_prob = prediction[0][0] * 100
        malignant_prob = prediction[0][1] * 100
        
        print(f"\n{os.path.basename(img_path)}:")
        print(f"  → Prediction: {predicted_class.upper()}")
        print(f"  → Confidence: {confidence*100:.2f}%")
        print(f"  → Benign: {benign_prob:.2f}% | Malignant: {malignant_prob:.2f}%")
        
        return predicted_class, confidence
        
    except Exception as e:
        print(f" Error processing {img_path}: {e}")
        return None


def run_mole_predictions(model):
    """Test model on new images in 'new_moles' folder"""
    
    new_image_folder = "new_moles"
    
    if not os.path.exists(new_image_folder):
        print(f"\nFolder '{new_image_folder}' not found.")
        print(f"   Create folder and add test images to use this feature.")
        return
    
    # Get all image files
    image_files = [f for f in os.listdir(new_image_folder) 
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    
    if not image_files:
        print(f"\n No images found in '{new_image_folder}' folder.")
        return
    
    print("\n" + "="*50)
    print(f"PREDICTING ON {len(image_files)} NEW IMAGES")
    print("="*50)
    
    results = []
    for filename in sorted(image_files):
        img_path = os.path.join(new_image_folder, filename)
        result = predict_new_image(img_path, model)
        if result:
            results.append((filename, result[0], result[1]))
    
    # Summary
    if results:
        print("\n" + "="*50)
        print("SUMMARY")
        print("="*50)
        benign_count = sum(1 for _, pred, _ in results if pred == 'benign')
        malignant_count = len(results) - benign_count
        print(f"Total images: {len(results)}")
        print(f"Benign: {benign_count}")
        print(f"Malignant: {malignant_count}")


# Run predictions on new images
run_mole_predictions(model)