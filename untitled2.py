import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
import gc
from PIL import Image
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.models import load_model

# # # # # # # # إعداد المسارات
data_dir = 'C:\\Users\\mhdwt\\OneDrive\\Desktop\\MWT\\myprojects\\مشروع فصلي 1\\qq\\data4'

# # # # # # # # تحميل البيانات
def load_data(data_dir):
    images = []
    labels = []
   
    for label in os.listdir(data_dir):
        label_dir = os.path.join(data_dir, label)
        if os.path.isdir(label_dir):
            for img_file in os.listdir(label_dir):
                img_path = os.path.join(label_dir, img_file)
                img = plt.imread(img_path)
                # img = cv2.resize(img, (128, 128))  #  حجم الصورة إلى 128
                Image.open(img_path).convert('RGB')
                images.append(img)
                labels.append(label)
   
    return np.array(images), np.array(labels)

# # # # # # # # تحميل البيانات
X, y = load_data(data_dir)

print('orgenal labels:',np.unique(y))
# # # # # # # # # تطبيع البيانات
X = X.astype('float32') / 255.0
encoder=OneHotEncoder(sparse_output=False)
y=encoder.fit_transform(y.reshape(-1,1))

# # # # # # # تحقق من الأبعاد
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)
print(np.isnan(X).sum())
print(np.isnan(y).sum())
# # # # # # # تقسيم البيانات إلى مجموعة تدريب واختبار
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # # # # # # تحقق من الأبعاد بعد التقسيم
print("Shape of X_train:", X_train.shape)
print("Shape of X_test:", X_test.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of y_test:", y_test.shape)

# # # # # # # # إنشاء نموذج CNN
model = Sequential([
    Conv2D(8, (3, 3), activation='relu', input_shape=(128,128, 3)),  #  عدد الفلاتر إلى 16
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(16, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(32, activation='relu'),  #  عدد الوحدات إلى 64
    Dropout(0.5),
    Dense(2, activation='softmax')  # عدد الفئات
])

# # # # # # تجميع النموذج
model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

# # # # # # طباعة ملخص النموذج
model.summary()

# # # # # # استخدام Data Augmentation
datagen = ImageDataGenerator(rotation_range=20,
                              width_shift_range=0.1,
                              height_shift_range=0.1,
                              shear_range=0.1,
                              zoom_range=0.1,
                              horizontal_flip=True)

datagen.fit(X_train)

# # # # # # تحرير الذاكرة غير المستخدمة
class ClearMemory(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        gc.collect()

# # # # # # # # # تدريب النموذج 
mymodle = model.fit(datagen.flow(X_train, y_train, batch_size=16),  #  حجم الدفعة إلى 8
                    validation_data=(X_test, y_test),
                    epochs=50,
                    )

# # # # # # تقييم النموذج
loss, accuracy = model.evaluate(X_test, y_test)
print(f'Test accuracy: {accuracy * 100:.2f}%')

# # # # # # # # # رسم دقة التدريب والتقييم
plt.plot(mymodle.history['accuracy'], label='Training Accuracy')
plt.plot(mymodle.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.show()

model.save('C:\\Users\\mhdwt\\OneDrive\\Desktop\\MWT\\myprojects\\مشروع فصلي 1\\qq\\mymodle.h5')
