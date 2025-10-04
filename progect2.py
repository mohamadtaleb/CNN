import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# معالجة البيانات
data_gen = ImageDataGenerator( rescale=1./255, validation_split=0.2)

train_data = data_gen.flow_from_directory(
    'C:\\Users\\mhdwt\\OneDrive\\Desktop\\MWT\\myprojects\\مشروع فصلي 2\\MTaleb\\data4',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = data_gen.flow_from_directory(
    'C:\\Users\\mhdwt\\OneDrive\\Desktop\\MWT\\myprojects\\مشروع فصلي 2\\MTaleb\\data4',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(3, activation='softmax')  # ثلاث فئات:  حميد،خبيث، وصورة ليست ورم
])



model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


# تدريب النموذج
history = model.fit(train_data, validation_data=val_data, epochs=25)

# حفظ النموذج
model.save('tumor_classifier_model.h5')


import matplotlib.pyplot as plt

# رسم الخسارة والدقة
def plot_metrics(history):
    plt.figure(figsize=(12, 5))

    # خسارة التدريب والتحقق
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='خسارة التدريب')
    plt.plot(history.history['val_loss'], label='خسارة التحقق')
    plt.legend()
    plt.title('الخسارة عبر الحقب')

    # دقة التدريب والتحقق
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='دقة التدريب')
    plt.plot(history.history['val_accuracy'], label='دقة التحقق')
    plt.legend()
    plt.title('الدقة عبر الحقب')

    plt.show()

plot_metrics(history)

