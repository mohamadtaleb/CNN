import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf

# تحميل النموذج المدرب
model = tf.keras.models.load_model('C:\\Users\\mhdwt\\OneDrive\\Desktop\\MWT\\myprojects\\مشروع فصلي 1\\qq\\mymodle.h5')

def preprocess_image(image_path):
    image = Image.open(image_path)
    image = image.resize((128, 128))
    image = np.array(image)
    image = image.astype('float32') / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def classify_image():
    try:
        # فتح نافذة لاختيار ملف الصورة
        file_path = filedialog.askopenfilename()
        if file_path:
            # معالجة الصورة
            processed_image = preprocess_image(file_path)
           
            # التنبؤ باستخدام النموذج
            prediction = model.predict(processed_image)
            result = np.argmax(prediction, axis=1)
            confidence = np.max(prediction) * 100  # حساب نسبة الثقة
           
            # تحويل النتيجة إلى نص
            result_text = "حميد" if result[0] == 0 else "خبيث"
           
            # عرض النتيجة مع نسبة الثقة
            messagebox.showinfo("النتيجة", f"التصنيف: {result_text}\n نسبة الثقة: {confidence:.2f}")
    except Exception as e:
        messagebox.showerror("خطأ", str(e))

# إنشاء نافذة التطبيق
root = tk.Tk()
root.title("تصنيف الصور")

# تحديد حجم الواجهة عند أول ظهورها
root.geometry("600x400")

# تحميل الصورة الخلفية
background_image = Image.open('C:\\Users\\mhdwt\\OneDrive\\Desktop\\MWT\\myprojects\\مشروع فصلي 1\\qq\\ww1.png')
background_photo = ImageTk.PhotoImage(background_image)

# إنشاء عنصر لعرض الصورة الخلفية
background_label = tk.Label(root, image=background_photo)
background_label.place(relwidth=1, relheight=1)

# زر لاختيار الصورة والتنبؤ
tk.Button(root, text="اختر صورة", command=classify_image).pack()

# تشغيل التطبيق
root.mainloop()

















