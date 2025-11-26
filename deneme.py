import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

print("TensorFlow Versiyonu:", tf.__version__)

# 1. Veri Kümesini Yükleme ve Hazırlama
# MNIST veri kümesi: 0-9 arası el yazısı rakamlar
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Görüntüleri normalleştirme: 0-255 piksel değerlerini 0-1 aralığına sıkıştır
train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

train_labels = tf.keras.utils.to_categorical(train_labels)
test_labels = tf.keras.utils.to_categorical(test_labels)

print(f"Eğitim Görüntü Boyutu: {train_images.shape}")
print(f"Test Görüntü Boyutu: {test_images.shape}")
print(f"Eğitim Etiket Boyutu: {train_labels.shape}")

# 2. CNN Modelini Tanımlama
def create_cnn_model():
    model = models.Sequential()
    
    # 1. Evrişim Katmanı
    # 32 filtre, 3x3 boyutunda çekirdek (kernel), relu aktivasyon, input shape (giriş boyutu)
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
    model.add(layers.MaxPooling2D((2, 2)))

    # 2. Evrişim Katmanı
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    # 3. Evrişim Katmanı
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))

    # Düzleştirme (Flatten) Katmanı: 2D çıktıları 1D vektöre dönüştürür
    model.add(layers.Flatten())
    
    # Yoğun (Dense) Bağlantılı Katmanlar (Tamamen Bağlı Katmanlar)
    model.add(layers.Dense(64, activation='relu'))
    # Çıkış Katmanı: 10 sınıf (0-9 arası rakamlar), softmax olasılık dağılımı için
    model.add(layers.Dense(10, activation='softmax'))

    return model

cnn_model = create_cnn_model()

# Modeli Derleme (Compile)
# optimizer: ağırlıkları güncelleme algoritması
# loss: modelin ne kadar kötü performans gösterdiğini ölçen fonksiyon
# metrics: eğitim ve test sırasında izlenecek performans ölçütleri
cnn_model.compile(optimizer='adam',
                  loss='categorical_crossentropy', # Sınıflandırma için
                  metrics=['accuracy'])

# Model Özetini Görüntüleme
cnn_model.summary()

# 3. Modeli Eğitme
print("\n--- CNN Modeli Eğitiliyor ---")
history = cnn_model.fit(train_images, train_labels, 
                        epochs=5, # Eğitim döngüsü sayısı
                        batch_size=64, # Her adımda işlenecek örnek sayısı
                        validation_data=(test_images, test_labels)) # Doğrulama verisi

# 4. Model Performansını Değerlendirme
print("\n--- CNN Modeli Test Ediliyor ---")
test_loss, test_acc = cnn_model.evaluate(test_images, test_labels, verbose=2)
print(f"Test Doğruluğu: {test_acc:.4f}")

# 5. Sonuçları Görselleştirme
plt.figure(figsize=(12, 5))

# Doğruluk Grafiği
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.xlabel('Epok')
plt.ylabel('Doğruluk')
plt.legend()
plt.title('Eğitim ve Doğrulama Doğruluğu')

# Kayıp Grafiği
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
plt.xlabel('Epok')
plt.ylabel('Kayıp')
plt.legend()
plt.title('Eğitim ve Doğrulama Kaybı')

plt.show()

# Tahmin Örneği
print("\n--- Örnek Tahminler ---")
predictions = cnn_model.predict(test_images[:5]) # İlk 5 test görüntüsünü tahmin et
predicted_classes = np.argmax(predictions, axis=1) # En yüksek olasılıklı sınıfı al

plt.figure(figsize=(10, 4))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(test_images[i].reshape(28, 28), cmap='gray')
    plt.title(f"Tahmin: {predicted_classes[i]}\nGerçek: {np.argmax(test_labels[i])}")
    plt.axis('off')
plt.show()