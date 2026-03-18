import keras
import tensorflow
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Flatten, Dropout
from keras.layers import Conv2D, MaxPooling2D
import matplotlib.pyplot as plt
from keras.constraints import MaxNorm
from keras.utils import np_utils
from tensorflow.keras.optimizers import SGD
from keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

for i in range(9):
    plt.subplot(330 + 1+ i)
    plt.imshow(x_train[i])

plt.show() 

num_classes = 10
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)

x_train = x_train.astype("float32")
x_test = x_test.astype("float32")

x_train /= 255
x_test /= 255

print(f"x_train shape: {x_train.shape}")
print(x_train.shape[0], "train samples")
print(x_test.shape[0], "test samples")

model = Sequential()
model.add(Conv2D(32, (3 ,3), input_shape = (32,32,3), activation="relu", padding="same"))
model.add(Dropout(0.2))
model.add(Conv2D(32, (3,3), activation="relu", padding= "same"))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Conv2D(64, (3,3), activation="relu", padding= "same"))
model.add(Dropout(0.2))
model.add(Conv2D(64, (3,3), activation="relu", padding= "same"))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Conv2D(128, (3,3), activation="relu", padding= "same"))
model.add(Dropout(0.2))
model.add(Conv2D(128, (3,3), activation="relu", padding= "same"))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Flatten())
model.add(Dropout(0.2))
model.add(Dense(1024, activation="relu", kernel_constraint=MaxNorm(3)))
model.add(Dropout(0.2))
model.add(Dense(512, activation="relu", kernel_constraint=MaxNorm(3)))
model.add(Dropout(0.2))
model.add(Dense(num_classes, activation="softmax"))
print(model.summary())

opt = SGD(learning_rate = 0.01, momentum=0.9, decay=0.0002, nesterov=False)
model.compile(loss="categorical_crossentropy", optimizer=opt,metrics=["accuracy"])