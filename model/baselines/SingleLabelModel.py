import keras
from keras import layers
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

num_filters=8
filter_size=(3,3)

class SingleLabelModel(keras.Model):
    def __init__(self, num_classes, **kwargs):
            super().__init__(**kwargs)

            self.conv1 = layers.Conv2D(
                filters=num_filters,
                kernel_size=filter_size,
                activation="relu"
            )
            self.pool = layers.MaxPooling2D(pool_size=2)
            self.flatten = layers.Flatten()
            self.output_layer = layers.Dense(num_classes, activation="softmax")
        
    def call(self, inputs, training=False):
        x = self.conv1(inputs)
        x = self.pool(x)
        x = self.flatten(x)
        return self.output_layer(x)
      
