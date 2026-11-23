import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten


class SingleLabelModel(keras.Model):
    def __init__(self, num_classes, num_filters=8, filter_size=3, **kwargs):
            super().__init__(**kwargs)

            self.conv1 = Conv2D(
                filters=num_filters,
                kernel_size=filter_size,
                activation="relu"
            )
            self.pool = MaxPooling2D(pool_size=2)
            self.flatten = Flatten()
            self.output = Dense(num_classes, activation="softmax")
        
    def call(self, inputs, training=False):
        x = self.conv1(inputs)
        x = self.pool(x)
        x = self.flatten(x)
        return self.output(x)
      
