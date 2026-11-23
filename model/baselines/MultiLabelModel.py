import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten

num_filters=8
filter_size=(3,3)

num_filters=8, 
filter_size=3

class MultiLabelModel(keras.Model):
    def __init__(self, num_classes, **kwargs):
            super().__init__(**kwargs)

            self.conv1 = Conv2D(
                filters=num_filters,
                kernel_size=filter_size,
                activation="relu"
            )
            self.pool = MaxPooling2D(pool_size=2)
            self.flatten = Flatten()
            self.output_layer = Dense(num_classes, activation="softmax")
            self.rescale = keras.layers.Rescaling(1.0/255)
        
    def call(self, inputs, training=False):
        x = self.rescale(x)
        x = self.conv1(inputs)
        x = self.pool(x)
        x = self.flatten(x)
        return self.output_layer(x)
      
