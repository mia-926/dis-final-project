import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

num_filters=8
filter_size=(3,3)

def projectionRelu(inputs):
    # Avoid TF-Metal dropping the fused Dense ReLU in graph mode.
    return keras.ops.maximum(inputs, 0)


class SingleLabelModel(keras.Model):
    def __init__(self, num_classes, **kwargs):
            super().__init__(**kwargs)
            self.num_classes = num_classes
            self.conv1 = Conv2D(
                filters=num_filters,
                kernel_size=filter_size,
                activation=projectionRelu
            )
            self.pool = MaxPooling2D(pool_size=2)
            self.flatten = Flatten()
            self.output_layer = Dense(num_classes, activation="softmax")

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config
        
    def call(self, inputs, training=False):
        inputs = keras.ops.cast(inputs, "float32") / 255.0 
        x = self.conv1(inputs)
        x = self.pool(x)
        x = self.flatten(x)
        return self.output_layer(x)
