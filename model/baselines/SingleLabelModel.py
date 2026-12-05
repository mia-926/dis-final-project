import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

num_filters=8
filter_size=(3,3)

def projectionRelu(inputs):
    # Avoid TF-Metal dropping the fused Dense ReLU in graph mode.
    return keras.ops.maximum(inputs, 0)

"""
Define SingleLabelModel class
This is the baseline model where each artwork
is just labeled with the majority emotion.
We removed any artworks where there was a tie from training
and evaluation. 

It consists of a convolution layer followed by max pooling 
and a Dense layer with 256 nodes

The projectionRelu is used because normal relu does not work
properly on apply silicon gpu but it does the same thing

And then finally a dropout layer and an output layer of all 9 
classes using softmax
"""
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
            self.firstLayer = Dense(256, activation=projectionRelu)
            self.dropout = Dropout(0.3)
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
        x = self.firstLayer(x)
        x = self.dropout(x, training=training)
        return self.output_layer(x)
