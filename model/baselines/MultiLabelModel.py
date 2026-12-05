import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout

num_filters=8
filter_size=3

def projectionRelu(inputs):
    # Avoid TF-Metal dropping the fused Dense ReLU in graph mode.
    return keras.ops.maximum(inputs, 0)

"""
Define MultiLabelModel class
This is the baseline model where each artwork
is labeled with a vector representing the proportion 
of people that voted the associated emotion for that piece

For example if for the Mona Lisa, 5 people voted contenment,
2 voted amusement, and 1 voted sadness, then our associated vector
would look like: [0.25 0  0  0 .625  0  0  0.125  0]
given the emotions:
amusement, anger, awe, disgust, contentment, excitement, fear, sadness, and something else 

It consists of a convolution layer followed by max pooling 
and a dense layer with 256 nodes

The projectionRelu is used because normal relu does not work
properly on apply silicon gpu but it does the same thing

And then finally a dropout layer and an output layer of all 9 
classes using softmax
"""
class MultiLabelModel(keras.Model):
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
            self.rescale = keras.layers.Rescaling(1.0/255)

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
