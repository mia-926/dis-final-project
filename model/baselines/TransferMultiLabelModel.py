import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout

num_filters=8
filter_size=3

class TransferMultiLabelModel(keras.Model):
    def __init__(self, num_classes, **kwargs):
            super().__init__(**kwargs)

            self.base_model = keras.applications.ResNet50(
                    weights="imagenet",
                    include_top=False,
                )
            self.base_model.trainable = False
            self.firstLayer = Dense(256, activation="relu")
            self.dropout = Dropout(0.3)
            self.outputLayer = Dense(num_classes, activation="softmax")
    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config
        
    def call(self, inputs, training=False):
        inputs = keras.ops.cast(inputs, "float32") / 255.0 
        x = self.base_model(inputs, training=False)
        x = self.firstLayer(inputs)
        x = self.dropout(x)
        return self.outputLayer(x)
      
