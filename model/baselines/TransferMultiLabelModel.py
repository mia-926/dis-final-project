import keras
from tensorflow.keras.layers import Conv2D, Dense, Dropout, GlobalAveragePooling2D

num_filters=8
filter_size=(3,3)

class TransferMultiLabelModel(keras.Model):
    def __init__(self, num_classes, size = "small", **kwargs):
            super().__init__(**kwargs)
            self.num_classes = num_classes
            self.size = size
            if(self.size == "small"):
                ResNet = keras.applications.ResNet50
            else:
                ResNet = keras.applications.ResNet101

            self.base_model = ResNet(
                weights="imagenet",
                include_top=False,
                pooling=None
            )
            self.base_model.trainable = False
            self.firstLayer = Dense(256)
            self.dropout = Dropout(0.3)
            #self.secondLayer = Dense(64, activation="relu")
            self.outputLayer = Dense(num_classes, activation="softmax")
    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes,
            "size": self.size
        })
        return config
        
    def call(self, inputs, training=False):
        x = keras.ops.cast(inputs, "float32")
        x = keras.applications.resnet.preprocess_input(x)
        x = self.base_model(x, training=False)
        x = keras.ops.maximum(self.firstLayer(x), 0)
        x = self.dropout(x, training=training)
        return self.outputLayer(x)
      
