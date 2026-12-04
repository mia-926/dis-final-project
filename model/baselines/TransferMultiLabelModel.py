import keras
from tensorflow.keras.layers import Dense, Dropout


def projectionRelu(inputs):
    # Avoid TF-Metal dropping the fused Dense ReLU in graph mode.
    return keras.ops.maximum(inputs, 0)


class TransferMultiLabelModel(keras.Model):
    def __init__(self, num_classes, size="small", *, second_dense_units=None, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.size = size
        self.second_dense_units = second_dense_units
        resnet = keras.applications.ResNet50 if size == "small" else keras.applications.ResNet101
        self.base_model = resnet(weights="imagenet", include_top=False, pooling="avg")
        self.base_model.trainable = False
        self.firstLayer = Dense(256, activation=projectionRelu)
        self.dropout = Dropout(0.3)
        self.secondLayer = (
            Dense(second_dense_units, activation=projectionRelu)
            if second_dense_units is not None else None
        )
        self.outputLayer = Dense(num_classes, activation="softmax")

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes,
            "size": self.size,
            "second_dense_units": self.second_dense_units,
        })
        return config
        
    def call(self, inputs, training=False):
        x = keras.ops.cast(inputs, "float32")
        x = keras.applications.resnet.preprocess_input(x)
        x = self.base_model(x, training=False)
        x = self.firstLayer(x)
        x = self.dropout(x, training=training)
        if self.secondLayer is not None:
            x = self.secondLayer(x)
        return self.outputLayer(x)
