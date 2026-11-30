import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, UnitNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

num_filters=8
filter_size=(3,3)

class ImageEncoder(keras.Model):
    def __init__(self, latentSpaceDimension, **kwargs):
            super().__init__(**kwargs)
            self.latentSpaceDimension = latentSpaceDimension
            self.base_model = keras.applications.ResNet50(
                    weights="imagenet",
                    include_top=False,
                    pooling="avg"
                )
            self.base_model.trainable = False
            self.firstLayer = Dense(256, activation="relu")
            self.dropout = Dropout(0.3)
            self.outputLayer = Dense(latentSpaceDimension)
            self.normalize = UnitNormalization(axis=-1)
    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.latentSpaceDimension})
        return config
        
    def call(self, inputs, training=False):
        x = keras.ops.cast(inputs, "float32")
        x = keras.applications.resnet50.preprocess_input(x)
        x = self.base_model(inputs, training=False)
        x = self.firstLayer(x)
        x = self.dropout(x, training=training)
        x = self.outputLayer(x)
        return self.normalize(x)

class TextEncoder(keras.Model):
    def __init__(self, latentSpaceDimension, **kwargs):
            super().__init__(**kwargs)

            self.base_model = keras.models.BertTextEmbedder.from_preset(
                "all_minilm_l6_v2_en"
            )
            self.base_model.trainable = False
            self.firstLayer = Dense(256, activation="relu")
            self.dropout = Dropout(0.3)
            self.outputLayer = Dense(latentSpaceDimension, activation="softmax")
            self.normalize = UnitNormalization(axis=-1)
    def get_config(self):
        config = super().get_config()
        config.update({"latentSpaceDimension": self.latentSpaceDimension})
        return config
        
    def call(self, inputs, training=False):
        x = self.base_model(inputs, training=False)
        x = self.firstLayer(x)
        x = self.dropout(x, training=training)
        x = self.outputLayer(x)
        return self.normalize(x)
    
class latentSpaceModel(keras.Model):
    def __init__(self, latentSpaceDimension, **kwargs):
        super().__init__(**kwargs)
        self.latentSpaceDimension = latentSpaceDimension
        self.imageEncoder = ImageEncoder(latentSpaceDimension)
        self.textEncoder = TextEncoder(latentSpaceDimension)
    def get_config(self):
        config = super().get_config()
        config.update({"latentSpaceDimension": self.latentSpaceDimension})
        return config
        
    def call(self, inputs, training=False):
        imageInputs, textInputs = inputs
        imageVector = self.imageEncoder(
            imageInputs, training=training
        )
        textVector = self.textEncoder(
            textInputs, training=training
        )
        return imageVector, textVector