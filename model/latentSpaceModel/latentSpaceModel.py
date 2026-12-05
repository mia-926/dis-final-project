import keras
import keras_hub
from keras.layers import Dense, Dropout, UnitNormalization
from tensorflow import GradientTape, constant
import numpy as np


@keras.saving.register_keras_serializable(package="ArtEmis")
def projectionRelu(inputs):
    # Avoid TF-Metal dropping the fused Dense ReLU in graph mode.
    return keras.ops.maximum(inputs, 0)


@keras.saving.register_keras_serializable(package="ArtEmis")
class ImageEncoder(keras.Model):
    def __init__(self, latentSpaceDimension, backbone="ResNet50", weights="imagenet", **kwargs):
            super().__init__(**kwargs)
            self.latentSpaceDimension = latentSpaceDimension
            self.backbone = backbone
            self.base_model = getattr(keras.applications, backbone)(
                    weights=weights,
                    include_top=False,
                    pooling="avg"
                )
            self.base_model.trainable = False
            self.firstLayer = Dense(256, activation=projectionRelu)
            self.dropout = Dropout(0.3)
            self.outputLayer = Dense(latentSpaceDimension)
            self.normalize = UnitNormalization(axis=-1)
    def build(self, input_shape):
        self.firstLayer.build((None, self.base_model.output_shape[-1]))
        self.outputLayer.build((None, 256))
        super().build(input_shape)

    def get_config(self):
        config = super().get_config()
        config.update({"latentSpaceDimension": self.latentSpaceDimension, "backbone": self.backbone})
        return config
        
    def call(self, inputs, training=False):
        x = keras.ops.cast(inputs, "float32")
        x = keras.applications.resnet50.preprocess_input(x)
        x = self.base_model(x, training=False)
        x = self.firstLayer(x)
        x = self.dropout(x, training=training)
        x = self.outputLayer(x)
        return self.normalize(x)

@keras.saving.register_keras_serializable(package="ArtEmis")
class TextEncoder(keras.Model):
    def __init__(self, latentSpaceDimension, preset="all_minilm_l6_v2_en", loadWeights=True, **kwargs):
            super().__init__(**kwargs)

            self.preset = preset
            self.base_model = keras_hub.models.TextEmbedder.from_preset(
                preset, load_weights=loadWeights, compile=False
            )
            self.latentSpaceDimension = latentSpaceDimension
            self.base_model.trainable = False
            self.firstLayer = Dense(256, activation=projectionRelu)
            self.dropout = Dropout(0.3)
            self.outputLayer = Dense(latentSpaceDimension)
            self.normalize = UnitNormalization(axis=-1)
    def build(self, input_shape):
        self.firstLayer.build((None, self.base_model.output_shape[-1]))
        self.outputLayer.build((None, 256))
        super().build(input_shape)

    def get_config(self):
        config = super().get_config()
        config.update({"latentSpaceDimension": self.latentSpaceDimension, "preset": self.preset})
        return config
        
    def call(self, inputs, training=False):
        inputs = self.base_model.preprocessor(inputs)
        x = self.base_model(inputs, training=False)
        x = self.firstLayer(x)
        x = self.dropout(x, training=training)
        x = self.outputLayer(x)
        return self.normalize(x)
    
@keras.saving.register_keras_serializable(package="ArtEmis")
class latentSpaceModel(keras.Model):
    def __init__(
        self, allLabels, latentSpaceDimension, temperatures, emotionLossWeight,
        imageBackbone="ResNet50", textPreset="all_minilm_l6_v2_en",
        imageWeights="imagenet", textWeights=True, **kwargs,
    ):
        super().__init__(**kwargs)
        self.latentSpaceDimension = latentSpaceDimension
        self.imageEncoder = ImageEncoder(latentSpaceDimension, backbone=imageBackbone, weights=imageWeights)
        self.textEncoder = TextEncoder(latentSpaceDimension, preset=textPreset, loadWeights=textWeights)
        self.allLabels = list(allLabels)

        self.emotionLossWeight = emotionLossWeight
        self.emotionPrompts = constant(["This painting evokes a feeling of " + label for label in self.allLabels])

        self.temperatures = temperatures
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.contrastive_tracker = keras.metrics.Mean(name="contrastive_loss")
        self.emotion_tracker = keras.metrics.Mean(name="emotion_loss")
    def build(self, input_shape):
        if not self.imageEncoder.built:
            self.imageEncoder.build(input_shape[0])
        if not self.textEncoder.built:
            self.textEncoder.build(input_shape[1])
        super().build(input_shape)

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.contrastive_tracker,
            self.emotion_tracker
        ]

    def train_step(self, data):
        (images, descriptions), emotion_distributions, _ = keras.utils.unpack_x_y_sample_weight(data)
        with GradientTape() as tape:
            imageVectors, textVectors = self((images, descriptions), training=True)

            contrastiveLoss = self.calculateContrastiveLoss(imageVectors, textVectors, self.temperatures["contrastive"])

            emotionEmbedding = self.textEncoder(self.emotionPrompts, training = False)

            emotionLoss = self.calculateEmotionLoss(imageVectors, emotionEmbedding, emotion_distributions, self.temperatures["emotion"])

            totalLoss = contrastiveLoss + (self.emotionLossWeight * emotionLoss)

        gradients = tape.gradient(totalLoss, self.trainable_variables)

        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
                                       
        self.loss_tracker.update_state(totalLoss)
        self.contrastive_tracker.update_state(contrastiveLoss)
        self.emotion_tracker.update_state(emotionLoss)

        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        (images, descriptions), emotion_distributions, _ = keras.utils.unpack_x_y_sample_weight(data)
        
        imageVectors, textVectors = self((images, descriptions), training=False)

        contrastiveLoss = self.calculateContrastiveLoss(imageVectors, textVectors, self.temperatures["contrastive"])

        emotionEmbedding = self.textEncoder(self.emotionPrompts, training = False)

        emotionLoss = self.calculateEmotionLoss(imageVectors, emotionEmbedding, emotion_distributions, self.temperatures["emotion"])

        totalLoss = contrastiveLoss + (self.emotionLossWeight * emotionLoss)
                                       
        self.loss_tracker.update_state(totalLoss)
        self.contrastive_tracker.update_state(contrastiveLoss)
        self.emotion_tracker.update_state(emotionLoss)

        return {m.name: m.result() for m in self.metrics}
    
    def calculateContrastiveLoss(self, imageEmbeddings, textEmbeddings, temperature):
        similarities = keras.ops.divide(keras.ops.matmul(imageEmbeddings, keras.ops.transpose(textEmbeddings)), temperature)
        labels = keras.ops.arange(keras.ops.shape(similarities)[0])

        loss = keras.losses.sparse_categorical_crossentropy(
            labels,
            similarities,
            from_logits=True
        )

        transposeLoss = keras.losses.sparse_categorical_crossentropy(
            labels,
            keras.ops.transpose(similarities),
            from_logits=True
        )
        return (keras.ops.mean(loss) + keras.ops.mean(transposeLoss))/2
    
    def calculateEmotionLoss(self, imageEmbeddings, emotionEmbeddings, emotionDistributions, temperature):
        similarities = keras.ops.matmul(
            imageEmbeddings,
            keras.ops.transpose(emotionEmbeddings)
        ) / temperature

        loss = keras.losses.categorical_crossentropy(
            emotionDistributions,
            similarities,
            from_logits=True
        )

        return keras.ops.mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({
            "allLabels": self.allLabels,
            "latentSpaceDimension": self.latentSpaceDimension,
            "imageBackbone": self.imageEncoder.backbone,
            "textPreset": self.textEncoder.preset,
            "temperatures": self.temperatures,
            "emotionLossWeight": self.emotionLossWeight
        })
        return config

    @classmethod
    def from_config(cls, config, custom_objects=None):
        # A saved latent model already contains the encoder weights.
        config = {**config, "imageWeights": None, "textWeights": False}
        return super().from_config(config, custom_objects=custom_objects)
        
    def call(self, inputs, training=False):
        imageInputs, textInputs = inputs
        imageVector = self.imageEncoder(
            imageInputs, training=training
        )
        textVector = self.textEncoder(
            textInputs, training=training
        )
        return imageVector, textVector
