from pathlib import Path

import keras


SOURCE = "TransferClassBaseline_v0_v2_.001"
NAME = "FineTunedTransferClassBaseline_v0_v2"
CHECKPOINT = Path("model/savedModels") / SOURCE / "fold1.keras"


def projectionRelu(inputs):
    # Avoid TF-Metal dropping the fused Dense ReLU in graph mode.
    return keras.ops.maximum(inputs, 0)

"""
This functionallows to pass in a checkpoint so we can start finetuning after already
training the head with a MultiLabelModel
"""
def load_pretrained_model(num_classes, *, image_shape, unfreeze_from=5, checkpoint=CHECKPOINT):
    model = FineTunedTransferMultiLabelModel(num_classes, unfreeze_from=unfreeze_from)
    model.build((None, *image_shape))
    model.load_weights(str(checkpoint))
    return model

"""
Define FineTunedTransferMultiLabelModel class
This is the same as TransferMultiLabelModel
except instead of using ResNet as a feature extractor,
we are fine-tuning it by unfreezing either the last stage
or last 2 stages

When initializing the class, you can pass what stage you want 
to unfreeze from

Like the other baselines, this has a dense layer with 256 nodes, 
dropout, and an output layer for the 9 emotions using softmax

The projectionRelu is used because normal relu does not work
properly on apply silicon gpu but it does the same thing
"""
@keras.saving.register_keras_serializable()
class FineTunedTransferMultiLabelModel(keras.Model):
    #The original ResNet50 transfer classifier with selected final stages unfrozen
    def __init__(self, num_classes, unfreeze_from=5, *, backbone_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.unfreeze_from = unfreeze_from
        self.base_model = keras.applications.ResNet50(
            weights=backbone_weights, include_top=False, pooling="avg"
        )
        self.configure_fine_tuning()
        self.firstLayer = keras.layers.Dense(256, activation=projectionRelu)
        self.dropout = keras.layers.Dropout(0.3)
        self.outputLayer = keras.layers.Dense(num_classes, activation="softmax")

    def configure_fine_tuning(self):
        self.base_model.trainable = True
        prefixes = tuple(f"conv{stage}_" for stage in range(self.unfreeze_from, 6))
        for layer in self.base_model.layers:
            layer.trainable = layer.name.startswith(prefixes) and not isinstance(
                layer, keras.layers.BatchNormalization
            )

    def build(self, input_shape):
        pooled_shape = self.base_model.compute_output_shape(input_shape)
        self.firstLayer.build(pooled_shape)
        self.outputLayer.build(self.firstLayer.compute_output_shape(pooled_shape))
        super().build(input_shape)

    def get_config(self):
        return {
            **super().get_config(),
            "num_classes": self.num_classes,
            "unfreeze_from": self.unfreeze_from,
        }

    def call(self, inputs, training=False):
        x = keras.ops.cast(inputs, "float32")
        x = keras.applications.resnet.preprocess_input(x)
        x = self.base_model(x, training=False)
        x = self.firstLayer(x)
        x = self.dropout(x, training=training)
        return self.outputLayer(x)
