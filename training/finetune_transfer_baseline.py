import argparse

import keras

from model.baselines.FineTunedTransferMultiLabelModel import (
    CHECKPOINT,
    FineTunedTransferMultiLabelModel,
    NAME,
    load_pretrained_model,
)
from training.baselinetraining import load_baseline_data
from utils import trainModel


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the ResNet50 baseline.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, help="Training seed for batch order and dropout.")
    parser.add_argument("--cv", action="store_true", help="Run three-fold CV with conv4 and conv5.")
    parser.add_argument("--head-epochs", type=int, default=20, help="Head training budget per CV fold.")
    parser.add_argument(
        "--unfreeze-from", type=int, choices=(4, 5),
        help="First ResNet stage to train. Defaults to 4 for CV and 5 for holdout.",
    )
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    if args.cv and args.unfreeze_from == 5:
        parser.error("--cv uses conv4 and conv5.")
    if not args.cv and not CHECKPOINT.is_file():
        parser.error(f"Missing source checkpoint: {CHECKPOINT}")

    stage = args.unfreeze_from or (4 if args.cv else 5)
    seed = 2026 if args.cv and args.seed is None else args.seed
    loss = "categorical_crossentropy"
    metric = "categorical_accuracy"

    def train_fold_head(model, train_data, val_data):
        model.base_model.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=[metric])
        model.fit(
            train_data, validation_data=val_data, epochs=args.head_epochs, shuffle=False,
            callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
        )
        model.configure_fine_tuning()
        model.compile(
            optimizer=keras.optimizers.Adam(args.learning_rate), loss=loss, metrics=[metric]
        )

    images, (emotions, pieces, targets, _, _) = load_baseline_data()
    variant = NAME if stage == 5 else f"{NAME}_conv4_conv5"
    if args.cv:
        variant = f"{variant}_3fold"
    name = f"{variant}_{args.learning_rate}"
    if seed is not None:
        name = f"{name}_seed{seed}"
    model_args = {"unfreeze_from": stage}
    if args.cv:
        model_args["backbone_weights"] = "imagenet"
    else:
        model_args["image_shape"] = images.shape[1:]
    trainModel(
        FineTunedTransferMultiLabelModel if args.cv else load_pretrained_model,
        name,
        images,
        pieces,
        targets,
        args.batch_size,
        args.epochs,
        len(emotions),
        loss,
        metric,
        3 if args.cv else 1,
        args.learning_rate,
        training_seed=seed,
        modelArgs=model_args,
        prepare_fold=train_fold_head if args.cv else None,
    )


if __name__ == "__main__":
    main()
