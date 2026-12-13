"""Train + evaluate one model on one task.

  python train.py --task helmet --model cnn
  python train.py --task helmet --model mobilenet
  python train.py --task car    --model cnn
  python train.py --task car    --model mobilenet

--model cnn        : small CNN trained from scratch
--model resnet     : ImageNet ResNet50, fine-tuned the same way as MobileNetV2
--model mobilenet  : ImageNet MobileNetV2 fine-tuned in ONE stage (all layers trainable, one LR,
                     BatchNorm layers kept in inference mode), no freeze/unfreeze schedule.
Data comes from ../prepared (made by prepare_data.py); pass --data to point elsewhere (e.g. Kaggle).
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["helmet", "car"], required=True)
ap.add_argument("--model", choices=["cnn", "mobilenet", "resnet"], required=True)
ap.add_argument("--data", default=str(Path(__file__).resolve().parent.parent / "prepared"))
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results"))
ap.add_argument("--img", type=int, default=160)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 cnn, 1e-4 mobilenet")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only (no ImageNet download)")
ap.add_argument("--smoke", action="store_true", help="1 epoch, a few batches")
a = ap.parse_args()

tf.keras.utils.set_random_seed(a.seed)
root = Path(a.data) / ("helmet" if a.task == "helmet" else "car_damage")
out = Path(a.out) / f"{a.task}_{a.model}"
out.mkdir(parents=True, exist_ok=True)


def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        root / split, image_size=(a.img, a.img), batch_size=a.batch, label_mode="int",
        shuffle=shuffle, seed=a.seed)


train_ds, val_ds, test_ds = load("train", True), load("val", False), load("test", False)
classes = train_ds.class_names
n_cls = len(classes)
counts = np.array([len(list((root / "train" / c).glob("*"))) for c in classes])
cw = {i: float(counts.sum() / (n_cls * c)) for i, c in enumerate(counts)}
print("classes", classes, "train counts", counts.tolist(), "class weights", cw)

if a.smoke:
    train_ds, val_ds, test_ds = train_ds.take(2), val_ds.take(1), test_ds.take(1)
AUTOTUNE = tf.data.AUTOTUNE
train_ds, val_ds, test_ds = (d.prefetch(AUTOTUNE) for d in (train_ds, val_ds, test_ds))

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
], name="augment")


def build_cnn():
    L = tf.keras.layers
    x = inp = tf.keras.Input((a.img, a.img, 3))
    x = augment(x)
    x = L.Rescaling(1 / 255.0)(x)
    for f in (32, 64, 128, 256):
        x = L.Conv2D(f, 3, padding="same", use_bias=False)(x); x = L.BatchNormalization(momentum=0.9)(x); x = L.ReLU()(x)
        x = L.Conv2D(f, 3, padding="same", use_bias=False)(x); x = L.BatchNormalization(momentum=0.9)(x); x = L.ReLU()(x)
        x = L.MaxPooling2D()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.4)(x)
    return tf.keras.Model(inp, L.Dense(n_cls, activation="softmax")(x), name="cnn_scratch")


def build_mobilenet():
    L = tf.keras.layers
    base = tf.keras.applications.MobileNetV2(
        (a.img, a.img, 3), include_top=False, weights=None if a.no_pretrained else "imagenet")
    base.trainable = True  # single stage: everything trainable from the start
    inp = tf.keras.Input((a.img, a.img, 3))
    x = augment(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)  # BatchNorm stays in inference mode
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(inp, L.Dense(n_cls, activation="softmax")(x), name="mobilenetv2_ft")


def build_resnet():
    L = tf.keras.layers
    base = tf.keras.applications.ResNet50(
        include_top=False, weights=None if a.no_pretrained else "imagenet", input_shape=(a.img, a.img, 3))
    base.trainable = True  # single stage: everything trainable from the start
    inp = tf.keras.Input((a.img, a.img, 3))
    x = augment(inp)
    x = tf.keras.applications.resnet50.preprocess_input(x)
    x = base(x, training=False)  # BatchNorm stays in inference mode
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(inp, L.Dense(n_cls, activation="softmax")(x), name="resnet50_ft")


model = {"cnn": build_cnn, "mobilenet": build_mobilenet, "resnet": build_resnet}[a.model]()
lr = a.lr or (1e-3 if a.model == "cnn" else 1e-4)
model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
cbs = [tf.keras.callbacks.EarlyStopping("val_loss", patience=10, restore_best_weights=True, start_from_epoch=10),
       tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=3, min_lr=1e-6)]
t0 = time.time()
hist = model.fit(train_ds, validation_data=val_ds, epochs=1 if a.smoke else a.epochs,
                 class_weight=cw, callbacks=cbs, verbose=2)
train_s = time.time() - t0

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_prob = model.predict(test_ds, verbose=0)
y_pred = y_prob.argmax(1)
rep = classification_report(y_true, y_pred, labels=list(range(n_cls)), target_names=classes,
                            output_dict=True, zero_division=0)
metrics = {
    "task": a.task, "model": a.model, "img": a.img, "seed": a.seed, "lr": lr, "classes": classes,
    "train_counts": counts.tolist(), "test_n": int(len(y_true)),
    "test_accuracy": float((y_true == y_pred).mean()),
    "test_macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(n_cls)))),
    "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in classes},
    "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(n_cls))).tolist(),
    "params": int(model.count_params()), "epochs_run": len(hist.history["loss"]),
    "best_val_loss": float(min(hist.history["val_loss"])), "train_seconds": round(train_s, 1),
}
(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
(out / "history.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in hist.history.items()}, indent=2))
model.save(out / "model.keras")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for k in ("loss", "val_loss"): ax[0].plot(hist.history[k], label=k)
    for k in ("accuracy", "val_accuracy"): ax[1].plot(hist.history[k], label=k)
    for x_ in ax: x_.legend(); x_.set_xlabel("epoch")
    fig.suptitle(f"{a.task} / {a.model}"); fig.tight_layout(); fig.savefig(out / "curves.png", dpi=120)
except Exception as e:
    print("plot skipped:", e)
print(json.dumps({k: metrics[k] for k in ("test_accuracy", "test_macro_f1", "confusion_matrix")}, indent=2))
