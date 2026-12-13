"""Simple alert module combining the two models' outputs.

make_alert() is pure Python (no TensorFlow) so it can be unit-tested; the CLI runs both trained
models on an image pair:
  python alert.py --helmet-model results/helmet_mobilenet/model.keras --helmet-img crop.png \
                  --car-model results/car_mobilenet/model.keras --car-img car.jpg
"""
import argparse, json

HELMET_CLASSES = ["helmet", "no_helmet"]          # alphabetical = training label order
CAR_CLASSES = ["minor", "moderate", "severe"]
VIOLATION_CONF = 0.60   # min confidence to raise a no-helmet violation
SEVERITY_CONF = 0.50    # min confidence to trust a severity label


def make_alert(violation=None, severity=None):
    """violation / severity: {'label': str, 'conf': float} or None. Returns dict(level, actions, reasons)."""
    reasons, actions = [], []
    viol = bool(violation and violation["label"] == "no_helmet" and violation["conf"] >= VIOLATION_CONF)
    sev = severity["label"] if severity and severity["conf"] >= SEVERITY_CONF else None
    if viol:
        reasons.append(f"no helmet detected ({violation['conf']:.0%})")
        actions.append("issue violation notice")
    if sev:
        reasons.append(f"{sev} damage ({severity['conf']:.0%})")
    if sev == "severe":
        level = "CRITICAL"; actions.append("dispatch emergency response")
    elif viol and sev == "moderate":
        level = "HIGH"; actions.append("send patrol / assess injuries")
    elif viol:
        level = "WARNING"
    elif sev == "moderate":
        level = "MEDIUM"; actions.append("log incident for inspection")
    elif sev == "minor":
        level = "LOW"; actions.append("log incident")
    else:
        level = "INFO"; reasons.append("no violation or damage above confidence thresholds")
    return {"level": level, "reasons": reasons, "actions": actions}


def _predict(model_path, img_path, classes, size=160):
    import numpy as np, tensorflow as tf
    m = tf.keras.models.load_model(model_path)
    x = tf.keras.utils.load_img(img_path, target_size=(size, size))
    p = m.predict(np.expand_dims(tf.keras.utils.img_to_array(x), 0), verbose=0)[0]
    return {"label": classes[int(p.argmax())], "conf": float(p.max())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--helmet-model"); ap.add_argument("--helmet-img")
    ap.add_argument("--car-model"); ap.add_argument("--car-img")
    a = ap.parse_args()
    v = _predict(a.helmet_model, a.helmet_img, HELMET_CLASSES) if a.helmet_model and a.helmet_img else None
    s = _predict(a.car_model, a.car_img, CAR_CLASSES) if a.car_model and a.car_img else None
    print(json.dumps({"violation": v, "severity": s, "alert": make_alert(v, s)}, indent=2))
