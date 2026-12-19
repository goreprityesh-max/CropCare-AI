"""Grad-CAM for Keras image classifiers (flat CNNs or transfer-learning models
where a pretrained base such as MobileNet/EfficientNet is nested inside)."""
import numpy as np
import tensorflow as tf
from PIL import Image


def _last_4d_layer(layers):
    """Last layer whose output is a feature map (batch, h, w, channels)."""
    for layer in reversed(layers):
        try:
            if len(layer.output.shape) == 4:
                return layer
        except (AttributeError, RuntimeError):
            continue
    raise ValueError("No convolutional feature-map layer found in this model.")


def make_gradcam(model, x, class_idx=None):
    """Return (heatmap in [0, 1] as a 2D array, class index used).

    x: float array of shape (1, H, W, 3), already scaled the way the model expects.
    """
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
    convolutional_layers = (
        tf.keras.layers.Conv2D,
        tf.keras.layers.Conv2DTranspose,
        tf.keras.layers.DepthwiseConv2D,
        tf.keras.layers.SeparableConv2D,
    )
    base_i = next(
        (
            i
            for i, layer in enumerate(layers)
            if isinstance(layer, tf.keras.Model)
            and any(isinstance(inner, convolutional_layers) for inner in layer.layers)
        ),
        None,
    )

    with tf.GradientTape() as tape:
        if base_i is None:
            # Flat model: run the layers one by one and keep the last feature map.
            conv_layer = _last_4d_layer(layers)
            h = x
            for l in layers:
                h = l(h, training=False)
                if l is conv_layer:
                    conv_out = h
            preds = h
        else:
            # Transfer-learning model: preprocessing -> nested base -> head.
            pre, base, post = layers[:base_i], layers[base_i], layers[base_i + 1:]
            conv_layer = _last_4d_layer(base.layers)
            inner = tf.keras.Model(base.inputs, [conv_layer.output, base.output])
            h = x
            for l in pre:
                h = l(h, training=False)
            conv_out, h = inner(h, training=False)
            for l in post:
                h = l(h, training=False)
            preds = h

        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]

    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), class_idx


def overlay_heatmap(img, cam, strength=0.6):
    """Blend the heatmap onto a PIL image. Low-attention areas stay untouched."""
    v = np.asarray(
        Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    heat = np.stack(
        [
            np.clip(1.5 - np.abs(4 * v - 3), 0, 1),  # red
            np.clip(1.5 - np.abs(4 * v - 2), 0, 1),  # green
            np.clip(1.5 - np.abs(4 * v - 1), 0, 1),  # blue
        ],
        axis=-1,
    )
    a = (strength * v)[..., None]
    out = np.asarray(img, dtype=np.float32) * (1 - a) + heat * 255 * a
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))


def _image_segments(image, n_segments=24):
    from skimage.segmentation import slic

    return slic(
        image,
        n_segments=n_segments,
        compactness=10,
        start_label=0,
        convert2lab=False,
        channel_axis=-1,
    )


def _segment_weights_to_heatmap(segments, weights):
    cam = np.zeros(segments.shape, dtype=np.float32)
    weights = [(int(segment), abs(float(weight))) for segment, weight in weights]
    max_weight = max((weight for _, weight in weights), default=0.0)
    if max_weight <= 1e-8:
        return cam

    for segment, weight in weights:
        cam[segments == segment] = weight / max_weight
    return cam


def make_lime_heatmap(image, predict_proba, num_samples=128):
    from lime.lime_image import LimeImageExplainer

    image = np.asarray(image, dtype=np.uint8)
    segments = _image_segments(image)
    segment_count = int(segments.max()) + 1
    background = np.mean(image, axis=(0, 1)).astype(np.uint8)
    explainer = LimeImageExplainer(random_state=0)
    explanation = explainer.explain_instance(
        image,
        predict_proba,
        labels=(1,),
        hide_color=background,
        num_features=min(8, segment_count),
        num_samples=num_samples,
        batch_size=32,
        segmentation_fn=lambda _: segments,
        random_seed=0,
    )
    return _segment_weights_to_heatmap(
        segments,
        explanation.local_exp.get(1, []),
    )


def make_shap_heatmap(image, predict_score, num_samples=128):
    import shap

    image = np.asarray(image, dtype=np.uint8)
    segments = _image_segments(image)
    segment_count = int(segments.max()) + 1
    background = np.mean(image, axis=(0, 1)).astype(np.float32)

    def predict_masked(masks):
        masks = np.asarray(masks, dtype=np.float32)
        if masks.ndim == 1:
            masks = masks[None, :]
        batch = np.broadcast_to(
            image,
            (len(masks), *image.shape),
        ).astype(np.float32).copy()
        for sample_idx, mask in enumerate(masks):
            for segment_idx in np.flatnonzero(mask < 0.5):
                batch[sample_idx][segments == segment_idx] = background
        return np.asarray(predict_score(batch), dtype=np.float64).reshape(-1)

    explainer = shap.KernelExplainer(
        predict_masked,
        np.zeros((1, segment_count), dtype=np.float32),
        link="identity",
    )
    values = explainer.shap_values(
        np.ones((1, segment_count), dtype=np.float32),
        nsamples=max(num_samples, 2 * segment_count + 2),
        silent=True,
    )
    if isinstance(values, list):
        values = values[0]
    values = np.asarray(values, dtype=np.float32).reshape(-1, segment_count)[0]
    return _segment_weights_to_heatmap(
        segments,
        enumerate(values),
    )