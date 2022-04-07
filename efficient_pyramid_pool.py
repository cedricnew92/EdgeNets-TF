import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow import keras
import math
from cnn_utils import CBR, BR, Shuffle

class EfficientPyrPool(keras.layers.Layer):
    """Efficient Pyramid Pooling Module"""

    def __init__(self, in_planes, proj_planes, out_planes, scales=[2.0, 1.5, 1.0, 0.5, 0.1], last_layer_br=True):
        super(EfficientPyrPool, self).__init__()
        self.stages = []
        scales.sort(reverse=True)

        self.projection_layer = CBR(in_planes, proj_planes, 1, 1)
        for _ in enumerate(scales):
            self.stages.append(tf.keras.layers.Conv2D(proj_planes, 3, padding="same", strides=1, use_bias=False, groups=proj_planes))

        self.merge_layer = keras.Sequential([
            # perform one big batch normalization instead of p small ones
            BR(proj_planes * len(scales)),
            Shuffle(groups=len(scales)),
            CBR(proj_planes * len(scales), proj_planes, 3, 1, groups=proj_planes),
            tf.keras.layers.Conv2D(out_planes, 1, strides=1, use_bias=not last_layer_br)
        ])
        if last_layer_br:
            self.br = BR(out_planes)
        self.last_layer_br = last_layer_br
        self.scales = scales

    def call(self, x):
        hs = []
        x = self.projection_layer(x)
        height, width, _ = x.shape[1:]
        for i, stage in enumerate(self.stages):
            h_s = int(math.ceil(height * self.scales[i]))
            w_s = int(math.ceil(width * self.scales[i]))
            h_s = h_s if h_s > 5 else 5
            w_s = w_s if w_s > 5 else 5
            # h_s = h_s / height
            # w_s = w_s / width
            if self.scales[i] < 1.0:
                input_size = x.shape[1]
                output_size = h_s
                stride = input_size//output_size
                pool_size = input_size - (output_size - 1) * stride
                h = tf.keras.layers.AveragePooling2D(pool_size=pool_size, strides=stride, padding='valid')(x)
                h = stage(h)
                h = tf.image.resize(h, (height, width), method='bilinear')
            elif self.scales[i] > 1.0:
                h = tf.image.resize(x, (h_s, w_s), method='bilinear')
                h = stage(h)
                input_size = h.shape[1]
                output_size = height
                stride = input_size//output_size
                pool_size = input_size - (output_size - 1) * stride
                h = tf.keras.layers.AveragePooling2D(pool_size=pool_size, strides=stride, padding='valid')(h)
            else:
                h = stage(x)
            hs.append(h)
        out = tf.concat(hs, 3)
        out = self.merge_layer(out)
        if self.last_layer_br:
            return self.br(out)
        return out