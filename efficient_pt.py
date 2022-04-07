import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow import keras
from cnn_utils import CBR, BR, Shuffle
import math
from cnn_utils import CBR

class EfficientPWConv(keras.layers.Layer):
    def __init__(self, nin, nout):
        super(EfficientPWConv, self).__init__()
        self.wt_layer = keras.Sequential([
            tfa.layers.AdaptiveAveragePooling2D(output_size=1),
            tf.keras.layers.Conv2D(nout, 1, strides=1, use_bias=False, groups=1, activation='sigmoid', padding="same")
        ])

        self.groups = math.gcd(nin, nout)
        self.expansion_layer = CBR(nin, nout, kSize=3, stride=1, groups=self.groups)

        self.out_size = nout
        self.in_size = nin

    def call(self, x):
        wts = self.wt_layer(x)
        x = self.expansion_layer(x)
        x = x * wts
        return x

    def __repr__(self):
        s = '{name}(in_channels={in_size}, out_channels={out_size})'
        return s.format(name=self.__class__.__name__, **self.__dict__)

