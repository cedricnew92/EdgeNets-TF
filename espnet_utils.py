import tensorflow as tf
from tensorflow import keras

class CBR(keras.layers.Layer):
    def __init__(self, nIn, nOut, kSize, stride=1, groups=1):
        super(CBR, self).__init__()
        # padding = int((kSize - 1) / 2)
        # padding = (padding, padding)
        #kSize = (kSize, kSize)
        #strides = (stride, stride)
        # self.pad = tf.keras.layers.ZeroPadding2D(padding)
        # self.conv = tf.keras.layers.Conv2D(nOut, kSize, strides=stride, use_bias=False, groups=groups)
        self.conv = tf.keras.layers.Conv2D(nOut, kSize, strides=stride, use_bias=False, groups=groups, padding="same")
        self.bn = tf.keras.layers.BatchNormalization() #128
        self.act = tf.keras.layers.PReLU()

    def call(self, input):
        # output = self.pad(input)
        output = self.conv(input)
        output = self.bn(output)
        output = self.act(output)
        return output


class CDilated(keras.layers.Layer):
    def __init__(self, nIn, nOut, kSize, stride=1, d=1, groups=1):
        super().__init__()
        # padding = int((kSize - 1) / 2) * d
        # padding = (padding, padding)
        #kSize = (kSize, kSize)
        #strides = (stride, stride)
        #d = (d, d)
        # self.pad = tf.keras.layers.ZeroPadding2D(padding)
        self.conv = tf.keras.layers.Conv2D(nOut, kSize, strides=1, use_bias=False, groups=groups, dilation_rate=d, padding="same")
        self.conv_stride = None
        if stride != 1:
            self.conv_stride = keras.layers.Conv2D(
                filters=nOut,
                kernel_size=1,
                strides=stride,
                padding='valid',
                use_bias=False,
                groups=nOut,
                kernel_initializer=keras.initializers.Constant(value=1),
                trainable=False,
                dynamic=self.dynamic
            )
        #self.conv = tf.keras.layers.Conv2D(nOut, kSize, strides=strides, use_bias=False, groups=groups, padding="same", dilation=d)

    def call(self, input):
        # output = self.pad(input)
        output = self.conv(input)
        if self.conv_stride is not None:
            output = self.conv_stride(output)
        return output


class CB(keras.layers.Layer):
    def __init__(self, nIn, nOut, kSize, stride=1, groups=1):
        super().__init__()
        # padding = int((kSize - 1) / 2)
        # padding = (padding, padding)
        #kSize = (kSize, kSize)
        #strides = (stride, stride)
        # self.pad = tf.keras.layers.ZeroPadding2D(padding)
        self.conv = tf.keras.layers.Conv2D(nOut, kSize, strides=stride, use_bias=False, groups=groups, padding="same")
        self.bn = tf.keras.layers.BatchNormalization()

    def call(self, input):
        # output = self.pad(input)
        output = self.conv(input)
        output = self.bn(output)
        return output

class BR(keras.layers.Layer):
    def __init__(self):
        super().__init__()
        self.bn = tf.keras.layers.BatchNormalization()
        self.act = tf.keras.layers.PReLU()

    def call(self, input):
        output = self.bn(input)
        output = self.act(output)
        return output