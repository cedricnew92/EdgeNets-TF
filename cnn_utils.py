import tensorflow as tf
from tensorflow import keras

# helper function for activations
def activation_fn(features, name='prelu', inplace=True):
    '''
    :param features: # of features (only for PReLU)
    :param name: activation name (prelu, relu, selu)
    :param inplace: Inplace operation or not
    :return:
    '''
    if name == 'relu':
        return layers.Activation(keras.layers.activations.relu)
    elif name == 'selu':
        return layers.Activation(tf.keras.activations.selu)
    elif name == 'prelu':
        return tf.keras.layers.PReLU()
    else:
        NotImplementedError('Not implemented yet')
        exit()

class CBR(keras.layers.Layer):
    '''
    This class defines the convolution layer with batch normalization and activation function
    '''

    def __init__(self, nIn, nOut, kSize, stride=1, dilation=1, groups=1, act_name='prelu'):
        '''
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: stride rate for down-sampling. Default is 1
        :param groups: # of groups for group-wise convolution
        :param act_name: Name of the activation function
        '''
        super().__init__()
        # padding = int((kSize - 1) / 2)*dilation
        # padding = (padding, padding)
        self.cbr = keras.Sequential()
        self.cbr.add(tf.keras.layers.Conv2D(nOut, kSize, strides=1, use_bias=False, groups=groups, dilation_rate=dilation, padding="same"))
        if stride != 1:
            self.cbr.add(
                keras.layers.Conv2D(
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
            )
        self.cbr.add(tf.keras.layers.BatchNormalization())
        self.cbr.add(activation_fn(features=nOut, name=act_name))

    def call(self, x):
        return self.cbr(x)

class CB(keras.layers.Layer):
    '''
    This class implements convolution layer followed by batch normalization
    '''

    def __init__(self, nIn, nOut, kSize, stride=1, dilation=1, groups=1):
        '''

        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: stride rate for down-sampling. Default is 1
        :param groups: # of groups for group-wise convolution
        '''
        super().__init__()
        padding = int((kSize - 1) / 2)*dilation
        padding = (padding, padding)
        self.cb = keras.Sequential([
            tf.keras.layers.ZeroPadding2D(padding),
            tf.keras.layers.Conv2D(nOut, kSize, strides=1, use_bias=False, groups=groups, dilation_rate=1),
            tf.keras.layers.BatchNormalization(),
        ])

    def call(self, x):
        '''
        :param input: input feature map
        :return: transformed feature map
        '''
        return self.cb(x)


class BR(keras.layers.Layer):
    '''
    This class implements batch normalization and  activation function
    '''
    def __init__(self, nOut, act_name='prelu'):
        '''
        :param nIn: number of input channels
        :param act_name: Name of the activation function
        '''
        super().__init__()
        self.br = keras.Sequential([
            tf.keras.layers.BatchNormalization(),
            activation_fn(nOut, name=act_name)
        ])

    def call(self, x):
        '''
        :param input: input feature map
        :return: transformed feature map
        '''
        return self.br(x)


class Shuffle(keras.layers.Layer):
    '''
    This class implements Channel Shuffling
    '''
    def __init__(self, groups):
        '''
        :param groups: # of groups for shuffling
        '''
        super().__init__()
        self.groups = groups

    def call(self, x):
        batchsize, height, width, num_channels = x.shape
        # if batchsize is None:
        #     batchsize = -1
        # shape = tf.shape(x)
        batchsize = tf.shape(x)[0]
        # height = shape[1]
        # width = shape[2]
        # num_channels = shape[3]
        channels_per_group = num_channels // self.groups
        x = tf.reshape(x, [batchsize, height, width, self.groups, channels_per_group])
        x = tf.transpose(x, perm=[0, 1, 2, 4, 3])
        x = tf.reshape(x, [batchsize, height, width, self.groups * channels_per_group])
        # x = x.numpy().reshape(batchsize, -1, height, width)
        return x


class DWConv(keras.layers.Layer):
    def __init__(self, nin):
        super(DWConv, self).__init__()
        self.dw_layer = nn.Sequential(
            nn.Conv2d(nin, nin, kernel_size=3, stride=1, padding=1, bias=False, groups=nin),
            nn.BatchNorm2d(nin),
            nn.PReLU(nin)
        )

    def call(self, x):
        return self.dw_layer(x)