import tensorflow as tf
from tensorflow import keras
import numpy as np
from segmentation.espnetv2 import *
# from classification.espnetv2 import EESPNet

# x = np.random.rand(2, 3, 2)
# print(x)
# print(tf.transpose(x, perm=[0, 2, 1]))


# import tensorflow as tf
# from tensorflow import keras
# from espnet_utils import *
# from eesp import *
# import espnetv2_config as config_all

# class EESPNet(tf.keras.Model):
#     '''
#     This class defines the ESPNetv2 architecture for the ImageNet classification
#     '''

#     def __init__(self, args):
#         '''
#         :param classes: number of classes in the dataset. Default is 1000 for the ImageNet dataset
#         :param s: factor that scales the number of output feature maps
#         '''
#         super().__init__()

#         # ====================
#         # Network configuraiton
#         # ====================
#         try:
#             num_classes = args.num_classes
#         except:
#             # if not specified, default to 1000 for imageNet
#             num_classes = 1000  # 1000 for imagenet

#         try:
#             channels_in = args.channels
#         except:
#             # if not specified, default to RGB (3)
#             channels_in = 3

#         s = args.s
#         if not s in config_all.sc_ch_dict.keys():
#             print_error_message('Model at scale s={} is not suppoerted yet'.format(s))
#             exit(-1)

#         out_channel_map = config_all.sc_ch_dict[args.s]
#         reps_at_each_level = config_all.rep_layers

#         recept_limit = config_all.recept_limit  # receptive field at each spatial level
#         K = [config_all.branches]*len(recept_limit) # No. of parallel branches at different level
#         #print(K)

#         # True for the shortcut connection with input
#         self.input_reinforcement = config_all.input_reinforcement

#         assert len(K) == len(recept_limit), 'Length of branching factor array and receptive field array should be the same.'

#         self.level1 = CBR(channels_in, out_channel_map[0], 3, 2)  # 112 L1


#     def call(self, input, p=0.2):
#         '''
#         :param input: Receives the input RGB image
#         :return: a C-dimensional vector, C=# of classes
#         '''
#         out_l1 = self.level1(input)  # 112

#         return out_l1




input = np.ones((1, 512, 512, 3))
# input = np.ones((2, 14, 14, 50))

import argparse
parser = argparse.ArgumentParser(description='Testing')
parser.add_argument('--weights', type=str, default='weights/segmentation/espnet.h5', help='path to weights')
args = parser.parse_args()
args.s = 2.0

# model = CBR(in_planes, proj_planes, 1, 1)
# model = BR(proj_planes * 5)
# model = Shuffle(groups=5)
args.classes = 2
layers = espnetv2_seg(args)
x = tf.keras.Input(shape=(H, W, 3))
model = tf.keras.Model(inputs=[x], outputs=layers.call(x))
# model = EESPNet(args)
# model.build(input_shape=(512, 512, 3))
# model.summary()
# model.compile(optimizer='adam', loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),metrics=['accuracy'])

# print('input shape')
# print(input.shape)
output = model(input)
print('output shape')
print(output.shape)