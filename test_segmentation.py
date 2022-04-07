import argparse
import os
import tensorflow as tf
import random
import math
import time
import numpy as np
from glob import glob
import cv2
import matplotlib.pyplot as plt
from IPython.display import clear_output
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau, EarlyStopping, TensorBoard
from metrics import dice_loss, dice_coef, iou

H = 224
W = 224

BATCH_SIZE = 10

checkpoint_filepath = 'tmp/checkpoint'

#gpus = tf.config.list_physical_devices('GPU')
#if gpus:
#  # Restrict TensorFlow to only allocate 1GB of memory on the first GPU
#  try:
#    tf.config.set_logical_device_configuration(
#        gpus[0],
#        [tf.config.LogicalDeviceConfiguration(memory_limit=10240)])
#    logical_gpus = tf.config.list_logical_devices('GPU')
#    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
#  except RuntimeError as e:
#    # Virtual devices must be set before GPUs have been initialized
#    print(e)

def read_image(path):
    path = path.decode()
    x = cv2.imread(path, cv2.IMREAD_COLOR)
    x = x[0:H, 0:W]
    x = x.astype(np.float32)
    return x

def read_mask(path):
    path = path.decode()
    x = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    x = x[0:H, 0:W]
    x = x.astype(np.float32)
    x = np.expand_dims(x, axis=-1)
    # z = tf.zeros(x.shape)
    # x = tf.concat([z, x], 2)
    return x

def tf_parse(x, y):
    def _parse(x, y):
        x = read_image(x)
        y = read_mask(y)
        return x, y

    x, y = tf.numpy_function(_parse, [x, y], [tf.float32, tf.float32])
    x.set_shape([H, W, 3])
    y.set_shape([H, W, 1])
    return x, y


def load_data(path, data):
    x = sorted(glob(os.path.join(path,  data + "/image/", "*.jpg")))
    y = sorted(glob(os.path.join(path, data + "/mask/", "*.jpg")))
    return x, y

def tf_dataset(x, y, batch=8):
    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    dataset = dataset.map(tf_parse)
    dataset = dataset.batch(batch)
    # dataset = dataset.prefetch(10)
    return dataset

def display(display_list):
    plt.figure(figsize=(10, 10))

    title = ['Input Image', 'True Mask', 'Predicted Mask']

    for i in range(len(display_list)):
        plt.subplot(1, len(display_list), i+1)
        plt.title(title[i])
        plt.imshow(tf.keras.utils.array_to_img(display_list[i]))
        plt.axis('off')
        plt.pause(0.05)
    plt.show()


def create_mask(pred_mask):
    pred_mask = tf.argmax(pred_mask, axis=-1)
    pred_mask = pred_mask[..., tf.newaxis]
    return pred_mask


def show_predictions(model, dataset=None, num=6):
    for image, mask in dataset.take(num):
        pred_mask = model.predict(image)
        for i, img in enumerate(image):
            display([img, mask[i], create_mask(pred_mask[i])])


def main(args):
    crop_size = args.crop_size
    assert isinstance(crop_size, tuple)
    # print_info_message('Running Model at image resolution {}x{} with batch size {}'.format(crop_size[0], crop_size[1], args.batch_size))
    # if not os.path.isdir(args.savedir):
    #     os.makedirs(args.savedir)

    root = 'vision_datasets/'
    custom = root + 'documents/'

    train = 'train.txt'
    train_x = []
    train_y = []
    
    with open(custom + train, 'r') as lines:
        for line in lines:
            rgb_img_loc = custom + 'images/' + line.split(",")[0]
            label_img_loc = custom + 'annotations/' + line.split(",")[1].strip()
            assert os.path.isfile(rgb_img_loc)
            assert os.path.isfile(label_img_loc)
            train_x.append(rgb_img_loc)
            train_y.append(label_img_loc)

    val = 'val.txt'
    val_x = []
    val_y = []
    with open(custom + val, 'r') as lines:
        for line in lines:
            rgb_img_loc = custom + 'images/' + line.split(",")[0]
            label_img_loc = custom + 'annotations/' + line.split(',')[1].strip()
            assert os.path.isfile(rgb_img_loc)
            assert os.path.isfile(label_img_loc)
            val_x.append(rgb_img_loc)
            val_y.append(label_img_loc)
    

    train_dataset = tf_dataset(train_x, train_y, batch=BATCH_SIZE)
    val_dataset = tf_dataset(val_x, val_y, batch=BATCH_SIZE)

    CLASS_LIST = ['background', 'mykad']

    seg_classes = len(CLASS_LIST)
    class_wts = np.ones(seg_classes)
    

    print('Training samples: {}'.format(len(train_dataset)))
    print('Validation samples: {}'.format(len(val_dataset)))

    # if args.model == 'espnetv2':
    from segmentation.espnetv2 import espnetv2_seg
    args.classes = seg_classes
    layers = espnetv2_seg(args)
    x = tf.keras.Input(shape=(H, W, 3))
    model = tf.keras.Model(inputs=[x], outputs=layers.call(x))
    model.load_weights(checkpoint_filepath)

    show_predictions(model, val_dataset)
    


if __name__ == "__main__":
    from general_details import segmentation_models, segmentation_schedulers, segmentation_loss_fns, segmentation_datasets

    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='weights/segmentation/espnet.h5', help='path to weights')

    # dataset and result directories
    parser.add_argument('--dataset', type=str, default='pascal', choices=segmentation_datasets, help='Datasets')
    parser.add_argument('--savedir', type=str, default='./results_segmentation', help='Location to save the results')
    ## only for cityscapes
    parser.add_argument('--coarse', action='store_true', default=False, help='Want to use coarse annotations or not')

    # scheduler details
    # parser.add_argument('--scheduler', default='hybrid', choices=segmentation_schedulers, help='Learning rate scheduler (fixed, clr, poly)')
    parser.add_argument('--epochs', type=int, default=100, help='num of training epochs')
    parser.add_argument('--step-size', default=51, type=int, help='steps at which lr should be decreased')
    parser.add_argument('--lr', default=9e-3, type=float, help='initial learning rate')
    # parser.add_argument('--lr-mult', default=10.0, type=float, help='initial learning rate')
    # parser.add_argument('--lr-decay', default=0.5, type=float, help='factor by which lr should be decreased')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    # parser.add_argument('--weight-decay', default=4e-5, type=float, help='weight decay (default: 4e-5)')
    # for Polynomial LR
    # parser.add_argument('--power', default=0.9, type=float, help='power factor for Polynomial LR')

    # for hybrid LR
    # parser.add_argument('--clr-max', default=61, type=int, help='Max number of epochs for cylic LR before changing last cycle to linear')
    # parser.add_argument('--cycle-len', default=5, type=int, help='Duration of cycle')

    # input details
    parser.add_argument('--batch-size', type=int, default=40, help='list of batch sizes')
    parser.add_argument('--crop-size', type=int, nargs='+', default=[256, 256], help='list of image crop sizes, with each item storing the crop size (should be a tuple).')
    parser.add_argument('--loss-type', default='ce', choices=segmentation_loss_fns, help='Loss function (ce or miou)')

    # model related params
    parser.add_argument('--s', type=float, default=2.0, help='Factor by which channels will be scaled')
    # parser.add_argument('--model', default='espnet', choices=segmentation_models, help='Which model? basic= basic CNN model, res=resnet style)')
    parser.add_argument('--channels', default=3, type=int, help='Input channels')
    parser.add_argument('--num-classes', default=1000, type=int, help='ImageNet classes. Required for loading the base network')
    # parser.add_argument('--finetune', default='', type=str, help='Finetune the segmentation model')

    args = parser.parse_args()

    random.seed(1882)
    tf.random.set_seed(1882)

    if args.dataset == 'pascal':
        args.scale = (0.5, 2.0)
    elif args.dataset == 'city':
        if args.crop_size[0] == 512:
            args.scale = (0.25, 0.5)
        elif args.crop_size[0] == 1024:
            args.scale = (0.35, 1.0)  # 0.75 # 0.5 -- 59+
        elif args.crop_size[0] == 2048:
            args.scale = (1.0, 2.0)
        else:
            print_error_message('Select image size from 512x256, 1024x512, 2048x1024')
        print_log_message('Using scale = ({}, {})'.format(args.scale[0], args.scale[1]))
    else:
        print_error_message('{} dataset not yet supported'.format(args.dataset))

    # if not args.finetune:
    #     from model.weight_locations.classification import model_weight_map

    #     weight_file_key = '{}_{}'.format(args.model, args.s)
    #     assert weight_file_key in model_weight_map.keys(), '{} does not exist'.format(weight_file_key)
    #     args.weights = model_weight_map[weight_file_key]
    # else:
    #     args.weights = ''
    #     assert os.path.isfile(args.finetune), '{} weight file does not exist'.format(args.finetune)

    assert len(args.crop_size) == 2, 'crop-size argument must contain 2 values'
    # assert args.data_path != '', 'Dataset path is an empty string. Please check.'

    args.crop_size = tuple(args.crop_size)
    # timestr = time.strftime("%Y%m%d-%H%M%S")
    # args.savedir = '{}/model_{}_{}/s_{}_sch_{}_loss_{}_res_{}_sc_{}_{}/{}'.format(args.savedir, args.model, args.dataset, args.s,
    #                                                                      args.scheduler,
    #                                                                      args.loss_type, args.crop_size[0], args.scale[0], args.scale[1], timestr)
    main(args)
