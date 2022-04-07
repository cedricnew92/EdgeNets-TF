import argparse
import os
import tensorflow as tf
import random
import math
import time
import numpy as np
import sys
from glob import glob
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau, EarlyStopping, TensorBoard
from metrics import *
from segmentation_loss import *

H = 224
W = 224

def read_image(path):
    path = path.decode()
    x = cv2.imread(path, cv2.IMREAD_COLOR)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    x = x[0:H, 0:W]
    #x = x/255.0
    x = x.astype(np.float32)
    return x

def read_mask(path):
    path = path.decode()
    x = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    x = x[0:H, 0:W]
    #x = x/255.0
    #x = x > 0.5
    x = x.astype(np.float32)
    x = np.expand_dims(x, axis=-1)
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
        #display([image, mask, create_mask(pred_mask)])
        #image = image[8]
        #mask = mask[8]
        #pred_mask = model(tf.expand_dims(image, axis=0), training=False)
        #display([image, mask, create_mask(pred_mask)])


def main(args):
    np.set_printoptions(threshold=sys.maxsize)
    H, W = args.crop_size
    C = args.channels
    B = args.batch_size
    CHECKPOINT = args.checkpoint
    print('Running Model at image resolution {}x{} with batch size {}'.format(H, W, B))

    # args.dataset == 'pascal'
    #root = 'vision_datasets/'
    #voc = root + 'pascal_voc/VOCdevkit/VOC2012/'
    #pascal = voc + 'list/train_aug.txt'
    #coco = root + 'coco_preprocess'

    #train_x = []
    #train_y = []

    #with open(pascal, 'r') as lines:
    #    for line in lines:
    #        rgb_img_loc = voc + os.sep  + line.split()[0]
    #        label_img_loc = voc + os.sep + line.split()[1]
    #        assert os.path.isfile(rgb_img_loc)
    #        assert os.path.isfile(label_img_loc)
    #        train_x.append(rgb_img_loc)
    #        train_y.append(label_img_loc)

    #with open(coco + '/train_2017.txt', 'r') as lines:
    #    for line in lines:
    #        rgb_img_loc = coco + os.sep + line.split()[0]
    #        label_img_loc = coco + os.sep + line.split()[1]
    #        assert os.path.isfile(rgb_img_loc)
    #        assert os.path.isfile(label_img_loc)
    #        train_x.append(rgb_img_loc)
    #        train_y.append(label_img_loc)


    #val_x = []
    #val_y = []


    #with open(voc + 'list/val.txt', 'r') as lines:
    #    for line in lines:
    #        rgb_img_loc = voc + os.sep  + line.split()[0]
    #        label_img_loc = voc + os.sep + line.split()[1]
    #        assert os.path.isfile(rgb_img_loc)
    #        assert os.path.isfile(label_img_loc)
    #        val_x.append(rgb_img_loc)
    #        val_y.append(label_img_loc)

    #train_dataset = tf_dataset(train_x, train_y, batch=BATCH_SIZE)
    #val_dataset = tf_dataset(val_x, val_y, batch=BATCH_SIZE)

    #CLASS_LIST = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
    #                'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
    #                'motorbike', 'person', 'potted-plant', 'sheep', 'sofa', 'train',
    #                'tv/monitor']



    #train_x, train_y = load_data("vision_datasets/ct/", "train")
    #val_x, val_y = load_data("vision_datasets/ct/", "valid")

    #CLASS_LIST = ['background', 'lung']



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
    

    train_dataset = tf_dataset(train_x, train_y, batch=B)
    val_dataset = tf_dataset(val_x, val_y, batch=B)

    CLASS_LIST = ['background', 'mykad']

    seg_classes = len(CLASS_LIST)
    class_wts = np.ones(seg_classes)
    

    print('Training samples: {}'.format(len(train_dataset)))
    print('Validation samples: {}'.format(len(val_dataset)))

    # if args.model == 'espnetv2':
    from segmentation.espnetv2 import espnetv2_seg
    args.classes = seg_classes
    layers = espnetv2_seg(args)
    # x = tf.keras.Input(shape=(H, W, C), batch_size=B)
    x = tf.keras.Input(shape=(H, W, C))
    model = tf.keras.Model(inputs=[x], outputs=layers.call(x))


    checkpoint_dir = os.path.dirname(CHECKPOINT)
    if os.path.isdir(checkpoint_dir) and len(os.listdir(checkpoint_dir)) > 0:
        model.load_weights(CHECKPOINT)
        print('reloaded from checkpoint')


    # input = np.ones((1, H, W, C))
    # output = model(input)
    # print(output.shape)

    #model.summary()

    # model.build_graph((H, W, C)).summary()

    # training
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=CHECKPOINT,
        mode='max',
        save_weights_only=True,
        monitor='val_accuracy',
    )


    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=args.lr,
        decay_steps=args.lr_step,
        decay_rate=args.lr_decay)
    optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule)

    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        #loss=DiceLoss(), 
        #metrics=[tf.keras.metrics.MeanIoU(num_classes=seg_classes)]
        metrics=[MIOU(seg_classes)]
    )


    #model.compile(
    #    optimizer='sgd',
    #    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    #    metrics=[dice_coef_func]
    #)

    model_history = model.fit(
        train_dataset, 
        epochs=args.epochs,
        validation_data=val_dataset,
        callbacks=[model_checkpoint_callback]
    )


    #model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    #    filepath=CHECKPOINT,
    #    mode='max',
    #    save_weights_only=True,
    #    monitor='val_miou',
    #)

    #lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    #    initial_learning_rate=9e-3,
    #    decay_steps=10000,
    #    decay_rate=0.5)
    #optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule)

    #model.compile(
    #    optimizer=optimizer,
    #    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    #    metrics=[iou]
    #)

    #model_history = model.fit(
    #    train_dataset, 
    #    epochs=50,
    #    validation_data=val_dataset,
    #    callbacks=[model_checkpoint_callback],
    #)


    show_predictions(model, val_dataset)


if __name__ == "__main__":
    from general_details import segmentation_models, segmentation_schedulers, segmentation_datasets

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='saved/trains/{}/cp.ckpt', help='path to checkpoint')

    # dataset and result directories
    parser.add_argument('--dataset', type=str, default='pascal', choices=segmentation_datasets, help='Datasets')
    parser.add_argument('--outdir', type=str, default='./results_segmentation', help='Location to save the results')

    # scheduler details
    # parser.add_argument('--scheduler', default='hybrid', choices=segmentation_schedulers, help='Learning rate scheduler (fixed, clr, poly)')
    parser.add_argument('--epochs', type=int, default=100, help='num of training epochs')
    parser.add_argument('--lr', default=9e-3, type=float, help='initial learning rate')
    parser.add_argument('--lr-step', default=5000, type=int, help='steps at which lr should be decreased')
    # parser.add_argument('--lr-mult', default=10.0, type=float, help='initial learning rate')
    parser.add_argument('--lr-decay', default=0.5, type=float, help='factor by which lr should be decreased')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    # parser.add_argument('--weight-decay', default=4e-5, type=float, help='weight decay (default: 4e-5)')
    # for Polynomial LR
    # parser.add_argument('--power', default=0.9, type=float, help='power factor for Polynomial LR')

    # for hybrid LR
    # parser.add_argument('--clr-max', default=61, type=int, help='Max number of epochs for cylic LR before changing last cycle to linear')
    # parser.add_argument('--cycle-len', default=5, type=int, help='Duration of cycle')

    # input details
    parser.add_argument('--batch-size', type=int, default=40, help='list of batch sizes')
    parser.add_argument('--crop-size', type=int, nargs='+', default=[224, 224], help='list of image crop sizes, with each item storing the crop size (should be a tuple).')
    #parser.add_argument('--loss-type', default='ce', choices=segmentation_loss_fns, help='Loss function (ce or miou)')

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
            print('Select image size from 512x256, 1024x512, 2048x1024')
        print('Using scale = ({}, {})'.format(args.scale[0], args.scale[1]))
    elif args.dataset == 'custom':
        args.scale = (0.5, 2.0)
    else:
        print('{} dataset not yet supported'.format(args.dataset))

    args.checkpoint = args.checkpoint.format(args.dataset)
    print(args.checkpoint)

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
