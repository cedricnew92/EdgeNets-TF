import numpy as np
import tensorflow as tf
from tensorflow.keras.losses import binary_crossentropy
from tensorflow.keras import backend as K


def dice_coefficient(y_true, y_pred):
  numerator = 2 * tf.reduce_sum(y_true * y_pred)
  denominator = tf.reduce_sum(y_true + y_pred)
  return numerator / (denominator + tf.keras.backend.epsilon())

def loss(y_true, y_pred):
    return binary_crossentropy(y_true, y_pred) - tf.math.log(dice_coefficient(y_true, y_pred) + tf.keras.backend.epsilon())

def iou(y_true, y_pred):
    def f(y_true, y_pred):
        intersection = (y_true * y_pred).sum()
        union = y_true.sum() + y_pred.sum() - intersection
        x = (intersection + 1e-10) / (union + 1e-10)
        x = x.astype(np.float32)
        return x
    return tf.numpy_function(f, [y_true, y_pred], tf.float32)

#def iou(y_true, y_pred, smooth=1):
#    intersection = K.sum(K.abs(y_true * y_pred), axis=[1,2,3])
#    union = K.sum(y_true,[1,2,3])+K.sum(y_pred,[1,2,3])-intersection
#    iou = K.mean((intersection + smooth) / (union + smooth), axis=0)
#    return iou


def mean_iou(y_true, y_pred):
    y_pred = tf.round(tf.cast(y_pred, tf.int32))
    intersect = tf.reduce_sum(tf.cast(y_true, tf.float32) * tf.cast(y_pred, tf.float32), axis=[1])
    union = tf.reduce_sum(tf.cast(y_true, tf.float32),axis=[1]) + tf.reduce_sum(tf.cast(y_pred, tf.float32),axis=[1])
    smooth = tf.ones(tf.shape(intersect))
    return tf.reduce_mean((intersect + smooth) / (union - intersect + smooth))


def iou_loss(y_true, y_pred):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(tf.cast(y_true, tf.float32) * tf.cast(y_pred, tf.float32))
    score = (intersection + 1.) / (tf.reduce_sum(tf.cast(y_true, tf.float32)) + 
    tf.reduce_sum(tf.cast(y_pred, tf.float32)) - intersection + 1.)
    return 1 - score


smooth = 1e-15
def dice_coef(y_true, y_pred):
    y_true = tf.keras.layers.Flatten()(y_true)
    y_pred = tf.keras.layers.Flatten()(y_pred)
    intersection = tf.reduce_sum(y_true * y_pred)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

class MIOU(tf.keras.metrics.Metric):

    def __init__(self, num_classes=21, name='MIOU', **kwargs):
        super(MIOU, self).__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.epsilon = 1e-6
        self.inter_meter = self.add_weight(name="inter", initializer='zeros')
        self.union_meter = self.add_weight(name="union",  initializer='zeros')

    def filter_range(self, x, min, max):
        mask = tf.math.less_equal(x, max)
        x = tf.boolean_mask(x, mask)
        mask = tf.math.greater_equal(x, min)
        x = tf.boolean_mask(x, mask)
        return x

    def channel_first(self, x):
        shape = tf.shape(x)
        x = tf.reshape(x, [shape[0], shape[3], shape[1], shape[2]])
        return x

    def update_state(self, y_true, y_pred, sample_weight=None):
        if isinstance(y_pred, tuple):
            y_pred = y_pred[0]
      
        pred = tf.argmax(y_pred, axis=-1)
        pred = tf.cast(pred, tf.float32)
        y_true = tf.cast(y_true, tf.float32)

        pred += 1
        y_true += 1

        temp = tf.cast(y_true > 0, tf.float32)
        print('1')
        shape = tf.shape(temp)
        temp = tf.reshape(temp, [shape[0], shape[3], shape[1], shape[2]])
        #temp = self.channel_first(temp)
        pred *= temp
        temp = tf.cast((pred == y_true), tf.float32)
        print('2')
        shape = tf.shape(temp)
        temp = tf.reshape(temp, [shape[0], shape[3], shape[1], shape[2]])
        #temp = self.channel_first(temp)
        inter = pred * temp
        print('3')

        ranges = [1, self.num_classes]
        inter = self.filter_range(inter, ranges[0], ranges[1])
        area_inter = tf.cast(tf.histogram_fixed_width(inter, ranges, nbins=self.num_classes), tf.float32)
        pred = self.filter_range(pred, ranges[0], ranges[1])
        area_pred = tf.cast(tf.histogram_fixed_width(pred,  ranges, nbins=self.num_classes), tf.float32)
        y_true = self.filter_range(y_true, ranges[0], ranges[1])
        area_mask = tf.cast(tf.histogram_fixed_width(y_true, ranges, nbins=self.num_classes), tf.float32)
        area_union = area_pred + area_mask - area_inter + self.epsilon

        self.inter_meter.assign_add(tf.reduce_mean(area_inter))
        self.union_meter.assign_add(tf.reduce_mean(area_union))

    def result(self):
        iou = self.inter_meter / (self.union_meter + 1e-10)
        miou = iou * 100
        return miou



def dice_coef_func(smooth=1, threshold=0.5):
    def dice_coef(y_true, y_pred):
        prediction = tf.where(y_pred > threshold, 1, 0)
        prediction = tf.cast(prediction, dtype=y_true.dtype)
        ground_truth_area = tf.reduce_sum(
            y_true, axis=(1, 2, 3))
        prediction_area = tf.reduce_sum(
            prediction, axis=(1, 2, 3))
        intersection_area = tf.reduce_sum(
            y_true*y_pred, axis=(1, 2, 3))
        combined_area = ground_truth_area + prediction_area
        dice = tf.reduce_mean(
            (2*intersection_area + smooth)/(combined_area + smooth))
        return dice
    return dice_coef


def jaccard_index_func(smooth=1, threshold=0.5):
    def jaccard_index(y_true, y_pred):
        prediction = tf.where(y_pred > threshold, 1, 0)
        prediction = tf.cast(prediction, dtype=y_true.dtype)
        ground_truth_area = tf.reduce_sum(
            y_true, axis=(1, 2, 3))
        prediction_area = tf.reduce_sum(
            prediction, axis=(1, 2, 3))
        intersection_area = tf.reduce_sum(
            y_true*y_pred, axis=(1, 2, 3))
        union_area = (ground_truth_area
                      + prediction_area
                      - intersection_area)
        jaccard = tf.reduce_mean(
            (intersection_area + smooth)/(union_area + smooth))
        return jaccard
    return jaccard_index