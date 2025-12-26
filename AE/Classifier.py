import tensorflow as tf
import argparse
from Classifier_model import Classifier
import os
import time
from partition import *


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def train_classifier(model, optimizer, train_dataset,test_dataset):
    print('Training a classifier')

    cross_ent = tf.keras.losses.CategoricalCrossentropy()
    train_loss = tf.keras.metrics.Mean(name='train_loss')
    test_loss = tf.keras.metrics.Mean(name='test_loss')
    train_acc = tf.keras.metrics.CategoricalAccuracy()
    test_acc = tf.keras.metrics.CategoricalAccuracy()

    @tf.function
    def train_step(images, labels, model, optimizer):
        with tf.GradientTape() as tape:
            pred = model(images, training=True)
            #loss = tf.nn.softmax_cross_entropy_with_logits(labels, pred)
            loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=pred)


        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        train_loss(loss)
        train_acc(labels, pred)

    @tf.function
    def test_step(images, labels, model):
        pred = model(images)
        #loss = tf.nn.softmax_cross_entropy_with_logits(labels, pred)
        loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=pred)

        test_loss(loss)
        test_acc(labels, pred)

    for epoch in range(1, 101):
        start = time.time()
        for images, labels in train_dataset:
            train_step(images, labels, model, optimizer)

        for images, labels in test_dataset:
            test_step(images, labels, model)

        template = 'Epoch {}, Train Loss: {:.4f}, Train acc {:.4f}, Test Loss: {:.4f}, Test acc: {:.4f}'
        print(template.format(epoch, train_loss.result(), train_acc.result(), test_loss.result(), test_acc.result()))
        print('Epoch time: {:.2f}'.format(time.time()-start))
        train_loss.reset_states()
        test_loss.reset_states()
        test_acc.reset_states()
        train_acc.reset_states()
