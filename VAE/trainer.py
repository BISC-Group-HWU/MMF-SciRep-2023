import tensorflow as tf
import tensorflow_addons as tfa
import numpy as np
from datetime import datetime
import time
import visualizer
import gc
import os
from model import GMVae
# from classifier import main as train_classifier
from losses.LossFunctions import *
from sklearn.metrics import accuracy_score
from metric_loss_ops import *

def kl_divergence_two_gauss(mean1,var1,mean2,var2):
    return tf.reduce_mean(tf.reduce_sum(tf.math.log(tf.math.sqrt(var2)) - tf.math.log(tf.math.sqrt(var1)) + ((var1 + tf.math.square(mean1-mean2)) / (2*var2)) - 0.5, axis=1))


def binary_cross_entropy(real, logits, average=True):
    loss = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(logits=logits, labels=real), axis=-1)
    if average:
        return tf.reduce_mean(loss)
    else:
        return loss

def log_normal(x, mu, var):
    return -0.5 * tf.reduce_sum(tf.math.log(2 * np.pi) + tf.math.log(var) + tf.square(x - mu) / var, axis=-1)

def labeled_loss(z, z_mu, z_var, z_mu_prior, z_var_prior, average=True):
    loss = log_normal(z, z_mu, z_var) - log_normal(z, z_mu_prior, z_var_prior) 
    loss = loss - np.log(0.1)
    if average:
        return tf.reduce_mean(loss)
    else:
        return loss

def train_local_global_autoencoder(model, optimizer, train_dataset, test_dataset, config):
    RUN_NAME = datetime.now().strftime("%Y%m%d-%H%M%S")
    # wandb.init(config = config, project = "lg-vae-project", tags = [config.tag], name = RUN_NAME, reinit = True)
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output/')
    if not os.path.exists(data_path):
        print('data folder doesn\'t exist, create data folder')
        os.mkdir(data_path)
    RUN_DIR = 'output/' + RUN_NAME + '/'
    os.mkdir(RUN_DIR)

    x_recon_train_loss = tf.keras.metrics.Mean(name='x_recon_train_loss')
    x_kl_train_loss = tf.keras.metrics.Mean(name='x_kl_train_loss')
    y_kl_train_loss = tf.keras.metrics.Mean(name='y_kl_train_loss')
    metric_train_loss = tf.keras.metrics.Mean(name='metric_train_loss')
    total_train_loss = tf.keras.metrics.Mean(name='total_train_loss')

    x_recon_test_loss = tf.keras.metrics.Mean(name='x_recon_test_loss')
    x_kl_test_loss = tf.keras.metrics.Mean(name='x_kl_test_loss')
    y_kl_test_loss = tf.keras.metrics.Mean(name='y_kl_test_loss')
    metric_test_loss = tf.keras.metrics.Mean(name='metric_test_loss')
    total_test_loss = tf.keras.metrics.Mean(name='total_test_loss')

    classifier_cluster_acc = tf.keras.metrics.Accuracy()

    @tf.function
    def train_step_gm_vae(model, images, z_images, labels, optimizer, temperature):
        with tf.GradientTape() as tape:
            output, reconstructed, z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model(images,tau=temperature,training=True)


            x_recon_loss = config.w_recon * binary_cross_entropy(z_images, output)
            # x_recon_loss = config.w_recon * tf.reduce_mean(tf.keras.metrics.binary_crossentropy(z_images, output))

            x_kl_loss = config.w_gauss * kl_divergence_two_gauss(z_mean_x, z_sig_x, z_prior_mean, z_prior_sig)
            # x_kl_loss = config.w_gauss * labeled_loss(z_x, z_mean_x, z_sig_x, z_prior_mean, z_prior_sig)

            # py = tf.nn.softmax(y_logits,axis=1)
            # y_kl_loss = config.w_categ * tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, y_logits, from_logits=True, axis=1))
            y_kl_loss = config.w_categ * tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=y_logits))
            # y_kl_loss2 = config.w_categ * tf.reduce_mean(tf.reduce_sum(py * (tf.math.log(py+1e-8)-tf.math.log(1.0/8.0)),axis=1))

            # z_mean_x_normalised = tf.math.l2_normalize(z_mean_x, axis=1)
            # loss_metric = config.w_metric * tfa.losses.triplet_hard_loss(labels, z_mean_x_normalised, soft=True, distance_metric="L2") #triplet_semihard_loss
            loss_metric = config.w_metric * triplet_semihard_loss(labels, z_mean_x, margin=0.5)

            total_loss = x_recon_loss + x_kl_loss + y_kl_loss + loss_metric
        
        gradients = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        x_recon_train_loss(x_recon_loss)
        x_kl_train_loss(x_kl_loss)
        y_kl_train_loss(y_kl_loss)
        metric_train_loss(loss_metric)
        total_train_loss(total_loss)

    @tf.function
    def test_step_gm_vae(model, images, z_images, labels=None):
        output, reconstructed, z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model(images)

        x_recon_loss = config.w_recon * binary_cross_entropy(z_images, output)

        x_kl_loss = config.w_gauss * kl_divergence_two_gauss(z_mean_x, z_sig_x, z_prior_mean, z_prior_sig)
        # x_kl_loss = config.w_gauss * labeled_loss(z_x, z_mean_x, z_sig_x, z_prior_mean, z_prior_sig)

        y_kl_loss = config.w_categ * tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=y_logits))

        loss_metric = config.w_metric * triplet_semihard_loss(labels, z_mean_x, margin=0.5)

        total_loss = x_recon_loss + x_kl_loss + y_kl_loss + loss_metric

        x_recon_test_loss(x_recon_loss)
        x_kl_test_loss(x_kl_loss)
        y_kl_test_loss(y_kl_loss)
        metric_test_loss(loss_metric)
        total_test_loss(total_loss)
        return output, z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig

    if isinstance(model, GMVae):
        train_step = train_step_gm_vae
        test_step = test_step_gm_vae

    # Train
    start = time.time()
    # for step,train_data in enumerate(train_dataset):
    #     print(step)
    best_accuracy = 0.85
    for step,train_data in enumerate(train_dataset):
        images = train_data[0]; labels = train_data[1]; images_z = train_data[2]
        # temperature = np.float32(0.5)
        temperature = np.maximum(1*np.exp(-0.013862944*((step//config.epoch_step) + 1) ), 0.5).astype('float32')
        train_step(model, images, images_z, labels, optimizer, temperature)

        if (step%config.epoch_step==0):
            print('Training time: {:.2f}'.format(time.time()-start))

            start = time.time()
            # Evaluation
            all_labels = []
            all_pred = []
            for test_data in test_dataset:
                test_images,test_labels,test_images_z = test_data[0], test_data[1], test_data[2]
                (x_mean, z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig) = test_step(model, test_images, test_images_z, test_labels)
                all_labels += tf.unstack(test_labels)
                all_pred += tf.unstack(y_logits)
            all_labels = tf.stack(all_labels)
            all_pred = tf.stack(all_pred)
            classifier_cluster_acc(all_labels,tf.argmax(all_pred,axis=1))
            print('Testing time: {:.2f}'.format(time.time()-start))

            template = 'Training step {}\n\
            X Recon Loss: {:.4f}, X KL loss: {:.4f}, Y KL loss: {:.4f}, Metric loss: {:.4f}, Total loss: {:.4f} \n\
            Test X Recon Loss: {:.4f}, Test X KL loss: {:.4f}, Test Y KL loss: {:.4f}, Test Metric loss: {:.4f}, Test Total loss: {:.4f} \n\
            Classifier cluster acc: {:.4f}'
            print(template.format(step/config.epoch_step,
                            x_recon_train_loss.result(),
                            x_kl_train_loss.result(),
                            y_kl_train_loss.result(),
                            metric_train_loss.result(),
                            total_train_loss.result(),

                            x_recon_test_loss.result(),
                            x_kl_test_loss.result(),
                            y_kl_test_loss.result(),
                            metric_test_loss.result(),
                            total_test_loss.result(),

                            classifier_cluster_acc.result()
                            ))

            # if (classifier_cluster_acc.result() > best_accuracy):
            #     model.save_weights('models/gmvae_MMF_'+str(step//config.epoch_step).zfill(2)+'_acc='+str(classifier_cluster_acc.result()).zfill(2)+'.h5')
            #     best_accuracy = classifier_cluster_acc.result()

            # if (step/config.epoch_step) % 50 ==0:
            #     model.save_weights(config.name_save+'_iter='+str(int(step/config.epoch_step))+'.h5')
         
            x_recon_train_loss.reset_states()
            x_kl_train_loss.reset_states()
            y_kl_train_loss.reset_states()
            metric_train_loss.reset_states()
            total_train_loss.reset_states()

            x_recon_test_loss.reset_states()
            x_kl_test_loss.reset_states()
            y_kl_test_loss.reset_states()
            metric_test_loss.reset_states()
            total_test_loss.reset_states()

            classifier_cluster_acc.reset_states()

            gc.collect()
            start = time.time()
        if (step>=config.training_steps):
            print('Training done!')
            break

    # model.save_weights('models/'+RUN_NAME+'.h5')
    # model.save_weights('models/gmvae_MMF_Final2.h5')