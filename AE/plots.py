"""
---------------------------------------------------------------------
-- Author: Jhosimar George Arias Figueroa
---------------------------------------------------------------------

Util functions for partitioning input data

"""

import numpy as np
from skimage.transform import resize
import tkinter
import matplotlib
import matplotlib.pyplot as plt
# matplotlib.use('TkAgg')
from sklearn.metrics import confusion_matrix
import time


def im_psnr(img1, img2, max_value=1):
    """"Calculating peak signal-to-noise ratio (PSNR) between two images."""
    mse = np.mean((np.array(img1, dtype=np.float32) -
                   np.array(img2, dtype=np.float32)) ** 2)
    if mse == 0:
        return 100
    return 20 * np.log10(max_value / (np.sqrt(mse)))


def plot_reconstruction(recon_test, z_test, y_test, num_digits, name):
    h, w = 64, 64
    n = 10
    count = 0
    ave_psnr = [0] * n * num_digits
    canvas_x = np.empty((h*num_digits*2, w*n))
    for i in range(num_digits):
        gt = z_test[y_test == i]
        pred = recon_test[y_test == i]
        for j in range(n):
            canvas_x[2*h*i:2*h*i+h, j*w:(j+1)*w] = gt[j].reshape((64, 64))
            canvas_x[2*h*i+h:2*h*i+h+h, j *
                     w:(j+1)*w] = pred[j].reshape((64, 64))
            ave_psnr[count] = im_psnr(gt[j], pred[j])
            count += 1
    print("Average PSNR: %.5lf" % (np.mean(ave_psnr)))
    fig = plt.figure(figsize=(10, 10))
    plt.imshow(canvas_x)
    # plt.colorbar()
    plt.close(fig)
    # plt.show()
    mean_psnr = np.mean(ave_psnr)
    fig.savefig(name+str(round(mean_psnr,2)).zfill(4)+'.png')
    return mean_psnr
    

def plot_reconstruction_realdata(images,recon_test, z_test, name):
    num_digits = 1
    h, w = 64, 64
    n = 20
    count = 0
    ave_psnr = [0] * n * num_digits
    canvas_x = np.empty((h*num_digits*3, w*n))
    for i in range(1):
        gt = z_test
        pred = recon_test
        for j in range(n):
            canvas_x[2*h*i:2*h*i+h,        j*w:(j+1)*w] = gt[j].reshape((64, 64))
            canvas_x[2*h*i+h:2*h*i+h+h,    j*w:(j+1)*w] = images[j].reshape((64, 64))
            canvas_x[2*h*i+2*h:2*h*i+h+2*h,j*w:(j+1)*w] = pred[j].reshape((64, 64))
            ave_psnr[count] = im_psnr(gt[j], pred[j])
            count += 1
    print("Average PSNR: %.5lf" % (np.mean(ave_psnr)))
    fig = plt.figure(figsize=(10, 10))
    plt.imshow(canvas_x)
    # plt.colorbar()
    plt.close(fig)
    # plt.show()
    ave_snr = np.mean(ave_psnr)
    fig.savefig(name+str(round(ave_snr,2))+'.png')
    return np.mean(ave_psnr)
    

def plot_latentspace(embedding, y, name):
    fig = plt.figure(figsize=(8, 6))
    plt.scatter(embedding[:, 0], embedding[:, 1], c=y, marker='o',
                edgecolor='none', cmap=plt.cm.get_cmap('jet', len(np.unique(y))), s=10)
    plt.colorbar()
    plt.close(fig)
    # plt.show()
    fig.savefig(name)


def plot_confusion_matrix(cls_pred, cls_true, num_classes, name):
    # This is called from print_test_accuracy() below.

    # cls_pred is an array of the predicted class-number for
    # all images in the test-set.

    # Get the confusion matrix using sklearn.
    cm = confusion_matrix(y_true=cls_true,
                          y_pred=cls_pred)

    # Print the confusion matrix as text.
    print(cm)
    # Plot the confusion matrix as an image.
    plt.matshow(cm)

    # Make various adjustments to the plot.
    plt.colorbar()
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, range(num_classes))
    plt.yticks(tick_marks, range(num_classes))
    plt.xlabel('Predicted')
    plt.ylabel('True')

    # Ensure the plot is shown correctly with multiple plots
    # in a single Notebook cell.
    # plt.show()
    plt.savefig(name)
    plt.close()


def KLdivergence(x, y):
    """Compute the Kullback-Leibler divergence between two multivariate samples.
    Parameters
    ----------
    x : 2D array (n,d)
      Samples from distribution P, which typically represents the true
      distribution.
    y : 2D array (m,d)
      Samples from distribution Q, which typically represents the approximate
      distribution.
    Returns
    -------
    out : float
      The estimated Kullback-Leibler divergence D(P||Q).
    References
    ----------
    Pérez-Cruz, F. Kullback-Leibler divergence estimation of
  continuous distributions IEEE International Symposium on Information
  Theory, 2008.
    """
    from scipy.spatial import cKDTree as KDTree

    # Check the dimensions are consistent
    x = np.atleast_2d(x)
    y = np.atleast_2d(y)

    n, d = x.shape
    m, dy = y.shape

    assert(d == dy)

    # Build a KD tree representation of the samples and find the nearest neighbour
    # of each point in x.
    xtree = KDTree(x)
    ytree = KDTree(y)

    # Get the first two nearest neighbours for x, since the closest one is the
    # sample itself.
    r = xtree.query(x, k=2, eps=.01, p=2)[0][:, 1]
    s = ytree.query(x, k=1, eps=.01, p=2)[0]

    # There is a mistake in the paper. In Eq. 14, the right side misses a negative sign
    # on the first term of the right hand side.
    return -np.log(r/s).sum() * d / n + np.log(m / (n - 1.))


def plot_KLdivergence(recon_test, predicted_labels, num_digits, name):
    kl_matrix = np.zeros((num_digits, num_digits))
    for i in range(num_digits):
        class1 = recon_test[predicted_labels == i]
        for j in range(num_digits):
            class2 = recon_test[predicted_labels == j]
            kl_matrix[i, j] = KLdivergence(class1, class2)
    print(kl_matrix)
    plt.matshow(kl_matrix)
    plt.colorbar()
    tick_marks = np.arange(num_digits)
    plt.xticks(tick_marks, range(num_digits))
    plt.yticks(tick_marks, range(num_digits))
    plt.savefig(name)
    # plt.close()


class Timer(object):
    def __init__(self, name=None):
        self.name = name

    def __enter__(self):
        self.tstart = time.time()

    def __exit__(self, type, value, traceback):
        if self.name:
            print('[%s]' % self.name,)
        print('Elapsed: %s' % (time.time() - self.tstart))
