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


def plot_reconstruction(recon_test, z_test, y_test, num_digits, name,n=10):
    h, w = 64, 64
    count = 0
    ave_psnr = [0] * n * num_digits
    canvas_x = np.empty((h*num_digits*2, w*n))
    for i in range(num_digits):
        gt = z_test[y_test == i]
        pred = recon_test[y_test == i]
        shuffler = np.random.permutation(len(gt))
        gt = gt[shuffler]
        pred = pred[shuffler]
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


def plot_reconstruction_video(images,recon_test, z_test, name):
    num_digits = 1
    h, w = 64, 64
    n = 25
    count = 0
    ave_psnr = [0] * n * num_digits
    canvas_x = np.empty((h*num_digits*3, w*n))
    for i in range(1):
        gt = z_test
        pred = recon_test
        for j in range(n):
            canvas_x[2*h*i:2*h*i+h,        j*w:(j+1)*w] = gt.reshape((64, 64))
            canvas_x[2*h*i+h:2*h*i+h+h,    j*w:(j+1)*w] = images[j].reshape((64, 64))
            canvas_x[2*h*i+2*h:2*h*i+h+2*h,j*w:(j+1)*w] = pred[j].reshape((64, 64))
            ave_psnr[count] = im_psnr(gt, pred[j])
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
    fig.savefig(name,bbox_inches='tight',transparent=True,pad_inches=0)


def plot_confusion_matrix(predicted_labels, y_test, name, alphabet=None, xlabels=None):
    # draw confusion matrix
    # fig = plt.figure(figsize=(8, 6))
    plt.style.use('default')
    C = confusion_matrix(y_test, predicted_labels)
    conf_arr = C
    norm_conf = []
    for i in conf_arr:
        a = 0
        tmp_arr = []
        a = sum(i)
        for j in i:
            tmp_arr.append(float(j)/float(a))
        norm_conf.append(tmp_arr)

    fig = plt.figure()
    plt.clf()
    ax = fig.add_subplot(111)
    ax.set_aspect(1)
    res = ax.imshow(np.array(norm_conf), cmap=plt.cm.jet,
                interpolation='nearest')
    width = len(conf_arr)
    height = len(conf_arr[0])

    for x in range(width):
        for y in range(height):
            ax.annotate(str(conf_arr[x][y]), xy=(y, x),
                        horizontalalignment='center',
                        verticalalignment='center',color='w', weight='bold',size=10)
    if xlabels != None:
        plt.xticks(range(width), xlabels[:width])
    if alphabet != None:
        plt.yticks(range(height), alphabet[:height])
    # plt.close(fig)
    plt.savefig(name)
    # plt.savefig('confusion_matrix.eps', format='eps')
    # plt.style.use('ggplot')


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


def plot_latentspace_3D(embedding, y_train, num_classes, name):
    fontsize = 28
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = fontsize
    # plt.rcParams["savefig.transparent"] = False
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set(facecolor = "white")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    # ax.view_init(30, 60)
    # Hide grid lines
    ax.grid(False)
    # Hide axes ticks
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    if num_classes == 3:
        colors = ['g', 'r', 'b']  # G -> R -> B
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('my_list', colors, N=3)
        p = ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2],
        c=y_train, marker='o',edgecolor='none', cmap=cmap, s=15)
        # produce a legend with the unique colors from the scatter
        legend1 = ax.legend(*p.legend_elements(),loc="best", ncol = 3,columnspacing=.1,markerscale=2,handletextpad=0)
        legend1.get_texts()[0].set_text('Alpha')
        legend1.get_texts()[1].set_text('Gamma')
        legend1.get_texts()[2].set_text('Neutron')
        ax.add_artist(legend1)
    if num_classes == 4:
        colors = ['g', 'r', 'b', 'c']  # G -> R -> B
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('my_list', colors, N=4)
        p = ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2],
        c=y_train, marker='o',edgecolor='none', cmap=cmap, s=15)
        # produce a legend with the unique colors from the scatter
        legend1 = ax.legend(*p.legend_elements(),loc="upper left", ncol = 2,columnspacing=.1,markerscale=2,handletextpad=0)
        legend1.get_texts()[0].set_text('Alpha')
        legend1.get_texts()[1].set_text('Deuterium')
        legend1.get_texts()[2].set_text('Electron')
        legend1.get_texts()[3].set_text('Proton')
        ax.add_artist(legend1)
    fig.savefig(name, format='png', bbox_inches='tight')
    fig.show()