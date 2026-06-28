import numpy as np
import imageio
import cv2
import torch
import sys
import os
sys.path.append('align_methods')

from align import align, re_align

def save_priv(image, align_image, original_image, src, M, epsilon, model_name, output_dir):
    """Unchanged logic — only scipy.misc.imresize/imsave + tf.gfile.Open
    swapped for cv2/imageio equivalents."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    path = src + '-' + str(epsilon) + '.png'
    image = cv2.resize(image, (112, 112))
    align_image = cv2.resize(align_image, (112, 112))
    image = re_align(image, align_image, original_image, M)
    image = np.clip(image, original_image - epsilon, original_image + epsilon)
    image = np.clip(image, 0, 255).astype(np.uint8)
    imageio.imwrite(os.path.join(output_dir, path), image)
    return os.path.join(output_dir, path)

def cosdistance(x, y, offset=1e-5):
    x = x / torch.sqrt(torch.sum(x**2)) + offset
    y = y / torch.sqrt(torch.sum(y**2)) + offset
    return torch.sum(x * y)

def L2distance(x, y):
    return torch.sqrt(torch.sum((x - y)**2))

def inference(x, model, use_prelogits=False, image_shape=(112, 112)):
    assert x.ndim == 3 or x.ndim == 4
    if x.ndim == 3:
        x = x[None, :]
    batchsize = x.shape[0]
    if x.shape[1:3] != (112, 112) and x.shape[1:3] != image_shape:
        align_x = np.zeros((batchsize, 112, 112, 3))
        for i in range(batchsize):
            align_x[i], _ = align(x[i])
        x = align_x
    if x.shape[1:3] != image_shape:
        normal_x = x
        x = np.zeros((batchsize, image_shape[0], image_shape[1], 3))
        for i in range(batchsize):
            x[i] = cv2.resize(normal_x[i], (image_shape[1], image_shape[0]))
    x = torch.Tensor(x).cuda()
    x = x.permute(0, 3, 1, 2)
    return model.forward(x, use_prelogits)

def compare(model, img1_path, img2_path, image_shape):
    img1 = imageio.imread(img1_path).astype(np.float32)
    img2 = imageio.imread(img2_path).astype(np.float32)
    feat1 = inference(img1[np.newaxis], model, use_prelogits=False, image_shape=image_shape)
    feat2 = inference(img2[np.newaxis], model, use_prelogits=False, image_shape=image_shape)
    cos_similarity = cosdistance(feat1, feat2)
    feat1 = inference(img1[np.newaxis], model, use_prelogits=True, image_shape=image_shape)
    feat2 = inference(img2[np.newaxis], model, use_prelogits=True, image_shape=image_shape)
    L2_similarity = -L2distance(feat1, feat2)
    return cos_similarity, L2_similarity