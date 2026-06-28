"""
Patched for environments without TF1. The original align() runs MTCNN
(TensorFlow 1.x session API, incompatible with modern TF) to detect and
crop a face from an arbitrary photo. Since inputs here are already
112x112 aligned crops, detection is redundant — this is an I/O
compatibility fix, not a change to the adversarial attack itself.

re_align() is copied UNCHANGED from the original. It already has a
built-in M-is-None fallback (see below) — this patch causes that
existing path to be exercised, rather than adding new behavior.
"""
import numpy as np
import cv2

def align(img, image_size=(112, 112)):
    img = img.astype(np.uint8)
    resized = cv2.resize(img, (image_size[1], image_size[0]))
    return resized, None


def re_align(img_small_adv, img_small, img_origin, M):
    perturb = img_small_adv.astype(float) - img_small.astype(float)
    img_origin = img_origin.astype(float)
    mask = np.ones_like(img_small)
    if M is None:
        origin_shape = img_origin.shape
        det1 = int(0)
        det2 = int(0)
        size1 = origin_shape[0] - 2 * det1
        size2 = origin_shape[1] - 2 * det2
        perturb = cv2.resize(perturb, (size2, size1))
        img_origin[det1:(det1 + size1), det2:(det2 + size2), :] += perturb
    else:
        perturb = cv2.warpAffine(src=perturb, M=M, dsize=(img_origin.shape[1], img_origin.shape[0]),
                                  flags=cv2.WARP_INVERSE_MAP, borderValue=0.0)
        adv = cv2.warpAffine(src=img_small_adv, M=M, dsize=(img_origin.shape[1], img_origin.shape[0]),
                              flags=cv2.WARP_INVERSE_MAP, borderValue=0.0)
        mask = cv2.warpAffine(src=mask, M=M, dsize=(img_origin.shape[1], img_origin.shape[0]),
                               flags=cv2.WARP_INVERSE_MAP, borderValue=0.0)
        img_origin = img_origin * (mask == 0) + adv * (mask > 0)
    img_origin = np.clip(img_origin, 0, 255)
    return img_origin