from __future__ import absolute_import, division, print_function
import numpy as np
import random
import torch
import os
import sys
sys.path.append('align_methods')
from align import align
import argparse
import imageio.v2 as imageio
import pandas as pd
from get_model import getmodel
from input_diversify import input_diversity
import cv2
from config import threshold
from torch.autograd import Variable
from mmd import mmd_loss
from utils import save_priv

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
np.random.seed(0)

LAMBDA = 0.20

parser = argparse.ArgumentParser()
parser.add_argument('--csv_path', type=str, default='./datasets/pairs.csv')
parser.add_argument('--img_dir', type=str, default='/content/face_module/dataset_extractedfaces/celeba_pairs')
parser.add_argument('--num_iter', type=int, default=100)
parser.add_argument('--src_model', type=str, default='ArcFace', choices=threshold.keys())
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--output', type=str, default='output/tipim_facesm')
parser.add_argument('--gain', type=str, default='gain3')
parser.add_argument('--gamma', type=float, default=0.0)
parser.add_argument('--norm', type=str, default='l2')
parser.add_argument('--mode', type=str, default='impersonation_attack', choices=['impersonation_attack', 'dodging_attack'])
parser.add_argument('--out_col', type=str, default='tipim_attack_facesm')
args = parser.parse_args()

def flip_img(x):
    return torch.flip(x, dims=[3])

def l2n(x):
    return x / x.norm(dim=1, keepdim=True)

def fused_embed(model, img_tensor):
    """Eq. 4 — mirror-fused embedding."""
    feat = l2n(model.forward(img_tensor))
    feat_flip = l2n(model.forward(flip_img(img_tensor)))
    return l2n(feat + feat_flip)

def fused_inference(x, model, image_shape=(112, 112)):
    """Same shape-handling as utils.inference(), but routes through fused_embed."""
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
    x = torch.Tensor(x).cuda().permute(0, 3, 1, 2)
    return fused_embed(model, x)

def cos_s(a, b):
    return torch.sum(a * b, dim=1) / (a.norm(dim=1) * b.norm(dim=1))

def L2distance(x, y):
    return torch.sqrt(torch.sum((x - y)**2, dim=1))

def Gain1(adv_fea, init_feas, target_feas, idx=0):
    d1 = L2distance(adv_fea, init_feas)
    d2 = torch.sum(torch.exp(d1 - L2distance(adv_fea, target_feas)))
    return torch.log(1.0 + d2)

def Gain2(adv_fea, init_feas, target_feas, idx=0):
    d1 = L2distance(adv_fea, init_feas)
    d2 = torch.min(torch.exp(d1 - L2distance(adv_fea, target_feas)))
    return torch.log(1.0 + d2)

def Gain3(adv_fea, init_feas, target_feas, idx=0):
    d1 = L2distance(adv_fea, init_feas)
    d2 = torch.max(torch.exp(d1 - L2distance(adv_fea, target_feas)))
    return torch.log(1.0 + d2)

def submodular(target_feas, init_feas, tmp_advs, model, Gain):
    tmp_advs = torch.cat(tmp_advs)
    gains = torch.zeros(size=(len(target_feas),), dtype=torch.float32)
    tmpadv_feas = model.forward(tmp_advs)
    for idx in range(len(tmpadv_feas)):
        gains[idx] = Gain(tmpadv_feas[idx].unsqueeze(0), init_feas, target_feas, idx)
    return torch.argmax(gains)


def main():
    model, img_shape = getmodel(args.src_model)
    iters = args.num_iter
    candidate_e = [12]
    func = {'gain1': Gain1, 'gain2': Gain2, 'gain3': Gain3}
    batch_size = args.batch_size
    m = 1.0

    df_full = pd.read_csv(args.csv_path)
    if args.out_col not in df_full.columns:
        df_full[args.out_col] = ''
        df_full.to_csv(args.csv_path, index=False)

    # working subset — keep original index for writing back
    df = df_full[
        df_full['attack_type'].str.strip().str.lower() == args.mode.lower()
    ].copy().reset_index(drop=False)   # 'index' col = original row number in full CSV
    print(f"Found {len(df)} rows for mode='{args.mode}'")

    for row_idx, row in df.iterrows():
        original_idx = row['index']
        # skip already-done rows
        if pd.notna(row[args.out_col]) and str(row[args.out_col]).strip() != '':
            print(f"  [{row_idx}] already done, skipping")
            continue
        src_path = os.path.join(args.img_dir, row['img1'])
        tgt_path = os.path.join(args.img_dir, row['img2'])
        attacker_name = os.path.basename(row['img1']).split('.')[0]
        print(f"[{row_idx}] {src_path} ======== {tgt_path}  ({args.mode}, FaceSM)")

        original_img = imageio.imread(src_path).astype(np.float32)
        align_img, tmpM = align(original_img)
        align_img = cv2.resize(align_img, (img_shape[1], img_shape[0]))
        aligned_images = np.array([align_img])

        input_init = torch.Tensor(aligned_images).cuda().permute(0, 3, 1, 2)
        init_feas = Variable(fused_embed(model, input_init))

        target_img = imageio.imread(tgt_path).astype(np.float32)
        align_target_img, _ = align(target_img)
        align_target_img = cv2.resize(align_target_img, (img_shape[1], img_shape[0]))
        target_nums = 1
        target_feas = Variable(fused_inference(np.array([align_target_img]), model, image_shape=img_shape))

        for epsilon in candidate_e:
            alpha = 1.5 * epsilon / iters
            inputs = torch.Tensor(aligned_images.copy()).cuda().permute(0, 3, 1, 2)
            sum_grad = torch.zeros_like(inputs)
            min_img = torch.clamp(inputs - epsilon, min=0)
            max_img = torch.clamp(inputs + epsilon, max=255)
            adv_images = inputs.detach().clone().requires_grad_(True)

            for iii in range(iters):
                std_proj = random.uniform(0.01, 0.1)
                std_rotate = random.uniform(0.01, 0.1)
                tmp_advs, tmp_grads, tmp_losses = [], [], []
                model.zero_grad()
                images = input_diversity(adv_images, std_proj, std_rotate)
                adv_feas = fused_embed(model, images)
                loss_mmd = mmd_loss(adv_images.clone().reshape(batch_size, -1),
                                     inputs.clone().reshape(batch_size, -1))

                for idx in range(target_nums):
                    model.zero_grad()
                    cos_tgt = cos_s(adv_feas, target_feas[idx].unsqueeze(0))
                    cos_src = cos_s(adv_feas, init_feas)

                    if args.mode == 'impersonation_attack':
                        loss = (1 - cos_tgt).mean() + LAMBDA * cos_src.mean() + args.gamma * loss_mmd
                    else:  # dodging — Eq. 6
                        loss = (1 - cos_tgt).mean() + LAMBDA * (1 - cos_src).mean() + args.gamma * loss_mmd

                    loss.backward(retain_graph=True)
                    grad = adv_images.grad.data.clone()
                    grad = grad / grad.abs().mean(dim=[1, 2, 3], keepdim=True)
                    tmp_sum_grad = m * sum_grad.clone() + grad
                    adv_images.grad.data.zero_()
                    tmp_adv_images = adv_images.data.clone()

                    if args.norm == 'linf':
                        tmp_adv_images = tmp_adv_images - torch.sign(tmp_sum_grad) * alpha
                    elif args.norm == 'l2':
                        factor = np.sqrt(np.prod(img_shape) * 3)
                        grad2d = tmp_sum_grad.reshape((tmp_sum_grad.size(0), -1))
                        gradnorm = grad2d.norm(p=2, dim=1, keepdim=True)
                        grad_unit = grad2d / gradnorm
                        delta = -torch.reshape(grad_unit, tmp_sum_grad.size()) * alpha * factor
                        tmp_adv_images = tmp_adv_images + delta

                    tmp_adv_images = torch.max(tmp_adv_images, min_img)
                    tmp_adv_images = torch.min(tmp_adv_images, max_img)
                    tmp_grads.append(tmp_sum_grad)
                    tmp_advs.append(tmp_adv_images)
                    tmp_losses.append(loss.data.unsqueeze(0))

                tmp_losses = torch.cat(tmp_losses)
                best_idx = submodular(target_feas, init_feas, tmp_advs, model, func[args.gain])
                sum_grad = tmp_grads[best_idx]
                adv_images = tmp_advs[best_idx]
                print(f"  iter {iii}: loss {tmp_losses[best_idx].item():.4f}")
                adv_images = adv_images.detach().requires_grad_(True)

            adv_images_np = adv_images.detach().permute(0, 2, 3, 1).cpu().numpy()
            save_path = save_priv(adv_images_np[0], aligned_images[0], original_img,
                                   attacker_name, tmpM, epsilon, args.src_model, args.output)
            print("  saved:", save_path)
             # reload full CSV, update one row, write back — other rows untouched
            df_full = pd.read_csv(args.csv_path)
            if args.out_col not in df_full.columns:
                df_full[args.out_col] = ''
            df_full.at[original_idx, args.out_col] = save_path
            df_full.to_csv(args.csv_path, index=False)

if __name__ == '__main__':
    main()