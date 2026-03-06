from loguru import logger as loguru_logger
import os
import os.path as osp
import torch
import torch.nn.functional as F
import argparse
# from train_MemFlowNet import *
import cv2
from core.FlowFormer import build_flowformer
from configs.submissions import get_cfg as get_submission_cfg
from core.utils.flow_viz import flow_to_image
from core.utils.frame_utils import readFlow, writeFlow
from core.utils.utils import InputPadder, forward_interpolate
import math
from tqdm import *


def read_img_to_torch(im_path):
    im = cv2.imread(im_path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = torch.from_numpy(im).cuda().float() / 255.0
    ## h, w, 3 -> 1, 3, h, w
    im = im.permute(2,0,1).unsqueeze(dim=0)
    return im


def compute_grid_indices(image_shape, patch_size, min_overlap=20):
    if min_overlap >= patch_size[0] or min_overlap >= patch_size[1]:
        raise ValueError("!!")
    hs = list(range(0, image_shape[0], patch_size[0] - min_overlap))
    ws = list(range(0, image_shape[1], patch_size[1] - min_overlap))
    # Make sure the final patch is flush with the image boundary
    hs[-1] = image_shape[0] - patch_size[0]
    ws[-1] = image_shape[1] - patch_size[1]
    return [(h, w) for h in hs for w in ws]


def compute_weight(hws, image_shape, patch_size, sigma=1.0, wtype='gaussian'):
    patch_num = len(hws)
    h, w = torch.meshgrid(torch.arange(patch_size[0]), torch.arange(patch_size[1]))
    h, w = h / float(patch_size[0]), w / float(patch_size[1])
    c_h, c_w = 0.5, 0.5
    h, w = h - c_h, w - c_w
    weights_hw = (h ** 2 + w ** 2) ** 0.5 / sigma
    denorm = 1 / (sigma * math.sqrt(2 * math.pi))
    weights_hw = denorm * torch.exp(-0.5 * (weights_hw) ** 2)

    weights = torch.zeros(1, patch_num, *image_shape)
    for idx, (h, w) in enumerate(hws):
        weights[:, idx, h:h+patch_size[0], w:w+patch_size[1]] = weights_hw
    weights = weights.cuda()
    patch_weights = []
    for idx, (h, w) in enumerate(hws):
        patch_weights.append(weights[:, idx:idx+1, h:h+patch_size[0], w:w+patch_size[1]])

    return patch_weights


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='load model', default='ckpt/sintel.pth')
    #####
    parser.add_argument('--dataset_root', default='/data/rzhao/rssf_pp')
    parser.add_argument('--start_scene_idx', '-stidx', default=1, type=int)
    parser.add_argument('--end_scene_idx', '-edidx', default=41, type=int)
    parser.add_argument('--dt', default=10, type=int)
    args = parser.parse_args()

    if args.dt not in [10, 20, 30]:
        print('dt must be 10 or 20 or 30')
        exit()

    ######################## 加载model ########################
    cfg = get_submission_cfg()
    cfg.update(vars(args))
    model = torch.nn.DataParallel(build_flowformer(cfg))
    model.load_state_dict(torch.load(cfg.model))
    model.cuda()
    model.eval()
    ######################## 加载model ########################
    
    imgs_root = osp.join(args.dataset_root, 'slow_flow_v2')
    scene_list = sorted(os.listdir(imgs_root))
    for scene_idx, scene in enumerate(scene_list):
        if (scene_idx+1 < args.start_scene_idx) or (scene_idx+1 > args.end_scene_idx):
            continue
        print('Estimating flow for [{:02d} / {:02d}] {:20s}...'.format(scene_idx+1, len(scene_list), scene))
        flow_path = osp.join(args.dataset_root, 'flow{:d}'.format(args.dt//10), scene)
        os.makedirs(flow_path, exist_ok=True)
        imgs_path = osp.join(args.dataset_root, 'slow_flow_v2', scene)
        
        flow_prev = None
        # for idx in tqdm(range(235)):
        for img_idx in tqdm(range(20)):
            im1 = read_img_to_torch(osp.join(imgs_path, '{:07d}.png'.format(img_idx)))
            im2 = read_img_to_torch(osp.join(imgs_path, '{:07d}.png'.format(img_idx+args.dt//10)))
            
            IMAGE_SIZE = im1.shape[-2:]
            TRAIN_SIZE = [512, 640]

            hws = compute_grid_indices(IMAGE_SIZE, TRAIN_SIZE)
            weights = compute_weight(hws, IMAGE_SIZE, TRAIN_SIZE, 0.05)
            flows = 0
            flow_count = 0
            
            for idx, (h, w) in enumerate(hws):
                image1_tile = im1[:, :, h:h+TRAIN_SIZE[0], w:w+TRAIN_SIZE[1]]
                image2_tile = im2[:, :, h:h+TRAIN_SIZE[0], w:w+TRAIN_SIZE[1]]

                with torch.no_grad():
                    flow_pre, flow_low = model(image1_tile, image2_tile)

                padding = (w, IMAGE_SIZE[1]-w-TRAIN_SIZE[1], h, IMAGE_SIZE[0]-h-TRAIN_SIZE[0], 0, 0)
                flows += F.pad(flow_pre * weights[idx], padding)
                flow_count += F.pad(weights[idx], padding)

            flow_pre = flows / flow_count
            flow = flow_pre[0].permute(1, 2, 0).cpu().numpy()
            
            save_path = osp.join(flow_path, '{:07d}.flo'.format(img_idx))
            writeFlow(save_path, flow)

    