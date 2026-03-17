import cv2
import numpy as np
import os
import argparse
import torch
import matplotlib.pyplot as plt
import time

from pathlib import Path

from nanodet.data.batch_process import stack_batch_img
from nanodet.data.collate import naive_collate
from nanodet.data.transform import Pipeline
from nanodet.model.arch import build_model
from nanodet.util import Logger, cfg, load_config, load_model_weight
from boxmot.utils import ROOT, WEIGHTS, CONFIG, VIDEO
from boxmot.tracker_zoo import create_tracker
from utils.utils import create_exp, get_image_list, write_mot_results
from utils.show import Show
           
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo", default="video", help="demo type, eg. image, video"
    )
    parser.add_argument('--tracking-method', type=str, default='hybridsort',
                        help='deepocsort, botsort, strongsort, ocsort, bytetrack, nanotrack, sparsetrack')
    parser.add_argument("--config", help="model config file path", default= CONFIG / 'nanodet' /'nanodet-plus-m_416.yml')
    parser.add_argument("--model", help="model file path", default= WEIGHTS / 'nanodet-plus-m_416.ckpt')
    parser.add_argument('--reid-model', type=Path, default= WEIGHTS / 'osnet_x0_25_msmt17.pt',
                        help='reid model path')
    parser.add_argument("--path", default= '/home/briox/Software/datasets/MOT20/train/MOT20-01/img1/%06d.jpg', help="path to images or video")
    parser.add_argument('--conf', type=float, default=0.3,
                        help='confidence threshold')
    parser.add_argument('--classes', nargs='+', type=str, default=['0'],
                    help='filter by class: --classes 0, or --classes 0 2 3')
    parser.add_argument('--only-detect', action='store_true',
                        help='only display detection')
    parser.add_argument('--device', default='cpu',
                        help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--project', default=ROOT / 'runs' / 'test',
                        help='save results to project/name')
    parser.add_argument('--name', default='exp',
                        help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true',
                        help='existing project/name ok, do not increment')
    parser.add_argument('--save', action='store_true',
                        help='save video tracking results')
    parser.add_argument('--save-mot', action='store_true',
                    help='...')
    parser.add_argument('--show', action='store_true',
                        help='display tracking video results')
    parser.add_argument('--per-class', default=False, action='store_true',
                        help='not mix up classes when tracking')
    parser.add_argument('--half', action='store_true',
                        help='use FP16 half-precision inference')
    parser.add_argument('--dets-path', type=str, default='/home/briox/Software/datasets/MOT20/train/MOT20-01/yolox-nano/det.txt',
                        help='path to precomputed det.txt (MOT format: frame,-1,x,y,w,h,score). Bypasses detector.')
    args = parser.parse_args()
    return args

def on_predict_start(args, predictor, device="cpu"):
    """
    Initialize tracker for object tracking during prediction
    """

    tracking_config = \
        ROOT /\
        'boxmot' /\
        'configs' /\
        (args.tracking_method + '.yaml')

    tracker_device = predictor.device if predictor is not None else device
    tracker = create_tracker(
        args.tracking_method,
        tracking_config,
        args.reid_model,
        tracker_device,
        args.half,
        args.per_class
    )

    if hasattr(tracker, 'model'):
            tracker.model.warmup()
    
    return tracker

class Predictor(object):
    def __init__(self, cfg, model_path, logger, device="cuda:0"):
        self.cfg = cfg
        self.device = device
        model = build_model(cfg.model)
        ckpt = torch.load(model_path, map_location=lambda storage, loc: storage)
        load_model_weight(model, ckpt, logger)
        if cfg.model.arch.backbone.name == "RepVGG":
            deploy_config = cfg.model
            deploy_config.arch.backbone.update({"deploy": True})
            deploy_model = build_model(deploy_config)
            from nanodet.model.backbone.repvgg import repvgg_det_model_convert
            model = repvgg_det_model_convert(model, deploy_model)
        self.model = model.to(device).eval()
        self.pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)

    def inference(self, img):
        img_info = {"id": 0}
        if isinstance(img, str):
            img_info["file_name"] = os.path.basename(img)
            img = cv2.imread(img)
        else:
            img_info["file_name"] = None

        height, width = img.shape[:2]
        img_info["height"] = height
        img_info["width"] = width
        meta = dict(img_info=img_info, raw_img=img, img=img)
        meta = self.pipeline(None, meta, self.cfg.data.val.input_size)
        meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1)).to(self.device)
        meta = naive_collate([meta])
        meta["img"] = stack_batch_img(meta["img"], divisible=32)
        with torch.no_grad():
            results = self.model.inference(meta)
        return meta, results

def load_precomputed_dets(dets_path, conf_thresh, classes):
    """Load MOT-format det.txt into a dict keyed by 1-based frame index.
    Returns {frame_id: np.array([[x1,y1,x2,y2,score,cls], ...])}
    """
    dets_by_frame = {}
    with open(dets_path) as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 7:
                continue
            frame_id = int(parts[0])
            x, y, w, h, score = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
            if score < conf_thresh:
                continue
            cls = 0  # MOT det.txt is pedestrian-only
            if str(cls) not in classes:
                continue
            x1, y1, x2, y2 = x, y, x + w, y + h
            dets_by_frame.setdefault(frame_id, []).append([x1, y1, x2, y2, score, cls])
    return {k: np.array(v) for k, v in dets_by_frame.items()}


def main():
    args = parse_args()
    local_rank = 0
    device = "cpu" #torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False

    if args.dets_path:
        precomputed_dets = load_precomputed_dets(args.dets_path, args.conf, args.classes)
        predictor = None
    else:
        load_config(cfg, args.config)
        logger = Logger(local_rank, use_tensorboard=False)
        logger.log('Press "Esc", "q" or "Q" to exit.')
        predictor = Predictor(cfg, args.model, logger, device=device)
        precomputed_dets = None
    tracker = on_predict_start(args, predictor, device=device)

    if args.save:
        filename = create_exp(args)
    if args.demo == "image":
        if os.path.isdir(args.path):
            files = get_image_list(args.path)
        else:
            files = [args.path]
        files.sort()
        out = None
        if args.save and files:
            first = cv2.imread(files[0])
            h, w = first.shape[:2]
            out = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'XVID'), 30, (w, h))
        _all_ids_seen = set()
        _prev_ids = set()
        _fps_times = []
        _mot_buffer = []  # buffered MOT results, written once after loop

        from utils.mot_eval import MotEvaluator
        gt_path = Path(args.path).parent / 'gt' / 'gt.txt'
        mot_evaluator = MotEvaluator(gt_path) if gt_path.exists() else None
        mot_txt_path = Path(args.project) / Path(args.name) / 'mot' / (Path(args.path).parent.name + '.txt')

        _t = getattr(tracker, 'tracker', tracker)
        _tracker_needs_image = (
            getattr(_t, 'EG_weight_high_score', 0) > 0 or
            getattr(_t, 'use_reid', False) or
            getattr(_t, 'ECC', False)
        )
        _need_image = args.show or args.save or _tracker_needs_image
        fps = 0.0

        for frame_idx, image_name in enumerate(files):
            if frame_idx % 100 == 0:
                fps_str = f'  {fps:.1f} fps' if _fps_times else ''
                print(f'\rFrame {frame_idx + 1}/{len(files)}{fps_str}', end='', flush=True)
            im = cv2.imread(image_name) if _need_image else None
            if precomputed_dets is not None:
                dets = precomputed_dets.get(frame_idx + 1, np.empty((0, 6)))
            else:
                meta, res = predictor.inference(image_name)
                all_box = []
                for label in res[0]:
                    for bbox in res[0][label]:
                        score = bbox[-1]
                        if score > args.conf and str(label) in args.classes:
                            x0, y0, x1, y1 = [int(i) for i in bbox[:4]]
                            all_box.append([x0, y0, x1, y1, score, label])
                dets = np.array(all_box)
            if dets.shape[0] == 0:
                continue
            
            show = Show(args, im) if im is not None else None
            if args.only_detect:
                if show: show.show_dets(dets)
            else:
                t0 = time.perf_counter()
                tracks = tracker.update(dets, im)  # --> (x, y, x, y, id, conf, cls, ind)
                elapsed = time.perf_counter() - t0

                _fps_times.append(elapsed)
                if len(_fps_times) > 30:
                    _fps_times.pop(0)
                fps = 1.0 / (sum(_fps_times) / len(_fps_times)) if _fps_times else 0.0

                curr_ids = set(tracks[:, 4].astype(int)) if len(tracks) > 0 else set()
                new_ids  = curr_ids - _all_ids_seen
                lost_ids = _prev_ids - curr_ids
                _all_ids_seen |= curr_ids
                _prev_ids = curr_ids

                if show:
                    show.show_tracks(tracks)
                hud = {
                    'frame':     frame_idx + 1,
                    'active':    len(curr_ids),
                    'dets':      len(dets),
                    'total_ids': len(_all_ids_seen),
                    'new_ids':   len(new_ids),
                    'lost_ids':  len(lost_ids),
                    'fps':       fps,
                }
                if mot_evaluator is not None:
                    eval_stats = mot_evaluator.update(frame_idx + 1, tracks)
                    hud.update(eval_stats)
                if show:
                    show.draw_mot_stats(hud)

            if args.show:
                cv2.imshow('tracking', im)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if args.save:
                out.write(im)

            if args.save_mot:
                _mot_buffer.append((tracks, frame_idx))

        if args.save_mot and _mot_buffer:
            for _tracks, _fidx in _mot_buffer:
                write_mot_results(mot_txt_path, _tracks, _fidx)
    elif args.demo == "video" or args.demo == "webcam":
        vid = cv2.VideoCapture(str(args.path))
        ret, im = vid.read()
        frame_idx = 0
        _all_ids_seen = set()
        _prev_ids = set()
        _fps_times = []
        from utils.mot_eval import MotEvaluator
        _seq_root = Path(args.path).parent
        gt_path = _seq_root / 'gt' / 'gt.txt'
        if not gt_path.exists():  # path was img1/%06d.jpg — go one level up
            gt_path = _seq_root.parent / 'gt' / 'gt.txt'
        mot_evaluator = MotEvaluator(gt_path) if gt_path.exists() else None
        if args.save:
            height, width, _ = im.shape
            out = cv2.VideoWriter(filename,cv2.VideoWriter_fourcc(*'XVID'),30,(width, height))
        while True:
            if ret:
                show = Show(args, im)
                if precomputed_dets is not None:
                    dets = precomputed_dets.get(frame_idx + 1, np.empty((0, 6)))
                else:
                    meta, res = predictor.inference(im)
                    all_box = []
                    for label in res[0]:
                        for bbox in res[0][label]:
                            score = bbox[-1]
                            if score > args.conf and str(label) in args.classes:
                                x0, y0, x1, y1 = [int(i) for i in bbox[:4]]
                                all_box.append([x0, y0, x1, y1, score, label])
                    dets = np.array(all_box)

                frame_idx += 1
                if dets.shape[0] == 0:
                    ret, im = vid.read()
                    continue
                if args.only_detect:
                    show.show_dets(dets)
                else:
                    t0 = time.perf_counter()
                    tracks = tracker.update(dets, im) # --> (x, y, x, y, id, conf, cls, ind)
                    elapsed = time.perf_counter() - t0
                    print(f"tracker.update: {elapsed * 1000:.2f} ms")

                    _fps_times.append(elapsed)
                    if len(_fps_times) > 30:
                        _fps_times.pop(0)
                    fps = 1.0 / (sum(_fps_times) / len(_fps_times)) if _fps_times else 0.0

                    curr_ids = set(tracks[:, 4].astype(int)) if len(tracks) > 0 else set()
                    new_ids  = curr_ids - _all_ids_seen
                    lost_ids = _prev_ids - curr_ids
                    _all_ids_seen |= curr_ids
                    _prev_ids = curr_ids

                    show.lw = 2
                    show.show_tracks(tracks)
                    hud = {
                        'frame':     frame_idx,
                        'active':    len(curr_ids),
                        'dets':      len(dets),
                        'total_ids': len(_all_ids_seen),
                        'new_ids':   len(new_ids),
                        'lost_ids':  len(lost_ids),
                        'fps':       fps,
                    }
                    if mot_evaluator is not None:
                        eval_stats = mot_evaluator.update(frame_idx, tracks)
                        hud.update(eval_stats)
                    show.draw_mot_stats(hud)

                if args.show:
                    im = cv2.resize(im, (1280, 960))
                    cv2.imshow('frame', im)

                if args.save:
                    out.write(im)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            ret, im = vid.read()
            if not ret:
                break
        vid.release()
        cv2.destroyAllWindows()

    if args.save:
        out.release()

if __name__ == '__main__':
    main()
