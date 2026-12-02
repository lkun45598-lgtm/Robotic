#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""使用YOLO26 OBB复用现有双目几何，识别并测量多支办公笔。"""

import argparse
import copy
import importlib
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


DEFAULT_CALIBRATION = Path(
    "/home/elephant/robotac_records/task10/stereo/calibration_active.yaml"
)
DEFAULT_MULTIVIEW_CONFIG = Path(
    "/home/elephant/robotac_ws/src/robotac_camera/config/pen_multiview.yaml"
)
DEFAULT_RECORD_DIR = Path("/home/elephant/robotac_records/task14/pen_yolo_scan")
RIGHT_ARM_DEVICE = "/dev/right_arm"
VIEW_NAMES = ("left", "center", "right")
HEAD_MOVE_SPEED = 5
FIXED_J11_ANGLE_DEG = -32.0
FIXED_VIEW_ANGLES_DEG = {"left": -19.0, "center": 0.0, "right": 18.0}
FIXED_ANGLE_TOLERANCE_DEG = 0.05
STREAM_START_ATTEMPTS = 3
STREAM_START_RETRY_WAIT_S = 8.0


class PenYoloError(RuntimeError):
    """YOLO模型、推理结果或运行环境不满足安全识别要求。"""


def _load_sibling_module(filename, module_name):
    source = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise PenYoloError("无法加载现有模块：{}".format(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_yolo_model(model_path, import_module_fn=importlib.import_module):
    """延迟导入Ultralytics并加载命令行指定的OBB模型。"""

    path = Path(model_path)
    if not path.is_file():
        raise PenYoloError("YOLO模型文件不存在：{}".format(path))
    try:
        ultralytics = import_module_fn("ultralytics")
    except ImportError as exc:
        raise PenYoloError(
            "缺少Ultralytics，无法运行YOLO OBB识别；请先在机器人Python环境中安装与模型兼容的ultralytics"
        ) from exc
    yolo_class = getattr(ultralytics, "YOLO", None)
    if yolo_class is None:
        raise PenYoloError("当前Ultralytics缺少YOLO接口，请检查安装版本")
    try:
        return yolo_class(str(path))
    except Exception as exc:
        raise PenYoloError("加载YOLO模型失败：{}".format(exc)) from exc


def _to_numpy(value):
    if value is None:
        return np.asarray([])
    current = value
    for method_name in ("detach", "cpu"):
        method = getattr(current, method_name, None)
        if callable(method):
            current = method()
    method = getattr(current, "numpy", None)
    if callable(method):
        current = method()
    return np.asarray(current)


def _class_name(names, class_id):
    if isinstance(names, Mapping):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        if 0 <= class_id < len(names):
            return str(names[class_id])
    return str(class_id)


def _normalise_axis_angle(angle_deg):
    angle = float(angle_deg)
    while angle >= 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    return angle


def build_yolo_candidates(
    boxes,
    confidences,
    class_ids,
    class_names,
    frame,
    target_class="pen",
    min_confidence=0.35,
    cv2_module=None,
):
    """把Ultralytics OBB四角点转换为pen_detect候选字典。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - 机器人运行环境错误
            raise PenYoloError("缺少OpenCV，无法转换YOLO旋转框") from exc
    try:
        points_array = _to_numpy(boxes).astype(np.float32).reshape(-1, 4, 2)
        confidence_array = _to_numpy(confidences).astype(float).reshape(-1)
        class_array = _to_numpy(class_ids).astype(float).reshape(-1)
        image = np.asarray(frame)
    except (TypeError, ValueError) as exc:
        raise PenYoloError("YOLO OBB输出格式无效：{}".format(exc)) from exc
    if not (
        len(points_array) == len(confidence_array) == len(class_array)
    ):
        raise PenYoloError("YOLO旋转框、置信度和类别数量不一致")
    if image.ndim != 3 or image.shape[2] != 3:
        raise PenYoloError("YOLO候选转换要求BGR三通道图像")

    lab_image = cv2_module.cvtColor(image, cv2_module.COLOR_BGR2LAB)
    candidates = []
    for points, confidence_value, class_value in zip(
        points_array, confidence_array, class_array
    ):
        confidence = float(confidence_value)
        class_id = int(round(float(class_value)))
        name = _class_name(class_names, class_id)
        if confidence < float(min_confidence) or name != str(target_class):
            continue
        if not np.isfinite(points).all():
            continue
        edges = np.roll(points, -1, axis=0) - points
        edge_lengths = np.linalg.norm(edges, axis=1)
        longest_index = int(np.argmax(edge_lengths))
        length_px = float(
            (edge_lengths[longest_index] + edge_lengths[(longest_index + 2) % 4])
            / 2.0
        )
        width_px = float(
            (
                edge_lengths[(longest_index + 1) % 4]
                + edge_lengths[(longest_index + 3) % 4]
            )
            / 2.0
        )
        if length_px <= 1e-6 or width_px <= 1e-6:
            continue
        center = np.mean(points, axis=0)
        axis = edges[longest_index] / edge_lengths[longest_index]
        if axis[0] < 0.0 or (abs(float(axis[0])) <= 1e-9 and axis[1] < 0.0):
            axis = -axis
        endpoints = np.asarray(
            [center - axis * length_px / 2.0, center + axis * length_px / 2.0],
            dtype=float,
        )
        angle_deg = _normalise_axis_angle(
            math.degrees(math.atan2(float(axis[1]), float(axis[0])))
        )
        polygon = np.rint(points).astype(np.int32)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2_module.fillConvexPoly(mask, polygon, 255)
        mean_lab = [float(value) for value in cv2_module.mean(lab_image, mask=mask)[:3]]
        x, y, width, height = cv2_module.boundingRect(points.astype(np.float32))
        candidates.append(
            {
                "center_px": [float(value) for value in center],
                "length_px": length_px,
                "width_px": width_px,
                "angle_deg": angle_deg,
                "endpoints_px": [
                    [float(value) for value in endpoint] for endpoint in endpoints
                ],
                "box_points": [
                    [float(value) for value in point] for point in points
                ],
                "bounding_box": [int(x), int(y), int(width), int(height)],
                "contour_area_px": float(abs(cv2_module.contourArea(points))),
                "mean_lab": mean_lab,
                "score": confidence,
                "confidence": confidence,
                "class_name": name,
            }
        )
    return candidates


def _rectify_detect_candidates(candidates,calibration,index,cv2):
    """Rectify observed feature coordinates without cropping the physical view."""
    import math
    k,d,r,p=[np.asarray(calibration[name]) for name in ['K'+str(index),'D'+str(index),'R'+str(index),'P'+str(index)]]
    def transform(points):
        return cv2.undistortPoints(np.asarray(points,np.float64).reshape(-1,1,2),k,d,R=r,P=p).reshape(-1,2)
    output=[]
    for source in candidates:
        candidate=copy.deepcopy(source)
        candidate['center_px']=transform([candidate['center_px']])[0].tolist()
        endpoints=transform(candidate['endpoints_px']);candidate['endpoints_px']=endpoints.tolist()
        box=transform(candidate['box_points']);candidate['box_points']=box.tolist()
        axis=endpoints[1]-endpoints[0]
        candidate['length_px']=float(np.linalg.norm(axis))
        candidate['angle_deg']=(math.degrees(math.atan2(axis[1],axis[0]))+90)%180-90
        candidate['bounding_box']=list(map(int,cv2.boundingRect(box.astype(np.float32))))
        candidate['width_px']=float(min(cv2.minAreaRect(box.astype(np.float32))[1]))
        output.append(candidate)
    return output

def _geometry_detect_candidates(frame,boxes,confidences,classes,names,pen_detect,cv2,min_confidence=.35,target_class='pen'):
    height,width=frame.shape[:2]
    output=[];rejections=[]
    for box,confidence,class_id in zip(boxes,confidences,classes):
        class_id=int(class_id)
        name=names.get(class_id,names.get(str(class_id),str(class_id))) if isinstance(names,dict) else names[class_id]
        if name!=target_class or float(confidence)<min_confidence:continue
        x1,y1,x2,y2=map(float,box)
        if x1<=3 or y1<=3 or x2>=width-3 or y2>=height-3:
            rejections.append({'box':list(map(float,box)),'reason':'incomplete_object_at_image_border'})
            continue
        pad=max(16,int(.30*max(x2-x1,y2-y1)))
        left,top=max(0,int(x1)-pad),max(0,int(y1)-pad)
        right,bottom=min(width,int(x2)+pad+1),min(height,int(y2)+pad+1)
        crop=frame[top:bottom,left:right]
        found=pen_detect.detect_pen_candidates(crop,cv2_module=cv2,min_length_px=30,max_width_px=45,
             min_aspect_ratio=3,min_box_area_px=120,max_box_area_ratio=.90,roi_top_ratio=0,roi_bottom_ratio=1)
        # Split the dark object from its softer desk shadow inside the semantic ROI.
        gray=cv2.GaussianBlur(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(3,3),0)
        threshold,_=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        dark=gray[gray<threshold]
        if dark.size>=30:
            strong_threshold,_=cv2.threshold(dark.reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            ink=(gray<=strong_threshold).astype(np.uint8)*255
            # Estimate the axis from the detected object, keeping the padded crop
            # available for its full contour and longitudinal extent.
            support=np.zeros_like(ink)
            support[max(0,int(y1-top)-2):min(crop.shape[0],int(y2-top)+3),
                    max(0,int(x1-left)-2):min(crop.shape[1],int(x2-left)+3)]=255
            points=cv2.findNonZero(cv2.bitwise_and(ink,support))
            if points is not None and len(points)>=30:
                strong=pen_detect._candidate_from_contour(cv2.convexHull(points),crop.shape,
                    cv2.cvtColor(crop,cv2.COLOR_BGR2LAB),cv2,30,45,3,120,.90)
                if strong is not None:
                    # The high-contrast ink body provides the axis; the detected
                    # complete-object box supplies its visible longitudinal extent.
                    center=np.asarray(strong["center_px"],dtype=float)
                    direction=np.diff(np.asarray(strong["endpoints_px"]),axis=0)[0]
                    direction/=np.linalg.norm(direction)
                    bounds=np.asarray([[x1-left,y1-top],[x2-left,y2-top]])
                    lo,hi=-np.inf,np.inf
                    for dim in (0,1):
                        if abs(direction[dim])>1e-6:
                            span=(bounds[:,dim]-center[dim])/direction[dim]
                            lo,hi=max(lo,float(span.min())),min(hi,float(span.max()))
                    if hi>lo:
                        strong["observed_ink_endpoints_px"]=strong["endpoints_px"]
                        strong["endpoints_px"]=[(center+lo*direction).tolist(),(center+hi*direction).tolist()]
                        strong["center_px"]=(center+(lo+hi)*.5*direction).tolist()
                        strong["length_px"]=hi-lo
                    strong["geometry_source"]="contrast_axis_semantic_extent"
                    found.append(strong)
        ranked=[]
        for candidate in found:
            candidate=copy.deepcopy(candidate)
            for key in ['center_px']:
                candidate[key]=[candidate[key][0]+left,candidate[key][1]+top]
            for key in ['endpoints_px','box_points']:
                candidate[key]=[[p[0]+left,p[1]+top] for p in candidate[key]]
            bx,by,bw,bh=candidate['bounding_box'];bx+=left;by+=top
            candidate['bounding_box']=[bx,by,bw,bh]
            intersection=max(0,min(bx+bw,x2)-max(bx,x1))*max(0,min(by+bh,y2)-max(by,y1))
            union=bw*bh+(x2-x1)*(y2-y1)-intersection
            iou=intersection/max(union,1e-6)
            if iou>=.45:
                candidate.update({'score':float(confidence),'confidence':float(confidence),'class_name':name,
                    'semantic_box_xyxy':list(map(float,box)),'geometry_source':candidate.get('geometry_source','image_contour'),'semantic_contour_iou':iou})
                ranked.append((iou,candidate))
        ranked.sort(key=lambda p:p[0],reverse=True)
        ambiguous=False
        if len(ranked)>1 and ranked[0][0]-ranked[1][0]<.1:
            first,second=ranked[0][1],ranked[1][1]
            direction=np.diff(np.asarray(first['endpoints_px']),axis=0)[0]
            direction/=np.linalg.norm(direction)
            delta=np.asarray(second['center_px'])-first['center_px']
            angle_delta=abs((first['angle_deg']-second['angle_deg']+90)%180-90)
            perpendicular=abs(float(direction[0]*delta[1]-direction[1]*delta[0]))
            parallel=abs(float(direction@delta))
            same_axis=(angle_delta<=5 and
                       perpendicular<=max(2.,.5*(first['width_px']+second['width_px'])) and
                       parallel<=.25*min(first['length_px'],second['length_px']))
            ambiguous=not same_axis
        if not ranked or ambiguous:
            rejections.append({'box':list(map(float,box)),'reason':'missing_or_ambiguous_pen_axis'})
            continue
        output.append(ranked[0][1])
    return output,rejections

def _install_jetson_nms():
    import torch
    import torchvision
    torch.set_num_threads(2)
    original = torchvision.ops.nms
    if getattr(original, '_robotac_cpu_nms', False):
        return
    def cpu_nms(boxes, scores, threshold):
        return original(boxes.detach().float().cpu(), scores.detach().float().cpu(), threshold).to(boxes.device)
    cpu_nms._robotac_cpu_nms = True
    torchvision.ops.nms = cpu_nms

class YoloObbDetector:
    """很薄的Ultralytics适配层，保持模型加载与单元测试解耦。"""

    def __init__(self, model_path, model=None):
        self.model_path = Path(model_path)
        if model is None:
            _install_jetson_nms()
        self.model = model if model is not None else load_yolo_model(self.model_path)
        task = getattr(self.model, "task", None)
        self.uses_raw_images = str(task).lower() == "detect"
        self.last_rejections = []
        if task is not None and str(task).lower() not in ("obb", "detect"):
            raise PenYoloError(
                "模型任务必须是OBB或detect，当前模型任务为{}".format(task)
            )

    def detect(
        self,
        frame,
        confidence=0.35,
        iou=0.45,
        imgsz=640,
        device="0",
        target_class="pen",
        cv2_module=None,
    ):
        options = {
            "source": frame,
            "conf": float(confidence),
            "iou": float(iou),
            "imgsz": int(imgsz),
            "device": str(device),
            "verbose": False,
        }
        try:
            results = self.model.predict(**options)
        except Exception as exc:
            raise PenYoloError("YOLO OBB推理失败：{}".format(exc)) from exc
        if not results:
            return []
        result = results[0]
        if self.uses_raw_images:
            if cv2_module is None:
                import cv2 as cv2_module
            if not hasattr(self, "_contour_module"):
                self._contour_module = _load_sibling_module("pen_detect.py", "robotac_pen_contour_for_detect")
            boxes = result.boxes
            self.last_semantic_boxes = [
                {"box": box.tolist(), "confidence": float(conf)}
                for box, conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())]
            candidates, self.last_rejections = _geometry_detect_candidates(
                frame, boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy(), result.names, self._contour_module,
                cv2_module, min_confidence=confidence, target_class=target_class)
            return candidates
        obb = getattr(result, "obb", None)
        if obb is None or getattr(obb, "xyxyxyxy", None) is None:
            raise PenYoloError("模型没有返回OBB旋转框，请确认传入的是*-obb.pt模型")
        names = getattr(result, "names", getattr(self.model, "names", {}))
        return build_yolo_candidates(
            obb.xyxyxyxy,
            getattr(obb, "conf", []),
            getattr(obb, "cls", []),
            names,
            frame,
            target_class=target_class,
            min_confidence=confidence,
            cv2_module=cv2_module,
        )

    def warmup(self, calibration, confidence=0.35, iou=0.45, imgsz=640,
               device="0", cv2_module=None):
        """在移动头部和视角计时前完成模型首次初始化；丢弃预热结果。"""
        frame = np.zeros((int(calibration["image_height"]),
                          int(calibration["image_width"]), 3), dtype=np.uint8)
        self.detect(frame, confidence=confidence, iou=iou, imgsz=imgsz,
                    device=device, cv2_module=cv2_module)


def analyse_yolo_candidates(
    left_candidates,
    right_candidates,
    calibration,
    cv2_module=None,
    matcher_kwargs=None,
    min_depth_m=0.25,
    max_depth_m=1.20,
    min_pen_length_m=0.08,
    max_pen_length_m=0.22,
    pen_detect_module=None,
):
    """复用pen_detect的匹配、左右分配、三角测量和长度检查。"""

    module = pen_detect_module or _load_sibling_module(
        "pen_detect.py", "robotac_camera_pen_detect_yolo"
    )
    return module.analyse_candidate_pair(
        left_candidates,
        right_candidates,
        calibration,
        cv2_module=cv2_module,
        matcher_kwargs=matcher_kwargs,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        min_pen_length_m=min_pen_length_m,
        max_pen_length_m=max_pen_length_m,
    )


def observe_gripper_tips(left_frame, right_frame, calibration, left_seeds, right_seeds, cv2_module=None):
    """Track the two dark finger ends near calibrated image seeds and triangulate."""
    if cv2_module is None:
        import cv2 as cv2_module
    cv2 = cv2_module
    observed = []
    for frame, seeds in ((left_frame, left_seeds), (right_frame, right_seeds)):
        pixels = []
        for sx,sy in seeds:
            x0,x1=max(0,int(sx)-18),min(frame.shape[1],int(sx)+19)
            y0,y1=max(0,int(sy)-28),min(frame.shape[0],int(sy)+21)
            gray=cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
            _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
            count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
            choices=[]
            for label in np.unique(labels[0]):
                if label==0 or stats[label,cv2.CC_STAT_AREA]<25:
                    continue
                yy,xx=np.nonzero(labels==label)
                bottom=int(yy.max())
                if bottom>=gray.shape[0]-2:
                    continue
                tip=[float(np.median(xx[yy>=bottom-1]))+x0,float(bottom)+y0]
                choices.append((np.linalg.norm(np.asarray(tip)-[sx,sy]),tip))
            if not choices:
                raise ValueError("Finger end is not visible inside its current image window")
            pixels.append(min(choices,key=lambda item:item[0])[1])
        observed.append(np.asarray(pixels,dtype=float))
    rectified=[]
    for pixels,index in zip(observed,(1,2)):
        rectified.append(cv2.undistortPoints(pixels.reshape(-1,1,2),
            np.asarray(calibration["K"+str(index)]),np.asarray(calibration["D"+str(index)]),
            R=np.asarray(calibration["R"+str(index)]),P=np.asarray(calibration["P"+str(index)])).reshape(-1,2))
    epipolar=rectified[0][:,1]-rectified[1][:,1]
    if np.max(np.abs(epipolar))>4:
        raise ValueError("Finger stereo observations do not agree on the epipolar lines")
    geometry=_load_sibling_module("pen_detect.py","robotac_finger_stereo_geometry")
    points=geometry.rectified_to_left_camera_points(
        geometry.triangulate_points_3d(rectified[0],rectified[1],calibration,cv2),calibration)
    opening=float(np.linalg.norm(points[1]-points[0]))
    if not .025<opening<.11:
        raise ValueError("Observed finger separation is incompatible with the current wide opening")
    return {"left_pixels":observed[0].tolist(),"right_pixels":observed[1].tolist(),
            "epipolar_errors_px":epipolar.tolist(),"tips_camera_m":points.tolist(),
            "tip_midpoint_camera_m":points.mean(axis=0).tolist(),"opening_m":opening}


def coarse_semantic_stereo_centers(left_boxes, right_boxes, calibration, cv2_module):
    """Coarse docking depth from semantic-box centers; never a grasp-axis measurement."""
    stereo = _load_sibling_module("stereo_calibrate.py", "robotac_bbox_depth_stereo")
    geometry = _load_sibling_module("pen_detect.py", "robotac_bbox_depth_geometry")
    width=int(calibration["image_width"]);height=int(calibration["image_height"])
    def eligible(items):
        return [p for p in items if p["confidence"]>=.35
                and p["box"][0]>3 and p["box"][1]>3
                and p["box"][2]<width-3 and p["box"][3]<height-3]
    left=eligible(left_boxes);right=eligible(right_boxes)
    if not left or not right:return []
    def rectify(items,index):
        points=np.array([[(p["box"][0]+p["box"][2])/2,(p["box"][1]+p["box"][3])/2] for p in items],dtype=float)
        k,d,r,p=[np.asarray(calibration[n+str(index)]) for n in ["K","D","R","P"]]
        return cv2_module.undistortPoints(points.reshape(-1,1,2),k,d,R=r,P=p).reshape(-1,2)
    lp=rectify(left,1);rp=rectify(right,2);pairs=[]
    for i,l in enumerate(left):
        for j,r in enumerate(right):
            epi=abs(float(lp[i,1]-rp[j,1]));disparity=float(lp[i,0]-rp[j,0])
            if epi>6 or disparity<=8:continue
            dl=math.hypot(l["box"][2]-l["box"][0],l["box"][3]-l["box"][1])
            dr=math.hypot(r["box"][2]-r["box"][0],r["box"][3]-r["box"][1])
            cost=epi+3*abs(math.log(max(dl,1)/max(dr,1)))
            pairs.append((cost,i,j,epi))
    used_left=set();used_right=set();out=[]
    for cost,i,j,epi in sorted(pairs):
        if i in used_left or j in used_right:continue
        alternatives=[c for c,ii,jj,_ in pairs if ii==i and jj!=j]
        if alternatives and min(alternatives)-cost<1.:continue
        xyz=geometry.rectified_to_left_camera_points(
            geometry.triangulate_points_3d(lp[i:i+1],rp[j:j+1],calibration,cv2_module),calibration)[0]
        if not np.isfinite(xyz).all() or not .25<xyz[2]<1.8:continue
        out.append({"id":len(out)+1,"center_camera_m":xyz.tolist(),"confidence":min(left[i]["confidence"],right[j]["confidence"]),
                    "epipolar_error_px":epi,"coarse_only":True,"geometry_source":"semantic_box_center_stereo"})
        used_left.add(i);used_right.add(j)
    return out


def _analyse_frames(
    left,
    right,
    calibration,
    detector,
    confidence,
    iou,
    imgsz,
    device,
    min_depth_m,
    max_depth_m,
    min_pen_length_m,
    max_pen_length_m,
    cv2_module,
    pen_detect_module,
):
    detector_options = {
        "confidence": confidence,
        "iou": iou,
        "imgsz": imgsz,
        "device": device,
        "cv2_module": cv2_module,
    }
    left_candidates = detector.detect(left, **detector_options)
    left_semantic = list(getattr(detector, "last_semantic_boxes", []))
    right_candidates = detector.detect(right, **detector_options)
    right_semantic = list(getattr(detector, "last_semantic_boxes", []))
    if getattr(detector, "uses_raw_images", False):
        left_candidates = _rectify_detect_candidates(left_candidates, calibration, 1, cv2_module)
        right_candidates = _rectify_detect_candidates(right_candidates, calibration, 2, cv2_module)
    analysis = analyse_yolo_candidates(
        left_candidates,
        right_candidates,
        calibration,
        cv2_module=cv2_module,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        min_pen_length_m=min_pen_length_m,
        max_pen_length_m=max_pen_length_m,
        pen_detect_module=pen_detect_module,
    )
    analysis["semantic_boxes_left"] = left_semantic
    analysis["semantic_boxes_right"] = right_semantic
    analysis["coarse_stereo_centers"] = coarse_semantic_stereo_centers(left_semantic,right_semantic,calibration,cv2_module)
    return analysis


def _collect_stable_view(
    view_name,
    stream,
    calibration,
    detector,
    stereo_module,
    pen_detect_module,
    cv2_module,
    confidence=0.35,
    iou=0.45,
    imgsz=640,
    device="0",
    stable_frames=3,
    view_timeout=30.0,
    fps=8.0,
    min_depth_m=0.25,
    max_depth_m=1.20,
    min_pen_length_m=0.08,
    max_pen_length_m=0.22,
    sleep_fn=time.sleep,
    print_fn=print,
    required_pen_count=None,
    allow_stable_empty=False,
    diagnostic_dir=None,
):
    tracker = pen_detect_module.StablePenTracker(
        required_frames=stable_frames, max_center_shift_m=0.04
    )
    deadline = time.monotonic() + float(view_timeout)
    frame_interval = 1.0 / max(1.0, float(fps))
    last_analysis = None
    empty_streak = 0
    frame_trace = []
    max_streak = 0
    scan_started = time.monotonic()
    last_report = scan_started
    while time.monotonic() < deadline:
        started = time.monotonic()
        left_raw, right_raw = stream.read_pair()
        left, right = stereo_module.rectify_pair(
            left_raw, right_raw, calibration, cv2_module
        )
        inference_started = time.monotonic()
        analysis = _analyse_frames(
            left_raw if getattr(detector, "uses_raw_images", False) else left,
            right_raw if getattr(detector, "uses_raw_images", False) else right,
            calibration,
            detector,
            confidence,
            iou,
            imgsz,
            device,
            min_depth_m,
            max_depth_m,
            min_pen_length_m,
            max_pen_length_m,
            cv2_module,
            pen_detect_module,
        )
        raw_pens = list(analysis["pens"])
        if raw_pens:
            empty_streak = 0
        else:
            empty_streak += 1
        stable_pens = tracker.update(raw_pens)
        inference_seconds = time.monotonic() - inference_started
        max_streak = max(max_streak, tracker.current_streak)
        analysis["raw_pen_count"] = len(raw_pens)
        analysis["stability_frames"] = tracker.current_streak
        analysis["pens"] = stable_pens
        last_analysis = analysis
        preview_started = time.monotonic()
        if os.environ.get("DISPLAY"):
            preview = pen_detect_module.build_detection_preview(
                left, right, analysis, cv2_module
            )
            cv2_module.imshow(
                "ROBOTAC YOLO pen scan - {}".format(view_name), preview
            )
            if int(cv2_module.waitKey(1)) & 0xFF in (ord("q"), ord("Q")):
                raise KeyboardInterrupt()
        terminal_key = stereo_module.poll_terminal_key()
        if terminal_key in (ord("q"), ord("Q")):
            raise KeyboardInterrupt()
        now = time.monotonic()
        frame_trace.append({
            "frame": len(frame_trace) + 1,
            "elapsed_s": now - scan_started,
            "frame_s": now - started,
            "inference_s": inference_seconds,
            "preview_and_input_s": now - preview_started,
            "left_candidates": analysis.get("left_candidate_count", 0),
            "right_candidates": analysis.get("right_candidate_count", 0),
            "matched_pairs": analysis.get("matched_pair_count", 0),
            "raw_pen_count": len(raw_pens),
            "streak": tracker.current_streak,
            "centers_camera_m": [item["center_camera_m"] for item in raw_pens],
            "rejected_matches": analysis.get("rejected_matches", []),
        })
        if len(frame_trace) == 1 or now - last_report >= 2.0:
            print_fn("[INFO] {}视角第{}帧：左右候选={}/{}，三维={}，连续稳定={}/{}，本帧={:.2f}s".format(
                view_name, len(frame_trace), analysis.get("left_candidate_count", 0),
                analysis.get("right_candidate_count", 0), len(raw_pens),
                tracker.current_streak, int(stable_frames), now - started))
            last_report = now
        if stable_pens and (
            required_pen_count is None or len(stable_pens) == int(required_pen_count)
        ):
            analysis["stable_state"] = "detected"
            print_fn(
                "[PASS] {}视角稳定识别到{}支笔（{}帧）".format(
                    view_name, len(stable_pens), tracker.current_streak
                )
            )
            return analysis
        if allow_stable_empty and empty_streak >= int(stable_frames):
            analysis["pens"] = []
            analysis["stability_frames"] = empty_streak
            analysis["stable_state"] = "empty"
            return analysis
        remaining = frame_interval - (time.monotonic() - started)
        if remaining > 0.0:
            sleep_fn(remaining)
    raw_count = 0 if last_analysis is None else last_analysis.get("raw_pen_count", 0)
    if diagnostic_dir is not None:
        try:
            directory = Path(diagnostic_dir)
            directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
            destination = directory / "{}_{}.json".format(view_name, stamp)
            destination.write_text(json.dumps({
                "view": view_name, "timeout_s": float(view_timeout),
                "required_frames": int(stable_frames), "max_center_shift_m": 0.04,
                "frames": frame_trace, "max_streak": max_streak,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            print_fn("[INFO] 扫描超时逐帧诊断：{}".format(destination))
        except (OSError, TypeError, ValueError) as exc:
            print_fn("[WARN] 扫描诊断保存失败：{}".format(exc))
    raise PenYoloError(
        "{}视角在{:.1f}秒内未获得稳定三维结果，最后三维候选={}，处理帧数={}，最长连续稳定={}/{}"
        .format(view_name, float(view_timeout), raw_count, len(frame_trace), max_streak, int(stable_frames))
    )


def _save_scan_result(record_dir, payload):
    directory = Path(record_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    destination = directory / "pen_yolo_scan_{}.json".format(stamp)
    temporary = destination.with_name(".{}.{}.tmp".format(destination.name, os.getpid()))
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return destination


def _finite_snapshot_vector(value, label):
    try:
        vector = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise PenYoloError("{}必须是三维有限坐标".format(label)) from exc
    if len(vector) != 3 or not all(math.isfinite(item) for item in vector):
        raise PenYoloError("{}必须是三维有限坐标".format(label))
    return vector


def build_snapshot_payload(
    analysis, model_path, calibration_path, captured_utc=None
):
    """Build a JSON-safe, center-view result for one stable pen."""

    pens = list(analysis.get("pens", [])) if isinstance(analysis, Mapping) else []
    if len(pens) != 1:
        raise PenYoloError("中心视角snapshot必须稳定识别到恰好一支笔")
    try:
        stable_frames = int(analysis.get("stability_frames", 0))
    except (TypeError, ValueError) as exc:
        raise PenYoloError("snapshot稳定帧数无效") from exc
    if stable_frames <= 0:
        raise PenYoloError("snapshot稳定帧数必须为正数")
    source = pens[0]
    if not isinstance(source, Mapping):
        raise PenYoloError("snapshot办公笔结果格式无效")
    center = _finite_snapshot_vector(source.get("center_camera_m"), "三维中心")
    grasp = _finite_snapshot_vector(
        source.get("grasp_center_camera_m", source.get("center_camera_m")),
        "三维抓取中心",
    )
    axis = _finite_snapshot_vector(
        source.get("axis_camera_unit", [1.0, 0.0, 0.0]), "三维长轴"
    )
    try:
        confidence = float(source.get("confidence"))
        length_m = float(source.get("length_m"))
    except (TypeError, ValueError) as exc:
        raise PenYoloError("snapshot置信度或长度无效") from exc
    if not all(math.isfinite(value) for value in (confidence, length_m)):
        raise PenYoloError("snapshot置信度或长度必须是有限数值")
    captured = captured_utc or datetime.now(timezone.utc).isoformat()
    return {
        "version": 1,
        "view": "center",
        "coordinate_frame": "screen_left_center_optical",
        "captured_utc": str(captured),
        "model": str(model_path),
        "calibration": str(calibration_path),
        "pen_count": 1,
        "stable_frames": stable_frames,
        "pens": [
            {
                "id": int(source.get("id", 1)),
                "confidence": confidence,
                "center_camera_m": center,
                "center_common_m": list(center),
                "grasp_center_camera_m": grasp,
                "grasp_center_common_m": list(grasp),
                "axis_camera_unit": axis,
                "axis_common_unit": list(axis),
                "length_m": length_m,
                "source_views": ["center"],
            }
        ],
    }


def save_snapshot_result(record_dir, payload, stamp=None):
    directory = Path(record_dir)
    directory.mkdir(parents=True, exist_ok=True)
    current_stamp = stamp or datetime.now().strftime("%Y%m%dT%H%M%S%f")
    destination = directory / "pen_yolo_snapshot_{}.json".format(current_stamp)
    temporary = destination.with_name(".{}.{}.tmp".format(destination.name, os.getpid()))
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return destination


def _validate_fixed_scan_pose(config):
    """在创建机械臂前确认本次授权只涵盖已经标定的固定姿态。"""

    try:
        actual_j11 = float(config["j11_angle_deg"])
        actual_views = {
            name: float(config["views"][name]["j12_angle_deg"])
            for name in VIEW_NAMES
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise PenYoloError("固定识别姿态配置无效：{}".format(exc)) from exc
    if not math.isfinite(actual_j11) or any(
        not math.isfinite(value) for value in actual_views.values()
    ):
        raise PenYoloError("固定识别姿态必须是有限数值")
    violations = []
    if abs(actual_j11 - FIXED_J11_ANGLE_DEG) > FIXED_ANGLE_TOLERANCE_DEG:
        violations.append("J11={}°".format(actual_j11))
    for name in VIEW_NAMES:
        expected = FIXED_VIEW_ANGLES_DEG[name]
        if abs(actual_views[name] - expected) > FIXED_ANGLE_TOLERANCE_DEG:
            violations.append("{}={}°".format(name, actual_views[name]))
    if violations:
        raise PenYoloError(
            "固定识别姿态必须为J11=-32°、J12=-19°/0°/+18°；当前{}"
            .format("，".join(violations))
        )


def _start_stream_with_retry(
    stream_factory,
    sleep_fn=time.sleep,
    print_fn=print,
    attempts=STREAM_START_ATTEMPTS,
    retry_wait_s=STREAM_START_RETRY_WAIT_S,
):
    """启动双目流；Argus残留会话导致的瞬时失败自动重试。"""

    try:
        attempts = int(attempts)
        retry_wait_s = float(retry_wait_s)
    except (TypeError, ValueError) as exc:
        raise PenYoloError("双目流重试参数无效") from exc
    if attempts <= 0 or not math.isfinite(retry_wait_s) or retry_wait_s < 0.0:
        raise PenYoloError("双目流重试参数无效")

    last_exc = None
    for attempt in range(1, attempts + 1):
        stream = None
        try:
            stream = stream_factory()
            stream.start()
            if attempt > 1:
                print_fn("[INFO] 双目流第{}次启动成功".format(attempt))
            return stream
        except Exception as exc:
            last_exc = exc
            if stream is not None:
                try:
                    stream.close()
                except Exception as cleanup_exc:
                    print_fn("[WARN] 双目流失败后的清理异常：{}".format(cleanup_exc))
            if attempt >= attempts:
                break
            print_fn(
                "[WARN] 双目流启动失败（第{}/{}次）：{}；等待{:.0f}秒后重试".format(
                    attempt, attempts, exc, retry_wait_s
                )
            )
            sleep_fn(retry_wait_s)
    raise PenYoloError(
        "双目流连续{}次启动失败；请确认无其它gst/相机程序后重启nvargus-daemon。最近一次错误：{}"
        .format(attempts, last_exc)
    ) from last_exc


def _validate_inference_arguments(args):
    """在模型、相机或机械臂初始化前拒绝无意义的运行参数。"""

    try:
        confidence = float(args.confidence)
        iou = float(args.iou)
        imgsz = int(args.imgsz)
        fps = float(args.fps)
        stable_frames = int(args.stable_frames)
        min_depth = float(args.min_depth_m)
        max_depth = float(args.max_depth_m)
        min_length = float(args.min_pen_length_m)
        max_length = float(args.max_pen_length_m)
        view_timeout = float(getattr(args, "view_timeout", 1.0))
    except (AttributeError, TypeError, ValueError) as exc:
        raise PenYoloError("YOLO运行参数格式无效：{}".format(exc)) from exc
    float_values = (
        confidence,
        iou,
        fps,
        min_depth,
        max_depth,
        min_length,
        max_length,
        view_timeout,
    )
    if not all(math.isfinite(value) for value in float_values):
        raise PenYoloError("YOLO运行参数必须是有限数值")
    if not 0.0 <= confidence <= 1.0:
        raise PenYoloError("--confidence必须在0到1之间")
    if not 0.0 <= iou <= 1.0:
        raise PenYoloError("--iou必须在0到1之间")
    if imgsz <= 0 or fps <= 0.0 or stable_frames <= 0 or view_timeout <= 0.0:
        raise PenYoloError("--imgsz、--fps、--stable-frames和--view-timeout必须为正数")
    if min_depth <= 0.0 or max_depth <= min_depth:
        raise PenYoloError("三维深度范围必须满足0 < min < max")
    if min_length <= 0.0 or max_length <= min_length:
        raise PenYoloError("办公笔三维长度范围必须满足0 < min < max")


def run_multiview_scan(
    config,
    calibration,
    detector,
    arm_factory=None,
    power_ensurer=None,
    stream_factory=None,
    move_head_fn=None,
    collect_view_fn=None,
    sleep_fn=time.sleep,
    print_fn=print,
    save_result=True,
    record_dir=DEFAULT_RECORD_DIR,
    collect_options=None,
    multiview_module=None,
):
    """只控制J11/J12完成三姿态检测，并转换、合并到中心坐标系。"""

    multiview = multiview_module or _load_sibling_module(
        "pen_multiview.py", "robotac_camera_pen_multiview_yolo"
    )
    multiview.validate_ready_config(config)
    _validate_fixed_scan_pose(config)
    if arm_factory is None:
        try:
            from pymycobot import Mercury
        except ImportError as exc:  # pragma: no cover - 机器人运行环境错误
            raise PenYoloError("缺少pymycobot，无法只控制J11/J12执行扫描") from exc
        arm_factory = Mercury
    if power_ensurer is None:
        power_ensurer = multiview.ensure_right_arm_powered
    if move_head_fn is None:
        move_head_fn = multiview.move_visual_head
    if stream_factory is None:
        stereo = _load_sibling_module(
            "stereo_calibrate.py", "robotac_camera_stereo_scan_yolo"
        )
        stream_factory = lambda: stereo.PersistentArgusPair(
            width=int(calibration["image_width"]),
            height=int(calibration["image_height"]),
        )
    if collect_view_fn is None:
        raise PenYoloError("缺少三姿态稳定采集函数")

    j11_angle = float(config["j11_angle_deg"])
    center_angle = float(config["views"]["center"]["j12_angle_deg"])
    arm = arm_factory(RIGHT_ARM_DEVICE)
    power_ensurer(arm)
    stream = _start_stream_with_retry(
        stream_factory,
        sleep_fn=sleep_fn,
        print_fn=print_fn,
    )
    transformed = []
    view_summary = {}
    options = {} if collect_options is None else dict(collect_options)
    options["allow_stable_empty"] = True
    print_fn("本程序只控制J11/J12，不控制六轴机械臂、夹爪或底盘。")
    try:
        for view_name in VIEW_NAMES:
            view = config["views"][view_name]
            feedback = move_head_fn(
                arm,
                j11_angle_deg=j11_angle,
                j12_angle_deg=float(view["j12_angle_deg"]),
                speed=HEAD_MOVE_SPEED,
                sleep_fn=sleep_fn,
            )
            sleep_fn(1.0)
            analysis = collect_view_fn(
                view_name=view_name,
                stream=stream,
                calibration=calibration,
                detector=detector,
                **options
            )
            pens = list(analysis.get("pens", []))
            for pen in pens:
                transformed.append(
                    multiview.transform_pen_detection(
                        pen, view["transform_to_center"], view_name
                    )
                )
            view_summary[view_name] = {
                "stable_state": str(analysis["stable_state"]),
                "stability_frames": int(analysis["stability_frames"]),
                "actual_j12_angle_deg": float(
                    feedback.get("actual_j12_angle_deg", view["j12_angle_deg"])
                ),
                "pen_count": len(pens),
            }
    finally:
        try:
            move_head_fn(
                arm,
                j11_angle_deg=j11_angle,
                j12_angle_deg=center_angle,
                speed=HEAD_MOVE_SPEED,
                sleep_fn=sleep_fn,
            )
            print_fn("[INFO] J12已返回0度中心姿态")
        except Exception as exc:
            print_fn("[WARN] 扫描结束后J12自动回零失败：{}".format(exc))
        try:
            stream.close()
        except Exception as exc:
            print_fn("[WARN] 关闭双目取流失败：{}".format(exc))

    merge = dict(config.get("merge", {}))
    pens = multiview.merge_common_detections(
        transformed,
        max_center_distance_m=float(merge.get("max_center_distance_m", 0.03)),
        max_axis_angle_deg=float(merge.get("max_axis_angle_deg", 15.0)),
        max_length_difference_m=float(merge.get("max_length_difference_m", 0.03)),
    )
    for index, pen in enumerate(pens, 1):
        pen["id"] = index
    result = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="milliseconds"),
        "coordinate_frame": str(config["common_frame"]),
        "pen_count": len(pens),
        "pens": pens,
        "views": view_summary,
    }
    if save_result:
        result_path = _save_scan_result(record_dir, result)
        result["result_file"] = str(result_path)
        print_fn("扫描结果：{}".format(result_path))
    return result


def run_preview(args):
    """只识别当前J12姿态并显示左右OBB和三维坐标。"""

    _validate_inference_arguments(args)
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - 机器人运行环境错误
        raise PenYoloError("缺少OpenCV，无法显示YOLO双目预览") from exc
    stereo = _load_sibling_module(
        "stereo_calibrate.py", "robotac_camera_stereo_preview_yolo"
    )
    pen_detect = _load_sibling_module(
        "pen_detect.py", "robotac_camera_pen_detect_preview_yolo"
    )
    calibration = stereo.load_calibration(Path(args.calibration))
    detector = YoloObbDetector(args.model)
    stream = stereo.PersistentArgusPair(
        width=int(calibration["image_width"]),
        height=int(calibration["image_height"]),
    )
    tracker = pen_detect.StablePenTracker(
        required_frames=args.stable_frames, max_center_shift_m=0.04
    )
    frame_interval = 1.0 / max(1.0, float(args.fps))
    print("===== ROBOTAC YOLO OBB双目办公笔预览 =====")
    print("本命令不控制机械臂、夹爪、底盘或J11/J12；按q退出。")
    try:
        stream.start()
        while True:
            started = time.monotonic()
            left_raw, right_raw = stream.read_pair()
            left, right = stereo.rectify_pair(
                left_raw, right_raw, calibration, cv2
            )
            analysis = _analyse_frames(
                left_raw if getattr(detector, "uses_raw_images", False) else left,
                right_raw if getattr(detector, "uses_raw_images", False) else right,
                calibration,
                detector,
                args.confidence,
                args.iou,
                args.imgsz,
                args.device,
                args.min_depth_m,
                args.max_depth_m,
                args.min_pen_length_m,
                args.max_pen_length_m,
                cv2,
                pen_detect,
            )
            raw_pens = list(analysis["pens"])
            analysis["pens"] = tracker.update(raw_pens)
            analysis["raw_pen_count"] = len(raw_pens)
            analysis["stability_frames"] = tracker.current_streak
            preview = pen_detect.build_detection_preview(
                left, right, analysis, cv2
            )
            try:
                cv2.imshow("ROBOTAC YOLO stereo pen detection", preview)
                window_key = int(cv2.waitKey(1)) & 0xFF
            except Exception as exc:
                raise PenYoloError(
                    "无法显示预览，请使用DISPLAY=:0运行：{}".format(exc)
                ) from exc
            terminal_key = stereo.poll_terminal_key()
            key = terminal_key if terminal_key >= 0 else window_key
            if key in (ord("q"), ord("Q")):
                break
            remaining = frame_interval - (time.monotonic() - started)
            if remaining > 0.0:
                time.sleep(remaining)
    finally:
        try:
            stream.close()
        finally:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    return 0


def run_snapshot(args):
    """Save one stable center-view detection without moving robot hardware."""

    _validate_inference_arguments(args)
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - robot runtime error
        raise PenYoloError("缺少OpenCV，无法运行中心视角snapshot") from exc
    stereo = _load_sibling_module(
        "stereo_calibrate.py", "robotac_camera_stereo_snapshot_yolo"
    )
    pen_detect = _load_sibling_module(
        "pen_detect.py", "robotac_camera_pen_detect_snapshot_yolo"
    )
    calibration = stereo.load_calibration(Path(args.calibration))
    detector = YoloObbDetector(args.model)
    stream = stereo.PersistentArgusPair(
        width=int(calibration["image_width"]),
        height=int(calibration["image_height"]),
    )
    print("===== ROBOTAC YOLO中心视角单笔快照 =====")
    print("本命令不控制J11/J12、六轴机械臂、夹爪或底盘。")
    try:
        stream.start()
        analysis = _collect_stable_view(
            "center",
            stream,
            calibration,
            detector,
            stereo,
            pen_detect,
            cv2,
            confidence=args.confidence,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            stable_frames=args.stable_frames,
            view_timeout=args.view_timeout,
            fps=args.fps,
            min_depth_m=args.min_depth_m,
            max_depth_m=args.max_depth_m,
            min_pen_length_m=args.min_pen_length_m,
            max_pen_length_m=args.max_pen_length_m,
            required_pen_count=1,
        )
        payload = build_snapshot_payload(
            analysis, args.model, args.calibration
        )
        destination = save_snapshot_result(args.record_dir, payload)
        print("单笔快照：{}".format(destination))
        return 0
    finally:
        try:
            stream.close()
        finally:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def run_scan_result(args, arm_factory=None):
    """执行三姿态扫描并保留结构化结果，供连续任务直接绑定。"""

    if not bool(getattr(args, "execute", False)):
        raise PenYoloError("三姿态扫描必须显式添加--execute")
    _validate_inference_arguments(args)
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - 机器人运行环境错误
        raise PenYoloError("缺少OpenCV，无法运行YOLO三姿态扫描") from exc
    stereo = _load_sibling_module(
        "stereo_calibrate.py", "robotac_camera_stereo_multiview_yolo"
    )
    pen_detect = _load_sibling_module(
        "pen_detect.py", "robotac_camera_pen_detect_multiview_yolo"
    )
    multiview = _load_sibling_module(
        "pen_multiview.py", "robotac_camera_pen_multiview_runtime_yolo"
    )
    calibration = stereo.load_calibration(Path(args.calibration))
    config = multiview.load_multiview_config(Path(args.config))
    multiview.validate_ready_config(config)
    detector = YoloObbDetector(args.model)

    def stream_factory():
        return stereo.PersistentArgusPair(
            width=int(calibration["image_width"]),
            height=int(calibration["image_height"]),
        )

    collect_options = {
        "stereo_module": stereo,
        "pen_detect_module": pen_detect,
        "cv2_module": cv2,
        "confidence": args.confidence,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "device": args.device,
        "stable_frames": args.stable_frames,
        "view_timeout": args.view_timeout,
        "fps": args.fps,
        "min_depth_m": args.min_depth_m,
        "max_depth_m": args.max_depth_m,
        "min_pen_length_m": args.min_pen_length_m,
        "max_pen_length_m": args.max_pen_length_m,
        "diagnostic_dir": Path(args.record_dir) / "diagnostics",
    }
    print("[INFO] 扫描前预热YOLO；预热时间不计入每个视角的扫描限时", flush=True)
    warmup_started = time.monotonic()
    detector.warmup(calibration, confidence=args.confidence, iou=args.iou,
                    imgsz=args.imgsz, device=args.device, cv2_module=cv2)
    print("[INFO] YOLO预热完成：{:.2f}s".format(time.monotonic() - warmup_started), flush=True)
    result = run_multiview_scan(
        config=config,
        calibration=calibration,
        detector=detector,
        arm_factory=arm_factory,
        stream_factory=stream_factory,
        collect_view_fn=_collect_stable_view,
        record_dir=args.record_dir,
        collect_options=collect_options,
        multiview_module=multiview,
    )
    return result


def run_scan(args):
    """CLI兼容包装：打印结构化扫描结果并返回传统进程退出码。"""

    result = run_scan_result(args)
    print("===== 三姿态统一坐标结果：{}支笔 =====".format(result["pen_count"]))
    for pen in result["pens"]:
        x, y, z = pen["center_common_m"]
        print(
            "P{}：X={:.3f} m，Y={:.3f} m，Z={:.3f} m，置信度={:.3f}，来源={}".format(
                pen["id"], x, y, z, pen["confidence"], ",".join(pen["source_views"])
            )
        )
    return 0


def _add_inference_arguments(parser):
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--stable-frames", type=int, default=3)
    parser.add_argument("--min-depth-m", type=float, default=0.25)
    parser.add_argument("--max-depth-m", type=float, default=1.20)
    parser.add_argument("--min-pen-length-m", type=float, default=0.08)
    parser.add_argument("--max-pen-length-m", type=float, default=0.22)


def build_parser():
    parser = argparse.ArgumentParser(description="ROBOTAC YOLO OBB办公笔双目识别")
    subparsers = parser.add_subparsers(dest="command", required=True)
    preview = subparsers.add_parser(
        "preview", help="只识别当前J12姿态，不控制机器人运动"
    )
    _add_inference_arguments(preview)
    snapshot = subparsers.add_parser(
        "snapshot", help="只识别并保存当前J12=0中心视角的一支稳定办公笔"
    )
    _add_inference_arguments(snapshot)
    snapshot.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    snapshot.add_argument("--timeout", dest="view_timeout", type=float, default=30.0)
    scan = subparsers.add_parser(
        "scan", help="只控制J11/J12执行左、中、右三姿态识别"
    )
    _add_inference_arguments(scan)
    scan.add_argument("--config", type=Path, default=DEFAULT_MULTIVIEW_CONFIG)
    scan.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    scan.add_argument("--view-timeout", type=float, default=30.0)
    scan.add_argument(
        "--execute",
        action="store_true",
        help="确认现场安全并允许只控制J11/J12执行扫描",
    )
    return parser


def main(argv=None, preview_runner=None, scan_runner=None, snapshot_runner=None):
    args = build_parser().parse_args(argv)
    if args.command == "scan" and not args.execute:
        print("[FAIL] 三姿态扫描会控制J11/J12；确认现场安全后必须显式添加--execute")
        return 2
    try:
        _validate_inference_arguments(args)
    except PenYoloError as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 2
    try:
        if args.command == "preview":
            return (preview_runner or run_preview)(args)
        if args.command == "snapshot":
            return (snapshot_runner or run_snapshot)(args)
        if args.command == "scan":
            return (scan_runner or run_scan)(args)
        raise PenYoloError("未知命令{}".format(args.command))
    except (PenYoloError, OSError, ValueError) as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[WARN] 操作员中断，YOLO识别已停止")
        return 130


if __name__ == "__main__":
    sys.exit(main())
