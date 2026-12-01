from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import os
import yaml
import json

#example
# 配置数据集 YAML 文件路径
# data_yaml = FiParams.dataYaml
# config=FiUtils.getConfig(data_yaml=data_yaml)
# coco_names=FiUtils.getCoCoNames(config=config)
# name_to_id=FiUtils.getNameToId(config=config)
# image_paths=FiUtils.getImagePaths(config=config)
#conf默认值0.25,iou默认值0.7
class MyCoco:
    @staticmethod
    def getConfig(data_yaml):
        # 读取 YAML 文件
        with open(data_yaml, 'r', encoding='utf-8') as file:
            try:
                config = yaml.safe_load(file)
            except yaml.YAMLError as e:
                print(f"Error loading YAML file: {e}")
        return config   

    @staticmethod
    def getCoCoNames(config):
        coco_names = config.get('names')
        return coco_names
    
    @staticmethod
    def getNameToId(config):
        val_annotations = os.path.join(config['path'],'annotations','instances_val2017.json')
        name_to_id = {}

        with open(val_annotations,'r') as rf:
            data=json.load(rf)
            categories=data['categories']
            for k in categories:
                name_to_id[k['name']]=k['id']
        return name_to_id
    
    @staticmethod
    def getImagePaths(config):
        # 获取验证集图像路径和图像 ID
        val_annotations = os.path.join(config['path'],'annotations','instances_val2017.json')
        cocoGt = COCO(val_annotations)
        image_ids = cocoGt.getImgIds()
        image_paths = []
        # return
        for img_id in image_ids:
            img_info = cocoGt.loadImgs(img_id)[0]
            image_paths.append(os.path.join(config['path'], 'images', 'val2017', img_info['file_name']))
        return image_paths
    
    @staticmethod
    def predict(model,image_path,coco_names,name_to_id,conf,iou):
        print("********************Start prediction!**************************")
        mylist=[]
        # 获取图片 ID，这里简单假设图片名是数字，实际情况可能需要根据 COCO 数据集的图片 ID 映射来调整
        image_id = int(os.path.basename(image_path).split('.')[0])
        # 进行目标检测
        # results = model.predict(img_path,  conf=0.001,iou=0.5,verbose=True, device=0)
        results = model(image_path,  conf=conf,iou=iou,verbose=True, device=0,rect=False,augment=False)
        # results[0].show()  # Display results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # 获取类别名称
                class_name = coco_names[int(box.cls)]
                # 获取类别 ID（YOLO 输出 0-79 → COCO 1-80）
                category_id = name_to_id[class_name]
                # 转换 bbox 格式：xyxy → xywh
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                # 获取置信度得分
                score = box.conf[0].cpu().item()
                
                # 构建检测结果字典
                detection = {
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [round(x, 3) for x in bbox],
                    "score": round(score, 5),
                }
                mylist.append(detection)
        print("***********************End prediction!*************************")
        return mylist

