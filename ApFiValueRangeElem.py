import torch
import torch.nn as nn
from ultralytics import YOLO  # 需安装 ultralytics：pip install ultralytics
import ApFiConfig
from ApFiUtils import MyCoco
import os
import json
import shutil
import torch
import numpy as np
import ApFiProfiler
import ApFiExcel
import pandas as pd

# -------------------------- 2. 定义钩子函数和存储字典 --------------------------
# 存储所有钩子句柄（后续用于移除，避免内存泄漏）
hook_handles = []


layerElementMaxs=[]
layerElementMins=[]


    



def forward_hook(module, input_tensor, output_tensor):

    layer_name = getattr(module, '_layer_name', 'unknown_layer')
    layerId=int(layer_name.split('_')[1])
    print('layerId:',layerId)
    # print("*"*10+layer_name+"*"*10)
    if isinstance(output_tensor, tuple):
        # 假设取元组中的第一个张量的形状，或根据需求调整
        output=output_tensor[0]
        output=output.detach().cpu().numpy()
        output=np.array(output)
    else:
        output=output_tensor.cpu().numpy()
    print('orig output shape:',output.shape)

    data=output.tolist()
    if len(output.shape)==4:
        B=len(data)
        C=len(data[0])
        H=len(data[0][0])
        W=len(data[0][0][0])
        shape=[B,C,H,W]
    elif len(output.shape)==3:
        B=len(data)
        C=len(data[0])
        H=len(data[0][0])
        W=H
        shape=[B,C,H]
    else:
        exit(-1)

    if layerId>=len(layerElementMaxs):
        if len(output.shape)==4:
            xMax = [0]*C*W*W#np.zeros((C*W*W), dtype=np.float32)
            xMin = [0]*C*W*W#np.zeros((C*W*W), dtype=np.float32)
        else:
            xMax = [0]*C*8400#np.zeros((C*H), dtype=np.float32)
            xMin = [0]*C*8400#np.zeros((C*H), dtype=np.float32)           
        layerElementMaxs.append(xMax)
        layerElementMins.append(xMin)
        print("--------------")

    if len(output.shape)==4:
        for ci in range(C):
            for hi in range(H):
                for wi in range(W):
                    val=data[0][ci][hi][wi]
                    index=ci*H*W+hi*W+wi
                    if val>layerElementMaxs[layerId][index]:
                        layerElementMaxs[layerId][index]=val
                    if val<layerElementMins[layerId][index]:
                        layerElementMins[layerId][index]=val
    elif len(output.shape)==3:
        for ci in range(C):
            for hi in range(H):
                    val=data[0][ci][hi]
                    index=ci*8400+hi
                    if val>layerElementMaxs[layerId][index]:
                        layerElementMaxs[layerId][index]=val
                    if val<layerElementMins[layerId][index]:
                        layerElementMins[layerId][index]=val



def main():
#################
    # 配置数据集 YAML 文件路径
    data_yaml = ApFiConfig.dataYaml
    config=MyCoco.getConfig(data_yaml=data_yaml)
    coco_names=MyCoco.getCoCoNames(config=config)
    name_to_id=MyCoco.getNameToId(config=config)
    image_paths=MyCoco.getImagePaths(config=config)
    # -------------------------- 1. 加载YOLOv8m模型 --------------------------
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # model = YOLO('yolov11m.pt')  # 自动下载或加载本地权重（确保网络通畅）
    model=YOLO('D:\\GitHub\\jstu_ensemble\\ensemble\\models\\yolov8m.pt')
    model=YOLO('D:\\GitHub\\jstu_ensemble\\ensemble\\models\\yolo11m.pt')
    model=YOLO('D:\\GitHub\\jstu_ensemble\\ensemble\\models\\yolov12m.pt')
    model = model.to(device)
    model.eval()  # 推理模式（禁用Dropout、固定BN）
###########################################################
    batch_size = 1
    input_tensor = torch.randn(batch_size, 3, 640, 640).to(device)

    # 关闭梯度计算（推理更快，减少显存占用）
    with torch.no_grad():
        model(input_tensor)  # 前向传播时，钩子自动捕获所有目标层输出 

    # layers=model.model.model.children()
    # layers=ApFiProfiler.parseYolo12ForDetect(model=model)
    layers=ApFiProfiler.parseYoloByModules(model=model)
    for (i,layer) in enumerate(layers):
        # print('layerId:{}'.format(i))
        # print('layer:{}'.format(layer))
        layerName='layer_{}'.format(i)
        layer._layer_name = layerName
        handle = layer.register_forward_hook(forward_hook)
        hook_handles.append(handle)  # 保存钩子句柄
    
    for i in range(len(image_paths[0:])):
        imagePath=image_paths[i]
        with torch.no_grad():
            model(imagePath)
    
    jsonData={
        'layerElementMaxs':layerElementMaxs,
        'layerElementMins':layerElementMins
    }
    with open('valueRangeElem.json','w') as wf:
        json.dump(jsonData,wf,indent=2)

    
    




if __name__=='__main__':
    main()