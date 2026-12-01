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

# -------------------------- 2. 定义钩子函数和存储字典 --------------------------
# 存储每一层输出：key=层名称，value=(层类型, 输出张量)
layer_outputs = []
# 存储所有钩子句柄（后续用于移除，避免内存泄漏）
hook_handles = []

layerMaxs=[]
layerMins=[]



def forward_hook(module, input_tensor, output_tensor):

    layer_name = getattr(module, '_layer_name', 'unknown_layer')
    layerId=int(layer_name.split('_')[1])
    print("*"*10+layer_name+"*"*10)
    if isinstance(output_tensor, tuple):
        # 假设取元组中的第一个张量的形状，或根据需求调整
        output=output_tensor[0]
        output=output.detach().cpu().numpy()
        output=np.array(output)
    else:
        output=output_tensor.cpu().numpy()
    # print('output shape:',output.shape)
    data=output.tolist()
    ###############找最值
    if np.amax(output)>layerMaxs[layerId]:
        layerMaxs[layerId]=np.amax(output)
    if np.amin(output)<layerMins[layerId]:
        layerMins[layerId]=np.amin(output)
    # data=tensor_to_list(output)
    # if len(data)==2:
    if len(output.shape)==4:
        b=len(data)
        c=len(data[0])
        h=len(data[0][0])
        w=len(data[0][0][0])
        shape=[b,c,h,w]
    elif len(output.shape)==3:
        b=len(data)
        c=len(data[0])
        h=len(data[0][0])
        shape=[b,c,h]
    else:
        exit(-1)
    print('data shape:{}'.format(shape))
    # #############################
    # layerMap=layer_outputs[layerId]
    # if layer_name!=layerMap['name']:
    #     print('layerName:',layer_name,'---mismatch name:',layerMap['name'])
    #     exit(-1)
    # layerMap['data']=data
    # layerMap['shape']=shape
    # #############


def main():
    global layer_outputs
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
    # model=YOLO('D:\\GitHub\\jstu_ensemble\\ensemble\\models\\yolo12m.pt')
    model=YOLO('D:\\GitHub\\jstu_ensemble\\ensemble\\models\\yolov8m.pt')
    model = model.to(device)
    model.eval()  # 推理模式（禁用Dropout、固定BN）
###########################################################
    batch_size = 1
    input_tensor = torch.randn(batch_size, 3, 640, 640).to(device)

    # 关闭梯度计算（推理更快，减少显存占用）
    with torch.no_grad():
        model(input_tensor)  # 前向传播时，钩子自动捕获所有目标层输出 

    # layers=model.model.model.children()
    layers=ApFiProfiler.parseYolo12ForDetect(model=model)
    # layers=ApFiProfiler.parseYoloByModules(model=model)
    for (i,layer) in enumerate(layers):
        # print('layerId:{}'.format(i))
        # print('layer:{}'.format(layer))
        layerName='layer_{}'.format(i)
        layer._layer_name = layerName
        layerMap={'name':layerName,'data':[],'data1':{}}
        layer_outputs.append(layerMap)
        handle = layer.register_forward_hook(forward_hook)
        hook_handles.append(handle)  # 保存钩子句柄
        layerMaxs.append(0)
        layerMins.append(0)
    
    total_layer_outputs=[]
    for i in range(len(image_paths[0:1])):
        imagePath=image_paths[i]
        image_id = os.path.basename(imagePath).split('.')[0]
        with torch.no_grad():
            model(imagePath)

    for i in range(len(layerMaxs)):
        maxVal=layerMaxs[i]
        minVal=layerMins[i]
        print(f"layerId:{i},maxVal:{maxVal},minVal:{minVal}")



if __name__=='__main__':
    main()