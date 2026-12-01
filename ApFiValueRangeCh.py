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
# 存储每一层输出：key=层名称，value=(层类型, 输出张量)
layer_outputs = []
# 存储所有钩子句柄（后续用于移除，避免内存泄漏）
hook_handles = []

layerMaxs=[]
layerMins=[]
layerChMaxs=[]
layerHMaxs=[]
layerWMaxs=[]



def forward_hook(module, input_tensor, output_tensor):

    layer_name = getattr(module, '_layer_name', 'unknown_layer')
    layerId=int(layer_name.split('_')[1])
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
    # print('data shape:{}'.format(shape))
    # if layerChMaxs[layerId]==0:
    #     ll=[0]*shape[1]
    #     layerChMaxs[layerId]=ll
    #     # print(ll)
    #     # exit(0)
    # if layerHMaxs[layerId]==0:
    #     ll=[0]*shape[2]
    #     layerHMaxs[layerId]=(ll)
    
    # if layerWMaxs[layerId]==0:
    #     if len(output.shape)==4:
    #         ll=[0]*shape[3]
    #     else:
    #         ll=[]
    #     layerWMaxs[layerId]=(ll)

    for i in range(shape[1]):
        maxVal=np.amax(output[0][i])
        if len(layerChMaxs[layerId])<(i+1):
            layerChMaxs[layerId].append(0)
        if maxVal>layerChMaxs[layerId][i]:
            layerChMaxs[layerId][i]=maxVal
    

    if len(output.shape)==4:
        output1=output.copy().transpose(0, 2, 1, 3)
        output2=output.copy().transpose(0, 3, 2, 1)
    elif len(output.shape)==3:
        output1=output.copy().transpose(0, 2, 1)
        pass
    print('output1 shape:',output1.shape)

    for i in range(shape[2]):
        maxVal=np.amax(output1[0][i])
        if len(layerHMaxs[layerId])<(i+1):
            layerHMaxs[layerId].append(0)
        if maxVal>layerHMaxs[layerId][i]:
            layerHMaxs[layerId][i]=maxVal
    if len(output.shape)==4:
        print('output2 shape:',output2.shape)
        for i in range(shape[3]):
            maxVal=np.amax(output2[0][i])
            if len(layerWMaxs[layerId])<(i+1):
                layerWMaxs[layerId].append(0)
            if maxVal>layerWMaxs[layerId][i]:
                layerWMaxs[layerId][i]=maxVal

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
    model=YOLO('D:\\GitHub\\jstu_ensemble\\ensemble\\models\\yolov8m.pt')
    # model=YOLO('D:\\GitHub\\jstu_ensemble\\ensemble\\models\\yolo11m.pt')
    # model=YOLO('D:\\GitHub\\jstu_ensemble\\ensemble\\models\\yolov12m.pt')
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
        layerMap={'name':layerName,'data':[],'data1':{}}
        layer_outputs.append(layerMap)
        handle = layer.register_forward_hook(forward_hook)
        hook_handles.append(handle)  # 保存钩子句柄
        layerMaxs.append(0)
        layerMins.append(0)
        layerChMaxs.append([])
        layerHMaxs.append([])
        layerWMaxs.append([])
    
    total_layer_outputs=[]
    for i in range(len(image_paths[0:100])):
        imagePath=image_paths[i]
        image_id = os.path.basename(imagePath).split('.')[0]
        with torch.no_grad():
            model(imagePath)

    for i in range(len(layerMaxs)):
        maxVal=layerMaxs[i]
        minVal=layerMins[i]
        print(f"layerId:{i},maxVal:{maxVal},minVal:{minVal}")
    fname1='C通道边界统计.xlsx'
    fname2='H通道边界统计.xlsx'
    fname3='W通道边界统计.xlsx'
    if os.path.exists(fname1):
        os.remove(fname1)
    if os.path.exists(fname2):
        os.remove(fname2)
    if os.path.exists(fname3):
        os.remove(fname3)
    all_data=[]      
    for layerId,chMaxs in enumerate(layerChMaxs):
        print("*"*40+'layerId:{}'.format(layerId))
        chIds=[]
        hIds=[]
        wIds=[]
        hMaxs=layerHMaxs[layerId]
        wMaxs=layerWMaxs[layerId]
        for chId,chMax in enumerate(chMaxs):
            chIds.append(chId)
        for hId,hMax in enumerate(hMaxs):
            hIds.append(hId)
        # print(wMaxs)
        for wId,wMax in enumerate(wMaxs):
            wIds.append(wId)
        if len(wIds)==0:
            wMaxs=[0]
            wIds=[0]
        if len(hIds)==0:
            hMaxs=[0]
            hIds=[0]
        if len(chIds)==0:
            chMaxs=[0]
            chIds=[0]
        # 修复：每个维度单独封装，而非强行合并为同长度列
        data1 = {
            '通道数据': {'chId': chIds, 'maxVal1': chMaxs},
            '高度数据': {'hId': hIds, 'maxVal2': hMaxs},
            '宽度数据': {'wId': wIds, 'maxVal3': wMaxs}
        }
        all_data.append(data1)

    output_excel = "多表数据汇总.xlsx"
    
    # ===================== 核心修复：分维度写入Sheet =====================
    try:
        with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
            for layerId, data_dict in enumerate(all_data):
                sheet_name = f'层{layerId}'
                
                # 步骤1：为每个维度创建DataFrame，计算最大长度
                df_ch = pd.DataFrame(data_dict['通道数据'])
                df_h = pd.DataFrame(data_dict['高度数据'])
                df_w = pd.DataFrame(data_dict['宽度数据'])
                
                # 步骤2：补空值到相同行数，方便合并展示
                max_rows = max(len(df_ch), len(df_h), len(df_w))
                df_ch = df_ch.reindex(range(max_rows)).fillna("")
                df_h = df_h.reindex(range(max_rows)).fillna("")
                df_w = df_w.reindex(range(max_rows)).fillna("")
                
                # 步骤3：合并三个维度的DataFrame（横向拼接）
                df_combined = pd.concat([df_ch, df_h, df_w], axis=1)
                
                # 步骤4：写入当前Sheet
                df_combined.to_excel(writer, sheet_name=sheet_name, index=False)
        
        print(f"✅ 数据成功写入：{output_excel}")
        # 验证：读取第一个Sheet查看
        df_check = pd.read_excel(output_excel, sheet_name='层0')
        print("\n📊 层0数据预览：")
        print(df_check)
    
    except Exception as e:
        print(f"❌ 写入失败：{str(e)}")
        # 兜底：删除损坏文件
        if os.path.exists(output_excel):
            os.remove(output_excel)
            print(f"已删除损坏文件：{output_excel}")




if __name__=='__main__':
    main()