import torch
import torch.nn as nn
from ultralytics import YOLO  # 需安装 ultralytics：pip install ultralytics
import os
import json
import shutil
import torch
import numpy as np
import ApFiConfig
import ApFiCoCoData
import ApFiFLOPs
import ApFiProfiler
import ApFiFaults
import ApFiHook
import ApFiModel
import ApFiUtils
import time
import ApFiMitigation
import ApFiGenChRangeList


##
def test_run(model):
    print('*'*40+'TEST_RUN_START'+'*'*40)  
    # batch_size = 1
    # input_tensor = torch.randn(batch_size, 3, 640, 640)
    # # 关闭梯度计算（推理更快，减少显存占用）
    # with torch.no_grad():
    model("D:\\jsut\\datasets\\coco\\images\\val2017\\000000397133.jpg")  # 前向传播时，钩子自动捕获所有目标层输出
    print('*'*40+'TEST_RUN_END'+'*'*40)  

def testHook(model,hook):
    hook_handles=attachHook(model,hook)
    print('*'*40+'TEST_RUN_START'+'*'*40)  
    model("D:\\jsut\\datasets\\coco\\images\\val2017\\000000397133.jpg")  # 前向传播时，钩子自动捕获所有目标层输出
    print('*'*40+'TEST_RUN_END'+'*'*40)  
    for id,handle in enumerate(hook_handles):
        handle.remove()


def attachHook(model,hook):
    print('*'*40+'ATTACH_hook_start'+'*'*40) 
    layers=profileModel(model=model)
    # print('attachHook:',layers)
    hook_handles=[]
    for (layerId,layer) in enumerate(layers):
        if 1:
            print('attachHook layerId:{}'.format(layerId))
        # print('layer:{}'.format(layer))
        layerName='layer_{}'.format(layerId)
        layer._layer_name=layerName
        layer._layer_id=layerId
        handle = layer.register_forward_hook(hook)
        # handle.remove()
        # handle = layer.register_forward_hook(hook)
        hook_handles.append(handle)  # 保存钩子句柄
    print('*'*40+'ATTACH_HOOK_END'+'*'*40) 
    return hook_handles

def profileModel(model):
    # layers=model.model.named_modules()
    layers=ApFiProfiler.parseYoloByModules(model,verbose=False)
    # layers=ApFiProfiler.parseYolo12ForDetect(model=model,verbose=True)
    # layers=ApFiProfiler.parseYolo12ForDetect(model=model,verbose=False)
    print("*"*40+"Profile Model End"+"*"*40)
    return layers

def hookModel(model,faultType):
    hook_handles=[]
    if faultType==ApFiConfig.FAULT_TYPE_NEURON:
        hook=ApFiHook.neural_fault_hook
        pass
    else:
        print('Unknown Fault Type=!'.format)
        exit(-1)
    # layers=ApFiProfiler.parseYoloByModules(model=model)
    ApFiHook.global_layerId=-1#初始化Hook那边的Id值，防止有些层名重复，网络层不重复
    layers=profileModel(model=model)
    #初始化网络层信息
    for layerId,layer in enumerate(layers):
        # print('_layer_name:',layerName)
        # layer_type = layer.__class__.__name__
        layer._layer_name='layer_{}'.format(layerId)
        layer._layer_id=layerId
        handle = layer.register_forward_hook(hook)
        # handle.remove()
        # handle = layer.register_forward_hook(hook)
        hook_handles.append(handle)  # 保存钩子句柄
    # exit(0)            
    return hook_handles

def doInjectFaults(model,fault,datasets):
    if fault['isInjected']:
        return
    # layerId=fault['layerId']
    imagePath=fault['imagePath']
    # dataformat=fault['dataformat']
    # bfm=fault['bfm']
    if fault['faultType']==ApFiConfig.FAULT_TYPE_NEURON:
        ApFiHook.neural_fault_hook_fault=fault
        hook_handles=hookModel(model=model,faultType=faultType)
    else:
        hook_handles=[]
        print('unknown fault type!')
        exit(-1)
    results=predict(model=model,imagePath=imagePath,datasets=datasets)
    for handle in hook_handles:
        handle.remove()
    fault['results']=results
    if fault['isInjected'] is not True:
        print('error!',fault)
        exit(-1)
    pass

def predict(model,imagePath,datasets):
    mylist=ApFiUtils.MyCoco.predict(model=model,image_path=imagePath,
                            name_to_id=datasets['name_to_id'],coco_names=datasets['coco_names'],
                            conf=0.8,iou=0.5)
    # print(mylist)
    # exit(0)
    return mylist

def injectFaults(model,outDir,datasets):
    assert os.path.exists(outDir)
    predDirs=os.listdir(outDir)
    # print(predDirs)
    for dirName in predDirs:
        predDir=os.path.join(outDir,dirName)
        # print(predDir)
        files=os.listdir(predDir)
        for f in files:
            if 'zfault_' not in f:
                continue
            fp=os.path.join(predDir,f)
            with open(fp,'r') as rf:
                fault=json.load(rf)
            if fault['isInjected']:
                continue
            doInjectFaults(model=model,fault=fault,datasets=datasets)
            with open(fp,'w') as wf:
                json.dump(fault,wf,indent=2)
        pass

def main(modelName,modelPath,outDir,dataformat,injTimes,mode,faultType,bfm,injLevel):
    #载入数据
    datasets=ApFiCoCoData.loadCoCoImages()
    imagePaths=datasets['imagePaths']
    coco_names=datasets['coco_names']
    name_to_id=datasets['name_to_id']

    #加载模型
    model = YOLO(modelPath)
    model.eval()
    #剖析结构
    print("*"*40+"Profile Model"+"*"*40)
    testHook(model=model,hook=ApFiHook.summary_hook)
    # #测试一遍
    # testHook(model=model,hook=ApFiHook.summary_hook)
    # exit(-1)
    # print(model)
    #读取FLOPs映射
    if injLevel==ApFiConfig.INJ_LEVEL_SUBMODULE:
        layerInfo=ApFiFLOPs.main(modelName=modelName,modelPath=modelPath)
    else:
        # flopsList=[]
        # layers=profileModel(model=model)
        # for id,layer in enumerate(layers):
        #     flopsList.append(1)
        pass
    # print(layerInfo)
    #生成故障列表
    ApFiFaults.genFaults(mode=mode,layerInfo=layerInfo,imagePaths=imagePaths,
                                   dataformat=dataformat,injTimes=injTimes,
                                   faultType=faultType,bfm=bfm,outDir=outDir)
    # exit(0)
    #装备模型
    # print("*"*40+"Hook Model"+"*"*40)
    # hookModel(model=model,faultType=faultType)
    #开始故障实验
    print("*"*40+"Start Injectting"+"*"*40)
    injectFaults(model=model,outDir=outDir,datasets=datasets)


    pass

if __name__=='__main__':
    # modelName=ApFiConfig.mo
    # modelPath=ApFiConfig.getModelF(modelName=modelName)
    rootPath="D:\\GitHub\\jstu_ensemble\\flop-apfi"
    modelName=ApFiConfig.modelName
    modelPath=os.path.join(rootPath,'models','{}.pt'.format(modelName))
    outDir=os.path.join(rootPath,'out')
    dataformat=ApFiConfig.dataformat
    injTimes=ApFiConfig.injTimes
    mode=ApFiConfig.mode
    faultType=ApFiConfig.faultType
    bfm=ApFiConfig.bfm
    injLevel=ApFiConfig.INJ_LEVEL_SUBMODULE
    # injLevel=ApFiConfig.INJ_LEVEL_MODEL
    #mitigation config
    if 0:
        #FT-CLIPACT
        # ApFiHook.neural_mitigation_infos=ApFiMitigation.yolov8m_clipper1
        # ApFiHook.neural_mitigation_infos=ApFiMitigation.yolov11m_clipper1
        # ApFiHook.neural_mitigation_infos=ApFiMitigation.yolov12m_clipper1
        #Ranger
        # ApFiHook.neural_mitigation_infos=ApFiMitigation.yolov8m_clipper2
        # ApFiHook.neural_mitigation_infos=ApFiMitigation.yolov11m_clipper2
        # ApFiHook.neural_mitigation_infos=ApFiMitigation.yolov12m_clipper2
        #CBC
        # fileNameMap={
        #     'yolov8m':'8m多表数据汇总.xlsx',
        #     'yolo11m':'11m多表数据汇总.xlsx',
        #     'yolov12m':'12m多表数据汇总.xlsx',
        #     }
        # fileName=fileNameMap[ApFiConfig.modelName]
        # ApFiHook.neural_mitigation_infos=ApFiGenRangeList.traverse_excel_sheets(file_path=fileName)
        #FitACT
        with open('valueRangeElem12m.json','r') as rf:
            jsonData=json.load(rf)
            layerElementMaxs=jsonData['layerElementMaxs']
            layerElementMins=jsonData['layerElementMins']
            tlist=[]
            for layerId in range(len(layerElementMaxs)):
                Maxs=layerElementMaxs[layerId]
                Mins=layerElementMins[layerId]
                tlist.append(['FitACT',Maxs,Mins])
        ApFiHook.neural_mitigation_infos=tlist



    #
    if ApFiConfig.clearFlag and os.path.exists(outDir):
        shutil.rmtree(outDir)
    main(modelName=modelName,modelPath=modelPath,outDir=outDir,
         dataformat=dataformat,injTimes=injTimes,mode=mode,bfm=bfm,faultType=faultType,
         injLevel=injLevel)