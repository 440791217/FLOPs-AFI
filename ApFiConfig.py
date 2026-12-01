import os


DT_FP32='float32'
MODE_FLOPS='flops'
MODE_ALL='all'
FAULT_TYPE_NEURON=1
FAULT_TYPE_WEIGHT=2
BFM_SINGLE=1
BFM_DOUBLE=2
BFM_ZERO=12
BFM_MAX=13
BFM_HALF=14
BFM_INTER=15

BIT_WIDTH_32=32

INJ_LEVEL_MODEL=0
INJ_LEVEL_SUBMODULE=1



# models=[
#     # 'yolov8n',
#     # 'yolov8s',
#     'yolov8m',
#     # 'yolov8mint8',
#     # 'yolov8l',
#     # 'yolov8x',
#     # 'yolov10m',
#     'yolo11m',
#     'yolov12m',
# ]


# modelName='yolov8m'
# modelName='yolov8n'
# modelName='yolo11m'
modelName='yolov12m'

# modelName='yolov8s-cls'

appName=modelName
clearFlag=True #clear hitsory files
# bfm=BFM_SINGLE#1 single bit,0(强制0),99(max)
bfm=BFM_SINGLE
faultType=FAULT_TYPE_NEURON#1 neuron 2 weight
injTimes=2000# execution times
bitWidth=BIT_WIDTH_32#data bit width
conf=0.01
iou=0.5
dataYaml="d:/jsut/datasets/coco/coco.yaml"
dataformat=DT_FP32
# dataformat="quant8"
# dataformat="quant32"
mode=MODE_ALL
# mode=MODE_FLOPS
rangeThreshold=1
# injLayers=[0]#指定网络层
injLayers=[]
errorRate=1
# errorRate=1e-5

def getDir(paths):
    p=os.path.join(*paths)
    if not os.path.exists(p):
        os.mkdir(p)
    return p


def getCwdPath():
    return os.path.join(os.getcwd(),'ensemble')

def getModelsD():
    p=os.path.join(getCwdPath(),'models')
    return p

def getModelF(modelName):
    return os.path.join(getModelsD(),modelName+'.pt')

# def getOutD():
#     p=os.path.join(getCwdPath(),'out')
#     return p

# def getOutModelDir(name):
#     return os.path.join(getOutD(),name)


    



