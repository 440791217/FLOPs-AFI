from ultralytics import YOLO  # 需安装 ultralytics：pip install ultralytics
import ApFiConfig



##
def test_run(model):
    print('*'*40+'TEST_RUN_START'+'*'*40)  
    # batch_size = 1
    # input_tensor = torch.randn(batch_size, 3, 640, 640)
    # # 关闭梯度计算（推理更快，减少显存占用）
    # with torch.no_grad():
    model("D:\\jsut\\datasets\\coco\\images\\val2017\\000000397133.jpg")  # 前向传播时，钩子自动捕获所有目标层输出
    print('*'*40+'TEST_RUN_END'+'*'*40)

def testHook(model,layers,hook):
    hook_handles=[]
    for id,layer in enumerate(layers):
        layerName='layer_{}'.format(id)
        layer._layer_name = layerName
        layer_type = layer.__class__.__name__
        handle = layer.register_forward_hook(hook)
        # if id==0:
        print("layerId:{},layeType:{}".format(id,layer_type)+"*"*40)
        print(layer)
    test_run(model)
    for id,handle in enumerate(hook_handles):
        handle.remove()


def summary_hook(layer, input_tensor, output_tensor):
    layer_name = getattr(layer, '_layer_name', 'unknown_layer')
    assert layer_name!='unknown_layer'
    layerId=int(layer_name.split('_')[1])
    layer_type = layer.__class__.__name__
    print("*"*20+f"{layerId:^10}"+f"{layer_name:^10}|{layer_type:^10}"+"*"*20)


def parseYoloByModules(model,verbose=False):
    if verbose:
        layers=model.model.model.children()
        for id,layer in enumerate(layers):
            print('Layer{}*************************'.format(id))
            print(layer)
    layers=model.model.model.children()

    return layers

def findDetect(model):
    Detect=None
    layers=model.model.model.children()
    for id,layer in enumerate(layers):
        print('parseYoloForDetect Layer{}*************************'.format(id))
        className=layer.__class__.__name__
        if className=='Detect':
            Detect=layer
            print('find detect module!')
            return Detect
    assert Detect
            # print(layer.__class__.__name__)
            # layers=Detect.children()
            # if verbose:
            #     for id,layer in enumerate(layers):
            #         print('{}'.format(id)+"*"*40)
            #         print(layer)
            
def enumerateYOLO8Detect(model):
    detect=findDetect(model=model)
    targetLayers=[]
    # layers=Detect.modules()
    layers=detect.children()
    for id,layer in enumerate(layers):
        className=layer.__class__.__name__
        print('classname',className)
        if className=='ModuleList':
            layers1=layer.children()
            for id1,layer1 in enumerate(layers1):
                print(f'layer1Id:{id1}',layer1)
                targetLayers.append(layer1)
        else:
            targetLayers.append(layer)
    return targetLayers

def parseYolo8ForDetect(model,verbose=False):

    if verbose:
        # layers=Detect.children()
        layers=enumerateYOLO8Detect(model=model)
        for id,layer in enumerate(layers):
            print(f'layerId:{id}'+"*"*40)
            print(layer)
    layers=enumerateYOLO8Detect(model=model)
    return layers

def enumerateYOLO12Detect(model):
    detect=findDetect(model=model)
    targetLayers=[]
    # layers=Detect.modules()
    layers=detect.children()
    for id,layer in enumerate(layers):
        className=layer.__class__.__name__
        print(f'{id} classname',className)
        print(f"class info:",layer)
        if className=='ModuleList':
            layers1=layer.children()
            for id1,layer1 in enumerate(layers1):
                # print(f'layer1Id:{id1}',layer1)
                targetLayers.append(layer1)
        else:
            targetLayers.append(layer)
    return targetLayers

def parseYolo12ForDetect(model,verbose=False):

    if verbose:
        # layers=Detect.children()
        layers=enumerateYOLO12Detect(model=model)
        for id,layer in enumerate(layers):
            print(f'layerId:{id}'+"*"*40)
            print(layer)
    layers=enumerateYOLO12Detect(model=model)
    return layers

def parseModules(model,verbose=False):
    if verbose:
        layers=model.model.model.children()
        for id,layer in enumerate(layers):
            print('Layer{}*************************'.format(id))
            print(layer)
    layers=model.model.model.children()

    return layers

def test(modelPath):
    model=YOLO(modelPath)
    test_run(model)
    # parseYoloByModules(model=model,verbose=True)
    # layers=parseYolo8ForDetect(model=model,verbose=True)
    # layers=parseYolo12ForDetect(model=model,verbose=True)
    layers=parseModules(model=model)
    testHook(model=model,layers=layers,hook=summary_hook)
if __name__=='__main__':
    # modelName='yolov8m'
    modelName=ApFiConfig.modelName
    modelPath='D:\\GitHub\\jstu_ensemble\\ensemble\\models\\{}.pt'.format(modelName)
    test(modelPath=modelPath)