import random
import ApFiFlip
import ApFiConfig
import math
import ApFiMitigation
import numpy as np

neural_fault_hook_fault=None
neural_mitigation_infos=None
global_layerId=-1 #全局标记

def summary_hook(layer, input_tensor, output_tensor):
    layer_name = getattr(layer, '_layer_name', 'unknown_layer')
    layerId=getattr(layer, '_layer_id', 'unknown_id')
    assert layer_name!='unknown_layer'
    assert layerId!='unknown_id'
    layer_type = layer.__class__.__name__
    print("*"*20+f"{layerId:^10}"+f"{layer_name:^10}|{layer_type:^10}"+"*"*20)

def neural_fault_hook(layer, input_tensor, output_tensor):
    # global global_layerId
    # global_layerId+=1#递增一标记
    layer_name = getattr(layer, '_layer_name', 'unknown_layer')
    layerId=getattr(layer, '_layer_id', 'unknown_id')
    assert layer_name!='unknown_layer'
    assert layerId!='unknown_id'
    layer_type = layer.__class__.__name__
    assert neural_fault_hook_fault
    # layerId=global_layerId
    print('*********layerId:',layerId,'--layer_name:',layer_name)

    if int(layerId)!=neural_fault_hook_fault['layerId']:
        return
    print("*"*20+f"{layerId:^10}"+f"{layer_name:^10}|{layer_type:^10}"+"*"*20)
    if isinstance(output_tensor, tuple):
        # 假设取元组中的第一个张量的形状，或根据需求调整
        output=output_tensor[0]
    else:
        output=output_tensor

    mysize=1

    if ApFiConfig.errorRate<1 and ApFiConfig.errorRate>0:
        for dim in output.shape:
            mysize=mysize*(dim+1)
        mysize=int(mysize*ApFiConfig.errorRate)

    for i in range(mysize):
        location=[]
        myshape=[]
        for dim in output.shape:
            myshape.append(dim)
            t=random.randint(0,dim-1)
            location.append(t)
        # location[1]=12
        shapeSize=len(output.shape)
        if shapeSize==4:
            dim0=location[0]
            dim1=location[1]
            dim2=location[2]
            dim3=location[3]
            preVal=output[dim0][dim1][dim2][dim3]
        elif shapeSize==3:
            dim0=location[0]
            dim1=location[1]
            dim2=location[2]
            preVal=output[dim0][dim1][dim2]
        else:
            print('unknown shape!')
            exit(-1)


        #层幅值限制
        print('modelName:',ApFiConfig.modelName)
        if ApFiConfig.modelName=='yolov8m':
            bound=ApFiMitigation.yolov8m_clipper1
        elif ApFiConfig.modelName=='yolo11m':
            bound=ApFiMitigation.yolov11m_clipper1
        elif ApFiConfig.modelName=='yolov12m':
            bound=ApFiMitigation.yolov12m_clipper1
        else:
            print('unkonwn model name!')
            exit(-1)
        minVal=bound[layerId][2]
        maxVal=bound[layerId][1]  
        # maxVal=np.max(output)
        # minVal=np.min(output)

            

        #tensor convert
        randBit=-1#default value
        preVal=preVal.cpu().item()
        if neural_fault_hook_fault['bfm']==ApFiConfig.BFM_ZERO:
            newVal=0
        elif neural_fault_hook_fault['bfm']==ApFiConfig.BFM_HALF:
            newVal=(maxVal-minVal)*0.5+minVal
        elif neural_fault_hook_fault['bfm']==ApFiConfig.BFM_INTER:
            newVal=random.uniform(minVal,maxVal)
        elif neural_fault_hook_fault['bfm']==ApFiConfig.BFM_MAX:
            newVal=maxVal
        elif neural_fault_hook_fault['bfm']==ApFiConfig.BFM_SINGLE:
            if neural_fault_hook_fault['dataformat']==ApFiConfig.DT_FP32:
                randBit=random.randint(0,31)
                newVal=ApFiFlip.flipFloatVal(val=preVal,position=randBit,precision=ApFiConfig.DT_FP32)
            else:
                print('unknown dataformat!')
                exit(-1)
        else:
            print('unknown bfm!')
            exit(-1)
        # if newVal>maxVal:
        #     newVal=maxVal
        # elif newVal<minVal:
        #     newVal=0
    ###mitigation plugin
        if neural_mitigation_infos is not None:
            mitigationInfo=neural_mitigation_infos[layerId]
            newVal=error_mitigation_plugin(mitigationInfo=mitigationInfo,newVal=newVal,location=location,shape=myshape)
        
        if shapeSize==4:
            output[dim0][dim1][dim2][dim3]=newVal
        elif shapeSize==3:
            output[dim0][dim1][dim2]=newVal  

    faultInfo={
        'loc':location,
        'preVal':preVal,
        'newVal':newVal,
        'randBits':[randBit]
    }
    neural_fault_hook_fault['faultInfo']=faultInfo  

    print(f"output.shape:{output.shape},output.size:{len(output.shape)}")
    # print(f"neural_fault_hook:{neural_fault_hook_fault}")
    neural_fault_hook_fault['isInjected']=True
    pass


def error_mitigation_plugin(mitigationInfo,newVal,location,shape):
    type=mitigationInfo[0]
    if type == 'FT-ClipAct':
        maxVal=mitigationInfo[1]*ApFiConfig.rangeThreshold
        minVal=mitigationInfo[2]
        if newVal>maxVal or newVal<minVal or math.isnan(newVal):
            newVal=0
    elif type=='Ranger':
        maxVal=mitigationInfo[1]*ApFiConfig.rangeThreshold
        minVal=mitigationInfo[2]
        if newVal<minVal:
            newVal=0
        elif newVal>maxVal or math.isnan(newVal):
            newVal=maxVal        
    elif type=='CBC':
        chId=location[1]
        rangeInfo=mitigationInfo[1]
        maxVal=rangeInfo[chId][0]
        minVal=rangeInfo[chId][0]
        if newVal>maxVal or newVal<minVal or math.isnan(newVal):
            newVal=0
    elif type=='FitACT':
        # print('1111111111222')
        Maxs=mitigationInfo[1]
        Mins=mitigationInfo[2]
        if len(shape)==4:
            H=shape[2]
            W=shape[3]
            index=location[1]*H*W+location[2]*W+location[3]
        elif len(shape)==3:
            H=shape[2]
            index=location[1]*H+location[2]
        else:
            print('1111111111222444',shape)
            exit(-1)
        maxVal=Maxs[index]
        minVal=Mins[index]
        if newVal>maxVal or newVal<minVal or math.isnan(newVal):
            newVal=0   
        print('111111111122233')
    elif type =='DWC_ZERO':
        newVal=0
        
    return newVal