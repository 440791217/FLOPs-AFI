import random
import ApFiFlip
import ApFiConfig

neural_fault_hook_fault=None
neural_mitigation_infos=None

def summary_hook(layer, input_tensor, output_tensor):
    layer_name = getattr(layer, '_layer_name', 'unknown_layer')
    layerId=getattr(layer, '_layer_id', 'unknown_id')
    assert layer_name!='unknown_layer'
    assert layerId!='unknown_id'
    layer_type = layer.__class__.__name__
    print("*"*20+f"{layerId:^10}"+f"{layer_name:^10}|{layer_type:^10}"+"*"*20)

def neural_fault_hook(layer, input_tensor, output_tensor):
    layer_name = getattr(layer, '_layer_name', 'unknown_layer')
    assert layer_name!='unknown_layer'
    layerId=int(layer_name.split('_')[1])
    layer_type = layer.__class__.__name__
    assert neural_fault_hook_fault
    # print(f"layerId1:{layerId},layerId2:{neural_fault_hook_fault['layerId']}")  
    if int(layerId)!=neural_fault_hook_fault['layerId']:
        return
    print("*"*20+f"{layerId:^10}"+f"{layer_name:^10}|{layer_type:^10}"+"*"*20)
    if isinstance(output_tensor, tuple):
        # 假设取元组中的第一个张量的形状，或根据需求调整
        output=output_tensor[0]
    else:
        output=output_tensor
    location=[]
    for dim in output.shape:
        t=random.randint(0,dim-1)
        location.append(t)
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
    
    #tensor convert
    randBit=-1#default value
    preVal=preVal.cpu().item()
    if neural_fault_hook_fault['bfm']==ApFiConfig.BFM_ZERO:
        newVal=0
    elif neural_fault_hook_fault['bfm']==ApFiConfig.BFM_HALF:
        minVal=output.min().cpu().item()
        maxVal=output.max().cpu().item()
        newVal=(maxVal-minVal)*0.5+minVal
        # newVal=newVal.cpu().item()
    elif neural_fault_hook_fault['bfm']==ApFiConfig.BFM_INTERL:
        minVal=output.min().cpu().item()
        maxVal=output.max().cpu().item()
        newVal=random.uniform(minVal,maxVal)
    elif neural_fault_hook_fault['bfm']==ApFiConfig.BFM_MAX:
        newVal=output.max().cpu().item()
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
###mitigation plugin
    if neural_mitigation_infos is not None:
        mitigationInfo=neural_mitigation_infos[layerId]
        newVal=error_mitigation_plugin(mitigationInfo=mitigationInfo,newVal=newVal)
    
    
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
    pass


def error_mitigation_plugin(mitigationInfo,newVal):
    type=mitigationInfo[0]
    maxVal=mitigationInfo[1]*ApFiConfig.rangeThreshold
    minVal=mitigationInfo[2]
    if type == 'FT-ClipAct':
        if newVal>maxVal or newVal<minVal:
            newVal=0
            # newVal=maxVal
    elif type =='DWC_ZERO':
        newVal=0
        
    return newVal


    # # print('output shape:',output.shape)
    # data=output.tolist()
    ###############找最值
    # if np.amax(output)>layerMax[layerId]:
    #     layerMax[layerId]=np.amax(output)
    # if np.amin(output)<layerMin[layerId]:
    #     layerMin[layerId]=np.amin(output)
    # data=tensor_to_list(output)
    # if len(data)==2:
    # if len(output.shape)==4:
    #     b=len(data)
    #     c=len(data[0])
    #     h=len(data[0][0])
    #     w=len(data[0][0][0])
    #     shape=[b,c,h,w]
    # elif len(output.shape)==3:
    #     b=len(data)
    #     c=len(data[0])
    #     h=len(data[0][0])
    #     shape=[b,c,h]
    # else:
    #     exit(-1)
    # print('data shape:{}'.format(shape))
    pass