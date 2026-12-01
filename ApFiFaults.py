
import math
import json
import os

import ApFiCoCoData
import ApFiConfig
def genFaults(mode,layerInfo,injTimes,imagePaths,dataformat,faultType,bfm,outDir):
    totalFlops=0
    countList=[]
    if not os.path.exists(outDir):
        # print(f'Directory:{outDir} does not exist!')
        os.makedirs(outDir)

    for info in layerInfo:
        totalFlops+=info['flops']
        countList.append(0)

    for i,info in enumerate(layerInfo):
        flops=info['flops']
        if mode=='all':
            prob=1
        else:
            prob=flops/totalFlops
        count=math.ceil(prob*injTimes)
        # print(count)
        countList[i]=count
    # print(countList)
    # exit(0)
    for layerId,info in enumerate(layerInfo):

        if len(ApFiConfig.injLayers)>0 and layerId not in ApFiConfig.injLayers:
            continue

        layerName=''
        flops=info['flops']
        counts=countList[layerId]
        predDir=os.path.join(outDir,'layer_{}'.format(str(layerId).zfill(4)))
        headerFile=os.path.join(predDir,'header.json')
        if not os.path.exists(predDir):
            os.makedirs(predDir)
        if os.path.exists(headerFile):
            continue  
        for injId in range(counts):
            fp=os.path.join(predDir,'zfault_{}.json'.format(str(injId).zfill(5)))
            if os.path.exists(fp):
                continue
            fault={
                'injId':injId,
                'layerName':layerName,
                'layerId':layerId,
                'isInjected':False,
                'imagePath':imagePaths[injId],
                'dataformat':dataformat,
                'faultType':faultType,
                'bfm':bfm,
            }      
            with open(fp,'w') as wf:
                json.dump(fault,wf,indent=2)
        header={
            'type':'header',
            'layerName':layerName,
            'flops':flops,
            'flopsProb':flops/totalFlops,
            'totalFlops':totalFlops,
            'layerId':layerId,
            'isInjected':True,
        }
        with open(headerFile,'w') as wf:
            json.dump(header,wf,indent=2)

def test():
    results=ApFiCoCoData.loadCoCoImages()
    imagePaths=results['imagePaths']
    dataformat=ApFiConfig.DT_FP32
    mode=ApFiConfig.MODE_FLOPS
    flopList=[1,2,3]
    genFaults(mode=mode,injs=1000,flopsList=flopList,imagePaths=imagePaths,dataformat=dataformat)
    pass

if __name__=='__main__':
    test()