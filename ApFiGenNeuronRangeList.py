
import pandas as pd
import math
import json

def traverse_neurons(filePath):
    totalSize=0
    with open(filePath,'r') as rf:
        jsonData=json.load(rf)
    layerElementMaxs=jsonData['layerElementMaxs']
    layerElementMins=jsonData['layerElementMins']
    with open('neuronRange.c','w') as wf:
        layers=''
        for layerId in range(len(layerElementMaxs)):
            Maxs=layerElementMaxs[layerId]
            if layerId!=0:
                layers+=','
            layers+='neuronLayer{}'.format(layerId)
            valStr=''
            lensize=len(Maxs)
            # lensize=1000*100
            totalSize+=lensize
            # lensize=10
            for id,maxVal in enumerate(Maxs[0:lensize]):
                if id!=0:
                    valStr+=','
                valStr+=str(int(math.ceil(maxVal)))
            wf.write('__device__ const float neuronLayer{}[{}]={}{}{};\n'.format(layerId,lensize,'{',valStr,'}'))
        # layers.strip(',')
        wf.write('__device__ const float *totalChLayers[]={'+layers+'};\n')
        print(totalSize)
            # for id,t in enumerate(Maxs):
            #     wf.write(f'{t}')
            #     if id!=0:
            #         wf.write(',')
            # wf.write('{}\n'.format('}'))

    pass
        
        
if __name__ == "__main__":
    filePath='valueRangeElem12m.json'
    traverse_neurons(filePath=filePath)
    pass