import scipy.io as sio
from ultralytics import YOLO
import os
import json

def Convert(metaPath,modelNames):
    semantic_annotation = {
        50: "cardigan (dog)",        # 50 → 犬类cardigan
        836: "cardigan (clothes)",   # 836 → 衣物cardigan
        429: "crane (bird)",         # 429 → 鸟类crane
        545: "crane (machine)",      # 545 → 机械crane
        782: "maillot (tights)",     # 782 → 紧身裤maillot
        977: "maillot (tank suit)"   # 977 → 泳衣maillot
    }
    meta = sio.loadmat(metaPath, squeeze_me=True, struct_as_record=False)
    synsets = meta["synsets"]
    leaf_synsets = [s for s in synsets if int(s.num_children) == 0]#过滤多余的节点，不用管
    leaf_synsets = sorted(leaf_synsets, key=lambda x: int(x.ILSVRC2012_ID))
    #构建新的节点
    infos=[]
    for i in range(len(leaf_synsets)):
        s=leaf_synsets[i]
        id=s.ILSVRC2012_ID
        wind=s.WNID
        word=s.words.lower().split(",")[0]
        if id in semantic_annotation.keys():
            word=semantic_annotation[id]
        infos.append([id,wind,word,0])
        # if id==361:
        #     print([id,wind,word,0])
            # exit(0)
        # print(word)
    
    nameMap=[0]*len(modelNames)
    for id1 in range(len(modelNames)):
        name=modelNames[id1].lower().strip().replace("_"," ")
        if id1==264:
            name='cardigan (dog)'
        elif id1==474:
            name='cardigan (clothes)'
        tlist=[]
        tlist1=[]
        for id2 in range(len(infos)):
            info=infos[id2]
            if name == info[2]:
                tlist=info
                info[3]+=1
                tlist1.append(info)
        tmap={
            "id1":id1,
            "name":name,
            "origName":modelNames[id1],
            "list":tlist,
            "tlist1":tlist1,
        }
        nameMap[id1]=tmap

        # if len(tmap['list'])<3:
        #     print(tmap)
        # elif tmap['list'][3]>1:
        #     print("***:",tmap)
        # print(tmap)            
    # print(len(nameMap))
    for t in nameMap:
        if len(t['list'])==0:
            print("a:",t)
        elif t['list'][3]>1:
            print("b:",t)
    for t in infos:
        if t[3]!=1:
            print(t)
    return nameMap

if __name__=='__main__':
    modelName='yolov8x-cls.pt'
    modelDir="D:\\GitHub\\jstu_ensemble\\flop-apfi\\models"
    modelPath=os.path.join(modelDir,modelName)
    model=YOLO(modelPath)
    nameMap=Convert(metaPath=os.path.join("D:\\jsut\\datasets\\ImageNet\\ILSVRC2012_devkit_t12\\data","meta.mat"),modelNames=model.names)
    # exit(0)
    with open("classid2classid.json",'w') as wf:
        json.dump(nameMap,wf,indent=2)
    # print(model.names[230])
    # print(nameMap[230])
    # print(nameMap[230]['list'])
