from ultralytics import YOLO
import os
import json
import itertools
from collections import Counter
import random

AL_VOTER=0
AL_AVERAGE=1
AL_SELECT_CLASSIFY=2
AL_MODE=AL_VOTER

def readResults(modelResultDir):
    resultList=[]
    files=os.listdir(modelResultDir)
    for id,fname in enumerate(files[0:5000]):    
        fp=os.path.join(modelResultDir,fname)
        # print(fp)
        with open(fp,'r') as rf:
            dataJson=json.load(rf)
            dataJson['fileName']=fname
            resultList.append(dataJson)
    return resultList

def calAccuracy(results,id2idResults,valIds):
    totalNum=0
    correctNum=0
    for i,result in enumerate(results):
        predId=result['predId']
        id=result['id']
        if predId<0:
            # print(result)
            continue
        # print('predId:',predId)
        tlist=id2idResults[predId]['list']
        tPredId=tlist[0]
        groudId=valIds[id]
        totalNum+=1
        # print(f"id:{i},predId:{predId},tPredId{tPredId},groudId:{groudId}")
        if(int(tPredId)==int(groudId)):
            correctNum+=1
        # if i%25000==0:
        #     print(f"predId:{result['predId']},groundId:{result['groundId']},top1Id:{result['top1Id']}")
    return correctNum/totalNum,totalNum,correctNum



def extractTop1(resultList,confTh=0):
    results=[]
    for i,dataJson in enumerate(resultList):
        fname=dataJson['fileName']
        id=int(fname.split(".")[0].split('_')[-1])
        id=id-1
        top1Id=dataJson['top1Info']['classId']
        top1Conf=dataJson['top1Info']['classConf']
        if top1Conf>confTh:
            results.append({
                'id':id,
                'predId':top1Id,
                # 'predConf':top1Conf,
            })
    return results

def findMax(data):
    mostFrequentValue=-1
    mostFrequentCount=0
    for key in data.keys():
        count=data[key]
        if count>mostFrequentCount:
            mostFrequentCount=count
            mostFrequentValue=key
    return mostFrequentValue,mostFrequentCount


def evalByVoter(results,confTh=0):
    ids={}
    for i,result in enumerate(results):  
        predId=result['predId']
        predConf=result['predConf']
        # groundId=result['groundId']
        if predConf>confTh:
            if predId not in ids.keys():
                ids[predId]=1
            else:
                ids[predId]+=1
    freqValue,freqCount=findMax(ids)
    # if freqValue==-1:
    #     print(freqValue)
    #     exit(0)
    result={
        'predId':freqValue,      
    }
    return result

def evalByAvg(results,confTh=0):

    for i,result in enumerate(results):
        # print(len(result['all_confidences']))
        if i==0:
            all_confidences=result['all_confidences']
        else:
            for j,t in enumerate(all_confidences):
                all_confidences[j]+=t
    max_value = max(all_confidences)  # 找到最大值：638
    max_index = all_confidences.index(max_value)  # 找到最大值的索引：4
    if max_value>confTh:
        predId=max_index
    else:
        predId=-1
    result={
        'predId':predId,      
    }
    return result



def evalMultiModelsByVoter(totalResults,comb,confTh=0):
    modelName=comb[0]
    predResults=[]
    # totalResults[modelName]['resultList']
    size=len(totalResults[modelName]['resultList'])
    
    for i in range(size):
        results=[]
        for j,modelName in enumerate(comb):
            result=totalResults[modelName]['resultList'][i]
            top1Info=result['top1Info']
            classId=top1Info['classId']
            classConf=top1Info['classConf']
            if j==0:
                classId=random.randint(0,999)
                classConf=0
            results.append({
                'predId':classId,
                'predConf':classConf
            })

        predResult=evalByVoter(results=results,confTh=confTh)
        predResult['id']=i
        predResults.append(predResult)
    return predResults

def evalMultiModelsByAvg(totalResults,comb,confTh=0):
    modelName=comb[0]
    predResults=[]
    # totalResults[modelName]['resultList']
    size=len(totalResults[modelName]['resultList'])
    
    for i in range(size):
        results=[]
        for j,modelName in enumerate(comb):
            result=totalResults[modelName]['resultList'][i]
            all_confidences=result['top5Infos'][0]['all_confidences']
            results.append({
                'all_confidences':all_confidences,
            })

        predResult=evalByAvg(results=results,confTh=confTh)
        predResult['id']=i
        predResults.append(predResult)
    return predResults


def main(confTh=0):
    rp="D:\\GitHub\\jstu_ensemble"
    id2idPath=os.path.join(rp,"classid2classid.json")
    valResultPath=os.path.join("D:\\jsut\\datasets\\ImageNet\\ILSVRC2012_devkit_t12\\data",
                               "ILSVRC2012_validation_ground_truth.txt")
    with open(valResultPath,'r') as rf:
        valIds=rf.readlines()
    with open(id2idPath,'r') as rf:
        id2idResults=json.load(rf)
    modelNames=[
        "yolov8n-cls",
        "yolov8s-cls",
        "yolov8m-cls",
        "yolov8l-cls",
        # "yolov8x-cls",

        "yolo11n-cls",
        "yolo11s-cls",
        "yolo11m-cls",
        "yolo11l-cls",
        # "yolo11x-cls",
        
        # "yolo26n-cls",
        # "yolo26s-cls",
        # "yolo26m-cls",
    ]
    totalResults={

    }
    for modelName in modelNames:
        totalResults[modelName]={}
    for modelName in modelNames:
        modelResultDir=os.path.join(rp,"flop-apfi","doc",modelName,"out")
        resultList=readResults(modelResultDir)
        totalResults[modelName]['resultList']=resultList
    #单边
    print("*"*10+f"Single Model Evaluation-{confTh}."+"*"*10)
    for modelName in modelNames:
        results=extractTop1(resultList=totalResults[modelName]['resultList'],confTh=confTh)
        acc,totalNum,correctNum=calAccuracy(results=results,id2idResults=id2idResults,valIds=valIds)
        print(f"Model:{modelName}|"+f"ACC:{round(acc,2)},totalNum:{totalNum},correctNum:{correctNum}")



    # #多边投票
    print("*"*10+f"Multi Models Evaluation By Voter-{confTh}."+"*"*10)
    for i in [3]:
        combs = itertools.combinations(modelNames, i)
        for comb in list(combs):
            results=evalMultiModelsByVoter(totalResults=totalResults,comb=comb,confTh=confTh)
            acc,totalNum,correctNum=calAccuracy(results=results,id2idResults=id2idResults,valIds=valIds)
            print("Models:",comb,'|'+f"ACC:{round(acc,2)},totalNum:{totalNum},correctNum:{correctNum}")



    # print("*"*10+f"Multi Models Evaluation By AVG-{confTh}."+"*"*10)
    # for i in range(3,min(len(modelNames)+1,4)):
    #     combs = itertools.combinations(modelNames, i)
    #     for comb in list(combs):
    #         results=evalMultiModelsByAvg(totalResults=totalResults,comb=comb,confTh=confTh)
    #         acc,totalNum,correctNum=calAccuracy(results=results,id2idResults=id2idResults,valIds=valIds)
    #         print("Models:",comb,'|'+f"ACC:{round(acc,2)},totalNum:{totalNum},correctNum:{correctNum}")


if __name__=='__main__':
    # hh={
    #     1:2
    # }
    for i in range(4):
        confTh=(i*0.2)
        print(f"confTh Start:{confTh}"+"*"*20)
        main(confTh=confTh)
        print(f"confTh End:{confTh}"+"*"*20)