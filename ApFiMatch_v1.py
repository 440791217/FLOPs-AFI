#标准的
import os
import json
import numpy as np
import ApFiExcel
import ApFiConfig
import shutil

def calculate_iou(box1, box2):
    """计算两个边界框的IoU（x,y为左上角坐标时）"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # 计算边界框的坐标
    x1_min, y1_min = x1, y1
    x1_max, y1_max = x1 + w1, y1 + h1
    x2_min, y2_min = x2, y2
    x2_max, y2_max = x2 + w2, y2 + h2
    
    # 计算交集区域
    xi_min = max(x1_min, x2_min)
    yi_min = max(y1_min, y2_min)
    xi_max = min(x1_max, x2_max)
    yi_max = min(y1_max, y2_max)
    intersection_area = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)
    
    # 计算并集区域
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - intersection_area
    
    return intersection_area / (union_area + 1e-8)

def test_iou():
    # 测试示例
    box1 = (100, 100, 200, 150)  # 正确预测框
    box2 = (120, 110, 180, 160)  # 故障预测框

    iou = calculate_iou(box1, box2)
    print(f"IoU计算结果: {iou:.4f}")  # 应输出0.7500    

def match_predictions(correct_preds, faulty_preds, iou_threshold):
    """匹配正确预测和故障预测中的目标（x,y为左上角坐标时）"""
    # 函数逻辑不变，仅依赖calculate_iou的正确实现
    matched_pairs = []
    unmatched_correct = []
    unmatched_faulty = faulty_preds.copy()


    for correct_pred in correct_preds:
        box_c=correct_pred['bbox']
        class_c=correct_pred['category_id']
        conf_c=correct_pred['score']
        best_iou = 0
        best_match_idx = -1
        
        for i, faulty_pred in enumerate(unmatched_faulty):
            # box_f, class_f, conf_f = faulty_pred
            box_f= faulty_pred['bbox']
            class_f= faulty_pred['category_id']
            conf_f = faulty_pred['score']
            iou = calculate_iou(box_c, box_f)
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_match_idx = i
        
        if best_match_idx != -1:
            matched_pairs.append((correct_pred, unmatched_faulty[best_match_idx], best_iou))
            # unmatched_faulty.pop(best_match_idx)
            del unmatched_faulty[best_match_idx]
        else:
            unmatched_correct.append(correct_pred)
    
    return matched_pairs, unmatched_correct, unmatched_faulty

def detect_sdc(correct_preds, faulty_preds, iou_threshold):
    """检测YOLO预测中的静默数据损坏（SDC）"""
    # 匹配预测结果
    matched_pairs, unmatched_correct, unmatched_faulty = match_predictions(
        correct_preds, faulty_preds, iou_threshold
    )
    misclass=0
    csdc=0
    fsdc=0
    # 统计各类SDC情况
    sdc_results = {
        'total_targets': len(correct_preds),
        'correct_detections': 0,
        'bounding_box_shift': 0,  # 边界框偏移但类别正确
        'class_mismatch': 0,  # 类别预测错误
        'false_positives': len(unmatched_faulty),  # 误检（故障注入后多出的目标）
        'false_negatives': len(unmatched_correct),  # 漏检（故障注入后丢失的目标）
        'matched_pairs': []  # 存储匹配对的详细信息
    }
    
    # 分析匹配的预测对
    for correct_pred, faulty_pred, iou in matched_pairs:
        # box_c, class_c, conf_c = correct_pred
        # box_f, class_f, conf_f = faulty_pred
        box_c=correct_pred['bbox']
        class_c=correct_pred['category_id']
        conf_c=correct_pred['score']
        box_f= faulty_pred['bbox']
        class_f= faulty_pred['category_id']
        conf_f = faulty_pred['score']
        
        sdc_results['matched_pairs'].append({
            'correct': correct_pred,
            'faulty': faulty_pred,
            'iou': iou,
            'is_correct': class_c == class_f  # 类别是否一致
        })
        if class_c!=class_f:
            misclass+=1
        
        if class_c == class_f:
            sdc_results['correct_detections'] += 1
        else:
            sdc_results['class_mismatch'] += 1
    
    # 计算边界框偏移（类别正确但IoU未达100%）
            

    sdc_results['bounding_box_shift'] = sum(
        1 for pair in sdc_results['matched_pairs'] 
        if pair['is_correct'] and pair['iou'] <iou_threshold
    )

    # fsdc=sum(
    #     1 for pair in sdc_results['matched_pairs'] 
    #     if pair['is_correct'] and pair['iou'] >=iou_threshold and pair['iou']<0.99
    # )
    

    if len(unmatched_faulty)>0 or len(unmatched_correct)>0 or misclass>0:
        csdc=1
    else:
        for matched_pairs in sdc_results['matched_pairs']:
            if not matched_pairs['is_correct']:
                continue
            # print(matched_pairs)
            correct=matched_pairs['correct']
            faulty=matched_pairs['faulty']
            bbox1=correct['bbox']
            bbox2=faulty['bbox']
            score1=correct['score']
            score2=faulty['score']
            nn=0.1
            for i in range(4):
                if abs(bbox1[i]-bbox2[i])>=nn:
                    fsdc=1
                    # print(correct,'---',faulty)
            if abs(score1-score2)>=nn:
                fsdc=1

    
    sdc_results['csdc']=csdc
    sdc_results['fsdc']=fsdc

    return sdc_results

# 示例用法
def analyze_experiment_results(correct_results, faulty_results, iou_threshold=0.7):
    """分析整个实验结果（多幅图像）"""
    all_sdc_stats = []
    total_size=0
    csdc_size=0
    fsdc_size=0

    for id,faulty_result in enumerate(faulty_results):
        imageId=faulty_result['imageId']
        faultInfo=faulty_result['faultInfo']
        predResults=faulty_result['predResults']
        correct_preds = correct_results[imageId]
        sdc_stats = detect_sdc(correct_preds, predResults, iou_threshold)
        all_sdc_stats.append(sdc_stats)
        if sdc_stats['csdc']>0:
            csdc_size+=1
        elif sdc_stats['fsdc']>0:
            fsdc_size+=1
        total_size+=1

    # for img_id in correct_results.keys():
    #     correct_preds = correct_results[img_id]
    #     if img_id not in faulty_results.keys():
    #         continue
    #     faulty_preds = faulty_results[img_id]
    #     sdc_stats = detect_sdc(correct_preds, faulty_preds, iou_threshold)
    #     all_sdc_stats.append(sdc_stats)
    #     if sdc_stats['csdc']>0:
    #         csdc_size+=1
    #     elif sdc_stats['fsdc']>0:
    #         fsdc_size+=1
    #     total_size+=1
    
    # 汇总统计
    avg_sdc_rate = 0 #np.mean([stats['sdc_rate'] for stats in all_sdc_stats])
    total_targets = sum([stats['total_targets'] for stats in all_sdc_stats])
    total_correct = sum([stats['correct_detections'] for stats in all_sdc_stats])
    
    analysisResults={
            "平均SDC率":round(avg_sdc_rate,4),
            "总目标数":total_targets,
            "完全正确检测数":total_correct,
            "边界框偏移但类别正确":sum(s['bounding_box_shift'] for s in all_sdc_stats),
            "类别预测错误":sum(s['class_mismatch'] for s in all_sdc_stats),
            "误检数":sum(s['false_positives'] for s in all_sdc_stats),
            "漏检数":sum(s['false_negatives'] for s in all_sdc_stats),
            'fsdc':fsdc_size,
            'csdc':csdc_size,
            'totalsize':total_size
    }

    print(f"平均SDC率: {avg_sdc_rate:.4f}")
    print(f"总目标数: {total_targets}")
    # print(f"完全正确检测数: {total_correct} ({total_correct/total_targets:.4f})")
    print(f"边界框偏移但类别正确: {sum(s['bounding_box_shift'] for s in all_sdc_stats)}")
    print(f"类别预测错误: {sum(s['class_mismatch'] for s in all_sdc_stats)}")
    print(f"误检数: {sum(s['false_positives'] for s in all_sdc_stats)}")
    print(f"漏检数: {sum(s['false_negatives'] for s in all_sdc_stats)}")
    print(f"fsdc_size: {fsdc_size}")
    print(f"csdc_size: {csdc_size}")
    print(f"totalsize: {total_size}")
    
    return analysisResults


def readResults(dataDir,layerId,conf_threshold):
    # results={}
    results=[]
    fp=os.path.join(dataDir,"faults_l{}.json".format(str(layerId).zfill(3)))
    with open(fp,'r') as rf:
        dataJson=json.load(rf)
        for data in dataJson:
            if 'type' in data.keys() and data['type']=='header':
                continue
            imagePath=data['imagePath']
            imageId=os.path.basename(imagePath).split('.')[0]
            datajson2=[]
            for res in data['results']:
                if res['score']>conf_threshold:
                    datajson2.append(res)
            # results[imageId]={
            #     'faultInfo':data['faultInfo'],
            #     'predResults':datajson2,
            # }
            results.append({
                'faultInfo':data['faultInfo'],
                'predResults':datajson2,
                'imageId':imageId,
            })
    return results

def readGoldenData(dataDir,conf_threshold=None):
    goldenData={

    }
    # print('datadir:',dataDir)
    for data1 in os.listdir(dataDir):
        fp=os.path.join(dataDir,data1)
        imageId=os.path.basename(fp).split('.')[0]
        with open(fp,'r') as rf:
            dataJson1=json.load(rf)
            dataJson2=[]
            for data in dataJson1:
                # print(data)
                if data['score']>=conf_threshold:
                    dataJson2.append(data)
            # print(dataJson)
            goldenData[imageId]=dataJson2

    return goldenData

# def getDataDir(**args):
#     modelName=args['modelName']
#     conf=args['conf']
#     iou=args['iou']
#     dataformat=args['dataformat']
#     cwd=os.getcwd()
#     rootDir=os.path.join(cwd,'ensemble')
#     goldenDir=os.path.join(rootDir,'golden','{}_conf{}_iou{}'.format(modelName,conf,iou))
#     # resultsDir=os.path.join(rootDir,'history','quant32','{}_conf{}_iou{}'
#     #                         .format(modelName,conf,iou))
#     resultsDir=os.path.join(rootDir,'history',dataformat,'{}_conf{}_iou{}'
#                             .format(modelName,conf,iou))
#     # resultsDir=os.path.join(rootDir,'history','float32','{}_conf{}_iou{}'
#                             # .format(modelName,conf,iou))
#     return goldenDir,resultsDir

def matchPerLayer(results,goldenData):
    pass
    

def main(modelName,conf,iou,iou_threshold,conf_threshold=None,dataformat=None):
    global goldenDir,resultDir
    #con,iou,modelName决定结果目录
    # modelName="yolov8n"
    ln=0
    for f in os.listdir(resultDir):
        if 'faults_' in f:
            ln+=1
    layers=[i for i in range(ln)]
    # print(layers)
    # layers=[0]
    # goldenDir,resultDir=getDataDir(modelName=modelName,conf=conf,iou=iou,dataformat=dataformat)
    print('resultDir:',resultDir)
    goldenData=readGoldenData(dataDir=goldenDir,conf_threshold=conf_threshold)#json map,文件名是K值
    # print(len(goldenData))
    dataList=[]
    for layerId in layers:
        print('*'*10+'layerId:{}'.format(layerId)+'*'*10)
        results=readResults(dataDir=resultDir,layerId=layerId,conf_threshold=conf_threshold)
        # print(len(results))
        # matchPerLayer(results=results,goldenData=goldenData)
        analysisResults=analyze_experiment_results(correct_results=goldenData,
                                                   faulty_results=results,iou_threshold=iou_threshold)
        dataList.append([layerId,analysisResults])
        pass
    ###save excel
    header=['网络层索引号','平均SDC率','总目标数','完全正确检测数','边界框偏移但类别正确','类别预测错误','误检数','漏检数',
            'fsdc','csdc','totalsize']
    mylist={}
    for head in header:
        mylist[head]=[]
    for data in dataList:
        layerId=data[0]
        result=data[1]
        for head in header:
            if head=='网络层索引号':
                val=layerId
            else:
                val=result[head]
            mylist[head].append(val)
    print(mylist)
    fileName='{}_conf{}_iou{}_iou_threshold{}_conf_threshold{}'.\
                    format(modelName,conf,iou,iou_threshold,conf_threshold)
    ApFiExcel.toExcelofSheet(fileName=fileName,sheetName='数据汇总',data=mylist,mode='w')



###
modelName=ApFiConfig.modelName
goldenDir='D:\\GitHub\\jstu_ensemble\\flop-apfi\\golden\\{}_conf0.01_iou0.5'.format(modelName)
# resultDir='D:\\GitHub\\jstu_ensemble\\flop-apfi\\history\\yolov8m_float32'
resultDir='D:\\GitHub\\jstu_ensemble\\flop-apfi\\out'
if __name__=='__main__':

    conf_thresholds=[0.8]
    # dataformats=['quant8']
    dataformats=['float32']
    # dataformats=['float32_0']
    # dataformats=['float32_r']
    # dataformats=['float32_max']
    # dataformats=['float32_mid']
    # conf_threshold=0.8
    # iou_threshold=0.7
    iou_threshold=0.95
    iou=0.5
    conf=0.01
    for conf_threshold in conf_thresholds:
                for dataformat in dataformats:
                    main(modelName=modelName,iou=iou,conf=conf,
                        conf_threshold=conf_threshold,iou_threshold=iou_threshold,dataformat=dataformat)