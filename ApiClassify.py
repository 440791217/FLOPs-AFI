from ultralytics import YOLO
import os
import json



def main(modelName):
    modelDir="D:\\GitHub\\jstu_ensemble\\flop-apfi\\models"
    valPath="D:\\jsut\\datasets\\ImageNet\\ILSVRC2012_img_val"
    outDir=os.path.join("D:\\GitHub\\jstu_ensemble\\flop-apfi\\doc",modelName.split('.')[0],"out")
    if not os.path.exists(outDir):
        os.makedirs(outDir)
    modelPath=os.path.join(modelDir,modelName)
    model=YOLO(modelPath)
    # print(modelPath)
    # print(len(os.listdir(valPath)))
    for i,fname in  enumerate(os.listdir(valPath)[0:]):
        fin=os.path.join(valPath,fname)
        fout=os.path.join(outDir,fname.split(".")[0]+".json")
        print(fin)
        if os.path.exists(fout):
            continue
        results=model(fin)[0]
        # -------------------------- 核心数据提取 --------------------------
        # 1. 提取预测的类别ID（置信度最高的类别）
        top1_class_id = results.probs.top1  # int类型，如 282（对应猫）
        # print(f"最高置信度类别ID: {top1_class_id}")
        # 2. 提取预测的类别名称
        top1_class_name = results.names[top1_class_id]
        # print(f"最高置信度类别名称: {top1_class_name}")
        # 3. 提取最高置信度分数（0-1之间）
        top1_conf = results.probs.top1conf.item()  # 转为普通float类型
        # print(f"最高置信度分数: {top1_conf:.4f}")
        top1Info={
            "classId":top1_class_id,
            "className":top1_class_name,
            "classConf":float(top1_conf),
        }
        top5Infos=[]


        # 4. 提取Top-K预测结果（比如Top5）
        top5_indices = results.probs.top5  # 前5个类别ID数组
        top5_confs = results.probs.top5conf.cpu().numpy()  # 前5个置信度数组
        # print("\nTop5预测结果:")
        for i, (cls_id, conf) in enumerate(zip(top5_indices, top5_confs)):
            cls_name = results.names[cls_id]
            all_confs = results.probs.data.cpu().numpy()
            conf_list = all_confs.tolist()  

            # print(f"第{i+1}名: {cls_name} (ID:{cls_id}) - 置信度: {conf:.4f}")
            top5Infos.append({
                "id":i,
                "classId":cls_id,
                "className":cls_name,
                "classConf":float(conf),
                "all_confidences": conf_list,
            })
        # 5. 提取所有类别的置信度分数（长度等于模型总类别数，约1000类）
        # all_confs = results.probs.data.cpu().numpy()  # 转为numpy数组
        # print(f"\n所有类别置信度数组长度: {len(all_confs)}")
        # print(f"第{top1_class_id}类的置信度: {all_confs[top1_class_id]:.4f}")
        dataJson={
            "top1Info":top1Info,
            "top5Infos":top5Infos,
        }
        with open(fout,'w') as wf:
            json.dump(dataJson,wf,indent=2)
    
    
    pass


if __name__=='__main__':
    # modelName='yolov8n-cls.pt'
    # modelName='yolov8s-cls.pt'
    # modelName='yolov8m-cls.pt'
    # modelName='yolov8l-cls.pt'
    modelNamse=[
        # 'yolov8n-cls.pt',
        # 'yolov8s-cls.pt',
        # 'yolov8m-cls.pt',
        # 'yolov8l-cls.pt',
        # 'yolov8x-cls.pt'
        # 'yolo11n-cls.pt',
        # 'yolo11s-cls.pt',
        # 'yolo11m-cls.pt',
        # 'yolo11l-cls.pt',
        # 'yolo11x-cls.pt',
        # 'yolo26n-cls.pt',
        # 'yolo26s-cls.pt',
        # 'yolo26m-cls.pt',
        # 'yolo26l-cls.pt',
        # 'yolo26x-cls.pt',
    ]
    for modelName in modelNamse:
        main(modelName=modelName)