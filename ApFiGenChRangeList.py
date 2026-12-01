
import pandas as pd
import math
def traverse_excel_sheets(file_path):
    # 读取Excel文件
    xls = pd.ExcelFile(file_path)
    
    layerSize=0
    # 遍历所有sheet
    for sheet_name in xls.sheet_names:   
        layerSize+=1 
    totalClippers=[0]*layerSize
    # 遍历所有sheet
    for id,sheet_name in enumerate(xls.sheet_names):
        print(f"Processing sheet: {sheet_name}")
        layerId=int(sheet_name.split('层')[1])
        df = pd.read_excel(xls, sheet_name=sheet_name)
        chClippers=[]
        totalClippers[layerId]=['CBC',chClippers]
        rowCheck=0
        # 遍历每一行
        for index, row in df.iterrows():
            if pd.isna(row['chId']):
                break
            print(f"行索引: {index}")
            
            # 读取特定列数据
            chId = int(row['chId'])
            maxVal1 = row['maxVal1']
            if (layerId+1)==layerSize:
                #检测层
                if maxVal1>500:
                    minVal1=-22
                else:
                    minVal1=0
                pass
            else:
                minVal1=-0.2784
            maxVal1=round(maxVal1,2)
            minVal1=round(minVal1,2)
            chClippers.append([maxVal1,minVal1])
            if rowCheck!=chId:
                print("Unmatch chId!")
                exit(1)
            else:
                rowCheck+=1
            print("chId:{},maxVal1:{},minVal1:{}".format(chId,maxVal1,minVal1))
    # print(chMaxMap)
    return totalClippers          


#用于统计不同维度数量
def traverse_excel_sheets1(file_path):
    # 读取Excel文件
    xls = pd.ExcelFile(file_path)
    layerSize=0
    # 遍历所有sheet
    for sheet_name in xls.sheet_names:   
        layerSize+=1 
    totalDims=[0]*layerSize
    # 遍历所有sheet
    for id,sheet_name in enumerate(xls.sheet_names):
        print(f"Processing sheet: {sheet_name}")
        layerId=int(sheet_name.split('层')[1])
        df = pd.read_excel(xls, sheet_name=sheet_name)
        dims=[0]*4
        # 遍历每一行
        for index, row in df.iterrows():
            if not pd.isna(row['chId']):
                dims[0]+=1
            if not pd.isna(row['hId']):
                dims[1]+=1            
            if not pd.isna(row['wId']):
                dims[2]+=1
        totalDims[layerId]=(dims)
    with open('dims.c','w') as wf:
        wf.write('__device__ int myDims[][4]={\n')
        for id,dims in enumerate(totalDims):
            print(id,dims)
            wf.write('\t{'+'{},{},{},{}'.format(dims[0],dims[1],dims[2],dims[1]*dims[2])+'},\n')
        wf.write('};')

#用于统计不同通道的幅值范围
def traverse_excel_sheets2(file_path):
    # 读取Excel文件
    xls = pd.ExcelFile(file_path)
    layerSize=0
    # 遍历所有sheet
    for sheet_name in xls.sheet_names:   
        layerSize+=1 
    totalChRange=[0]*layerSize
    # 遍历所有sheet
    for id,sheet_name in enumerate(xls.sheet_names):
        print(f"Processing sheet: {sheet_name}")
        layerId=int(sheet_name.split('层')[1])
        df = pd.read_excel(xls, sheet_name=sheet_name)
        chSize=0
        # 遍历每一行
        for index, row in df.iterrows():
            if pd.isna(row['chId']):
                break
            chSize+=1
        chRange=[0]*chSize
        totalChRange[layerId]=chRange
        for index, row in df.iterrows():
            if pd.isna(row['chId']):
                break
            # 读取特定列数据
            chId = int(row['chId'])
            maxVal1 = math.ceil(row['maxVal1'])
            chRange[chId]=maxVal1
    with open('dimRange.c','w') as wf:
        layers=''
        for id,chRange in enumerate(totalChRange):
            print(id,len(chRange))
            valStr=''
            for i in range(len(chRange)):
                maxVal=chRange[i]
                valStr=valStr+'{}'.format(int(maxVal))
                if (i+1)!=len(chRange):
                    valStr+=','
            wf.write(f'__device__ float chLayer{id}[{i+1}]='+'{'+f'{valStr}'+'};\n')
            layers=layers+f'chLayer{id}'
            if (id+1)!=len(totalChRange):
                layers+=','
        wf.write('__device__ float *totalChLayers[]={'+layers+'};\n')
        
        
if __name__ == "__main__":
    file_path = '8m多表数据汇总.xlsx'
    # traverse_excel_sheets1(file_path)
    traverse_excel_sheets1(file_path)
    # traverse_excel_sheets2(file_path)