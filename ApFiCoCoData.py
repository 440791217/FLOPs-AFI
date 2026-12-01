import ApFiConfig
from ApFiUtils import MyCoco

def loadCoCoImages():
    # 配置数据集 YAML 文件路径
    data_yaml = ApFiConfig.dataYaml
    config=MyCoco.getConfig(data_yaml=data_yaml)
    coco_names=MyCoco.getCoCoNames(config=config)
    name_to_id=MyCoco.getNameToId(config=config)
    imagePaths=MyCoco.getImagePaths(config=config)
    result={
        'imagePaths':imagePaths,
        'coco_names':coco_names,
        'name_to_id':name_to_id,
    }
    return result

def getImagePaths():
    return loadCoCoImages['']

   

def test():
    results=loadCoCoImages()
    print('imagePaths[0]:',results['imagePaths'][0])
    pass

if __name__=='__main__':
    test()