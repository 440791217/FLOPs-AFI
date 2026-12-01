from ultralytics import YOLO
import torch
import ApFiConfig

# 为每个模块注册钩子
hooks = []
    # 存储每层信息的列表
layer_info = []

# 手动实现常用层的FLOPs计算函数，增加错误处理
def count_conv2d(module, input, output):
    """计算卷积层的FLOPs"""
    try:
        # 输入特征图尺寸 (N, C_in, H_in, W_in)
        N, C_in, H_in, W_in = input[0].size()
        # 输出特征图尺寸 (N, C_out, H_out, W_out)
        C_out, H_out, W_out = output.size(1), output.size(2), output.size(3)
        
        # 处理卷积核尺寸（可能是整数）
        if isinstance(module.kernel_size, (tuple, list)):
            K_h, K_w = module.kernel_size
        else:
            K_h = K_w = module.kernel_size
            
        # 计算量: N * C_out * H_out * W_out * C_in * K_h * K_w / 分组数
        flops = N * C_out * H_out * W_out * C_in * K_h * K_w // module.groups
        return flops
    except Exception as e:
        print(f"卷积层计算错误: {e}")
        return 0

def count_bn(module, input, output):
    """计算批归一化层的FLOPs"""
    try:
        # 每个元素需要2次操作(减均值、除标准差)
        return input[0].numel() * 2
    except Exception as e:
        print(f"批归一化层计算错误: {e}")
        return 0

def count_relu(module, input, output):
    """计算ReLU激活层的FLOPs"""
    try:
        # 每个元素1次比较操作
        return input[0].numel()
    except Exception as e:
        print(f"激活层计算错误: {e}")
        return 0

def count_maxpool(module, input, output):
    """计算池化层的FLOPs"""
    try:
        N, C, H_in, W_in = input[0].size()
        
        # 处理池化核尺寸（可能是整数）
        if isinstance(module.kernel_size, (tuple, list)):
            K_h, K_w = module.kernel_size
        else:
            K_h = K_w = module.kernel_size
            
        # 每个输出元素需要K_h*K_w次比较
        return N * C * output.size(2) * output.size(3) * K_h * K_w
    except Exception as e:
        print(f"池化层计算错误: {e}")
        return 0



# 定义钩子函数
def hook_fn(module, input, output, name):
    global layer_info
    # 计算FLOPs
    if isinstance(module, torch.nn.Conv2d):
        flops = count_conv2d(module, input, output)
    elif isinstance(module, torch.nn.BatchNorm2d):
        flops = count_bn(module, input, output)
    elif isinstance(module, (torch.nn.ReLU, torch.nn.LeakyReLU, torch.nn.SiLU)):
        flops = count_relu(module, input, output)
    elif isinstance(module, (torch.nn.MaxPool2d, torch.nn.AvgPool2d, torch.nn.AdaptiveAvgPool2d)):
        flops = count_maxpool(module, input, output)
    else:
        # 可以在这里添加其他层类型的支持
        flops = 0
    
    # 计算参数数量
    params = sum(p.numel() for p in module.parameters())
    
    layer_info.append({
        'name': name,
        'flops': flops,
        'params': params
    })



def main(modelName,modelPath):
    global layer_info,hooks
    layer_info=[]
    layer_info_map={}
    hooks=[]
    my_layer_info=[]
    # 加载模型
    model = YOLO(modelPath)
    model.eval()
    model_to_analyze = model.model
    # print(model_to_analyze)
    # exit(0)
    act_id=0
    for name, module in model_to_analyze.named_modules():
        if name != '':  # 排除根模块
            # if 'model.0.act' in name:
            #     name=name+'.{}'.format(act_id)
            #     act_id+=1
            # 使用lambda捕获当前name值
            hook = module.register_forward_hook(
                lambda m, i, o, n=name: hook_fn(m, i, o, n)
            )
            hooks.append(hook)
        # print(name)
    # exit(0)
    # 定义输入
    input_tensor = torch.randn(1, 3, 640, 640)
    # 执行一次前向传播以触发钩子
    with torch.no_grad():
        model_to_analyze(input_tensor)

    # 移除钩子
    for hook in hooks:
        hook.remove()

    # 打印结果
    print("{}各层FLOPs统计:".format(modelName))
    print("="*70)
    print(f"{'层名称':<50} | {'FLOPs (GFLOPs)':<15} | {'参数 (M)':<10}")
    print("-"*70)

    total_flops = 0
    total_params = 0

    layer_flops=[]
    layer_names=[]
    layerSet=set()
    for info in layer_info:
        infoName=info['name']
        layerId=infoName.split('.')[1]
        layerSet.add(layerId)
    for i in range(len(layerSet)):
        layer_flops.append({'flops':0,'params':0})
        layer_names.append('')

    layerId=0
    for info in layer_info:
        infoName=info['name']
        if 'model.0.act' not in infoName:
            layerId=int(infoName.split('.')[1])
        elif 'bn' in infoName:
            continue
        flops_g = info['flops'] / 1e9*2
        params_m = info['params'] / 1e6

        # if 'model.22' in info['name']:
        print(f"{info['name']:<50} | {flops_g:<15.4f} | {params_m:<10.4f}")
        total_flops += info['flops']
        total_params += info['params']
        layer_flops[layerId]['flops']+=flops_g
        layer_names[layerId]=info['name']
        #
        layer_info_map[infoName]={}
        layer_info_map[infoName]['flops']=info['flops']
        layer_info_map[infoName]['flops']=info['params']

    total_flops=total_flops*2
    # print("-"*30+modelName+"-"*30)
    print("-"*100)
    print("{:<10}|{:<10}|{:<10}".format('layerId','name','flops'))
    for id,flops in enumerate(layer_flops):
        name=layer_names[id]
        flops=round(flops['flops'],3)
        print("{:<10}|{:<10}|{:<10}".format(id,name,flops))
    print("-"*100)
    print(f"总FLOPs: {total_flops/1e9:.4f} GFLOPs")
    print("-"*100)

    # for info in layer_info:
    #     print(info)

    return layer_flops
    # return layer_flops,layer_info


    # print(f"总参数: {total_params/1e6:.4f} M")

if __name__ =='__main__':
    modelName='yolov12m'
    modelPath='D:\\GitHub\\jstu_ensemble\\ensemble\\models\\{}.pt'.format(modelName)
    main(modelName=modelName,modelPath=modelPath)