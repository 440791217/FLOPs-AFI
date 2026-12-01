import float_point
import ApFiConfig

def flipFloatVal(val,position,precision):
    # 转换为IEEE 754二进制
    ieee_bin = float_point.float_to_ieee754(val, precision)
    print(f"IEEE 754二进制 ({len(ieee_bin)}位): {ieee_bin}")
    
    # 指定要翻转的位位置（示例：翻转符号位，32位为0，64位也为0）
    flip_pos = position  # 可以修改为其他位置测试（0到31或0到63）
    print(f"\n翻转第{flip_pos}位...")
    
    # 执行位翻转
    flipped_bin = float_point.flip_bit(ieee_bin, flip_pos)
    print(f"翻转后二进制: {flipped_bin}")
    
    # 转换回浮点数
    flipped_num = float_point.ieee754_to_float(flipped_bin)
    print(f"翻转后数值: {flipped_num}")

    return flipped_num


def test():
    val=3.14
    flipped_num1=flipFloatVal(val,0,ApFiConfig.DT_FP32)
    flipped_num2=flipFloatVal(flipped_num1,0,ApFiConfig.DT_FP32)
    print(f'1:{flipped_num1}')
    print(f'2:{flipped_num2}')

if __name__=='__main__':
    test()