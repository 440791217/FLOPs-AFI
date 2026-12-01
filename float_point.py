import struct

def float_to_ieee754(num, precision='float32'):
    """将浮点数转换为IEEE 754标准的二进制字符串"""
    if precision == 'float32':
        format_char = '>f'  # 32位单精度
        bits = 32
    elif precision == 'float64':
        format_char = '>d'  # 64位双精度
        bits = 64
    else:
        raise ValueError("精度必须是'float32'或'float64'")
    
    try:
        byte_data = struct.pack(format_char, num)
    except struct.error as e:
        raise ValueError(f"无法转换该数值: {e}")
    
    binary_str = ''.join(f'{byte:08b}' for byte in byte_data)
    assert len(binary_str) == bits, f"生成的二进制长度应为{bits}位，实际为{len(binary_str)}位"
    return binary_str

def ieee754_to_float(binary_str):
    """将IEEE 754二进制字符串转换回浮点数"""
    bits = len(binary_str)
    if bits not in (32, 64):
        raise ValueError("二进制字符串必须是32位或64位")
    
    # 确定精度格式
    format_char = '>f' if bits == 32 else '>d'
    
    # 将二进制字符串转换为字节
    bytes_list = []
    for i in range(0, bits, 8):
        byte_str = binary_str[i:i+8]
        bytes_list.append(int(byte_str, 2))
    
    byte_data = bytes(bytes_list)
    
    # 解包为浮点数
    return struct.unpack(format_char, byte_data)[0]

def flip_bit(binary_str, position):
    """
    翻转二进制字符串中指定位置的位（0变1，1变0）
    position: 位位置，从0开始（最左侧为0）
    """
    if position < 0 or position >= len(binary_str):
        raise IndexError(f"位置{position}超出范围（有效范围0-{len(binary_str)-1}）")
    
    # 将字符串转换为列表以便修改
    bits = list(binary_str)
    # 翻转指定位置的位
    bits[position] = '1' if bits[position] == '0' else '0'
    return ''.join(bits)



def main():
    # 示例使用
    original_num = 3.14159
    precision = 'float32'  # 可改为'float64'测试双精度
    
    print(f"原始数值: {original_num}")
    
    # 转换为IEEE 754二进制
    ieee_bin = float_to_ieee754(original_num, precision)
    print(f"IEEE 754二进制 ({len(ieee_bin)}位): {ieee_bin}")
    
    # 指定要翻转的位位置（示例：翻转符号位，32位为0，64位也为0）
    flip_pos = 0  # 可以修改为其他位置测试（0到31或0到63）
    print(f"\n翻转第{flip_pos}位...")
    
    # 执行位翻转
    flipped_bin = flip_bit(ieee_bin, flip_pos)
    print(f"翻转后二进制: {flipped_bin}")
    
    # 转换回浮点数
    flipped_num = ieee754_to_float(flipped_bin)
    print(f"翻转后数值: {flipped_num}")
    
    # 验证翻转后的二进制能否正确还原
    restored_bin = float_to_ieee754(flipped_num, precision)
    print(f"\n验证还原的二进制: {restored_bin}")
    print(f"还原验证: {restored_bin == flipped_bin},值：{ieee754_to_float(restored_bin)}")

if __name__ == "__main__":
    main()
    