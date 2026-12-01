import pandas as pd
import json
import os

#写多个表
def toExcelofSheet(fileName, sheetName, data):
    df = pd.DataFrame(data)
    if os.path.exists(fileName):
        mode='a'
    else:
        mode='w'
    # 使用 ExcelWriter，mode='a' 表示追加
    with pd.ExcelWriter(
        fileName,
        engine='openpyxl',
        mode=mode
    ) as writer:
        df.to_excel(
            writer,
            sheet_name=sheetName,
            index=False
        )

def toExcel(fileName,data,sheetName='sheet1'):
    df = pd.DataFrame(data)
    df.to_excel('{}.xlsx'.format(fileName), index=False,)
    pass

# if __name__=='__main__':
#         # 从字典创建DataFrame
#     data = {
#         '姓名': ['张三', '李四', '王五'],
#         '年龄': [25, 30, 28],
#         '分数': [85.5, 92.0, 78.3]
#     }
#     toExcel(fileName='test',data=data)

if __name__ == '__main__':
    import os

    data1 = {
        '姓名1': ['张三', '李四', '王五'],
        '年龄': [25, 30, 28],
        '分数': [85.5, 92.0, 78.3]
    }

    data2 = {
        '课程': ['Python', '人工智能'],
        '学分': [3, 2]
    }

    toExcelofSheet('test', '学生信息', data1)
    toExcelofSheet('test', '课程信息', data2)