# 导入 openpyxl 库，用于读写 Excel（.xlsx）文件
import openpyxl
# 从 openpyxl 导入 Image 类，用于把图片插入 Excel 单元格区域
from openpyxl.drawing.image import Image
# 从 openpyxl 导入 PatternFill（单元格填充色）、Alignment（对齐方式）
from openpyxl.styles import PatternFill, Alignment
# 导入 PIL 的 Image 模块（改名为 PILImage，避免与 openpyxl 的 Image 重名），
# 用于读取图片的宽高
from PIL import Image as PILImage


def write_excel(hyperparameters, img_path, bias, xlsx_path,
                highlights=[], gap=1):
    """
    把一组超参数和对应的实验图片写入 Excel，一个实验占一个"模块"。

    每个模块的布局：第 1 列逐行写 "超参数名 = 值"；第 3 列合并成
    一个大单元格，里面放该实验的结果图片。多个实验的模块沿行方向
    依次排开，模块之间空 gap 行。

    参数：
        hyperparameters (dict)：超参数字典，键是超参数名（str），
            值是超参数取值（任意可转成字符串的类型）。
        img_path (str)：要插入的图片文件路径（含扩展名，如 .png）。
        bias (int)：这是第几个模块（从 0 开始的索引）。模块 k 的起始行
            由 k * (超参数个数 + gap) 决定，所以相同 bias 会覆盖旧内容。
        xlsx_path (str)：目标 Excel 文件路径；文件不存在时自动新建，
            存在时在原文件上追加。
        highlights (list[str])：需要高亮成黄色的超参数名列表，
            默认空列表。
        gap (int)：相邻两个模块之间空出的行数，默认 1。

    返回：
        None：结果直接保存到 xlsx_path 指向的文件中。
    """
    # 超参数的个数（int），决定每个模块占多少行
    hyperparameters_cnt = len(hyperparameters)

    try:
        # 尝试打开已有的 Excel 文件，返回工作簿对象 Workbook
        wb = openpyxl.load_workbook(xlsx_path)
        # 取当前活动工作表 Worksheet
        ws = wb.active
    except FileNotFoundError:
        # 文件不存在：提示后新建一个空工作簿
        print(f"The file {xlsx_path} does not exist. "
              f"Creating a new workbook.")
        # 新建工作簿 Workbook
        wb = openpyxl.Workbook()
        # 取新工作簿的活动工作表 Worksheet
        ws = wb.active

    # 当前模块之前已占用的行数（int）：每个模块占
    # "超参数行数 + 间隔行数"，乘以模块索引 bias 得到起始偏移
    row_bias = bias * (hyperparameters_cnt + gap)
    # 当前模块第一行超参数写入的行号（Excel 行号从 1 开始）
    row_num = row_bias + 1
    # 逐个超参数写入第 1 列
    for key, value in hyperparameters.items():
        # 在第 row_num 行第 1 列写入 "名称 = 取值"，返回单元格对象 Cell
        cell = ws.cell(row=row_num, column=1, value=f"{key} = {value}")
        # 垂直方向居中对齐，便于与右侧大图对齐观察
        cell.alignment = Alignment(vertical='center')
        # 需要高亮的超参数，用黄色（F5C142）填充整格背景
        if key in highlights:
            cell.fill = PatternFill(start_color='F5C142',
                                    end_color='F5C142',
                                    fill_type='solid')
        # 行号加 1，写下一个超参数
        row_num += 1

    # 第 1 列的列字母（str），即 'A'
    column_letter = openpyxl.utils.get_column_letter(1)
    # 把第 1 列的列宽设为 30（单位：字符宽度），让超参数文字完整显示
    ws.column_dimensions[column_letter].width = 30

    # 第 3 列的列字母（str），即 'C'，图片放在这一列
    column_letter = openpyxl.utils.get_column_letter(3)
    # 把第 3 列在本模块范围内的所有行合并成一个大单元格，用来放图片
    ws.merge_cells(f'{column_letter}{row_bias + 1}:'
                   f'{column_letter}{row_bias + hyperparameters_cnt}')

    # 用 PIL 打开图片，仅为读取尺寸
    img = PILImage.open(img_path)
    # 图片的宽、高（int，单位：像素）
    img_width, img_height = img.size
    # 按图片宽度设置第 3 列的列宽（经验换算：像素 / 8 约等于字符宽度）
    ws.column_dimensions[column_letter].width = img_width / 1 / 8

    # 逐行设置本模块每一行的行高，使这些行加起来刚好等于图片高度
    for row in range(row_bias + 1, row_bias + len(hyperparameters) + 1):
        # 行高单位是磅（point），像素除以 1.33 约等于磅
        ws.row_dimensions[row].height = (
            img_height / hyperparameters_cnt / 1.33)

    # 用 openpyxl 的 Image 重新加载图片，得到可插入工作表的图片对象
    img = Image(img_path)
    # 图片左上角锚定在合并单元格的左上角，如 'C1'
    img.anchor = f'{column_letter}{1 + row_bias}'
    # 把图片添加到工作表
    ws.add_image(img)

    # 保存工作簿到磁盘（会覆盖同名文件）
    wb.save(xlsx_path)
