# 导入 matplotlib.pyplot，提供画图、子图、保存与显示图片的接口
import matplotlib.pyplot as plt
# 导入 Axes3D，仅用于注册 3D 投影（add_subplot 的 projection='3d' 依赖它）
from mpl_toolkits.mplot3d import Axes3D
# 导入 FancyArrowPatch，用于在格子里画"动作箭头"
from matplotlib.patches import FancyArrowPatch
# 导入 numpy，用于网格坐标生成、argmax、随机抖动等数值运算
import numpy as np


def draw(state_value, policy):
    """
    绘制状态值的 3D 曲面图和 2D 热力图，并在热力图上标注策略信息。

    参数:
        state_value (np.ndarray): 状态价值，shape=(5, 5)，第 0 维是格子的
            行，第 1 维是格子的列，元素是该格的状态价值 v(s)（float）。
        policy (np.ndarray): 每个格子的贪心动作编号，shape=(25,)，
            下标是 行 * 5 + 列，元素取值 0~4（0 上、1 右、2 下、3 左、
            4 不动），用来在热力图上写箭头符号。

    返回:
        None：直接弹出（或在 notebook 中内嵌显示）一张图。
    """
    # 生成从 0 到 5 的 5 个等间距点，作为 3D 曲面的横坐标，shape=(5,)
    x = np.linspace(0, 5, 5)
    # 同样生成纵坐标，shape=(5,)
    y = np.linspace(0, 5, 5)

    # 把一维坐标展开成二维网格，X、Y 的 shape 都是 (5, 5)
    X, Y = np.meshgrid(x, y)

    # 创建一个新的图形窗口
    fig = plt.figure()
    # 添加一个 1 行 2 列的第 1 个子图，并设为 3D 投影
    ax1 = fig.add_subplot(121, projection='3d')
    # 画 3D 曲面：x、y 是格子位置，z 是状态价值；颜色映射用 summer
    ax1.plot_surface(Y, X, state_value, cmap='summer')
    # 设置 3D 子图的标题
    ax1.set_title('3D Plot')

    # 添加 1 行 2 列的第 2 个子图（普通 2D 坐标系）
    ax2 = fig.add_subplot(122)
    # 画 2D 热力图，origin='upper' 表示第 0 行画在最上面
    im = ax2.imshow(state_value, cmap='summer', origin='upper')
    # 设置 2D 子图的标题
    ax2.set_title('2D Heatmap')

    # 在每个格子中央标注状态价值（保留 2 位小数）
    for i in range(len(X)):
        for j in range(len(Y)):
            # 注意 text 的坐标是 (列, 行)，即 (j, i)
            text = ax2.text(j, i, round(state_value[i][j], 2), ha='center',
                            va='center', color='black', alpha=1, fontsize=8)

    # 动作编号 -> 箭头符号：0 上、1 右、2 下、3 左、4 不动
    logos = ['↑', '→', '↓', '←', '○']

    # 在每个格子上叠加贪心动作的箭头符号
    for i in range(len(X)):
        for j in range(len(Y)):
            # policy 是一维的，第 (i, j) 格的下标是 i * 5 + j
            text = ax2.text(j, i, logos[policy[i * 5 + j]], ha='center',
                            va='center', color='pink', alpha=0.6,
                            fontsize=30)
    # 添加颜色条，说明颜色深浅对应的价值大小
    plt.colorbar(im)
    # 显示图形
    plt.show()


def plot_policy(pre_frame_probabilities, now_frame_probabilities,
                trajectory_state_action_score, states_trajectory,
                mpdesc, img_path):
    """
    把"更新前的策略 / 这一局的轨迹 / 更新后的策略"三张格子图画在一起。

    参数:
        pre_frame_probabilities (np.ndarray): 更新前的策略概率，
            shape=(状态数, 动作数)，第 0 维是状态（行 * 列数 + 列），
            第 1 维是动作，元素是该状态选该动作的概率，每行和为 1。
        now_frame_probabilities (np.ndarray): 更新后的策略概率，
            shape 与含义同上。
        trajectory_state_action_score (np.ndarray): 轨迹得分，
            shape=(状态数, 动作数)，元素是该 (状态, 动作) 上的得分
            （累计或平均均可，agent.update 里算出的 loss 即可），
            0 表示没出现过，不画；用于在中间图上标注。
        states_trajectory (list): 这一局走过的状态序列，每个元素是 (x, y)
            坐标（行、列），按时间顺序排列，用来画轨迹箭头。
        mpdesc (list): 地图描述，字符串列表，由 env.get_map_description()
            传入，'.' 普通格、'#' 禁止格、'T' 目标格。
        img_path (str or None): 图片保存路径；为 None 时只显示不保存。

    返回:
        None：保存（可选）并显示一张含三个子图的图。

    注意:
        动作数为 5 时，'stay' 分支引用了本函数中没有定义的 ox、oy，
        会触发 NameError；本项目的 notebook 都用 4 个动作，不会走到这里，
        此处保持原代码不变。

    下面这段是测试代码:
        now_frame_probabilities = np.random.rand(25, 4)
        pre_frame_probabilities = np.random.rand(25, 4)
        trajectory_state_action_score = np.zeros((25, 4))
        mpdesc = [".....", ".##..", "..#..", ".#T#.", ".#..."]
        states = [[1, 2], [1, 3]]
        trajectory_state_action_score[7][1] = -9.7
        trajectory_state_action_score[8][2] = 30
        trajectory_state_action_score[9][2] = -9.9
        plot_policy(pre_frame_probabilities, now_frame_probabilities,
                    trajectory_state_action_score, states, mpdesc,
                    img_path=None)
    """
    # 地图描述的别名
    mp = mpdesc

    # 地图行数
    rows = len(mp)
    # 地图列数
    columns = len(mp[0])

    # 创建 1 行 3 列的子图，整体尺寸 11 x 4 英寸；axs 是长度为 3 的数组
    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(11, 4))

    # 第 1 个子图：更新前的概率
    ax_pre_frame_probabilities = axs[0]
    # 第 2 个子图：这一局的轨迹
    ax_trajectory = axs[1]
    # 第 3 个子图：更新后的概率
    ax_now_frame_probabilities = axs[2]

    # 设置三个子图的标题（用 SimHei 字体，避免中文乱码时仍能显示英文标题）
    ax_pre_frame_probabilities.set_title('pre frame', fontproperties='SimHei',
                                         fontsize=10)
    ax_trajectory.set_title('trajectory', fontproperties='SimHei',
                            fontsize=10)
    ax_now_frame_probabilities.set_title('now frame',
                                         fontproperties='SimHei',
                                         fontsize=10)

    # ===================== 上一帧的概率可视化 =====================

    # 箭头线宽
    arrow_width = 1
    # 动作名称列表，下面按动作数初始化
    actions = None
    # 各动作在格子里的方向向量 (dx, dy)，下面按动作数初始化
    directions = None
    # 偏移量（原代码保留的变量）
    offset = None
    # 箭头起点相对格子中心的偏移
    offset_arraw = None
    # 概率文字相对箭头的偏移
    offset_text = None

    # 根据动作数量（列数）初始化动作列表、偏移量和方向字典
    if len(pre_frame_probabilities[0]) == 5:
        # 5 个动作：上、右、下、左、原地
        actions = ['up', 'right', 'down', 'left', 'stay']
        # 箭头起点偏移
        offset_arraw = 0.1
        # 文字偏移
        offset_text = 0.1
        # 各动作方向向量，y 轴向上为正
        directions = {'up': (0, 0.7), 'right': (0.7, 0), 'down': (0, -0.7),
                      'left': (-0.7, 0), 'stay': (0, 0)}
    else:
        # 4 个动作：上、右、下、左
        actions = ['up', 'right', 'down', 'left']
        # 箭头起点偏移（比 5 动作小，避免箭头挤在一起）
        offset_arraw = 0.04
        # 文字偏移
        offset_text = 0.06
        # 偏移量
        offset = 0.0
        # 各动作方向向量
        directions = {'up': (0, 0.8), 'right': (0.8, 0), 'down': (0, -0.8),
                      'left': (-0.8, 0), 'stay': (0, 0)}

    # 绘制地图网格：按格子类型填色
    mp = mpdesc
    for i in range(rows):
        for j in range(columns):
            # 普通格：白色
            if mp[i][j] == '.':
                color = 'white'
            # 禁止格：黄色
            if mp[i][j] == '#':
                color = '#F5C142'
            # 目标格：青色
            if mp[i][j] == 'T':
                color = '#65FFFF'
            # 添加矩形表示地图格子；y 轴向上，所以第 i 行画在 rows-1-i 处
            ax_pre_frame_probabilities.add_patch(
                plt.Rectangle((j, rows - 1 - i), 1, 1, facecolor=color,
                              edgecolor='black', linewidth=0.2))

    # 绘制水平和垂直的网格线
    for x in range(6):
        ax_pre_frame_probabilities.axhline(x, lw=0.2, color='black',
                                           zorder=0)
        ax_pre_frame_probabilities.axvline(x, lw=0.2, color='black',
                                           zorder=0)

    # 定义箭头起点偏移字典：不同动作的箭头往各自方向错开一点
    offsets_arraw = {
        'up': (0, offset_arraw),
        'right': (offset_arraw, 0),
        'down': (0, -offset_arraw),
        'left': (-offset_arraw, 0),
        'stay': (0, 0)
    }
    # 定义文本偏移字典：概率数字往各自方向错开一点
    offsets_text = {
        'up': (0, offset_text),
        'right': (offset_text, 0),
        'down': (0, -offset_text),
        'left': (-offset_text, 0),
        'stay': (0, 0)
    }
    # 绘制每个格子里每个动作的箭头与概率
    for i in range(rows):
        for j in range(columns):
            for k, action in enumerate(actions):
                # 当前动作的方向向量
                dx, dy = directions[action]

                # 当前 (格子, 动作) 的概率，格子下标 = 行 * 列数 + 列
                prob = pre_frame_probabilities[i * columns + j][k]

                # 当前动作的箭头偏移与文字偏移
                ox_a, oy_a = offsets_arraw[action]
                ox_t, oy_t = offsets_text[action]

                # 默认画灰色细线，长度比例 0.3
                color = "gray"
                arrowstyle = "-"
                len_scale = 0.3
                # 概率最大的动作：画红色带箭头，稍长
                if k == np.array(pre_frame_probabilities[
                        i * columns + j]).argmax():
                    color = "red"
                    arrowstyle = '->'
                    len_scale = 0.37

                if action == 'stay':
                    # 用圆圈表示"原地不动"的动作
                    circle = plt.Circle((j + 0.5, rows - 0.5 - i), 0.1,
                                        color=color, fill=False, linewidth=1)
                    ax_pre_frame_probabilities.add_patch(circle)
                    # 在圆圈旁标注概率（百分数取整）
                    ax_pre_frame_probabilities.text(
                        j + 0.5 + ox, rows - 0.5 - i + oy,
                        f'{prob * 100:.0f}', color=color, ha='center',
                        va='center', fontsize=7)

                # 创建从格子中心附近指向动作方向的箭头，并添加到子图
                arrow = FancyArrowPatch(
                    (j + 0.5 + ox_a, rows - 1 - i + 0.5 + oy_a),
                    (j + 0.5 + dx * len_scale,
                     rows - 1 - i + 0.5 + dy * len_scale),
                    arrowstyle=arrowstyle, mutation_scale=5, lw=arrow_width,
                    color=color)
                ax_pre_frame_probabilities.add_patch(arrow)
                # 在箭头尖端附近添加概率文本（百分数取整）
                ax_pre_frame_probabilities.text(
                    j + 0.5 + ox_a + dx * 0.3 + ox_t,
                    rows - 0.5 - i + oy_a + dy * 0.3 + oy_t,
                    f'{prob * 100:.0f}', color=color, ha='center',
                    va='center', fontsize=7)

    # 设置子图的坐标轴范围（四周留 0.05 的边距）
    ax_pre_frame_probabilities.set_xlim(-0.05, columns + 0.05)
    ax_pre_frame_probabilities.set_ylim(-0.05, rows + 0.05)
    # 设置子图的纵横比为 1:1，格子才是正方形
    ax_pre_frame_probabilities.set_aspect('equal')
    # 隐藏坐标轴
    ax_pre_frame_probabilities.axis('off')

    # ========================= 轨迹绘制 =========================

    # 箭头线宽
    arrow_width = 1
    # 动作列表（轨迹图固定用 5 个动作的名称）
    actions = ['up', 'right', 'down', 'left', 'stay']
    # 动作方向字典
    directions = {'up': (0, 0.7), 'right': (0.7, 0), 'down': (0, -0.7),
                  'left': (-0.7, 0), 'stay': (0, 0)}
    # 绘制地图网格
    for i in range(rows):
        for j in range(columns):
            # 普通格：白色
            if mp[i][j] == '.':
                color = 'white'
            # 禁止格：黄色
            if mp[i][j] == '#':
                color = '#F5C142'
            # 目标格：青色
            if mp[i][j] == 'T':
                color = '#65FFFF'
            # 添加矩形表示地图格子
            ax_trajectory.add_patch(
                plt.Rectangle((j, rows - 1 - i), 1, 1, facecolor=color,
                              edgecolor='black', linewidth=0.2))

    # 绘制水平和垂直的网格线
    for x in range(6):
        ax_trajectory.axhline(x, lw=0.2, color='black', zorder=0)
        ax_trajectory.axvline(x, lw=0.2, color='black', zorder=0)

    # 先画前 250 步（轨迹不足 250 步时画全部）：相邻两个状态连一根箭头
    left = min(len(states_trajectory) - 1, 250)
    for i in range(left):
        # 起点坐标：(列, 反转后的行)，y 轴向上所以行号要反转
        start = states_trajectory[i]
        start = (start[1], rows - 1 - start[0])
        # 终点坐标，处理方式同起点
        end = states_trajectory[i + 1]
        end = (end[1], rows - 1 - end[0])
        # 箭头方向 = 终点 - 起点，再加随机抖动，避免重复路径完全重叠
        dx = end[0] - start[0] + np.random.uniform(-0.15, 0.15)
        dy = end[1] - start[1] + np.random.uniform(-0.15, 0.15)
        # 透明度
        alpha = 0.2
        # 颜色强度（原代码保留的变量，当前未真正用到颜色渐变）
        color_intensity = np.clip(alpha, 0, 1)
        # 箭头颜色固定为黑色
        color = "black"
        # 绘制箭头
        ax_trajectory.arrow(start[0] + 0.5, start[1] + 0.5, dx, dy,
                            head_width=0.1, head_length=0.1, fc=color,
                            ec=color, alpha=0.2)

    # 再画剩余的轨迹（超过 250 步的部分），处理方式与上面完全相同
    for i in range(max(len(states_trajectory) - 250, left),
                   len(states_trajectory) - 1):
        # 起点坐标
        start = states_trajectory[i]
        start = (start[1], rows - 1 - start[0])
        # 终点坐标
        end = states_trajectory[i + 1]
        end = (end[1], rows - 1 - end[0])
        # 带随机抖动的箭头方向
        dx = end[0] - start[0] + np.random.uniform(-0.15, 0.15)
        dy = end[1] - start[1] + np.random.uniform(-0.15, 0.15)
        # 透明度
        alpha = 0.2
        # 颜色强度（未真正使用）
        color_intensity = np.clip(alpha, 0, 1)
        # 箭头颜色
        color = "black"
        # 绘制箭头
        ax_trajectory.arrow(start[0] + 0.5, start[1] + 0.5, dx, dy,
                            head_width=0.1, head_length=0.1, fc=color,
                            ec=color, alpha=0.2)

    # 下面在同一张轨迹图上，叠加每个 (状态, 动作) 的得分标注
    # 箭头线宽
    arrow_width = 1
    # 动作名称列表，按动作数初始化
    actions = None
    # 各动作方向向量
    directions = None
    # 偏移量
    offset = None
    # 箭头起点偏移
    offset_arraw = None
    # 文字偏移
    offset_text = None

    # 根据动作数量（用更新后概率的列数判断）初始化各量
    if len(now_frame_probabilities[0]) == 5:
        # 5 个动作
        actions = ['up', 'right', 'down', 'left', 'stay']
        offset_arraw = 0.1
        offset_text = 0.1
        directions = {'up': (0, 0.7), 'right': (0.7, 0), 'down': (0, -0.7),
                      'left': (-0.7, 0), 'stay': (0, 0)}
    else:
        # 4 个动作
        actions = ['up', 'right', 'down', 'left']
        offset_arraw = 0.04
        offset_text = 0.06
        offset = 0.0
        directions = {'up': (0, 0.8), 'right': (0.8, 0), 'down': (0, -0.8),
                      'left': (-0.8, 0), 'stay': (0, 0)}

    # 定义箭头起点偏移字典
    offsets_arraw = {
        'up': (0, offset_arraw),
        'right': (offset_arraw, 0),
        'down': (0, -offset_arraw),
        'left': (-offset_arraw, 0),
        'stay': (0, 0)
    }
    # 定义文本偏移字典
    offsets_text = {
        'up': (0, offset_text),
        'right': (offset_text, 0),
        'down': (0, -offset_text),
        'left': (-offset_text, 0),
        'stay': (0, 0)
    }
    # 绘制每个格子里每个动作的得分箭头
    for i in range(rows):
        for j in range(columns):
            for k, action in enumerate(actions):
                # 当前动作的方向向量
                dx, dy = directions[action]

                # 当前 (格子, 动作) 的得分
                score = trajectory_state_action_score[i * columns + j][k]

                # 当前动作的箭头偏移与文字偏移
                ox_a, oy_a = offsets_arraw[action]
                ox_t, oy_t = offsets_text[action]

                # 默认画灰色细线
                color = "gray"
                arrowstyle = "-"
                len_scale = 0.3

                # 得分为 0 说明这一局没走过该动作，不画
                if score == 0:
                    continue

                # 要标注的文字
                text_str = ""
                # 把得分限制在 [-99, 99]，避免文字太长
                score = max(-99, score)
                score = min(99, score)

                # 得分为正：红色箭头
                if score > 0:
                    color = "red"
                    arrowstyle = '->'
                    len_scale = 0.37
                    # 大于 10 取整数，否则保留 1 位小数
                    if score > 10:
                        text_str = f'{score:.0f}'
                    else:
                        text_str = f'{score:.1f}'

                # 得分为负：蓝色箭头，文字显示绝对值
                if score < 0:
                    score = -score
                    color = "blue"
                    arrowstyle = '->'
                    len_scale = 0.37
                    if score > 10:
                        text_str = f'{score:.0f}'
                    else:
                        text_str = f'{score:.1f}'

                if action == 'stay':
                    # 用圆圈表示"原地不动"（add_patch 被注释，只标注文字）
                    circle = plt.Circle((j + 0.5, rows - 0.5 - i), 0.1,
                                        color=color, fill=False, linewidth=1)
                    # ax_trajectory.add_patch(circle)
                    ax_trajectory.text(j + 0.5 + ox, rows - 0.5 - i + oy,
                                       text_str, color=color, ha='center',
                                       va='center', fontsize=6, alpha=1)

                # 创建箭头并添加到子图
                arrow = FancyArrowPatch(
                    (j + 0.5 + ox_a, rows - 1 - i + 0.5 + oy_a),
                    (j + 0.5 + dx * len_scale,
                     rows - 1 - i + 0.5 + dy * len_scale),
                    arrowstyle=arrowstyle, mutation_scale=5, lw=arrow_width,
                    color=color, alpha=0.7)
                ax_trajectory.add_patch(arrow)
                # 添加得分文本
                ax_trajectory.text(j + 0.5 + ox_a + dx * 0.3 + ox_t,
                                   rows - 0.5 - i + oy_a + dy * 0.3 + oy_t,
                                   text_str, color=color, ha='center',
                                   va='center', fontsize=6, alpha=1)

    # 设置子图的坐标轴范围
    ax_trajectory.set_xlim(-0.05, columns + 0.05)
    ax_trajectory.set_ylim(-0.05, rows + 0.05)
    # 设置子图的纵横比为 1:1
    ax_trajectory.set_aspect('equal')
    # 隐藏坐标轴
    ax_trajectory.axis('off')

    # ==================== 当前帧的概率可视化 ====================

    # 箭头线宽
    arrow_width = 1
    # 动作名称列表
    actions = None
    # 各动作方向向量
    directions = None
    # 偏移量
    offset = None
    # 箭头起点偏移
    offset_arraw = None
    # 文字偏移
    offset_text = None

    # 根据动作数量初始化动作列表、偏移量和方向字典
    if len(now_frame_probabilities[0]) == 5:
        # 5 个动作
        actions = ['up', 'right', 'down', 'left', 'stay']
        offset_arraw = 0.1
        offset_text = 0.1
        directions = {'up': (0, 0.7), 'right': (0.7, 0), 'down': (0, -0.7),
                      'left': (-0.7, 0), 'stay': (0, 0)}
    else:
        # 4 个动作
        actions = ['up', 'right', 'down', 'left']
        offset_arraw = 0.04
        offset_text = 0.06
        offset = 0.0
        directions = {'up': (0, 0.8), 'right': (0.8, 0), 'down': (0, -0.8),
                      'left': (-0.8, 0), 'stay': (0, 0)}
    # 绘制地图网格
    mp = mpdesc
    for i in range(rows):
        for j in range(columns):
            # 普通格：白色
            if mp[i][j] == '.':
                color = 'white'
            # 禁止格：黄色
            if mp[i][j] == '#':
                color = '#F5C142'
            # 目标格：青色
            if mp[i][j] == 'T':
                color = '#65FFFF'
            # 添加矩形表示地图格子
            ax_now_frame_probabilities.add_patch(
                plt.Rectangle((j, rows - 1 - i), 1, 1, facecolor=color,
                              edgecolor='black', linewidth=0.2))

    # 绘制水平和垂直的网格线
    for x in range(6):
        ax_now_frame_probabilities.axhline(x, lw=0.2, color='black',
                                           zorder=0)
        ax_now_frame_probabilities.axvline(x, lw=0.2, color='black',
                                           zorder=0)

    # 定义箭头起点偏移字典
    offsets_arraw = {
        'up': (0, offset_arraw),
        'right': (offset_arraw, 0),
        'down': (0, -offset_arraw),
        'left': (-offset_arraw, 0),
        'stay': (0, 0)
    }
    # 定义文本偏移字典
    offsets_text = {
        'up': (0, offset_text),
        'right': (offset_text, 0),
        'down': (0, -offset_text),
        'left': (-offset_text, 0),
        'stay': (0, 0)
    }
    # 绘制每个格子里每个动作的箭头与概率
    for i in range(rows):
        for j in range(columns):
            for k, action in enumerate(actions):
                # 当前动作的方向向量
                dx, dy = directions[action]

                # 当前 (格子, 动作) 的概率
                prob = now_frame_probabilities[i * columns + j][k]

                # 当前动作的箭头偏移与文字偏移
                ox_a, oy_a = offsets_arraw[action]
                ox_t, oy_t = offsets_text[action]

                # 默认画灰色细线
                color = "gray"
                arrowstyle = "-"
                len_scale = 0.3
                # 概率最大的动作：红色带箭头
                if k == np.array(now_frame_probabilities[
                        i * columns + j]).argmax():
                    color = "red"
                    arrowstyle = '->'
                    len_scale = 0.37

                if action == 'stay':
                    # 用圆圈表示"原地不动"的动作
                    circle = plt.Circle((j + 0.5, rows - 0.5 - i), 0.1,
                                        color=color, fill=False, linewidth=1)
                    ax_now_frame_probabilities.add_patch(circle)
                    # 标注概率
                    ax_now_frame_probabilities.text(
                        j + 0.5 + ox, rows - 0.5 - i + oy,
                        f'{prob * 100:.0f}', color=color, ha='center',
                        va='center', fontsize=7)

                # 创建箭头并添加到子图
                arrow = FancyArrowPatch(
                    (j + 0.5 + ox_a, rows - 0.5 - i + oy_a),
                    (j + 0.5 + dx * len_scale,
                     rows - 0.5 - i + dy * len_scale),
                    arrowstyle=arrowstyle, mutation_scale=5, lw=arrow_width,
                    color=color)
                ax_now_frame_probabilities.add_patch(arrow)
                # 添加概率文本
                ax_now_frame_probabilities.text(
                    j + 0.5 + ox_a + dx * 0.3 + ox_t,
                    rows - 0.5 - i + oy_a + dy * 0.3 + oy_t,
                    f'{prob * 100:.0f}', color=color, ha='center',
                    va='center', fontsize=7)

    # 设置子图的坐标轴范围
    ax_now_frame_probabilities.set_xlim(-0.05, columns + 0.05)
    ax_now_frame_probabilities.set_ylim(-0.05, rows + 0.05)
    # 设置子图的纵横比为 1:1
    ax_now_frame_probabilities.set_aspect('equal')
    # 隐藏坐标轴
    ax_now_frame_probabilities.axis('off')

    # 如果指定了图片保存路径，保存图片（扩展名缺省时 matplotlib 补 .png）
    if img_path is not None:
        plt.savefig(img_path)
    # 显示图形
    plt.show()
