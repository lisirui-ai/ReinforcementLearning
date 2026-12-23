"""网格世界的状态价值与策略可视化工具。

动作编号：0 上、1 右、2 下、3 左、4 原地不动。
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
# 导入后会注册 "3d" 投影（旧版 matplotlib 需要）
from mpl_toolkits.mplot3d import Axes3D


def draw(state_value, policy):
    """并排绘制状态价值的三维曲面图和带策略箭头的热力图。

    参数:
        state_value (np.ndarray): 形状 (5, 5)，即 (行数, 列数) 的
            状态价值。
        policy (array-like): 长度 25 的一维序列，按行优先给出每个
            状态的动作编号。
    """
    # 在 [0, 5] 上各取 5 个点作为曲面图的坐标
    x = np.linspace(0, 5, 5)
    y = np.linspace(0, 5, 5)

    # X、Y 的形状均为 (5, 5)
    X, Y = np.meshgrid(x, y)

    fig = plt.figure()
    # 左图：三维曲面。传入顺序为 (Y, X)，即交换两个水平坐标轴
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_surface(Y, X, state_value, cmap='summer')
    ax1.set_title('3D Plot')

    # 右图：热力图，origin='upper' 使第 0 行显示在最上方
    ax2 = fig.add_subplot(122)
    im = ax2.imshow(state_value, cmap='summer', origin='upper')
    ax2.set_title('2D Heatmap')

    # 在每个格子上标注价值（保留两位小数）
    # text() 的前两个参数是 (横坐标=列号, 纵坐标=行号)
    for i in range(len(X)):
        for j in range(len(Y)):
            text = ax2.text(j, i, round(state_value[i][j], 2), ha='center',
                            va='center', color='black', alpha=1, fontsize=8)

    # 动作编号对应的符号
    logos = ['↑', '→', '↓', '←', '○']

    # 叠加策略符号；i * 5 + j 是一维状态编号（列数固定为 5）
    for i in range(len(X)):
        for j in range(len(Y)):
            text = ax2.text(j, i, logos[policy[i*5+j]], ha='center',
                            va='center', color='pink', alpha=0.6, fontsize=30)
    # 添加颜色条
    plt.colorbar(im)
    plt.show()


def plot_policy(pre_frame_probabilities,
                now_frame_probabilities,
                trajectory_state_action_score=None,
                transition_list=[],
                mpdesc=[".....", ".##..", "..#..", ".#T#.", ".#..."],
                img_path=None):
    """绘制三联图：更新前的策略、采样轨迹、更新后的策略。

    参数:
        pre_frame_probabilities (array-like): 更新前的策略，形状
            (状态个数, 动作个数)。
        now_frame_probabilities (array-like): 更新后的策略，形状同上。
        trajectory_state_action_score (np.ndarray | None): 形状
            (状态个数, 动作个数) 的得分，画在中间图上；0 不显示，
            正值为红色，负值为蓝色，绝对值截断到 99。
            None 表示全 0。
        transition_list (list): 经验列表，每个元素为
            (状态 [行, 列], 动作, 奖励, 下一状态 [行, 列])。
        mpdesc (list[str]): 地图描述，"." 普通、"#" 禁区、"T" 目标。
        img_path (str | None): 图片保存路径，None 表示不保存。
    """
    mp = mpdesc

    # 网格的行数和列数
    rows = len(mp)
    columns = len(mp[0])

    # 未传得分时按实际的动作个数（4 或 5）生成全 0 得分，避免下标越界
    if trajectory_state_action_score is None:
        trajectory_state_action_score = np.zeros(
            (rows * columns, len(now_frame_probabilities[0])))

    # 一行三个子图
    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(11, 4))

    ax_pre_frame_probabilities = axs[0]
    ax_trajectory = axs[1]
    ax_now_frame_probabilities = axs[2]

    ax_pre_frame_probabilities.set_title(
        'pre frame', fontproperties='DejaVu Sans', fontsize=10)
    ax_trajectory.set_title(
        'trajectory', fontproperties='DejaVu Sans', fontsize=10)
    ax_now_frame_probabilities.set_title(
        'now frame', fontproperties='DejaVu Sans', fontsize=10)

    ###########################################################################
    # 左图：更新前的策略概率
    ###########################################################################

    arrow_width = 1
    actions = None
    directions = None
    offset = None
    # 箭头起点相对格子中心的偏移量
    offset_arraw = None
    # 概率文字的额外偏移量
    offset_text = None

    # 按动作个数（4 或 5）选择动作列表、偏移量和箭头方向 (dx, dy)
    if len(pre_frame_probabilities[0]) == 5:
        actions = ['up', 'right', 'down', 'left', 'stay']
        offset_arraw = 0.1
        offset_text = 0.1
        directions = {'up': (0, 0.7), 'right': (0.7, 0), 'down': (0, -0.7),
                      'left': (-0.7, 0), 'stay': (0, 0)}
    else:
        actions = ['up', 'right', 'down', 'left']
        offset_arraw = 0.04
        offset_text = 0.06
        offset = 0.0

        directions = {'up': (0, 0.8), 'right': (0.8, 0), 'down': (0, -0.8),
                      'left': (-0.8, 0), 'stay': (0, 0)}

    # 绘制网格底色
    mp = mpdesc
    for i in range(rows):
        for j in range(columns):
            if mp[i][j] == '.':
                color = 'white'
            if mp[i][j] == '#':
                color = '#F5C142'
            if mp[i][j] == 'T':
                color = '#65FFFF'
            # 绘图坐标 y 轴向上，所以第 i 行画在 y = rows - 1 - i
            ax_pre_frame_probabilities.add_patch(plt.Rectangle(
                (j, rows - 1 - i), 1, 1, facecolor=color,
                edgecolor='black', linewidth=0.2))

    # 网格线（范围 0~5 按 5x5 地图写定）
    for x in range(6):
        ax_pre_frame_probabilities.axhline(x, lw=0.2, color='black', zorder=0)
        ax_pre_frame_probabilities.axvline(x, lw=0.2, color='black', zorder=0)

    # 每个动作方向上的箭头起点偏移和文字偏移
    offsets_arraw = {
        'up': (0, offset_arraw),
        'right': (offset_arraw, 0),
        'down': (0, -offset_arraw),
        'left': (-offset_arraw, 0),
        'stay': (0, 0)
    }
    offsets_text = {
        'up': (0, offset_text),
        'right': (offset_text, 0),
        'down': (0, -offset_text),
        'left': (-offset_text, 0),
        'stay': (0, 0)
    }
    # 绘制箭头和概率
    for i in range(rows):
        for j in range(columns):
            for k, action in enumerate(actions):
                dx, dy = directions[action]

                # i * columns + j 是一维状态编号
                prob = pre_frame_probabilities[i*columns+j][k]

                ox_a, oy_a = offsets_arraw[action]
                ox_t, oy_t = offsets_text[action]

                # 默认样式：灰色短线
                color = "gray"
                arrowstyle = "-"
                len_scale = 0.3
                # 概率最大的动作：红色带箭头且稍长
                if k == np.array(
                        pre_frame_probabilities[i*columns+j]).argmax():
                    color = "red"
                    arrowstyle = '->'
                    len_scale = 0.37

                if action == 'stay':
                    # “原地不动”用空心圆表示
                    circle = plt.Circle((j + 0.5, rows - 0.5 - i), 0.1,
                                        color=color, fill=False, linewidth=1)
                    ax_pre_frame_probabilities.add_patch(circle)
                    # 概率以百分数取整显示在圆心处
                    ax_pre_frame_probabilities.text(
                        j + 0.5, rows - 0.5 - i, f'{prob*100:.0f}',
                        color=color, ha='center', va='center', fontsize=7)
                    # 该动作没有方向，跳过下面的箭头绘制
                    continue

                arrow = FancyArrowPatch(
                    (j + 0.5 + ox_a, rows - 1 - i + 0.5 + oy_a),
                    (j + 0.5 + dx * len_scale,
                     rows - 1 - i + 0.5 + dy * len_scale),
                    arrowstyle=arrowstyle, mutation_scale=5, lw=arrow_width,
                    color=color)
                ax_pre_frame_probabilities.add_patch(arrow)
                ax_pre_frame_probabilities.text(
                    j + 0.5 + ox_a + dx * 0.3 + ox_t,
                    rows - 0.5 - i + oy_a + dy * 0.3 + oy_t,
                    f'{prob*100:.0f}', color=color, ha='center', va='center',
                    fontsize=7)

    # 设置显示范围、等比例并隐藏坐标轴
    ax_pre_frame_probabilities.set_xlim(-0.05, columns + 0.05)
    ax_pre_frame_probabilities.set_ylim(-0.05, rows + 0.05)
    ax_pre_frame_probabilities.set_aspect('equal')
    ax_pre_frame_probabilities.axis('off')

    ###########################################################################
    # 中图：采样轨迹与状态动作得分
    ###########################################################################

    arrow_width = 1
    actions = ['up', 'right', 'down', 'left', 'stay']
    directions = {'up': (0, 0.7), 'right': (0.7, 0), 'down': (0, -0.7),
                  'left': (-0.7, 0), 'stay': (0, 0)}

    # 绘制网格底色
    for i in range(rows):
        for j in range(columns):
            if mp[i][j] == '.':
                color = 'white'
            if mp[i][j] == '#':
                color = '#F5C142'
            if mp[i][j] == 'T':
                color = '#65FFFF'
            ax_trajectory.add_patch(plt.Rectangle(
                (j, rows - 1 - i), 1, 1, facecolor=color,
                edgecolor='black', linewidth=0.2))

    for x in range(6):
        ax_trajectory.axhline(x, lw=0.2, color='black', zorder=0)
        ax_trajectory.axvline(x, lw=0.2, color='black', zorder=0)

    # 经验很多时只画最前和最后各至多 250 条，避免图面过密
    left = min(len(transition_list), 250)
    for i in range(left):
        # 元素下标 0 是起点，下标 3 是终点
        start = transition_list[i][0]
        # [行, 列] 换算为绘图坐标 (x, y)
        start = (start[1], rows-1-start[0])
        end = transition_list[i][3]
        end = (end[1], rows-1-end[0])
        # 加随机抖动，使重复走过的路径不完全重叠
        dx = end[0] - start[0] + np.random.uniform(-0.15, 0.15)
        dy = end[1] - start[1] + np.random.uniform(-0.15, 0.15)
        alpha = 0.2
        color_intensity = np.clip(alpha, 0, 1)
        color = "black"
        # 半透明箭头：叠加越多颜色越深，表示该路径走得越频繁
        ax_trajectory.arrow(start[0]+0.5, start[1]+0.5, dx, dy,
                            head_width=0.1, head_length=0.1, fc=color,
                            ec=color, alpha=0.2)

    # 绘制末尾部分；起点取 max 是为了不与前一段重复
    for i in range(max(len(transition_list)-250, left), len(transition_list)):
        start = transition_list[i][0]
        start = (start[1], rows-1-start[0])
        end = transition_list[i][3]
        end = (end[1], rows-1-end[0])
        dx = end[0] - start[0] + np.random.uniform(-0.15, 0.15)
        dy = end[1] - start[1] + np.random.uniform(-0.15, 0.15)
        alpha = 0.2
        color_intensity = np.clip(alpha, 0, 1)
        color = "black"
        ax_trajectory.arrow(start[0]+0.5, start[1]+0.5, dx, dy,
                            head_width=0.1, head_length=0.1, fc=color,
                            ec=color, alpha=0.2)

    # 准备叠加状态动作得分
    arrow_width = 1
    actions = None
    directions = None
    offset = None
    offset_arraw = None
    offset_text = None

    # 动作个数以更新后的策略为准
    if len(now_frame_probabilities[0]) == 5:
        actions = ['up', 'right', 'down', 'left', 'stay']
        offset_arraw = 0.1
        offset_text = 0.1
        directions = {'up': (0, 0.7), 'right': (0.7, 0), 'down': (0, -0.7),
                      'left': (-0.7, 0), 'stay': (0, 0)}
    else:
        actions = ['up', 'right', 'down', 'left']
        offset_arraw = 0.04
        offset_text = 0.06
        offset = 0.0

        directions = {'up': (0, 0.8), 'right': (0.8, 0), 'down': (0, -0.8),
                      'left': (-0.8, 0), 'stay': (0, 0)}

    offsets_arraw = {
        'up': (0, offset_arraw),
        'right': (offset_arraw, 0),
        'down': (0, -offset_arraw),
        'left': (-offset_arraw, 0),
        'stay': (0, 0)
    }
    offsets_text = {
        'up': (0, offset_text),
        'right': (offset_text, 0),
        'down': (0, -offset_text),
        'left': (-offset_text, 0),
        'stay': (0, 0)
    }
    # 绘制得分箭头和数值
    for i in range(rows):
        for j in range(columns):
            for k, action in enumerate(actions):
                dx, dy = directions[action]

                score = trajectory_state_action_score[i*columns+j][k]

                ox_a, oy_a = offsets_arraw[action]
                ox_t, oy_t = offsets_text[action]

                color = "gray"
                arrowstyle = "-"
                len_scale = 0.3

                # 得分为 0 的动作不绘制
                if score == 0:
                    continue

                # 截断到 [-99, 99]，避免文字过长
                text_str = ""
                score = max(-99, score)
                score = min(99, score)

                # 正得分：红色；大于 10 取整，否则保留一位小数
                if score > 0:
                    color = "red"
                    arrowstyle = '->'
                    len_scale = 0.37
                    if score > 10:
                        text_str = f'{score:.0f}'
                    else:
                        text_str = f'{score:.1f}'

                # 负得分：蓝色，显示绝对值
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
                    # “原地不动”只在格子中心显示数值，不画箭头
                    ax_trajectory.text(
                        j + 0.5, rows - 0.5 - i, text_str,
                        color=color, ha='center', va='center', fontsize=6,
                        alpha=1)
                    continue

                arrow = FancyArrowPatch(
                    (j + 0.5 + ox_a, rows - 1 - i + 0.5 + oy_a),
                    (j + 0.5 + dx * len_scale,
                     rows - 1 - i + 0.5 + dy * len_scale),
                    arrowstyle=arrowstyle, mutation_scale=5, lw=arrow_width,
                    color=color, alpha=0.7)
                ax_trajectory.add_patch(arrow)
                ax_trajectory.text(
                    j + 0.5 + ox_a + dx * 0.3 + ox_t,
                    rows - 0.5 - i + oy_a + dy * 0.3 + oy_t,
                    text_str, color=color, ha='center', va='center',
                    fontsize=6, alpha=1)

    ax_trajectory.set_xlim(-0.05, columns + 0.05)
    ax_trajectory.set_ylim(-0.05, rows + 0.05)
    ax_trajectory.set_aspect('equal')
    ax_trajectory.axis('off')

    ###########################################################################
    # 右图：更新后的策略概率（画法与左图相同）
    ###########################################################################

    arrow_width = 1
    actions = None
    directions = None
    offset = None
    offset_arraw = None
    offset_text = None

    if len(now_frame_probabilities[0]) == 5:
        actions = ['up', 'right', 'down', 'left', 'stay']
        offset_arraw = 0.1
        offset_text = 0.1
        directions = {'up': (0, 0.7), 'right': (0.7, 0), 'down': (0, -0.7),
                      'left': (-0.7, 0), 'stay': (0, 0)}
    else:
        actions = ['up', 'right', 'down', 'left']
        offset_arraw = 0.04
        offset_text = 0.06
        offset = 0.0

        directions = {'up': (0, 0.8), 'right': (0.8, 0), 'down': (0, -0.8),
                      'left': (-0.8, 0), 'stay': (0, 0)}

    # 绘制网格底色
    mp = mpdesc
    for i in range(rows):
        for j in range(columns):
            if mp[i][j] == '.':
                color = 'white'
            if mp[i][j] == '#':
                color = '#F5C142'
            if mp[i][j] == 'T':
                color = '#65FFFF'
            ax_now_frame_probabilities.add_patch(plt.Rectangle(
                (j, rows - 1 - i), 1, 1, facecolor=color,
                edgecolor='black', linewidth=0.2))

    for x in range(6):
        ax_now_frame_probabilities.axhline(x, lw=0.2, color='black', zorder=0)
        ax_now_frame_probabilities.axvline(x, lw=0.2, color='black', zorder=0)

    offsets_arraw = {
        'up': (0, offset_arraw),
        'right': (offset_arraw, 0),
        'down': (0, -offset_arraw),
        'left': (-offset_arraw, 0),
        'stay': (0, 0)
    }
    offsets_text = {
        'up': (0, offset_text),
        'right': (offset_text, 0),
        'down': (0, -offset_text),
        'left': (-offset_text, 0),
        'stay': (0, 0)
    }
    # 绘制箭头和概率
    for i in range(rows):
        for j in range(columns):
            for k, action in enumerate(actions):
                dx, dy = directions[action]

                prob = now_frame_probabilities[i*columns+j][k]

                ox_a, oy_a = offsets_arraw[action]
                ox_t, oy_t = offsets_text[action]

                color = "gray"
                arrowstyle = "-"
                len_scale = 0.3
                if k == np.array(
                        now_frame_probabilities[i*columns+j]).argmax():
                    color = "red"
                    arrowstyle = '->'
                    len_scale = 0.37

                if action == 'stay':
                    # “原地不动”用空心圆表示
                    circle = plt.Circle((j + 0.5, rows - 0.5 - i), 0.1,
                                        color=color, fill=False, linewidth=1)
                    ax_now_frame_probabilities.add_patch(circle)
                    ax_now_frame_probabilities.text(
                        j + 0.5, rows - 0.5 - i, f'{prob*100:.0f}',
                        color=color, ha='center', va='center', fontsize=7)
                    # 该动作没有方向，跳过下面的箭头绘制
                    continue

                arrow = FancyArrowPatch(
                    (j + 0.5 + ox_a, rows - 0.5 - i + oy_a),
                    (j + 0.5 + dx * len_scale,
                     rows - 0.5 - i + dy * len_scale),
                    arrowstyle=arrowstyle, mutation_scale=5, lw=arrow_width,
                    color=color)
                ax_now_frame_probabilities.add_patch(arrow)
                ax_now_frame_probabilities.text(
                    j + 0.5 + ox_a + dx * 0.3 + ox_t,
                    rows - 0.5 - i + oy_a + dy * 0.3 + oy_t,
                    f'{prob*100:.0f}', color=color, ha='center', va='center',
                    fontsize=7)

    ax_now_frame_probabilities.set_xlim(-0.05, columns + 0.05)
    ax_now_frame_probabilities.set_ylim(-0.05, rows + 0.05)
    ax_now_frame_probabilities.set_aspect('equal')
    ax_now_frame_probabilities.axis('off')

    # savefig 必须在 show 之前调用，否则可能保存出空白图
    if img_path is not None:
        plt.savefig(img_path)
    plt.show()
