# 导入 random，用于生成随机地图时打乱格子编号
import random

# 导入 numpy，用于数组运算与按概率随机采样动作
import numpy as np

# GridWorld 环境的版本演进说明：
# v1 针对确定性策略；v2 针对随机策略，策略矩阵 shape=(25, 5)：
#     第 0 维是状态，第 1 维是动作，元素是该状态下选该动作的概率；
#     同时引入 trajectory（轨迹）概念，可用 getTrajectoryScore 按策略采样。
# v3 是最终的"采样版"：轨迹里每一步都带"是否终止"标志，
#     且最后一步以目标状态为终点（而不是起点），比 v2 少一步。
# v4 是 v3 的 Gym 风格版本，向下兼容，新增 reset 与 step 接口。
# v5 有两处改进：
#     ① 状态由编号改成 (行, 列) 坐标（reset/step 返回的 state 是 [行, 列]）；
#     ② 通过 action_space 取 4 或 5 切换"能不能原地不动"两种环境；
#     另外修复了若干 bug，并新增了返回地图描述的接口。
# v6（本文件）在 v5 基础上有三处改进：
#     ① 新增 enterForbiddenArea 参数，取 False 时 step 踏入禁止格即终止回合；
#     ② show 改为按地图字符选 emoji，不再依赖奖励值；
#     ③ 随机地图分支也设置 initState / nowState，可以调用 reset / step。


class GridWorld_v6(object):
    """
    GridWorld_v6 类用于创建一个网格世界环境，支持多种配置和操作。

    地图用字符串列表描述：'.' 是普通格，'#' 是禁止格，'T' 是目标格。
    动作编号：0 上、1 右、2 下、3 左、4 原地不动（仅 action_space=5 时有效）。

    属性:
        stateMap (list): 大小为 rows*columns 的二维列表，每个位置存状态编号。
        scoreMap (np.ndarray): shape=(rows, columns)，第 0 维是行，
            第 1 维是列，元素是进入该格的奖励值。
        score (float): 目标区域的得分。
        forbiddenAreaScore (float): 禁止区域的得分。
        moveScore (float): 移动得分。
        hitWallScore (float): 撞墙得分。
        terminal (int): 是否终止的标志，0 未终止，1 已终止。
        action_space (int): 动作空间的大小。
        map_description (list): 地图的描述信息。
        enterForbiddenArea (bool): 踏入禁止格后回合是否继续。
        rows (int): 网格的行数。
        columns (int): 网格的列数。
        initState (list): 初始状态，[行, 列]。
        nowState (list): 当前状态，[行, 列]。
    """
    # 大小为 rows*columns 的 list，每个位置存的是 state 的编号
    stateMap = None
    # 大小为 rows*columns 的数组，每个位置存的是奖励值
    scoreMap = None
    # 目标区域（targetArea）的得分
    score = 0
    # 禁止区域（forbiddenArea）的得分
    forbiddenAreaScore = 0

    def __init__(self, initState=10, rows=4, columns=5, forbiddenAreaNums=3,
                 targetNums=1, seed=-1, score=1, forbiddenAreaScore=-1,
                 hitWallScore=-1, moveScore=0, action_space=5, desc=None,
                 enterForbiddenArea=True):
        """
        初始化 GridWorld_v6 环境。

        参数:
            initState (int): 初始状态的编号，默认为 10。
            rows (int): 网格的行数，默认为 4（给定 desc 时被覆盖）。
            columns (int): 网格的列数，默认为 5（给定 desc 时被覆盖）。
            forbiddenAreaNums (int): 禁止区域的数量，默认为 3。
            targetNums (int): 目标区域的数量，默认为 1。
            seed (int): 随机地图的随机数种子，默认为 -1。
            score (float): 目标区域的得分，默认为 1。
            forbiddenAreaScore (float): 禁止区域的得分，默认为 -1。
            hitWallScore (float): 撞墙的得分，默认为 -1。
            moveScore (float): 移动的得分，默认为 0。
            action_space (int): 动作空间的大小，4（不能原地不动）或
                5（可以原地不动），默认为 5。
            desc (list): 地图的描述信息，字符串列表，默认为 None。
                给定时按它构造固定地图，否则按上面的参数随机生成地图。
            enterForbiddenArea (bool): 默认为 True。为 False 时，
                step 踏入禁止格即终止回合。

        返回:
            None。
        """
        # 保存移动得分
        self.moveScore = moveScore
        # 保存目标格得分
        self.score = score
        # 保存禁止格得分
        self.forbiddenAreaScore = forbiddenAreaScore
        # 保存撞墙得分
        self.hitWallScore = hitWallScore
        # 终止标志，0 表示回合尚未结束
        self.terminal = 0
        # 保存动作空间大小（4 或 5）
        self.action_space = action_space
        # 地图描述，先置空，下面按分支填充
        self.map_description = None
        # 保存踏入禁止格后是否继续回合
        self.enterForbiddenArea = enterForbiddenArea

        # 分支一：给定了地图描述，构造固定地图
        if desc is not None:
            # 直接使用传入的地图描述
            self.map_description = desc
            # 行数 = 描述字符串的个数
            self.rows = len(desc)
            # 列数 = 每行字符串的长度
            self.columns = len(desc[0])
            # 初始状态：把编号拆成 [行, 列]
            self.initState = [initState // self.columns,
                              initState % self.columns]
            # 当前状态从初始状态开始
            self.nowState = self.initState
            # 逐行收集奖励值，score_rows 最终是 rows*columns 的二维 list
            score_rows = []
            # 遍历每一行
            for i in range(self.rows):
                # 当前行的奖励值列表
                tmp = []
                # 遍历当前行的每一列
                for j in range(self.columns):
                    # 根据地图描述设置奖励值：
                    # '#' 是禁止格，'T' 是目标格，其余是普通移动得分
                    tmp.append(forbiddenAreaScore if desc[i][j] == '#'
                               else score if desc[i][j] == 'T'
                               else self.moveScore)
                # 把当前行加入奖励表
                score_rows.append(tmp)
            # 奖励表转成 ndarray，shape=(rows, columns)
            self.scoreMap = np.array(score_rows)
            # 状态编号表：第 (i, j) 格的编号是 i * columns + j
            self.stateMap = [[i * self.columns + j
                              for j in range(self.columns)]
                             for i in range(self.rows)]
            # 固定地图构造完毕，直接返回
            return

        # 分支二：未给定地图描述，随机生成地图
        # 行数
        self.rows = rows
        # 列数
        self.columns = columns
        # 禁止格数量
        self.forbiddenAreaNums = forbiddenAreaNums
        # 目标格数量
        self.targetNums = targetNums
        # 随机种子
        self.seed = seed
        # 初始状态：把编号拆成 [行, 列]，可能恰好落在禁止格或目标格上
        self.initState = [initState // self.columns, initState % self.columns]
        # 当前状态从初始状态开始
        self.nowState = self.initState

        # 用种子初始化随机数，保证地图可复现
        random.seed(self.seed)
        # 所有格子的编号 0 ~ rows*columns-1
        state_ids = [i for i in range(self.rows * self.columns)]
        # 用 shuffle 随机打乱编号顺序
        random.shuffle(state_ids)
        # 先把所有格子的奖励设为普通移动得分
        self.g = [self.moveScore for i in range(self.rows * self.columns)]
        # 打乱后前 forbiddenAreaNums 个编号设为禁止区域
        for i in range(forbiddenAreaNums):
            # 设置禁止进入的区域，奖励为 forbiddenAreaScore
            self.g[state_ids[i]] = forbiddenAreaScore
        # 紧接着的 targetNums 个编号设为目标区域
        for i in range(targetNums):
            # 目标区域的奖励为 score
            self.g[state_ids[forbiddenAreaNums + i]] = score

        # 奖励表转成 ndarray 并 reshape，shape=(rows, columns)
        self.scoreMap = np.array(self.g).reshape(rows, columns)
        # 由奖励表反推出地图描述
        desc = []
        # 遍历每一行
        for i in range(self.rows):
            # 当前行的描述字符串
            s = ""
            # 遍历每一列
            for j in range(self.columns):
                # 奖励值 -> 字符的映射，要求三种奖励值互不相同
                tmp = {self.moveScore: ".",
                       self.forbiddenAreaScore: "#",
                       self.score: "T"}
                # 拼接当前格的字符
                s = s + tmp[self.scoreMap[i][j]]
            # 当前行加入描述
            desc.append(s)
        # 这个是地图的描述信息
        self.map_description = desc
        # 状态编号表：第 (i, j) 格的编号是 i * columns + j
        self.stateMap = [[i * self.columns + j for j in range(self.columns)]
                         for i in range(self.rows)]

    def get_observation_space(self):
        """
        获取观察空间的维度。

        返回:
            int: 观察空间的维度，固定为 2（状态是 [行, 列] 两个数）。
        """
        # 状态是 (行, 列) 两个坐标，所以维度固定为 2
        return 2

    def get_action_space(self):
        """
        获取动作空间的大小。

        返回:
            int: 动作空间的大小，4 或 5。
        """
        # 返回构造时设定的动作个数
        return self.action_space

    def get_map_description(self):
        """
        获取地图的描述信息。

        返回:
            list: 地图的描述信息，字符串列表，'.' 普通、'#' 禁止、'T' 目标。
        """
        # 返回地图描述
        return self.map_description

    def show(self):
        """
        打印网格世界的可视化表示。

        普通格用 ⬜️，禁止格用 🚫，目标格用 ✅。

        返回:
            None。
        """
        # 逐行打印
        for i in range(self.rows):
            # 当前行的字符串
            s = ""
            # 遍历当前行的每一格
            for j in range(self.columns):
                # 地图字符 -> emoji 的映射
                tmp = {'.': "⬜️", '#': "🚫", 'T': "✅"}
                # 拼接当前格的 emoji
                s = s + tmp[self.map_description[i][j]]
            # 打印这一行
            print(s)

    def getScore(self, nowState, action):
        """
        根据当前状态和动作计算得分，并返回下一个状态。

        参数:
            nowState (int): 当前状态的编号。
            action (int): 执行的动作编号。

        返回:
            tuple: (得分, 下一个状态编号)。得分是 float 或 int，
                撞墙时得分为 hitWallScore 且状态不变。
        """
        # 当前状态的行号
        nowx = nowState // self.columns
        # 当前状态的列号
        nowy = nowState % self.columns

        # 坐标越界时打印错误提示
        if (nowx < 0 or nowy < 0
                or nowx >= self.rows or nowy >= self.columns):
            print(f"coordinate error: ({nowx},{nowy})")
        # 动作编号非法时打印错误提示
        if (action < 0 or action >= self.action_space):
            print(f"action error: ({action})")

        # 动作 -> (行变化, 列变化) 的列表：上、右、下、左、不动
        actionList = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)]
        # 执行动作后的行号
        tmpx = nowx + actionList[action][0]
        # 执行动作后的列号
        tmpy = nowy + actionList[action][1]
        # 走出网格边界视为撞墙：得到撞墙惩罚，且停在原地
        if (tmpx < 0 or tmpy < 0
                or tmpx >= self.rows or tmpy >= self.columns):
            return self.hitWallScore, nowState

        # 没撞墙：返回新格子的奖励和新格子的编号
        return self.scoreMap[tmpx][tmpy], self.stateMap[tmpx][tmpy]

    def getTrajectoryScore(self, nowState, action, policy):
        """
        根据提供的策略采样轨迹并计算得分。

        参数:
            nowState (int): 当前状态的编号。
            action (int): 初始动作的编号。
            policy (np.ndarray): shape=(rows*columns, action_space)，
                第 0 维是状态，第 1 维是动作，元素是该状态下选该动作的
                概率，每行和为 1。

        返回:
            list: 轨迹列表，每个元素是一个六元组
                (nowState, nowAction, score, nextState, nextAction,
                terminal)。到达目标即结束，最长 1001 步。
        """
        # 轨迹结果列表
        res = []
        # 下一状态，起始为传入的当前状态
        nextState = nowState
        # 下一动作，起始为传入的初始动作
        nextAction = action

        # 最多走 1001 步，防止策略不收敛时死循环
        for i in range(1001):
            # 本步的状态是上一步算出的下一状态
            nowState = nextState
            # 本步的动作是上一步抽出的下一动作
            nowAction = nextAction

            # 执行动作，得到本步奖励与下一状态编号
            score, nextState = self.getScore(nowState, nowAction)
            # 按策略在下一状态里抽下一个动作，p 是该状态的动作概率分布
            nextAction = np.random.choice(range(self.action_space), size=1,
                                          replace=False,
                                          p=policy[nextState])[0]

            # 终止标志，默认 0
            terminal = 0
            # 下一状态的行、列坐标
            nxtx, nxty = (nextState // self.columns,
                          nextState % self.columns)
            # 进入目标格则终止
            if self.scoreMap[nxtx][nxty] == self.score:
                terminal = 1

            # 记录这一步的六元组
            res.append((nowState, nowAction, score,
                        nextState, nextAction, terminal))

            # 终止则提前返回
            if terminal:
                return res
        # 走满 1001 步仍未终止，也返回已采的轨迹
        return res

    def showPolicy(self, policy):
        """
        可视化策略，用表情符号表示每个状态下的最优动作。

        参数:
            policy (np.ndarray): shape=(rows*columns, action_space)，
                表示每个状态下选择动作的概率分布。

        返回:
            None。
        """
        # 用 emoji 可视化策略：普通可通过区域用普通箭头 ⬆️➡️⬇️⬅️，
        # 若是 forbiddenArea，就用双箭头 ⏫️⏩️⏬⏪ 表示"十万火急"
        # 行数
        rows = self.rows
        # 列数
        columns = self.columns
        # 当前行的输出字符串
        s = ""
        # 按状态编号 0 ~ rows*columns-1 依次处理
        for i in range(self.rows * self.columns):
            # 该状态的行号
            nowx = i // columns
            # 该状态的列号
            nowy = i % columns
            # 目标格：画 ✅
            if (self.scoreMap[nowx][nowy] == self.score):
                s = s + "✅"
            # 普通格：画概率最大动作对应的普通箭头
            if (self.scoreMap[nowx][nowy] == self.moveScore):
                tmp = {0: "⬆️", 1: "➡️", 2: "⬇️", 3: "⬅️", 4: "🔄"}
                s = s + tmp[np.argmax(policy[i])]
            # 禁止格：画概率最大动作对应的双箭头
            if (self.scoreMap[nowx][nowy] == self.forbiddenAreaScore):
                tmp = {0: "⏫️", 1: "⏩️", 2: "⏬", 3: "⏪", 4: "🔄"}
                s = s + tmp[np.argmax(policy[i])]
            # 到达行末：打印这一行并清空
            if (nowy == columns - 1):
                print(s)
                s = ""

    def reset(self):
        """
        重置环境状态并返回初始状态。

        返回:
            list: 初始状态的坐标 [行, 列]。
        """
        # 当前状态回到初始状态
        self.nowState = self.initState
        # 终止标志清零
        self.terminal = 0
        # 返回初始状态
        return self.nowState

    def step(self, action):
        """
        根据给定的动作执行一步环境交互。

        参数:
            action (int): 执行的动作编号。

        返回:
            tuple: (下一个状态, 得分, 是否终止, 额外信息)。
                下一个状态是 [行, 列]（list）；得分是奖励；
                是否终止是 0 或 1（int）；额外信息固定为 0，仅为兼容
                Gym 的四元组接口。
        """
        # 当前 [行, 列] 换成编号，传给 getScore，得到奖励与下一状态编号
        score, nextState = self.getScore(
            self.nowState[0] * self.columns + self.nowState[1], action)

        # 下一状态编号拆成行、列
        nxtx, nxty = nextState // self.columns, nextState % self.columns
        # 下一状态改用 [行, 列] 表示
        nextState = [nxtx, nxty]
        # 更新环境内部的当前状态
        self.nowState = [nxtx, nxty]
        # 进入目标格则终止标志置 1
        if self.scoreMap[nxtx][nxty] == self.score:
            self.terminal = 1

        # 不允许进入禁止区域时，踏入禁止格也终止回合
        if not self.enterForbiddenArea \
                and self.map_description[nxtx][nxty] == '#':
            self.terminal = 1

        # 返回 (下一状态, 奖励, 是否终止, 额外信息)
        return nextState, score, self.terminal, 0
