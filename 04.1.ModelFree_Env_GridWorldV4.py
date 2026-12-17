import numpy as np  # 导入 numpy，用于数组运算和随机采样
import random        # 导入 random，用于随机打乱状态列表


class GridWorld_v4(object):
    """
    GridWorld 环境类（v4 GYM 版本）。

    支持两种初始化方式：
        1. 随机方式：根据行列数、禁区数量、目标数量随机生成地图。
        2. 固定方式：通过 desc 参数传入二维字符列表，固定地图布局。

    各版本的演进：
        - v1：仅支持确定性（deterministic）策略。
        - v2：支持随机（stochastic）策略，策略矩阵 shape==(状态数, 5)，
              第一维表示 state，第二维表示 action，元素为选择该动作的概率；
              同时引入 trajectory（轨迹）概念，可通过 getTrajectoryScore 按策略采样若干步。
              打印策略时，每个 state 只显示概率最大的动作。
        - v3：最终版本，在 trajectory 的每一步中引入 terminal（是否终止）标志；
              轨迹的最后一步以 target state 为终点（而非起点），比 v2 少一步。
        - v4：v3 的 GYM 版本，向下兼容 v3，新增 reset / step 接口：
              step 用动作向前推演一步，reset 将状态重置并返回当前状态。

    动作编号：
        A1(0): 向上；A2(1): 向右；A3(2): 向下；A4(3): 向左；A5(4): 原地不动。

    Attributes:
        stateMap (list[list[int]]): 形状为 (rows, columns) 的二维列表，
            每个位置存储对应状态的全局编号（行优先展开）。
        scoreMap (numpy.ndarray): 形状为 (rows, columns) 的二维数组，
            每个位置存储奖励值：0 表示普通区域，score 表示目标区域，
            forbiddenAreaScore 表示禁止区域。
        score (int): 目标区域（终点）的奖励值，默认为 1。
        forbiddenAreaScore (int): 禁止区域的惩罚值，默认为 -1。
        initState (int): 初始状态的全局编号，reset 时回到该状态。
        nowState (int): 当前所处状态的全局编号，step 时更新。
        terminal (int): 终止标志，0 表示未终止，1 表示已到达目标区域。
        rows (int): 网格行数。
        columns (int): 网格列数。
        forbiddenAreaNums (int): 随机模式下禁止区域的数量。
        targetNums (int): 随机模式下目标区域的数量。
        seed (int): 随机模式下的随机数种子，-1 表示不固定种子。
    """

    stateMap = None          # 状态编号映射表，shape=(rows, columns)，值为全局状态编号 int
    scoreMap = None          # 奖励值地图，shape=(rows, columns)，值为 0 / score / forbiddenAreaScore
    score = 0                # 目标区域的奖励值，int
    forbiddenAreaScore = 0   # 禁止区域的惩罚值，int

    def __init__(self, initState=10, rows=4, columns=5, forbiddenAreaNums=3, targetNums=1,
                 seed=-1, score=1, forbiddenAreaScore=-1, desc=None):
        """
        初始化 GridWorld_v4 环境。

        Args:
            initState (int): 初始状态的全局编号，reset 时回到该状态，默认为 10。
            rows (int): 网格行数，仅在随机模式（desc=None）下生效，默认为 4。
            columns (int): 网格列数，仅在随机模式下生效，默认为 5。
            forbiddenAreaNums (int): 禁止区域数量，仅在随机模式下生效，默认为 3。
            targetNums (int): 目标区域数量，仅在随机模式下生效，默认为 1。
            seed (int): 随机种子，-1 表示不固定，仅在随机模式下生效，默认为 -1。
            score (int): 目标区域的奖励值，默认为 1。
            forbiddenAreaScore (int): 禁止区域的惩罚值，默认为 -1。
            desc (list[list[str]] | None): 固定地图描述，二维字符列表；
                '#' 表示禁止区域，'T' 表示目标区域，其余字符表示普通区域；
                为 None 时使用随机模式，默认为 None。
        """
        self.initState = initState                    # 保存初始状态编号，int
        self.nowState = initState                     # 当前状态初始化为初始状态，int
        self.score = score                            # 保存目标区域奖励值，int
        self.forbiddenAreaScore = forbiddenAreaScore  # 保存禁止区域惩罚值，int
        self.terminal = 0                             # 终止标志，0 表示未终止，int

        # ── 固定地图模式 ──────────────────────────────────────────────────────
        if desc is not None:
            self.rows = len(desc)           # 从 desc 推断行数，int
            self.columns = len(desc[0])     # 从 desc 推断列数，int
            l = []                          # 临时列表，用于构建奖励矩阵，list[list[int]]
            for i in range(self.rows):      # 遍历每一行索引
                tmp = []                    # 当前行的奖励列表，list[int]
                for j in range(self.columns):  # 遍历当前行每一列索引
                    # 根据字符映射奖励值：'#'->惩罚, 'T'->奖励, 其他->0
                    tmp.append(
                        forbiddenAreaScore if desc[i][j] == '#'
                        else score if desc[i][j] == 'T'
                        else 0
                    )
                l.append(tmp)              # 将当前行追加到总列表
            self.scoreMap = np.array(l)    # 转换为 ndarray，shape=(rows, columns)，dtype=int
            # 构建状态编号映射：第 i 行第 j 列的状态编号 = i*columns + j
            self.stateMap = [[i * self.columns + j for j in range(self.columns)]
                             for i in range(self.rows)]  # list[list[int]]，shape=(rows, columns)
            return  # 固定模式初始化完毕，提前返回

        # ── 随机地图模式 ──────────────────────────────────────────────────────
        self.rows = rows                           # 保存行数，int
        self.columns = columns                     # 保存列数，int
        self.forbiddenAreaNums = forbiddenAreaNums  # 保存禁区数量，int
        self.targetNums = targetNums               # 保存目标数量，int
        self.seed = seed                           # 保存随机种子，int

        random.seed(self.seed)  # 设置随机种子，保证可复现性（seed=-1 时不固定）

        # 生成所有状态的全局编号列表，取值范围 [0, rows*columns)，list[int]
        l = [i for i in range(self.rows * self.columns)]
        random.shuffle(l)  # 原地随机打乱，使禁区/目标位置随机分布，返回 None

        self.g = [0 for i in range(self.rows * self.columns)]  # 初始化奖励列表，全为 0，list[int]

        for i in range(forbiddenAreaNums):    # 依次将前 forbiddenAreaNums 个打乱位置设为禁区
            self.g[l[i]] = forbiddenAreaScore  # 对应全局状态编号处赋惩罚值，int

        for i in range(targetNums):  # 依次将紧随禁区之后的 targetNums 个位置设为目标
            # 偏移 forbiddenAreaNums，避免与禁区重叠
            self.g[l[forbiddenAreaNums + i]] = score  # 对应全局状态编号处赋目标奖励值，int

        # 将一维奖励列表重塑为二维数组，shape=(rows, columns)，dtype=int
        self.scoreMap = np.array(self.g).reshape(rows, columns)
        # 构建状态编号映射表，list[list[int]]，shape=(rows, columns)
        self.stateMap = [[i * self.columns + j for j in range(self.columns)]
                         for i in range(self.rows)]

    def show(self):
        """
        在终端可视化当前网格地图，用 Emoji 区分不同类型的格子。

        普通区域显示 ⬜️，禁止区域显示 🚫，目标区域显示 ✅。
        """
        for i in range(self.rows):   # 逐行遍历
            s = ""                   # 当前行的显示字符串，str
            for j in range(self.columns):  # 逐列遍历
                # 构建映射字典：奖励值 -> Emoji 字符，dict[int, str]
                tmp = {0: "⬜️", self.forbiddenAreaScore: "🚫", self.score: "✅"}
                s = s + tmp[self.scoreMap[i][j]]  # 按当前格奖励值拼接对应 Emoji
            print(s)  # 打印当前行

    def getScore(self, nowState, action):
        """
        根据当前状态和动作执行一步交互，返回奖励与下一状态。

        若动作导致越界，则奖励为 -1，下一状态保持不变（原地不动）。

        Args:
            nowState (int): 当前状态的全局编号，取值范围 [0, rows*columns)。
            action (int): 执行的动作编号；0=上, 1=右, 2=下, 3=左, 4=不动。

        Returns:
            tuple[int | float, int]:
                - 第一个元素：执行动作后获得的奖励值（int 或 -1）。
                - 第二个元素：下一个状态的全局编号（int）。
        """
        nowx = nowState // self.columns  # 当前状态的行坐标，int
        nowy = nowState % self.columns   # 当前状态的列坐标，int

        # 坐标合法性检查，越界则打印错误信息
        if nowx < 0 or nowy < 0 or nowx >= self.rows or nowy >= self.columns:
            print(f"coordinate error: ({nowx},{nowy})")
        # 动作合法性检查，动作超出范围则打印错误信息
        if action < 0 or action >= 5:
            print(f"action error: ({action})")

        # 动作偏移量列表：上(-1,0), 右(0,1), 下(1,0), 左(0,-1), 不动(0,0)
        actionList = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)]  # list[tuple[int,int]]

        tmpx = nowx + actionList[action][0]  # 执行动作后的目标行坐标，int
        tmpy = nowy + actionList[action][1]  # 执行动作后的目标列坐标，int

        # 若目标坐标越出网格边界，则返回惩罚 -1 并保持当前状态
        if tmpx < 0 or tmpy < 0 or tmpx >= self.rows or tmpy >= self.columns:
            return -1, nowState  # tuple[int, int]

        # 返回目标格的奖励值和目标格的全局状态编号，tuple[int, int]
        return self.scoreMap[tmpx][tmpy], self.stateMap[tmpx][tmpy]

    def getTrajectoryScore(self, nowState, action, policy):
        """
        按照给定策略从指定状态和动作出发，采样一条完整轨迹直至终止。

        每一步记录 (当前状态, 当前动作, 奖励, 下一状态, 下一动作, 是否终止)，
        到达目标区域（terminal=1）时立即停止采样并返回结果。
        最多采样 1001 步以防死循环。

        Args:
            nowState (int): 起始状态的全局编号，取值范围 [0, rows*columns)。
            action (int): 起始动作编号；0=上, 1=右, 2=下, 3=左, 4=不动。
            policy (list[list[float]]): 策略矩阵，shape=(rows*columns, 5)；
                每行对应一个状态，5 个元素分别为选择各动作的概率，
                且每行概率之和为 1。

        Returns:
            list[tuple[int, int, int, int, int, int]]:
                轨迹列表，每个元素为一个六元组：
                (nowState, nowAction, score, nextState, nextAction, terminal)，
                其中 terminal=1 表示 nextState 为目标区域，0 表示未终止。
        """
        res = []                  # 存储轨迹步骤的列表，list[tuple]
        nextState = nowState      # 下一状态初始化为起始状态，int
        nextAction = action       # 下一动作初始化为起始动作，int

        for i in range(1001):     # 最多采样 1001 步，防止策略在非终止状态无限循环
            nowState = nextState    # 更新当前状态为上一步的下一状态，int
            nowAction = nextAction  # 更新当前动作为上一步的下一动作，int

            # 执行一步交互，获取即时奖励和下一状态
            score, nextState = self.getScore(nowState, nowAction)  # int, int

            # 按策略概率分布随机采样下一动作，p 为长度为 5 的概率数组
            nextAction = np.random.choice(
                range(5),             # 动作空间：0~4，range
                size=1,               # 采样数量为 1，int
                replace=False,        # 不放回采样（实际只取 1 个，无影响），bool
                p=policy[nextState]   # 下一状态对应的动作概率分布，array-like[float]
            )[0]  # 取出标量值，int

            terminal = 0  # 默认未终止，int
            nxtx = nextState // self.columns  # 下一状态的行坐标，int
            nxty = nextState % self.columns   # 下一状态的列坐标，int

            # 若下一状态为目标区域，则标记终止
            if self.scoreMap[nxtx][nxty] == self.score:
                terminal = 1  # 终止标志置 1，int

            # 将当前步信息以六元组形式追加到轨迹列表
            res.append((nowState, nowAction, score, nextState, nextAction, terminal))

            if terminal:  # 到达目标区域时提前返回轨迹，避免继续采样
                return res  # list[tuple[int, int, int, int, int, int]]
        return res  # 超过最大步数后返回已采样结果，list[tuple[int, int, int, int, int, int]]

    def showPolicy(self, policy):
        """
        在终端可视化当前策略，每个格子显示该状态下概率最大的动作对应的 Emoji 箭头。

        普通区域使用常规箭头（⬆️➡️⬇️⬅️🔄），
        禁止区域使用加急双箭头（⏫️⏩️⏬⏪🔄）以示区分，
        目标区域显示 ✅。

        Args:
            policy (list[list[float]]): 策略矩阵，shape=(rows*columns, 5)；
                每行对应一个状态，5 个元素分别为选择各动作的概率。
        """
        columns = self.columns  # 缓存列数，减少属性访问，int
        s = ""                  # 当前行的显示字符串，str

        for i in range(self.rows * self.columns):  # 遍历所有状态的全局编号
            nowx = i // columns   # 当前状态的行坐标，int
            nowy = i % columns    # 当前状态的列坐标，int

            # 目标区域：直接显示 ✅，不显示动作箭头
            if self.scoreMap[nowx][nowy] == self.score:
                s = s + "✅"

            # 普通区域：显示常规方向箭头，取策略中概率最大的动作
            if self.scoreMap[nowx][nowy] == 0:
                tmp = {0: "⬆️", 1: "➡️", 2: "⬇️", 3: "⬅️", 4: "🔄"}  # dict[int, str]
                s = s + tmp[np.argmax(policy[i])]  # argmax 返回最大概率动作编号，int

            # 禁止区域：显示加急双箭头，取策略中概率最大的动作
            if self.scoreMap[nowx][nowy] == self.forbiddenAreaScore:
                tmp = {0: "⏫️", 1: "⏩️", 2: "⏬", 3: "⏪", 4: "🔄"}  # dict[int, str]
                s = s + tmp[np.argmax(policy[i])]  # argmax 返回最大概率动作编号，int

            # 当遍历到当前行最后一列时，打印并重置字符串
            if nowy == columns - 1:
                print(s)  # 打印当前行的策略可视化字符串
                s = ""    # 重置字符串，准备下一行

    def reset(self):
        """
        将环境重置到初始状态。

        此方法会把当前状态设置为初始状态，并将终止标志重置为 0。

        Returns:
            int: 初始状态的全局编号。
        """
        self.nowState = self.initState  # 将当前状态设置为初始状态，int
        self.terminal = 0               # 将终止标志重置为 0，表示环境未终止，int
        return self.nowState            # 返回当前的初始状态，int

    def step(self, action):
        """
        在环境中执行一个动作并返回相应的反馈（GYM 风格接口）。

        此方法根据当前状态和输入的动作，计算下一个状态、奖励和终止标志。

        Args:
            action (int): 要执行的动作编号；0=上, 1=右, 2=下, 3=左, 4=不动。

        Returns:
            tuple[int, int | float, int, int]:
                - nextState (int)：下一状态的全局编号。
                - score (int | float)：本步获得的即时奖励。
                - terminal (int)：终止标志，1 表示已到达目标区域，0 表示未终止。
                - info (int)：额外信息，此处固定为 0，仅为对齐 gym 接口。
        """
        # 调用 getScore，根据当前状态和动作获取奖励和下一状态，int/float, int
        score, nextState = self.getScore(self.nowState, action)

        self.nowState = nextState  # 更新当前状态为下一状态，int
        # 计算下一状态的行、列坐标，int, int
        nxtx, nxty = nextState // self.columns, nextState % self.columns
        # 如果下一状态是目标区域，将终止标志设置为 1，表示环境已终止
        if self.scoreMap[nxtx][nxty] == self.score:
            self.terminal = 1

        # 返回下一状态、奖励、终止标志和额外信息（固定为 0）
        return nextState, score, self.terminal, 0
