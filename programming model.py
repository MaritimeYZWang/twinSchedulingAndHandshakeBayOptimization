import numpy as np
import pandas as pd
import xlwt
import matplotlib.pyplot as plt
from docplex.mp.model import Model
import time
import cplex
mDir = 'D:\\yzwang\\PROBLEM\\ASC_Scheduling\\TwinASC-Handshake\\data\input\\'
csfont = {'fontname':'Times New Roman'}



class TwinASC_handshake_opti:
    def __init__(self):
        self.mData = {}

    def data(self, N, ASC, Name):
        dataset = pd.read_excel(mDir + 'handshakeBay.xlsx', sheet_name=Name, skiprows=0)
        df = pd.DataFrame(dataset)
        J = list(df['N'].values)[0:N]   # 任务
        Type = list(df['Type'].values)[0:N]   # 任务类型 1:进口（卸船）;0:出口（装船）
        O = list(df['O'].values)[0:N]   #起始位置
        D = list(df['D'].values)[0:N]   #目标位置
        N_U = [i-1 for i in J if Type[i-1] == 1]
        N_L = [i-1 for i in J if Type[i-1] == 0]
        B = 40
        K = 2

        return B, K, ASC, O, D, N_U, N_L

    def model_basic_import(self, N, K, B, ASC, O, D):
        m = Model("TwinASC_basic")

        a = m.integer_var_matrix(N, K, name="a")  # 由起重机k执行的任务i的初始贝位
        d = m.integer_var_matrix(N, K, name="d")  # 由起重机k执行的任务i的目标贝位
        s = m.integer_var_matrix(N, K, name="s")  # 起重机k执行任务i的开始时间
        e = m.integer_var_matrix(N, K, name="e")  # 起重机k执行任务i的结束时间
        x = m.binary_var_cube(N, N, K, name="x")  # 起重机k执行完任务i后立即执行任务j
        z = m.continuous_var(name="z")

        M1 = 2 * N * B * ASC['TM'] + 2 * N * ASC['TH']

        m.minimize(z)
        m.add_constraints(z >= e[i, k] for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for j in range(N)) <= 1 for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for i in range(N)) <= 1 for j in range(N) for k in range(K))
        m.add_constraint(m.sum(x[i, j, 0] for i in range(N) for j in range(N)) == N - 1)

        m.add_constraints(e[i, 0] >= s[i, 0] + (d[i, 0] - a[i, 0]) * ASC['TM'] + 2 * ASC['TH'] for i in range(N))
        m.add_constraints(
            s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1) for i in range(N) for j in
            range(N) for k in range(K))
        m.add_constraints(e[i, k] >= s[i, k] for i in range(N) for k in range(K))
        m.add_constraints(a[i, 0] == O[i] for i in range(N))
        m.add_constraints(d[i, 0] == D[i] for i in range(N))

        # m.parameters.timelimit = 120                 # 最大求解时间
        # m.parameters.mip.tolerances.mipgap = 0.1      # best integer 与 best bound之间的GAP
        solution = m.solve(log_output=True)
        TB = []
        if solution:
            # m.print_solution()
            obj = m.objective_value
            for i in range(N):
                for j in range(N):
                    for k in range(K):
                        if x[i, j, k].solution_value >= 0.5:
                            print(k, i, j)

            for i in range(N):
                if s[i, 0].solution_value >= 0:
                    TS = s[i, 0].solution_value
                    TE = e[i, 0].solution_value
                    CA = a[i, 0].solution_value
                    PD = d[i, 0].solution_value
                    print((i, '*', TS, TE, CA, PD))
                    TB.append((i, '*', TS, TE, CA, PD))

            order_s = []
            for i in range(N):
                for j in range(N):
                    if x[i, j, 0].solution_value == 1:
                        order_s.append((i, j))

            s_order = [i for i in order_s[0]]
            while len(s_order) != N:
                for i in range(1, len(order_s)):
                    if order_s[i][0] == s_order[-1]:
                        s_order.append(order_s[i][1])
                    elif order_s[i][1] == s_order[0]:
                        s_order.insert(0, order_s[i][0])

            return TB, obj, s_order

        else:
            print("The model is infeasible!")
    def model_basic_hybrid(self, N, K, B, ASC, O, D, N_U, N_L):
        m = Model("TwinASC_basic")

        a = m.integer_var_matrix(N, K, name="a")  # 由起重机k执行的任务i的初始贝位
        d = m.integer_var_matrix(N, K, name="d")  # 由起重机k执行的任务i的目标贝位
        s = m.integer_var_matrix(N, K, name="s")  # 起重机k执行任务i的开始时间
        e = m.integer_var_matrix(N, K, name="e")  # 起重机k执行任务i的结束时间
        x = m.binary_var_cube(N, N, K, name="x")  # 起重机k执行完任务i后立即执行任务j
        p = m.binary_var_matrix(N, N, name="p")  # 先卸载的集装箱i 在后装载集装箱j的左侧，即d_ki <= a_kj

        z = m.continuous_var(name="z")

        M1 = 2 * N * B * ASC['TM'] + 2 * N * ASC['TH']
        M3 = B

        m.minimize(z)
        m.add_constraints(z >= e[i, k] for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for j in range(N)) <= 1 for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for i in range(N)) <= 1 for j in range(N) for k in range(K))
        m.add_constraint(m.sum(x[i, j, 0] for i in range(N) for j in range(N)) == N - 1)

        for i in range(N):
            if i in N_U:
                m.add_constraint(e[i, 0] >= s[i, 0] + (d[i, 0] - a[i, 0]) * ASC['TM'] + 2 * ASC['TH'])
            elif i in N_L:
                m.add_constraint(e[i, 0] >= s[i, 0] + (a[i, 0] - d[i, 0]) * ASC['TM'] + 2 * ASC['TH'])

        for k in range(K):
            for j in range(N):
                for i in N_L:       # 先 装 再 卸或装
                    m.add_constraint(s[j, k] >= e[i, k] + (a[j, k] - d[i, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1))
                for i in N_U:       # 先卸
                    if j in N_U:    # 再卸
                        m.add_constraint(s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1))
                    elif j in N_L:  # 再装
                        m.add_constraint(s[j, k] >= e[i, k] + (a[j, k] - d[i, k]) * ASC['TM'] + M1 * (x[i, j, k] + p[i, j] - 2))        # pij=1,卸i 在 装j 的左侧
                        m.add_constraint(s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] - M1 * p[i, j] + M1 * (x[i, j, k] - 1))   # pij=0,卸i 在 装j 的右侧

        m.add_constraints(d[i, 0] <= a[j, 0] + (1 - p[i, j]) * M3 for i in N_U for j in N_L)
        m.add_constraints(d[i, 0] >= a[j, 0] - p[i, j] * M3 for i in N_U for j in N_L)


        m.add_constraints(e[i, k] >= s[i, k] for i in range(N) for k in range(K))
        m.add_constraints(a[i, 0] == O[i] for i in range(N))
        m.add_constraints(d[i, 0] == D[i] for i in range(N))

        m.parameters.timelimit = 900                 # 最大求解时间
        # m.parameters.mip.tolerances.mipgap = 0.1      # best integer 与 best bound之间的GAP
        solution = m.solve(log_output=True)
        TP, TC = [], []

        if solution:
            print(solution)
            # m.print_solution()
            obj = m.objective_value
            # for i in range(N):
            #     for j in range(N):
            #         for k in range(K):
            #             if x[i, j, k].solution_value >= 0.5:
            #                 print(k, i, j)
            for i in range(N):
                if s[i, 1].solution_value >= 0:
                    TS = s[i, 1].solution_value
                    TE = e[i, 1].solution_value
                    CA = a[i, 1].solution_value # 起始贝位
                    PD = d[i, 1].solution_value # 目标贝位
                    # print((i, '*', TS, TE, CA, PD))
                    TC.append((i, '*', TS, TE, CA, PD))



            for i in range(N):
                if s[i, 0].solution_value >= 0:
                    TS = s[i, 0].solution_value
                    TE = e[i, 0].solution_value
                    CA = a[i, 0].solution_value # 起始贝位
                    PD = d[i, 0].solution_value # 目标贝位
                    # print((i, '*', TS, TE, CA, PD))
                    TP.append((i, '*', TS, TE, CA, PD))

            order_s = []
            for i in range(N):
                for j in range(N):
                    if x[i, j, 0].solution_value == 1:
                        order_s.append((i, j))

            s_order = [i for i in order_s[0]]
            while len(s_order) != N:
                for i in range(1, len(order_s)):
                    if order_s[i][0] == s_order[-1]:
                        s_order.append(order_s[i][1])
                    elif order_s[i][1] == s_order[0]:
                        s_order.insert(0, order_s[i][0])
            print(TP, TC)

            return TP, obj, s_order

        else:
            print("The model is infeasible!")


    def model_fixed_import(self, N, K, B, ASC, O, D):
        m = Model("TwinASC_fixed")

        a = m.integer_var_matrix(N, K, name="a")  # 由起重机k执行的任务i的初始贝位
        d = m.integer_var_matrix(N, K, name="d")  # 由起重机k执行的任务i的目标贝位
        s = m.integer_var_matrix(N, K, name="s")  # 起重机k执行任务i的开始时间
        e = m.integer_var_matrix(N, K, name="e")  # 起重机k执行任务i的结束时间
        x = m.binary_var_cube(N, N, K, name="x")  # 起重机k执行完任务i后立即执行任务j
        y = m.binary_var_dict(N, name="y")              # 表示任务i进行接力
        u = m.binary_var_matrix(N, N, name="u")         # 起重机s在起重机l执行完任务i后执行任务j
        z = m.continuous_var(name="z")
        w = m.integer_var(min(O) + 1, max(D) - 1, name="w")  ## fixed handshake


        M1 = 2 * N * B * ASC['TM'] + 2 * N * ASC['TH']
        M2 = 2 * N * B * ASC['TM'] + N * (2 * ASC['TH'] + ASC['TD'])
        M3 = B

        m.minimize(z)
        m.add_constraints(z >= e[i, k] for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for j in range(N)) <= 1 for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for i in range(N)) <= 1 for j in range(N) for k in range(K))
        m.add_constraint(m.sum(x[i, j, 0] for i in range(N) for j in range(N)) == N - 1)
        m.add_constraint(m.sum(x[i, j, 1] for i in range(N) for j in range(N)) == m.sum(y[i] for i in range(N)) - 1)


        m.add_constraints(e[i, 0] >= s[i, 0] + (d[i, 0] - a[i, 0]) * ASC['TM'] + 2 * ASC['TH'] for i in range(N))
        m.add_constraints(e[i, 1] >= s[i, 1] + (d[i, 1] - a[i, 1]) * ASC['TM'] + 2 * ASC['TH'] + M1 * (y[i] - 1) for i in range(N))
        # m.add_constraints(e[i, 1] >= s[i, 1] for i in range(N))
        m.add_constraints(s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1) for i in range(N) for j in range(N) for k in range(K))

        m.add_constraints(s[j, 1] >= e[i, 0] + ASC['TD'] + M2 * (u[i, j] - 1) for i in range(N) for j in range(N))
        m.add_constraints(e[i, 0] >= s[j, 1] + ASC['TD'] + 2 * ASC['TH'] - M2 * u[i, j] for i in range(N) for j in range(N))
        m.add_constraints(m.sum(u[i, j] for i in range(N)) <= N * y[j] for j in range(N))
        m.add_constraints(u[i, i] == y[i] for i in range(N))

        m.add_constraints(a[i, 0] == O[i] for i in range(N))
        m.add_constraints(w >= d[i, 0] + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(d[i, 0] >= w + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(D[i] >= d[i, 0] - M3 * y[i] for i in range(N))
        m.add_constraints(d[i, 0] >= D[i] - M3 * y[i] for i in range(N))
        m.add_constraints(w >= a[i, 1] + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(a[i, 1] >= w + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(D[i] >= d[i, 1] + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(d[i, 1] >= D[i] + M3 * (y[i] - 1) for i in range(N))

        m.add_constraints(D[i] <= w + M3 * y[i] for i in range(N))
        m.add_constraints(2 * y[i] >= m.sum(x[i, j, 1] for j in range(N)) + m.sum(x[j, i, 1] for j in range(N)) for i in range(N))

        # m.parameters.timelimit = 120                 # 最大求解时间
        # m.parameters.mip.tolerances.mipgap = 0.1      # best integer 与 best bound之间的GAP
        solution = m.solve(log_output=True)

        # if m.solve(log_output=False):
        if solution:
            # m.print_solution()
            obj = m.objective_value
            n = 0  # 需要缓冲的任务数
            T = []
            W = w.solution_value
            for i in range(N):
                if y[i].solution_value == 1:  # 该任务接力
                    t1 = s[i, 0].solution_value
                    t2 = e[i, 0].solution_value
                    t3 = s[i, 1].solution_value
                    t4 = e[i, 1].solution_value
                    PD = d[i, 0].solution_value
                    CA = a[i, 1].solution_value
                    T.append((i, '*', t1, t2, PD, '*', CA, t3, t4))
                    n += 1

                elif y[i].solution_value == 0:
                    t1 = s[i, 0].solution_value
                    t2 = e[i, 0].solution_value
                    PD = d[i, 0].solution_value
                    CA = a[i, 1].solution_value
                    T.append((i, '*', t1, t2, PD, CA))

            order_p = []
            order_c = []
            for i in range(N):
                for j in range(N):
                    if x[i, j, 0].solution_value == 1:
                        order_p.append((i, j))
                    if x[i, j, 1].solution_value == 1:
                        order_c.append((i, j))
            p_order = [i for i in order_p[0]]
            while len(p_order) != N:
                for i in range(1, len(order_p)):
                    if order_p[i][0] == p_order[-1]:
                        p_order.append(order_p[i][1])
                    elif order_p[i][1] == p_order[0]:
                        p_order.insert(0, order_p[i][0])
            c_order = []
            if len(order_c) == 0:
                for i in range(N):
                    if y[i].solution_value == 1:
                        c_order.append(i)
            elif len(order_c) == 1:
                c_order.append(order_c[0][0])
                c_order.append(order_c[0][1])
            else:
                c_order.append(order_c[0][0])
                c_order.append(order_c[0][1])
                while len(c_order) != n:
                    for i in range(1, len(order_c)):
                        if order_c[i][0] == c_order[-1]:
                            c_order.append(order_c[i][1])
                        elif order_c[i][1] == c_order[0]:
                            c_order.insert(0, order_c[i][0])

            return T, W, obj, p_order, c_order

        else:
            print("The problem has no solution!")
    def model_fixed_hybrid(self, N, K, B, ASC, O, D, N_U, N_L, fb):
        m = Model("TwinASC_fixed_hybrid")

        a = m.integer_var_matrix(N, K, name="a")  # 由起重机k执行的任务i的初始贝位
        d = m.integer_var_matrix(N, K, name="d")  # 由起重机k执行的任务i的目标贝位
        s = m.integer_var_matrix(N, K, name="s")  # 起重机k执行任务i的开始时间
        e = m.integer_var_matrix(N, K, name="e")  # 起重机k执行任务i的结束时间
        x = m.binary_var_cube(N, N, K, name="x")  # 起重机k执行完任务i后立即执行任务j
        y = m.binary_var_dict(N, name="y")  # 表示任务i进行接力
        u = m.binary_var_matrix(N, N, name="u")  # 起重机s在起重机l执行完任务i后执行任务j
        p = m.binary_var_matrix(N, N, name="p")  # 先卸载的集装箱i 在后装载集装箱j的左侧，即d_ki <= a_kj
        # 先卸载的集装箱i 在后装载集装箱j的左侧，即d_ki <= a_kj
        h = m.binary_var_matrix(N_L, N_U, name="h")  #主起重机作业装船任务i的起始位置a_si，位于副起重机作业卸船任务j的起始位置a_lj，右侧
        z = m.continuous_var(name="z")
        w = m.integer_var(min(O) + 1, max(D) - 1, name="w")  ## fixed handshake

        M1 = 2 * N * B * ASC['TM'] + 2 * N * ASC['TH']
        M2 = 2 * N * B * ASC['TM'] + N * (2 * ASC['TH'] + ASC['TD'])
        M3 = B

        m.minimize(z)
        m.add_constraints(z >= e[i, k] for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for j in range(N)) <= 1 for i in range(N) for k in range(K))     # (5-3)
        m.add_constraints(m.sum(x[i, j, k] for i in range(N)) <= 1 for j in range(N) for k in range(K))     # (5-4)
        m.add_constraint(m.sum(x[i, j, 0] for i in range(N) for j in range(N)) == N - 1)                    # (5-5)
        m.add_constraint(m.sum(x[i, j, 1] for i in range(N) for j in range(N)) == m.sum(y[i] for i in range(N)) - 1)    # (5-16)


        for i in range(N):
            if i in N_U:
                m.add_constraint(e[i, 0] >= s[i, 0] + (d[i, 0] - a[i, 0]) * ASC['TM'] + 2 * ASC['TH'])  # (5-6 a)
            elif i in N_L:
                m.add_constraint(y[i] == 0)     #装船任务不交接    # (5-17)
                m.add_constraint(e[i, 0] >= s[i, 0] + (a[i, 0] - d[i, 0]) * ASC['TM'] + 2 * ASC['TH'])  # (5-6 b)

        for k in range(K):  ### (5-7a) ~ (5-7d)
            for j in range(N):
                for i in N_L:   # 先 装 再 卸或装
                    m.add_constraint(s[j, k] >= e[i, k] + (a[j, k] - d[i, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1))
                for i in N_U:   # 先卸
                    if j in N_U: # 再卸
                        m.add_constraint(s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1))
                    elif j in N_L: # 再装
                        m.add_constraint(s[j, k] >= e[i, k] + (a[j, k] - d[i, k]) * ASC['TM'] + M1 * (x[i, j, k] + p[i, j] - 2)) # pij=1,卸i 在 装j 的左侧
                        m.add_constraint(s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] + M1 * (x[i, j, k] - p[i, j] - 1)) # pij=0,卸i 在 装j 的右侧

        m.add_constraints(d[i, 0] <= a[j, 0] + (1 - p[i, j]) * M1 for i in N_U for j in N_L)        # (5-8)
        m.add_constraints(d[i, 0] >= a[j, 0] - p[i, j] * M1 for i in N_U for j in N_L)              # (5-9)

        m.add_constraints(e[i, 1] >= s[i, 1] + (d[i, 1] - a[i, 1]) * ASC['TM'] + 2 * ASC['TH'] + M1 * (y[i] - 1) for i in N_U)  # (5-18)
        m.add_constraints(s[j, 1] >= e[i, 0] + 2 * ASC['TD'] + M2 * (u[i, j] - 1) for i in range(N) for j in range(N))    # (5-19)
        m.add_constraints(e[i, 0] >= s[j, 1] + 2 * ASC['TD'] + 2 * ASC['TH'] - M2 * (u[i, j]) for i in range(N) for j in range(N))  # (5-20)

        m.add_constraints(a[j, 1] <= a[i, 0] + (1 - h[i, j]) * M2 for i in N_L for j in N_U)        # (5-L1)
        m.add_constraints(a[j, 1] >= a[i, 0] - h[i, j] * M2 for i in N_L for j in N_U)              # (5-L2)
        m.add_constraints(s[j, 1] >= s[i, 0] + (a[i, 0] - a[j, 1]) * ASC['TM'] + 2 * ASC['TD'] + ASC['TH'] + (h[i, j] - 1) * M2 for i in N_L for j in N_U)  # (5-L3)
        # m.add_constraints(m.sum(h[i, j] for j in N_U) <= 1 for i in N_L)

        m.add_constraints(m.sum(u[i, j] for i in N_U) <= len(N_U) * y[j] for j in N_U)              # (5-21)
        m.add_constraints(u[i, i] == y[i] for i in range(N))   # (5-22)

        m.add_constraints(a[i, 0] == O[i] for i in range(N))    # (5-10)
        m.add_constraints(d[i, 0] == D[i] for i in N_L)         # 装船任务的目标位置均位于 海侧交接区

        m.add_constraints(d[i, 0] >= D[i] - M3 * y[i] for i in N_U)         # (5-23)   卸船任务-海侧ASC目标位置：y_i=0, d[i, 0] = D[i]
        m.add_constraints(D[i] >= d[i, 0] - M3 * y[i] for i in N_U)         # (5-24)
        m.add_constraints(D[i] >= d[i, 1] + M3 * (y[i] - 1) for i in N_U)   # (5-25)   卸船任务-陆侧ASC目标位置：y_i=1, d[i, 1] = D[i]
        m.add_constraints(d[i, 1] >= D[i] + M3 * (y[i] - 1) for i in N_U)   # (5-26)
        m.add_constraints(w >= d[i, 0] + M3 * (y[i] - 1) for i in N_U)      # (5-27)   卸船任务-海侧ASC目标位置：y_i=1, d[i, 0] = w
        m.add_constraints(d[i, 0] >= w + M3 * (y[i] - 1) for i in N_U)      # (5-28)
        m.add_constraints(w >= a[i, 1] + M3 * (y[i] - 1) for i in N_U)      # (5-29)   卸船任务-陆侧ASC起始位置：y_i=1, a[i, 1] = w
        m.add_constraints(a[i, 1] >= w + M3 * (y[i] - 1) for i in N_U)      # (5-30)
        m.add_constraints(D[i] <= w + M3 * y[i] for i in N_U)               # (5-31)   卸船任务i的目标位置位于交接位w的右侧, 则进行交接；否则, 任务i放置其目标位置D[i]
        m.add_constraints(2 * y[i] >= m.sum(x[i, j, 1] for j in range(N)) + m.sum(x[j, i, 1] for j in range(N)) for i in range(N)) # (5-32)
        m.add_constraint(w == fb)

        m.parameters.timelimit = 300                 # 最大求解时间
        # m.parameters.mip.tolerances.mipgap = 0.1      # best integer 与 best bound之间的GAP
        solution = m.solve(log_output=False)

        TP, TC, SP, SC, HB = {}, {}, [], [], {}

        if solution:
            # m.print_solution()
            obj = m.objective_value
            # 尝试获取gap信息（‌注意：‌这取决于求解问题的类型和求解器的配置）‌
            gapp = 0
            if hasattr(solution, 'solve_details'):
                if hasattr(solution.solve_details, 'mip_relative_gap'):
                    gapp = solution.solve_details.mip_relative_gap
                    # print("MIP Relative Gap:", solution.solve_details.mip_relative_gap)
                else:
                    print("MIP Relative Gap is not available.")

            n = 0  # 需要缓冲的任务数
            T = []
            W = w.solution_value
            dirH = []
            for i in range(N):
                if y[i].solution_value == 1:  # 该任务接力
                    t1 = s[i, 0].solution_value
                    t2 = e[i, 0].solution_value
                    t3 = s[i, 1].solution_value
                    t4 = e[i, 1].solution_value
                    PD = d[i, 0].solution_value
                    CA = a[i, 1].solution_value
                    T.append((i, '*', t1, t2, PD, '*', CA, t3, t4))

                    TP[i] = [t1, t2]
                    TC[i] = [t3, t4]
                    HB[i] = PD
                    n += 1

                elif y[i].solution_value == 0:  # 该任务不接力
                    t1 = s[i, 0].solution_value
                    t2 = e[i, 0].solution_value
                    PD = d[i, 0].solution_value
                    if int(PD) == D[i] and i in N_U: ## 不交接的任务
                        print('直接**************', i)
                        dirH.append(i)
                    CA = a[i, 1].solution_value
                    T.append((i, '*', t1, t2, PD, CA))
                    TP[i] = [t1, t2]

            order_p = []
            order_c = []
            for i in range(N):
                for j in range(N):
                    if x[i, j, 0].solution_value == 1:
                        order_p.append((i, j))
                    if x[i, j, 1].solution_value == 1:
                        order_c.append((i, j))
            p_order = [i for i in order_p[0]]
            while len(p_order) != N:
                for i in range(1, len(order_p)):
                    if order_p[i][0] == p_order[-1]:
                        p_order.append(order_p[i][1])
                    elif order_p[i][1] == p_order[0]:
                        p_order.insert(0, order_p[i][0])
            c_order = []
            if len(order_c) == 0:
                for i in range(N):
                    if y[i].solution_value == 1:
                        c_order.append(i)
            elif len(order_c) == 1:
                c_order.append(order_c[0][0])
                c_order.append(order_c[0][1])
            else:
                c_order.append(order_c[0][0])
                c_order.append(order_c[0][1])
                while len(c_order) != n:
                    for i in range(1, len(order_c)):
                        if order_c[i][0] == c_order[-1]:
                            c_order.append(order_c[i][1])
                        elif order_c[i][1] == c_order[0]:
                            c_order.insert(0, order_c[i][0])

            return T, W, obj, p_order, c_order, TP, TC, HB, gapp, dirH

        else:
            print("The problem has no solution!")


    def model_flexible_import(self, N, K, B, ASC, O, D):
        m = Model("TwinASC_flexible")

        a = m.integer_var_matrix(N, K, name="a")  # 由起重机k执行的任务i的初始贝位
        d = m.integer_var_matrix(N, K, name="d")  # 由起重机k执行的任务i的目标贝位
        s = m.integer_var_matrix(N, K, name="s")  # 起重机k执行任务i的开始时间
        e = m.integer_var_matrix(N, K, name="e")  # 起重机k执行任务i的结束时间
        x = m.binary_var_cube(N, N, K, name="x")  # 起重机k执行完任务i后立即执行任务j
        y = m.binary_var_dict(N, name="y")          # 表示任务i进行接力
        u = m.binary_var_matrix(N, N, name="u")  # 表示起重机s在起重机l执行完任务i后执行任务j
        z = m.continuous_var(name="z")
        w = m.integer_var_dict(N, min(O) + 1, max(D) - 1, name="w")

        M1 = 2 * N * B * ASC['TM'] + 2 * N * ASC['TH']
        M2 = 2 * N * B * ASC['TM'] + N * (2 * ASC['TH'] + ASC['TD'])
        M3 = B

        m.minimize(z)
        m.add_constraints(z >= e[i, k] for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for j in range(N)) <= 1 for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for i in range(N)) <= 1 for j in range(N) for k in range(K))
        m.add_constraint(m.sum(x[i, j, 0] for i in range(N) for j in range(N)) == N - 1)
        m.add_constraint(m.sum(x[i, j, 1] for i in range(N) for j in range(N)) == m.sum(y[i] for i in range(N)) - 1)

        m.add_constraints(e[i, 0] >= s[i, 0] + (d[i, 0] - a[i, 0]) * ASC['TM'] + 2 * ASC['TH'] for i in range(N))
        m.add_constraints(e[i, 1] >= s[i, 1] + (d[i, 1] - a[i, 1]) * ASC['TM'] + 2 * ASC['TH'] + M1 * (y[i] - 1) for i in range(N))
        # m.add_constraints(e[i, 1] >= s[i, 1] for i in range(N))
        m.add_constraints(s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1) for i in range(N) for j in range(N) for k in range(K))

        m.add_constraints(s[j, 1] >= e[i, 0] + ASC['TD'] + M2 * (u[i, j] - 1) for i in range(N) for j in range(N))
        m.add_constraints(e[i, 0] >= s[j, 1] + ASC['TD'] + 2 * ASC['TH'] - M2 * u[i, j] for i in range(N) for j in range(N))
        m.add_constraints(m.sum(u[i, j] for i in range(N)) <= N * y[j] for j in range(N))
        m.add_constraints(u[i, i] == y[i] for i in range(N))

        m.add_constraints(a[i, 0] == O[i] for i in range(N))

        m.add_constraints(w[i] >= d[i, 0] + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(d[i, 0] >= w[i] + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(D[i] >= d[i, 0] - M3 * y[i] for i in range(N))
        m.add_constraints(d[i, 0] >= D[i] - M3 * y[i] for i in range(N))
        m.add_constraints(w[i] >= a[i, 1] + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(a[i, 1] >= w[i] + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(D[i] >= d[i, 1] + M3 * (y[i] - 1) for i in range(N))
        m.add_constraints(d[i, 1] >= D[i] + M3 * (y[i] - 1) for i in range(N))

        m.add_constraints(w[i] <= y[i] * D[i] for i in range(N))
        m.add_constraints(w[i] >= y[i] for i in range(N))

        m.add_constraints(D[i] <= w[i] + M3 * y[i] for i in range(N))
        m.add_constraints(2 * y[i] >= m.sum(x[i, j, 1] for j in range(N)) + m.sum(x[j, i, 1] for j in range(N)) for i in range(N))
        # m.add_constraints(w[i] == 2 for i in range(N))

        # m.parameters.timelimit = 120                 # 最大求解时间
        # m.parameters.mip.tolerances.mipgap = 0.1      # best integer 与 best bound之间的GAP
        solution = m.solve(log_output=True)

        # if m.solve(log_output=False):
        if m.solve():
            m.print_solution()
            obj = m.objective_value
            # w_n = w.solution_value
            n = 0  # 需要缓冲的任务数
            T = []
            for i in range(N):
                if y[i].solution_value == 1:  # 该任务接力
                    t1 = s[i, 0].solution_value
                    t2 = e[i, 0].solution_value
                    t3 = s[i, 1].solution_value
                    t4 = e[i, 1].solution_value
                    PD = d[i, 0].solution_value
                    CA = a[i, 1].solution_value
                    T.append((i, '*', t1, t2, PD, '*', CA, t3, t4))

                    n += 1
                elif y[i].solution_value == 0:
                    t1 = s[i, 0].solution_value
                    t2 = e[i, 0].solution_value
                    PD = d[i, 0].solution_value
                    CA = a[i, 1].solution_value
                    T.append((i, '*', t1, t2, PD, CA))
            order_p = []
            order_c = []
            for i in range(N):
                for j in range(N):
                    if x[i, j, 0].solution_value == 1:
                        order_p.append((i, j))
                    if x[i, j, 1].solution_value == 1:
                        order_c.append((i, j))
            p_order = [i for i in order_p[0]]
            while len(p_order) != N:
                for i in range(1, len(order_p)):
                    if order_p[i][0] == p_order[-1]:
                        p_order.append(order_p[i][1])
                    elif order_p[i][1] == p_order[0]:
                        p_order.insert(0, order_p[i][0])
            c_order = []
            if len(order_c) == 0:
                for i in range(N):
                    if y[i].solution_value == 1:
                        c_order.append(i)
            elif len(order_c) == 1:
                c_order.append(order_c[0][0])
                c_order.append(order_c[0][1])
            else:
                c_order.append(order_c[0][0])
                c_order.append(order_c[0][1])
                while len(c_order) != n:
                    for i in range(1, len(order_c)):
                        if order_c[i][0] == c_order[-1]:
                            c_order.append(order_c[i][1])
                        elif order_c[i][1] == c_order[0]:
                            c_order.insert(0, order_c[i][0])

            return T, obj, p_order, c_order

        else:
            print("The problem has no solution!")
    def model_fiexible_hybrid(self, N, K, B, ASC, O, D, N_U, N_L):
        m = Model("TwinASC_flexible_hybrid")

        a = m.integer_var_matrix(N, K, name="a")  # 由起重机k执行的任务i的初始贝位
        d = m.integer_var_matrix(N, K, name="d")  # 由起重机k执行的任务i的目标贝位
        s = m.integer_var_matrix(N, K, name="s")  # 起重机k执行任务i的开始时间
        e = m.integer_var_matrix(N, K, name="e")  # 起重机k执行任务i的结束时间
        x = m.binary_var_cube(N, N, K, name="x")  # 起重机k执行完任务i后立即执行任务j
        y = m.binary_var_dict(N, name="y")  # 表示任务i进行接力
        u = m.binary_var_matrix(N, N, name="u")  # 起重机s在起重机l执行完任务i后执行任务j
        p = m.binary_var_matrix(N, N, name="p")  # 先卸载的集装箱i 在后装载集装箱j的左侧，即d_ki <= a_kj
        h = m.binary_var_matrix(N_L, N_U, name="h")  # 主起重机作业装船任务i的起始位置a_si，位于副起重机作业卸船任务j的起始位置(即交接位)a_lj，右侧
        z = m.continuous_var(name="z")
        w = m.integer_var_dict(N, min(O) + 1, max(D) - 1, name="w")  ## flexible handshake

        M1 = 2 * N * B * ASC['TM'] + 2 * N * ASC['TH']
        M2 = 2 * N * B * ASC['TM'] + N * (2 * ASC['TH'] + ASC['TD'])
        M3 = B

        m.minimize(z)
        m.add_constraints(z >= e[i, k] for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for j in range(N)) <= 1 for i in range(N) for k in range(K))
        m.add_constraints(m.sum(x[i, j, k] for i in range(N)) <= 1 for j in range(N) for k in range(K))
        m.add_constraint(m.sum(x[i, j, 0] for i in range(N) for j in range(N)) == N - 1)
        m.add_constraint(m.sum(x[i, j, 1] for i in range(N) for j in range(N)) == m.sum(y[i] for i in range(N)) - 1)
        for i in range(N):
            if i in N_U:
                m.add_constraint(e[i, 0] >= s[i, 0] + (d[i, 0] - a[i, 0]) * ASC['TM'] + 2 * ASC['TH'])  # (5-6 a)
            elif i in N_L:
                m.add_constraint(y[i] == 0)  # 装船任务不交接    # (5-17)
                m.add_constraint(e[i, 0] >= s[i, 0] + (a[i, 0] - d[i, 0]) * ASC['TM'] + 2 * ASC['TH'])  # (5-6 b)

        for k in range(K):  ### (5-7a) ~ (5-7d)
            for j in range(N):
                for i in N_L:  # 先 装 再 卸或装
                    m.add_constraint(s[j, k] >= e[i, k] + (a[j, k] - d[i, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1))
                for i in N_U:  # 先卸
                    if j in N_U:  # 再卸
                        m.add_constraint(s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] + M1 * (x[i, j, k] - 1))
                    elif j in N_L:  # 再装
                        m.add_constraint(s[j, k] >= e[i, k] + (a[j, k] - d[i, k]) * ASC['TM'] + M1 * (x[i, j, k] + p[i, j] - 2))  # pij=1,卸i 在 装j 的左侧
                        m.add_constraint(s[j, k] >= e[i, k] + (d[i, k] - a[j, k]) * ASC['TM'] + M1 * (x[i, j, k] - p[i, j] - 1))  # pij=0,卸i 在 装j 的右侧

        m.add_constraints(d[i, 0] <= a[j, 0] + (1 - p[i, j]) * M1 for i in N_U for j in N_L)  # (5-8)
        m.add_constraints(d[i, 0] >= a[j, 0] - p[i, j] * M1 for i in N_U for j in N_L)  # (5-9)

        m.add_constraints(e[i, 1] >= s[i, 1] + (d[i, 1] - a[i, 1]) * ASC['TM'] + 2 * ASC['TH'] + M1 * (y[i] - 1) for i in N_U)  # (5-18)
        m.add_constraints(s[j, 1] >= e[i, 0] + 2 * ASC['TD'] + M2 * (u[i, j] - 1) for i in range(N) for j in range(N))  # (5-19)
        m.add_constraints(e[i, 0] >= s[j, 1] + 2 * ASC['TD'] + 2 * ASC['TH'] - M2 * (u[i, j]) for i in range(N) for j in range(N))  # (5-20)


        m.add_constraints(a[j, 1] <= a[i, 0] + (1 - h[i, j]) * M2 for i in N_L for j in N_U)        # (5-L1)
        m.add_constraints(a[j, 1] >= a[i, 0] - h[i, j] * M2 for i in N_L for j in N_U)              # (5-L2)
        m.add_constraints(s[j, 1] >= s[i, 0] + (a[i, 0] - a[j, 1]) * ASC['TM'] + 2 * ASC['TD'] + ASC['TH'] + (h[i, j] - 1) * M2 for i in N_L for j in N_U)  # (5-L3)

        m.add_constraints(m.sum(u[i, j] for i in N_U) <= len(N_U) * y[j] for j in N_U)  # (5-21)
        # m.add_constraints(u[i, i] + p[i, i] >= 2 * y[i] for i in range(N))    # (5-22)
        m.add_constraints(u[i, i] == y[i] for i in range(N))  # (5-22)

        m.add_constraints(a[i, 0] == O[i] for i in range(N))  # (5-10)
        m.add_constraints(d[i, 0] == D[i] for i in N_L)  # 装船任务的目标位置均位于 海侧交接区

        m.add_constraints(D[i] >= d[i, 0] - M3 * y[i] for i in range(N)) ## N_U -> N 改吗？
        m.add_constraints(d[i, 0] >= D[i] - M3 * y[i] for i in range(N)) ## N_U -> N 改吗？

        m.add_constraints(D[i] >= d[i, 1] + M3 * (y[i] - 1) for i in N_U)
        m.add_constraints(d[i, 1] >= D[i] + M3 * (y[i] - 1) for i in N_U)

        m.add_constraints(w[i] >= d[i, 0] + M3 * (y[i] - 1) for i in N_U) #
        m.add_constraints(d[i, 0] >= w[i] + M3 * (y[i] - 1) for i in N_U) #
        m.add_constraints(w[i] >= a[i, 1] + M3 * (y[i] - 1) for i in N_U) #
        m.add_constraints(a[i, 1] >= w[i] + M3 * (y[i] - 1) for i in N_U) #



        m.add_constraints(D[i] <= w[i] + M3 * y[i] for i in N_U)
        m.add_constraints(2 * y[i] >= m.sum(x[i, j, 1] for j in range(N)) + m.sum(x[j, i, 1] for j in range(N)) for i in range(N))
        m.add_constraints(w[i] >= 5 for i in range(N))
        m.add_constraints(w[i] <= 40 for i in range(N))
        # m.add_constraint(w[6] == 18)

        m.parameters.timelimit = 30                # 最大求解时间
        # m.parameters.mip.tolerances.mipgap = 0.1      # best integer 与 best bound之间的GAP
        solution = m.solve(log_output=True)

        TP, TC, SP, SC, HB = {}, {}, [], [], {}
        if solution:
            obj = m.objective_value
            gapp = 0
            # 尝试获取gap信息（‌注意：‌这取决于求解问题的类型和求解器的配置）‌
            if hasattr(solution, 'solve_details'):
                if hasattr(solution.solve_details, 'mip_relative_gap'):
                    gapp = solution.solve_details.mip_relative_gap
                    # print("MIP Relative Gap:", solution.solve_details.mip_relative_gap)
                else:
                    print("MIP Relative Gap is not available.")

            ### 相邻两个任务i,j, 任务i的交接位Handshake bay 位于装船集装箱j的 左侧
            LEFTTASK = []
            print('the position of the handshake bay is located to the left of loading task...')
            for i in N_L:
                for j in N_U:
                    if h[i, j].solution_value >= 0.8 and \
                            u[i, j].solution_value >= 0.8 and \
                            w[j].solution_value >= 1.0 and \
                            e[j, 0].solution_value <= s[i, 1].solution_value:
                        if w[j].solution_value <= a[i, 0].solution_value - 1:
                            print(i, j)
                            LEFTTASK.append((i, j))

            n = 0  # 需要缓冲的任务数
            T = []
            dirH = []  ## 直接作业的任务
            for i in range(N):
                if y[i].solution_value == 1:  # 该任务接力
                    t1 = s[i, 0].solution_value
                    t2 = e[i, 0].solution_value
                    t3 = s[i, 1].solution_value
                    t4 = e[i, 1].solution_value
                    PD = d[i, 0].solution_value
                    CA = a[i, 1].solution_value
                    T.append((i, '*', t1, t2, PD, '*', CA, t3, t4))

                    TP[i] = [t1, t2]
                    TC[i] = [t3, t4]
                    HB[i] = PD
                    n += 1

                elif y[i].solution_value == 0:
                    t1 = s[i, 0].solution_value
                    t2 = e[i, 0].solution_value
                    PD = d[i, 0].solution_value  ## 海侧起重机结束位置
                    if int(PD) == D[i] and i in N_U: ## 不交接的任务
                        print('直接**************', i)
                        dirH.append(i)
                    CA = a[i, 1].solution_value  ## 陆侧起重机开始位置
                    T.append((i, '*', t1, t2, PD, CA))
                    TP[i] = [t1, t2]

            order_p = []
            order_c = []
            for i in range(N):
                for j in range(N):
                    if x[i, j, 0].solution_value == 1:
                        order_p.append((i, j))
                    if x[i, j, 1].solution_value == 1:
                        order_c.append((i, j))
            p_order = [i for i in order_p[0]]
            while len(p_order) != N:
                for i in range(1, len(order_p)):
                    if order_p[i][0] == p_order[-1]:
                        p_order.append(order_p[i][1])
                    elif order_p[i][1] == p_order[0]:
                        p_order.insert(0, order_p[i][0])
            c_order = []
            if len(order_c) == 0:
                for i in range(N):
                    if y[i].solution_value == 1:
                        c_order.append(i)
            elif len(order_c) == 1:
                c_order.append(order_c[0][0])
                c_order.append(order_c[0][1])
            else:
                c_order.append(order_c[0][0])
                c_order.append(order_c[0][1])
                while len(c_order) != n:
                    for i in range(1, len(order_c)):
                        if order_c[i][0] == c_order[-1]:
                            c_order.append(order_c[i][1])
                        elif order_c[i][1] == c_order[0]:
                            c_order.insert(0, order_c[i][0])

            return T, obj, p_order, c_order, TP, TC, HB, gapp, LEFTTASK, dirH

        else:
            print("The problem has no solution!")

