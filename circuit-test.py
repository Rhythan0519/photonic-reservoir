import numpy as np
import sys
sys.path.append(r"C:\Program Files\Lumerical\v241\api\python")
import lumapi
import random
import pandas as pd
import matplotlib.pyplot as plt
import os
import optuna
from optuna.samplers import CmaEsSampler
from optuna.trial import TrialState
ps = 1e-12

class CircuitTest:
    def __init__(self):
        self.bit_rate = 25 * 1e09
        self.bit_time = float(1 / self.bit_rate)
        self.basic_seed = 2025 #产生随机序列使用的基础种子
        self.seq_length = 1000 #产生的随机/不随机序列的比特长度
        self.seq_prefix_zeros_length = 50
        self.node_num  = 16
        self.samples_per_bit = 32
        self.optuna_storage = "sqlite:///reservoir_optuna.db"
        self.fiber_test_filename = "opticalfibertest.icp"
        self.reservoir_test_filename = "reservoirtest.icp"
        self.inner_delay_matrix = {
            'inner delay time': 0.5 * self.bit_time,
            'outer delay time horizonal': 1.5 * self.bit_time,  # 保持你目前工程里的拼写
            'outer delay time vertical': 1 * self.bit_time,
        }
        self.fb = None
        self.rc = None
        self.signal_sequence = None #输入系统的01信号
        self.bit_sequence = None #经过reservoir和读出层后从pin口读到的数据
        self.node_states = None
        self.seed = None #当前一代的种子
        self.dc_best_matrix = None #目前最优的dc矩阵
        self.mzi_delay_best_matrix = None #目前最优的delay矩阵
        self.ber_best = None #目前最优的误码率
        self.threshold_best = None
        self.configuration_best = None #目前最优的配置（包含误码率）
    def _generate_signal_sequence(self, random_sequence=False, seed=None, n_ones=0):
        """def generate_sequence

        用来生成喂进回路的序列，一共有两种方案，一种是开头是n_zeros个0后续采用随机序列，一种是采用开头是n_zeros个0,接着是n_ones个1，剩下全是0的序列

        random_sequence:是否采用随机生成
        seed:用来生成随机序列的种子
        n_ones:固定序列的1的个数
        n_zeros:序列开头0的个数

        输出：生成的序列
        """
        n_zeros = self.seq_prefix_zeros_length
        if random_sequence:
            rng = random.Random(seed)
            seq = np.zeros(self.seq_length, dtype=np.uint8)
            for i in range(self.seq_length - n_zeros):
                seq[n_zeros+i] = rng.randint(0, 1)
            with open(file='sequence.dat', mode='w', encoding='utf-8') as f:
                f.write('\n'.join(map(str, seq)))
        else:
            seq = np.zeros(self.seq_length, dtype=np.uint8)
            seq[n_zeros:n_zeros+n_ones] = 1
            with open(file='sequence.dat', mode='w', encoding='utf-8') as f:
                f.write('\n'.join(map(str, seq)))
        self.signal_sequence = seq

    def _read_csv_sequence(self, filename,skip_lines=14):
        """
        用来读取csv文件
        :param filename: csv文件名
        :param skip_lines: csv跳过行数
        :return: 返回读取到的csv数据
        """
        csv_data = pd.read_csv(filename, skiprows=skip_lines, names=['time', 'amplitude'])
        return csv_data

    def _get_node_state(self, node):
        """
        获取指定节点的时序动态
        :param node: 节点的序号
        :return:
        """
        node_state = self._read_csv_sequence(filename=f'./reservoirtest/pin_{node}_output.csv')
        return node_state

    def net_init(self):
        """
        初始化网络
        :return:
        """
        self.fb = lumapi.INTERCONNECT(filename=self.fiber_test_filename)
        self.rc = lumapi.INTERCONNECT(filename=self.reservoir_test_filename)
        self.ber_best = float(1)
        self.dc_best_matrix = np.zeros(self.node_num)
        self.mzi_delay_best_matrix = np.zeros(self.node_num)
        self.threshold_best = float(0)

    def _cal_ber(self, threshold: float=0.0, washout_zeros: int=0):
        """
        计算误码率
        :param threshold: 判决使用的阈值
        :param washout_zeros: 设置起始序列中有多少0需要被washout掉
        :return: BER: 误码率
        :return: self.bit_sequence_thresholded: 误码率
        """
        samples_per_bit = self.samples_per_bit
        signal_sequence = np.asarray(self.signal_sequence, dtype=np.uint8).ravel()
        bit_sequence = np.asarray(self.bit_sequence['amplitude'], dtype=float).ravel()
        bits_samp = (bit_sequence > float(threshold)).astype(np.uint8)
        n_bits = self.seq_length
        bits_samp = bits_samp[:n_bits * samples_per_bit].reshape(n_bits, samples_per_bit)
        bits_pred = (bits_samp.sum(axis=1) > (samples_per_bit // 2)).astype(np.uint8)
        self.bit_sequence_thresholded = bits_pred
        ber = float(np.count_nonzero(bits_pred[washout_zeros:n_bits] ^  signal_sequence[washout_zeros:n_bits]) / (n_bits - washout_zeros))
        return ber

    def analyze_node_similarity(self, plot=True, save_dir=None, max_points=4000):
        """
        分析 self.node_states 中 16 个节点的时序是否“都差不多”。

        参数
        ----
        plot: bool
            是否画图（3张：叠加波形、相关矩阵、奇异值能量）
        save_dir: str or None
            若提供，则把图保存到该目录
        max_points: int or None
            画叠加波形时最多画多少个点（避免太卡）

        返回
        ----
        results: dict
            {
              'X': 标准化后的状态矩阵 [T, N],
              'corr': 相关系数矩阵 [N, N],
              'avg_corr': 平均绝对相关(去对角),
              'singular_values': 奇异值,
              'energy': 奇异值能量占比,
              'cum_energy': 累计能量,
              'effective_rank': 有效秩(信息熵定义),
              'n_components_95': 达到95%能量需要的主成分数
            }
        """
        if self.node_states is None or len(self.node_states) == 0:
            raise ValueError("self.node_states 为空，请先运行 simulation() 生成节点输出。")

        # 1) 取 amplitude 序列
        amps = []
        for idx, df in enumerate(self.node_states):
            if df is None:
                raise ValueError(f"node_states[{idx}] 是 None")
            if "amplitude" not in df.columns:
                raise ValueError(f"node_states[{idx}] 缺少 'amplitude' 列")
            a = df["amplitude"].to_numpy(dtype=float)
            amps.append(a)

        # 2) 对齐长度（简单稳妥：截断到最短）
        T = min(len(a) for a in amps)
        if T == 0:
            raise ValueError("检测到空的 amplitude 序列。")

        amps = [a[:T] for a in amps]

        # 3) 堆成矩阵 X: [T, N]
        X = np.stack(amps, axis=1)

        # 4) 标准化（每个节点按列 z-score）
        mu = X.mean(axis=0, keepdims=True)
        std = X.std(axis=0, keepdims=True) + 1e-12
        Xz = (X - mu) / std

        # 5) 相关矩阵
        corr = np.corrcoef(Xz, rowvar=False)

        # 平均绝对相关（去除对角线）
        N = corr.shape[0]
        mask = ~np.eye(N, dtype=bool)
        avg_corr = float(np.mean(np.abs(corr[mask])))

        # 6) SVD 看有效维度
        # Xz: [T, N]，奇异值长度为 N
        _, S, _ = np.linalg.svd(Xz, full_matrices=False)
        energy = (S ** 2) / (np.sum(S ** 2) + 1e-12)
        cum_energy = np.cumsum(energy)

        # effective rank（信息熵定义）
        p = energy + 1e-12
        effective_rank = float(np.exp(-1*np.sum(p * np.log(p))))

        # 95% 能量需要的主成分数
        n_components_95 = int(np.searchsorted(cum_energy, 0.95) + 1)

        results = {
            "X": Xz,
            "corr": corr,
            "avg_corr": avg_corr,
            "singular_values": S,
            "energy": energy,
            "cum_energy": cum_energy,
            "effective_rank": effective_rank,
            "n_components_95": n_components_95,
            "T": T,
            "N": N,
        }

        # 7) 画图
        if plot:
            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)

            # (A) 叠加波形（只画前 max_points）
            plt.figure()
            show_T = T if (max_points is None) else min(T, int(max_points))
            for i in range(N):
                plt.plot(Xz[:show_T, i], label=f"node{i + 1}", alpha=0.7)
            plt.title(f"Node states overlay (z-scored), first {show_T} samples")
            plt.xlabel("sample index")
            plt.ylabel("normalized amplitude")
            if N <= 8:
                plt.legend()
            if save_dir:
                plt.savefig(os.path.join(save_dir, "overlay.png"), dpi=200, bbox_inches="tight")

            # (B) 相关矩阵热图
            plt.figure()
            plt.imshow(corr, aspect="auto")
            plt.title(f"Correlation matrix | avg abs corr = {avg_corr:.3f}")
            plt.xlabel("node")
            plt.ylabel("node")
            plt.colorbar()
            if save_dir:
                plt.savefig(os.path.join(save_dir, "corr_matrix.png"), dpi=200, bbox_inches="tight")

            # (C) 奇异值能量累计
            plt.figure()
            plt.plot(cum_energy, marker="o")
            plt.title(
                f"SVD cumulative energy | eff_rank={effective_rank:.2f} | "
                f"95% comps={n_components_95}"
            )
            plt.xlabel("component index")
            plt.ylabel("cumulative energy")
            plt.ylim(0, 1.05)
            plt.grid(True, alpha=0.3)
            if save_dir:
                plt.savefig(os.path.join(save_dir, "svd_energy.png"), dpi=200, bbox_inches="tight")

            plt.show()

        return results

    def _simulation(self, dc_matrix, mzi_delay_matrix):
        """
        进行lumerical仿真
        :return:
        """
        self.fb.clear()
        self.fb.clc()
        self.fb.switchtodesign()
        self.rc.clear()
        self.rc.clc()
        self.rc.switchtodesign()
        self.fb.run()
        self.fb.save()
        for i, dc in enumerate(dc_matrix):
            self.rc.select(f'DC_{i + 1}')
            self.rc.set('amplitude', float(dc))
        self.rc.select('Core')
        for name, delay in self.inner_delay_matrix.items():
            self.rc.set(name, float(delay))
        for i, delay in enumerate(mzi_delay_matrix):
            self.rc.select(f'DLY_{i + 1}')
            self.rc.set('delay', float(delay))
        self.rc.run()
        self.rc.save()
        # self.node_states = [self._get_node_state(i+1) for i in range(self.node_num)] #用于读取节点状态
        self.bit_sequence = self._read_csv_sequence(filename='./reservoirtest/pin_1_output.csv')

    def _threshold_sweep(self, n_trials, pop_size):
        """
        阈值扫描
        :param n_trials:每一代扫描多少trails
        :param pop_size: 每一个pop包含多少trails
        :return:
        """
        def obj(trial:optuna.Trial):
            threshold = trial.suggest_float("threshold", 0, max(self.bit_sequence['amplitude']))
            ber = self._cal_ber(threshold=threshold, washout_zeros=50)
            return ber
        sampler = CmaEsSampler(popsize=pop_size)
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
        )
        study.optimize(obj, n_trials=n_trials, gc_after_trial=True, show_progress_bar=True)
        self.threshold_best = study.best_trial.params['threshold']
        ber = study.best_value
        return ber

    def _dc_sweep(self, n_trials=0, pop_size=0, study_name: str=None):
        def obj(trial: optuna.Trial):
            dc_matrix = np.array([trial.suggest_float(f"V{i+1}", 0, 4) for i in range(self.node_num)], dtype=float)
            self._simulation(dc_matrix=dc_matrix, mzi_delay_matrix=self.mzi_delay_best_matrix * self.bit_time)
            ber = self._threshold_sweep(n_trials=500, pop_size=pop_size)
            return ber
        sampler = CmaEsSampler(popsize=pop_size,
                               x0 = {f"V{i + 1}": float(self.dc_best_matrix[i]) for i in range(self.node_num)})
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            storage=self.optuna_storage,
            study_name=study_name,
            load_if_exists=True
        )
        n_done = len([t for t in study.trials if t.state == TrialState.COMPLETE])
        n_remain = n_trials - n_done
        if n_remain > 0:
            print(f"[DC] Study '{study_name}': 已有 {n_done} 个 trial，继续跑 {n_remain} 个 trial")
            study.optimize(obj, n_trials=n_remain, gc_after_trial=True, show_progress_bar=True)
        else:
            print(f"[DC] Study '{study_name}': 已完成 {n_done} 个 trial，直接读取结果")
        self.dc_best_matrix = np.array([study.best_trial.params[f"V{i+1}"] for i in range(self.node_num)], float)

    def _delay_sweep(self, n_trials=0, pop_size=0, study_name: str = None):
        def obj(trial: optuna.Trial):
            mzi_delay_matrix = np.array([trial.suggest_float(f"delay{i + 1}", 0, 4) for i in range(self.node_num)], dtype=float)
            mzi_delay = mzi_delay_matrix * self.bit_time
            self._simulation(dc_matrix=self.dc_best_matrix, mzi_delay_matrix=mzi_delay)
            ber = self._threshold_sweep(n_trials=500, pop_size=pop_size)
            trial.set_user_attr("best_threshold", float(self.threshold_best))
            return ber

        sampler = CmaEsSampler(popsize=pop_size,
                               x0 = {f"delay{i+1}": float(self.mzi_delay_best_matrix[i]) for i in range(self.node_num)})
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            storage=self.optuna_storage,
            study_name=study_name,
            load_if_exists=True
        )
        n_done = len([t for t in study.trials if t.state == TrialState.COMPLETE])
        n_remain = n_trials - n_done
        if n_remain > 0:
            print(f"[Delay] Study '{study_name}': 已有 {n_done} 个 trial，继续跑 {n_remain} 个 trial")
            study.optimize(obj, n_trials=n_remain, gc_after_trial=True, show_progress_bar=True)
        else:
            print(f"[Delay] Study '{study_name}': 已完成 {n_done} 个 trial，直接读取结果")
        self.mzi_delay_best_matrix = np.array([study.best_trial.params[f"delay{i + 1}"] for i in range(self.node_num)], float)
        self.threshold_best = study.best_trial.user_attrs.get("best_threshold", None)
        ber = study.best_value
        return ber
    def cross_optimization(self, n_cycle: int=0):
        for i in range(n_cycle):
            self._generate_signal_sequence(random_sequence=True, seed=self.basic_seed+i)
            self._dc_sweep(n_trials=250, pop_size=25, study_name=f"cycle{i}_dc_sweep")
            ber = self._delay_sweep(n_trials=250, pop_size=25, study_name=f"cycle{i}_delay_sweep")
            if ber < self.ber_best:
                self.ber_best = ber
                self.configuration_best = {"best dc": self.dc_best_matrix,
                                           "best delay": self.mzi_delay_best_matrix,
                                           "best threshold": self.threshold_best,
                                           "best ber": self.ber_best}
                with open(file='result.txt', mode='w', encoding='utf-8') as f:
                    f.write(str(self.configuration_best))
if __name__ == '__main__':
    circuit_test = CircuitTest()
    circuit_test.net_init()
    circuit_test.cross_optimization(n_cycle=10)

    """下面的是用来检测网络是否正常的"""
    # circuit_test = CircuitTest()
    # circuit_test._generate_signal_sequence(random_sequence=True)
    # circuit_test._net_init()
    # circuit_test._simulation()
    # res = circuit_test.analyze_node_similarity(
    #     plot=True,
    #     save_dir="./node_similarity_figs",
    #     max_points=3000
    # )
    # print("avg_corr =", res["avg_corr"])
    # print("effective_rank =", res["effective_rank"])
    # print("95% components =", res["n_components_95"])