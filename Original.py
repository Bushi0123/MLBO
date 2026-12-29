import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import time
import os
from datetime import datetime
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
import lumapi


class AdvancedMetaLearningNV5FromNV4Optimizer:
    """基于Nv=4先验知识的高级元学习Nv=5优化器（固定种子，完全可复现）"""

    def __init__(self, session, bounds, meta_learning_files, run_id=1,
                 random_seed=None, meta_random_state=42):
        self.session = session
        self.bounds = bounds
        self.run_id = run_id
        self.nv_mode = 5
        self.source_nv_mode = 4
        self.meta_learning_files = (meta_learning_files
                                    if isinstance(meta_learning_files, list)
                                    else [meta_learning_files])

        # 随机种子
        self.random_seed = random_seed if random_seed is not None else run_id * 1000
        self.meta_random_state = meta_random_state  # 元学习先验构建种子（主实验固定42）

        # 参数
        self.param_names = ['X2', 'X_yu', 'Y1', 'Y2', 'Y3', 'Y4', 'Y5']
        self.nv4_param_names = ['X2', 'X_yu', 'Y1', 'Y2', 'Y3', 'Y4']
        self.nv4_to_nv5_mapping = {
            'X2': 'X2', 'X_yu': 'X_yu', 'Y1': 'Y1',
            'Y2': 'Y2', 'Y3': 'Y3', 'Y4': 'Y4'
        }

        self.run_dir = f"./advanced_meta_learning_nv5_from_nv4_runs/run_{run_id}"
        os.makedirs(self.run_dir, exist_ok=True)

        # 加载元知识
        self.meta_knowledge_base = self._load_advanced_meta_knowledge()
        self.meta_features = self._extract_meta_features()
        self.performance_predictor = self._build_performance_predictor()
        self.region_classifier = self._build_region_classifier()

        self.X_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

        optimized_kernel = self._get_meta_optimized_kernel()
        self.gp = GaussianProcessRegressor(
            kernel=optimized_kernel,
            n_restarts_optimizer=5,
            normalize_y=False,
            random_state=run_id,
            alpha=1e-10
        )

        self.X_history = np.empty((0, len(self.param_names)))
        self.y_history = []
        self.best_x = None
        self.best_y = float('inf')
        self.iteration_data = []
        self.generation_best_foms = []
        self.first_below_threshold = None
        self.first_below_085 = None
        self.meta_learning_effectiveness = []

        self.initial_gamma = self._get_meta_optimized_gamma()
        self.final_gamma = 0.1
        self.gamma = self.initial_gamma
        self.n_init = 8
        self.n_iter = 64

        print(f"🎯 初始化元学习Nv=5优化器 (运行{run_id}, seed={self.random_seed})")
        print(f"   元学习先验种子 meta_random_state={self.meta_random_state}")
        print(f"   优化参数: {self.param_names}")
        print(f"   配置: {self.n_init}初始点 + {self.n_iter}BO = {self.n_init+self.n_iter}次")
        print(f"   LCB: γ从{self.initial_gamma}衰减到{self.final_gamma}")

    # ---------- 元知识加载与适配 ----------
    def _load_advanced_meta_knowledge(self):
        kb = {'all_evaluations': [], 'optimal_points': [],
              'convergence_patterns': [], 'parameter_importance': {},
              'performance_landscape': None}
        for fp in self.meta_learning_files:
            try:
                with open(fp, 'rb') as f:
                    knowledge = pickle.load(f)
                print(f"✅ 加载元学习文件: {os.path.basename(fp)}")
                adapted = self._adapt_nv4_knowledge_to_nv5(knowledge)
                kb = self._merge_knowledge_bases(kb, adapted)
            except Exception as e:
                print(f"❌ 加载失败 {fp}: {e}")
        return self._fuse_meta_knowledge(kb)

    def _adapt_nv4_knowledge_to_nv5(self, nv4_knowledge):
        adapted = {'all_evaluations': [], 'optimal_points': [],
                   'parameter_importance': {}, 'performance_landscape': None}
        if 'all_evaluations' in nv4_knowledge:
            for point, fom in nv4_knowledge['all_evaluations']:
                if hasattr(point, '__len__'):
                    adapted['all_evaluations'].append(
                        (self._map_nv4_point_to_nv5(point), fom))
        if 'optimal_points' in nv4_knowledge:
            for point in nv4_knowledge['optimal_points']:
                if hasattr(point, '__len__'):
                    adapted['optimal_points'].append(self._map_nv4_point_to_nv5(point))
        if len(adapted['all_evaluations']) >= 10:
            adapted['parameter_importance'] = self._calculate_nv5_parameter_importance(
                adapted['all_evaluations'])
        print(f"  适配: {len(adapted['all_evaluations'])}评估点")
        return adapted

    def _map_nv4_point_to_nv5(self, nv4_point):
        try:
            nv5 = np.zeros(len(self.param_names))
            for n4, n5 in self.nv4_to_nv5_mapping.items():
                i4 = self.nv4_param_names.index(n4)
                i5 = self.param_names.index(n5)
                if i4 < len(nv4_point):
                    nv5[i5] = nv4_point[i4]
            y5_idx = self.param_names.index('Y5')
            nv5[y5_idx] = self._calculate_y5_from_nv4_knowledge(nv4_point)
            return self._ensure_in_bounds(nv5)
        except Exception as e:
            print(f"⚠️ 映射失败: {e}")
            return np.array([(self.bounds[i][0] + self.bounds[i][1]) / 2
                             for i in range(len(self.param_names))])

    def _calculate_y5_from_nv4_knowledge(self, nv4_point):
        try:
            y4 = nv4_point[self.nv4_param_names.index('Y4')]
            y3 = nv4_point[self.nv4_param_names.index('Y3')]
            if y3 > 0 and y4 > 0:
                ratio = y3 / y4
                if ratio > 1.1:
                    y5 = y4 * (1.0 + 0.1 * np.random.random())
                elif ratio < 0.9:
                    y5 = y4 * (0.9 + 0.1 * np.random.random())
                else:
                    y5 = y4 * (0.95 + 0.1 * np.random.random())
            else:
                y5 = y4 * (0.9 + 0.2 * np.random.random())
            b = self.bounds[self.param_names.index('Y5')]
            return max(b[0], min(b[1], y5))
        except Exception as e:
            print(f"⚠️ Y5计算失败: {e}")
            b = self.bounds[self.param_names.index('Y5')]
            return (b[0] + b[1]) / 2

    def _calculate_nv5_parameter_importance(self, evaluations):
        try:
            X, y = [], []
            for pt, fom in evaluations:
                if hasattr(pt, '__len__') and len(pt) == len(self.param_names):
                    X.append(pt); y.append(float(fom))
            if len(X) < 10:
                imp = {n: 1.0 for n in self.param_names}
                imp['Y5'] = 0.8
                return imp
            rf = RandomForestRegressor(n_estimators=50,
                                       random_state=self.meta_random_state)
            rf.fit(np.array(X), np.array(y))
            return dict(zip(self.param_names, rf.feature_importances_))
        except Exception as e:
            print(f"⚠️ 参数重要性失败: {e}")
            imp = {n: 1.0 for n in self.param_names}; imp['Y5'] = 0.8
            return imp

    def _merge_knowledge_bases(self, base, new):
        for k in ['all_evaluations', 'optimal_points', 'convergence_patterns']:
            if k in new:
                base[k].extend(new[k])
        if new.get('parameter_importance'):
            base['parameter_importance'] = new['parameter_importance']
        return base

    def _fuse_meta_knowledge(self, kb):
        try:
            unique = {}
            for item in kb['all_evaluations']:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    pt, fom = item[0], item[1]
                    if hasattr(pt, '__len__') and hasattr(fom, '__float__'):
                        key = tuple(np.round(pt, 10))
                        if key not in unique or fom < unique[key][1]:
                            unique[key] = (pt, fom)
            kb['all_evaluations'] = list(unique.values())
            if len(kb['all_evaluations']) >= 20:
                kb['performance_landscape'] = self._build_nv5_performance_landscape(
                    kb['all_evaluations'])
            print(f"📊 元知识融合: {len(kb['all_evaluations'])}评估点")
        except Exception as e:
            print(f"❌ 融合失败: {e}")
            kb['parameter_importance'] = {n: 1.0 for n in self.param_names}
        return kb

    def _build_nv5_performance_landscape(self, evaluations):
        try:
            X, y = [], []
            for pt, fom in evaluations:
                if hasattr(pt, '__len__') and len(pt) == len(self.param_names):
                    X.append(pt); y.append(float(fom))
            if len(X) < 20:
                return None
            X = np.array(X); y = np.array(y)
            n_clusters = min(5, len(X) // 4)
            kmeans = KMeans(n_clusters=n_clusters,
                            random_state=self.meta_random_state)
            clusters = kmeans.fit_predict(X)
            cp = {}
            for cid in np.unique(clusters):
                cpts = X[clusters == cid]; cfoms = y[clusters == cid]
                cp[cid] = {'center': kmeans.cluster_centers_[cid],
                           'mean_fom': np.mean(cfoms),
                           'best_fom': np.min(cfoms),
                           'size': len(cpts)}
            return {'clusters': cp, 'kmeans': kmeans}
        except Exception as e:
            print(f"⚠️ 性能地形图失败: {e}")
            return None

    def _extract_meta_features(self):
        mf = {}
        try:
            if self.meta_knowledge_base['all_evaluations']:
                evals = self.meta_knowledge_base['all_evaluations']
                foms = [float(f) for _, f in evals if hasattr(f, '__float__')]
                if foms:
                    mf.update({
                        'fom_range': np.ptp(foms) if len(foms) > 1 else 0,
                        'fom_mean': np.mean(foms),
                        'fom_std': np.std(foms) if len(foms) > 1 else 0,
                        'best_fom': np.min(foms),
                        'n_evaluations': len(evals),
                        'search_space_coverage': self._calc_coverage(evals),
                        'performance_gradient': self._estimate_gradient(evals)
                    })
        except Exception as e:
            print(f"⚠️ 元特征失败: {e}")
        return mf

    def _calc_coverage(self, evaluations):
        try:
            pts = [p for p, _ in evaluations
                   if hasattr(p, '__len__') and len(p) == len(self.param_names)]
            if len(pts) < 2:
                return 0
            pts = np.array(pts)
            ranges = np.ptp(pts, axis=0)
            total = np.product([h - l for l, h in self.bounds])
            covered = np.product(ranges[ranges > 0])
            return covered / total if total > 0 else 0
        except Exception:
            return 0

    def _estimate_gradient(self, evaluations):
        try:
            if len(evaluations) < 10:
                return 0
            X, y = [], []
            for pt, fom in evaluations:
                if hasattr(pt, '__len__') and len(pt) == len(self.param_names):
                    X.append(pt); y.append(float(fom))
            if len(X) < 10:
                return 0
            model = LinearRegression(); model.fit(np.array(X), np.array(y))
            return np.linalg.norm(model.coef_)
        except Exception:
            return 0

    def _build_performance_predictor(self):
        try:
            if not self.meta_knowledge_base['all_evaluations']:
                return None
            X, y = [], []
            for pt, fom in self.meta_knowledge_base['all_evaluations']:
                if hasattr(pt, '__len__') and len(pt) == len(self.param_names):
                    X.append(pt); y.append(float(fom))
            if len(X) < 10:
                return None
            rf = RandomForestRegressor(n_estimators=100, max_depth=10,
                                       random_state=self.meta_random_state)
            rf.fit(np.array(X), np.array(y))
            return rf
        except Exception as e:
            print(f"⚠️ 性能预测器失败: {e}")
            return None

    def _build_region_classifier(self):
        try:
            if (self.meta_knowledge_base['performance_landscape'] is None or
                    len(self.meta_knowledge_base['all_evaluations']) < 20):
                return None
            return self.meta_knowledge_base['performance_landscape']['kmeans']
        except Exception:
            return None

    def _get_meta_optimized_kernel(self):
        try:
            ls = 0.05 if self.meta_features.get('performance_gradient', 0) > 0.1 else 0.1
            return RBF(length_scale=ls, length_scale_bounds=(1e-2, 1.0)) + \
                   WhiteKernel(noise_level=1e-10)
        except Exception:
            return RBF(length_scale=0.1, length_scale_bounds=(1e-2, 1.0)) + \
                   WhiteKernel(noise_level=1e-10)

    def _get_meta_optimized_gamma(self):
        try:
            c = self.meta_features.get('search_space_coverage', 0)
            if c > 0.7:
                return 0.1
            elif c < 0.3:
                return 0.5
            else:
                return 0.3
        except Exception:
            return 0.3

    # ---------- 基础工具 ----------
    def _discretize_parameters(self, x):
        xd = np.copy(x)
        for i in range(len(x)):
            xd[i] = np.round(x[i] * 1e9) * 1e-9
        return xd

    def _ensure_in_bounds(self, point):
        bp = point.copy()
        for i in range(len(point)):
            low, high = self.bounds[i]
            bp[i] = max(low, min(high, point[i]))
        return bp

    def _random_sample_discrete(self, n):
        pts = np.zeros((n, len(self.param_names)))
        for i in range(n):
            for j in range(len(self.param_names)):
                low, high = self.bounds[j]
                lo = int(np.round(low * 1e9)); hi = int(np.round(high * 1e9))
                pts[i, j] = np.random.randint(lo, hi + 1) * 1e-9
        return pts

    def _format_parameters(self, x):
        return ", ".join([f"{n}={x[i]*1e9:.1f}nm" for i, n in enumerate(self.param_names)])

    # ---------- 初始点 ----------
    def generate_initial_points(self, n_points):
        print(f"🎯 生成 {n_points} 个元学习初始点")
        try:
            pts = self._advanced_nv4_meta_learning_sample(n_points)
            for i, p in enumerate(pts):
                print(f"  初始点{i+1}: {self._format_parameters(p)}")
            return pts
        except Exception as e:
            print(f"❌ 初始点失败，随机: {e}")
            return self._random_sample_discrete(n_points)

    def _advanced_nv4_meta_learning_sample(self, n_points):
        try:
            pts = np.zeros((n_points, len(self.param_names)))
            if not self.meta_knowledge_base['all_evaluations']:
                return self._random_sample_discrete(n_points)
            strategies = [
                self._sample_from_nv4_optimal_regions,
                self._sample_based_on_nv5_importance,
                self._sample_from_nv5_performance_gradient,
                self._sample_nv5_diverse_points
            ]
            weights = [0.4, 0.3, 0.2, 0.1]
            for i in range(n_points):
                s = np.random.choice(strategies, p=weights)
                p = s()
                pts[i] = self._discretize_parameters(self._ensure_in_bounds(p))
            return pts
        except Exception as e:
            print(f"⚠️ 元学习采样失败: {e}")
            return self._random_sample_discrete(n_points)

    def _sample_from_nv4_optimal_regions(self):
        try:
            if self.meta_knowledge_base['performance_landscape']:
                clusters = self.meta_knowledge_base['performance_landscape']['clusters']
                best = min(clusters.values(), key=lambda x: x['mean_fom'])
                return self._mutate_nv5_point(best['center'], 0.3)
            return self._sample_from_nv5_best_points()
        except Exception as e:
            print(f"⚠️ 最优区域采样失败: {e}")
            return self._random_sample_discrete(1)[0]

    def _sample_based_on_nv5_importance(self):
        try:
            imp = self.meta_knowledge_base['parameter_importance']
            if not imp:
                return self._random_sample_discrete(1)[0]
            pt = np.zeros(len(self.param_names))
            for i, name in enumerate(self.param_names):
                if name in imp:
                    v = imp[name]
                    low, high = self.bounds[i]
                    scale = 1.0 if v > 0.3 else 0.5
                    center = (low + high) / 2
                    width = (high - low) * scale
                    nl = max(low, center - width / 2)
                    nh = min(high, center + width / 2)
                    pt[i] = np.random.randint(int(np.round(nl * 1e9)),
                                              int(np.round(nh * 1e9)) + 1) * 1e-9
            return pt
        except Exception as e:
            print(f"⚠️ 重要性采样失败: {e}")
            return self._random_sample_discrete(1)[0]

    def _mutate_nv5_point(self, point, mutation_rate=0.2):
        try:
            m = point.copy()
            imp = self.meta_knowledge_base['parameter_importance']
            for i in range(len(point)):
                name = self.param_names[i]
                rate = mutation_rate
                if name in imp:
                    rate *= (1 + imp[name])
                if np.random.random() < rate:
                    cur = point[i] * 1e9
                    if name == 'Y5':
                        pert = np.random.randint(-20, 21)
                    elif name in imp and imp[name] > 0.3:
                        pert = np.random.randint(-15, 16)
                    else:
                        pert = np.random.randint(-5, 6)
                    nv = cur + pert
                    lo = int(np.round(self.bounds[i, 0] * 1e9))
                    hi = int(np.round(self.bounds[i, 1] * 1e9))
                    m[i] = np.clip(nv, lo, hi) * 1e-9
            return m
        except Exception as e:
            print(f"⚠️ 变异失败: {e}")
            return point

    def _sample_from_nv5_best_points(self):
        try:
            evals = self.meta_knowledge_base['all_evaluations']
            if not evals:
                return self._random_sample_discrete(1)[0]
            s = sorted(evals, key=lambda x: x[1])
            nb = max(1, len(s) // 10)
            bp = s[np.random.randint(0, nb)][0]
            return self._mutate_nv5_point(bp, 0.4)
        except Exception as e:
            print(f"⚠️ 最优点采样失败: {e}")
            return self._random_sample_discrete(1)[0]

    def _sample_from_nv5_performance_gradient(self):
        try:
            if self.performance_predictor is None:
                return self._random_sample_discrete(1)[0]
            if self.best_x is not None:
                base = self.best_x.copy()
            else:
                evals = self.meta_knowledge_base['all_evaluations']
                if not evals:
                    return self._random_sample_discrete(1)[0]
                base = min(evals, key=lambda x: x[1])[0]
            return self._nv5_gradient_based_mutation(base)
        except Exception as e:
            print(f"⚠️ 梯度采样失败: {e}")
            return self._random_sample_discrete(1)[0]

    def _sample_nv5_diverse_points(self):
        return self._random_sample_discrete(1)[0]

    def _nv5_gradient_based_mutation(self, point):
        try:
            m = point.copy()
            if self.performance_predictor is not None:
                pr = point.reshape(1, -1)
                eps = 1e-9
                grad = np.zeros(len(point))
                for i in range(len(point)):
                    pp = pr.copy(); pm = pr.copy()
                    pp[0, i] += eps; pm[0, i] -= eps
                    fp = self.performance_predictor.predict(pp)[0]
                    fm = self.performance_predictor.predict(pm)[0]
                    grad[i] = (fp - fm) / (2 * eps)
                step = 5e-9
                for i in range(len(point)):
                    if abs(grad[i]) > 1e-10:
                        d = -1 if grad[i] > 0 else 1
                        nv = point[i] * 1e9 + d * step * 1e9
                        lo = int(np.round(self.bounds[i, 0] * 1e9))
                        hi = int(np.round(self.bounds[i, 1] * 1e9))
                        m[i] = np.clip(nv, lo, hi) * 1e-9
            return m
        except Exception as e:
            print(f"⚠️ 梯度变异失败: {e}")
            return point

    # ---------- 评估 ----------
    def robust_evaluate_point(self, x, max_retries=3):
        xp = self._discretize_parameters(x)
        for attempt in range(max_retries):
            try:
                self.session.switchtolayout()
                for i, name in enumerate(self.param_names):
                    self.session.setnamed("::model", name, float(xp[i]))
                self.session.setnamed("::model", "Nv", self.nv_mode)
                print(f"🔄 评估: {self._format_parameters(xp)}")
                t0 = time.time()
                self.session.run()
                print(f"  仿真耗时: {time.time()-t0:.1f}秒")
                fom = float(self.session.getresult("::model", "fom"))
                print(f"✅ FOM={fom:.6f}")
                return fom
            except Exception as e:
                print(f"❌ 评估异常 ({attempt+1}/{max_retries}): {e}")
                if attempt == max_retries - 1:
                    return float('inf')
                time.sleep(2)
        return float('inf')

    # ---------- GP / 采集 ----------
    def fit_gp_model(self):
        try:
            if len(self.X_history) < 2:
                return
            Xs = self.X_scaler.transform(self.X_history)
            ys = self.y_scaler.transform(np.array(self.y_history).reshape(-1, 1)).flatten()
            self.gp.fit(Xs, ys)
            if len(self.X_history) % 8 == 0:
                print(f"  GP模型已更新，使用 {len(self.X_history)} 个样本")
        except Exception as e:
            print(f"⚠️ GP拟合异常: {e}")

    def get_next_point(self, n_candidates=500):
        try:
            candidates = []
            strategies = [
                (self._generate_nv4_meta_global_candidate, 0.4),
                (self._generate_nv4_meta_local_candidate, 0.4),
                (self._generate_nv5_gradient_based_candidate, 0.1),
                (self._generate_nv5_diversity_candidate, 0.1)
            ]
            for s, w in strategies:
                for _ in range(int(n_candidates * w)):
                    candidates.append(s())
            candidates = np.unique(np.array(candidates), axis=0)
            if len(self.X_history) >= 2:
                acq = self._lcb_acquisition(candidates)
                best = candidates[np.argmin(acq)]
            else:
                best = candidates[np.random.randint(0, len(candidates))]
            best = self._discretize_parameters(best)
            if len(self.X_history) >= 5:
                self._evaluate_meta_learning_effectiveness(best)
            return best
        except Exception as e:
            print(f"❌ 获取下一点失败: {e}")
            return self._random_sample_discrete(1)[0]

    def _lcb_acquisition(self, candidates):
        try:
            if len(self.X_history) <= self.n_init:
                return np.random.random(len(candidates))
            progress = min(1.0, (len(self.X_history) - self.n_init) / self.n_iter)
            self.gamma = self.initial_gamma - (self.initial_gamma - self.final_gamma) * progress
            Xs = self.X_scaler.transform(candidates)
            mu, sigma = self.gp.predict(Xs, return_std=True)
            sigma = np.maximum(sigma, 1e-6)
            lcb = mu - self.gamma * sigma
            boost = self._calculate_meta_boost(candidates)
            return lcb * (1 + 0.2 * boost)
        except Exception as e:
            print(f"⚠️ LCB异常: {e}")
            return np.random.random(len(candidates))

    def _generate_nv4_meta_global_candidate(self):
        try:
            evals = self.meta_knowledge_base.get('all_evaluations', [])
            if not evals:
                return self._generate_random_global_candidate()
            base = evals[np.random.randint(0, len(evals))][0]
            return self._ensure_in_bounds(self._mutate_nv5_point(base, 0.5))
        except Exception as e:
            print(f"⚠️ 全局候选失败: {e}")
            return self._generate_random_global_candidate()

    def _generate_nv4_meta_local_candidate(self):
        try:
            if self.best_x is not None:
                return self._mutate_nv5_point(self.best_x.copy(), 0.2)
            opts = self.meta_knowledge_base.get('optimal_points', [])
            if opts:
                return self._mutate_nv5_point(opts[0], 0.1)
            return self._generate_random_global_candidate()
        except Exception as e:
            print(f"⚠️ 局部候选失败: {e}")
            return self._generate_random_global_candidate()

    def _generate_nv5_gradient_based_candidate(self):
        return self._sample_from_nv5_performance_gradient()

    def _generate_nv5_diversity_candidate(self):
        return self._sample_nv5_diverse_points()

    def _generate_random_global_candidate(self):
        try:
            c = np.zeros(len(self.param_names))
            for i in range(len(self.param_names)):
                low, high = self.bounds[i]
                lo = int(np.round(low * 1e9)); hi = int(np.round(high * 1e9))
                c[i] = np.random.randint(lo, hi + 1) * 1e-9
            return c
        except Exception as e:
            print(f"⚠️ 随机候选失败: {e}")
            return np.array([(self.bounds[i][0] + self.bounds[i][1]) / 2
                             for i in range(len(self.param_names))])

    def _calculate_meta_boost(self, candidates):
        try:
            if self.performance_predictor is None:
                return np.zeros(len(candidates))
            boosts = np.zeros(len(candidates))
            for i, c in enumerate(candidates):
                pred = self.performance_predictor.predict(c.reshape(1, -1))[0]
                if pred < -0.5:
                    boosts[i] = 1.0
                elif pred < 0:
                    boosts[i] = 0.5
                else:
                    boosts[i] = -0.5
            return boosts
        except Exception as e:
            print(f"⚠️ boost失败: {e}")
            return np.zeros(len(candidates))

    def _evaluate_meta_learning_effectiveness(self, candidate):
        try:
            if self.performance_predictor is None:
                return
            pred = self.performance_predictor.predict(candidate.reshape(1, -1))[0]
            self.meta_learning_effectiveness.append({
                'iteration': len(self.X_history) + 1,
                'predicted_fom': pred,
                'meta_strategy_used': 'nv4_to_nv5_transfer'
            })
        except Exception as e:
            print(f"⚠️ 效果评估失败: {e}")

    # ---------- 历史 / 主流程 ----------
    def update_history(self, x, y, iteration, point_type='initial'):
        try:
            self.X_history = (np.vstack([self.X_history, x])
                              if len(self.X_history) > 0 else x.reshape(1, -1))
            self.y_history.append(y)
            imp = False
            if y < self.best_y:
                self.best_y = y
                self.best_x = x.copy()
                imp = True
            self.generation_best_foms.append(self.best_y)
            if self.first_below_threshold is None and self.best_y < -0.8:
                self.first_below_threshold = iteration
            if self.first_below_085 is None and self.best_y < -0.85:
                self.first_below_085 = iteration
            pt = 'initial' if iteration <= self.n_init else 'bayesian'
            rec = {'iteration': iteration, 'FOM': y, 'best_FOM': self.best_y,
                   'type': pt, 'improvement': imp, 'run_id': self.run_id,
                   'gamma': self.gamma}
            for i, name in enumerate(self.param_names):
                rec[name] = x[i]
            self.iteration_data.append(rec)
            return imp
        except Exception as e:
            print(f"⚠️ 更新历史失败: {e}")
            return False

    def optimize(self):
        print(f"\n🚀 元学习Nv=5优化 (运行{self.run_id}, seed={self.random_seed})")
        total_t0 = time.time()

        print(f"\n🔍 阶段1: 初始探索 ({self.n_init}点)")
        init_pts = self.generate_initial_points(self.n_init)
        for i, p in enumerate(init_pts):
            y = self.robust_evaluate_point(p)
            imp = self.update_history(p, y, i + 1, 'initial')
            print(f"  点{i+1}: FOM={y:.6f}, 最佳={self.best_y:.6f}{' 🎯' if imp else ''}")

        if len(self.X_history) >= 2:
            self.X_scaler.fit(self.X_history)
            self.y_scaler.fit(np.array(self.y_history).reshape(-1, 1))
            print("✅ 数据标准化完成")

        print(f"\n🔍 阶段2: BO ({self.n_iter}次)")
        opt_t0 = time.time()
        for i in range(self.n_iter):
            it = i + 1 + self.n_init
            print(f"\n--- 第 {it} 次迭代 --- 当前最佳: {self.best_y:.6f}")
            self.fit_gp_model()
            x_next = self.get_next_point()
            y_next = self.robust_evaluate_point(x_next)
            imp = self.update_history(x_next, y_next, it, 'bayesian')
            print(f"迭代{it:3d}: FOM={y_next:.6f}, 最佳={self.best_y:.6f}{' 🎯' if imp else ''}")
            if it % 8 == 0:
                self._save_progress()

        opt_time = time.time() - opt_t0
        total_time = time.time() - total_t0
        self._save_final_results(total_time, opt_time)
        knowledge_file = self._save_experience_knowledge()

        print(f"\n✅ 完成! 最佳FOM: {self.best_y:.6f}, 总时间: {total_time/60:.1f}分钟")
        return {
            'best_parameters': self.best_x,
            'best_fom': self.best_y,
            'convergence_history': self.iteration_data.copy(),
            'generation_best_foms': self.generation_best_foms.copy(),
            'first_below_threshold': self.first_below_threshold,
            'first_below_085': self.first_below_085,
            'knowledge_file': knowledge_file,
            'meta_learning_effectiveness': self.meta_learning_effectiveness,
            'random_seed': self.random_seed
        }

    def _save_progress(self):
        try:
            if len(self.iteration_data) < 5:
                return
            pd.DataFrame(self.iteration_data).to_csv(
                os.path.join(self.run_dir, 'iteration_data.csv'), index=False)
            self._plot_convergence()
            print(f"💾 进度已保存: {self.run_dir}")
        except Exception as e:
            print(f"⚠️ 保存进度失败: {e}")

    def _plot_convergence(self):
        try:
            if len(self.iteration_data) < 10:
                return
            its = [d['iteration'] for d in self.iteration_data]
            foms = [d['FOM'] for d in self.iteration_data]
            best = [d['best_FOM'] for d in self.iteration_data]
            types = [d['type'] for d in self.iteration_data]
            gammas = [d.get('gamma', 0.3) for d in self.iteration_data]
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            colors = ['blue' if t == 'initial' else 'red' for t in types]
            ax1.scatter(its, foms, c=colors, alpha=0.6, label='评估点')
            ax1.plot(its, best, 'g-', linewidth=2, label='最佳FOM')
            ax1.axvline(x=self.n_init, color='orange', linestyle='--', label='初始结束')
            ax1.set_xlabel('迭代'); ax1.set_ylabel('FOM')
            ax1.set_title(f'元学习Nv=5收敛 (运行{self.run_id})')
            ax1.legend(); ax1.grid(True, alpha=0.3)
            ax2.plot(its[self.n_init:], gammas[self.n_init:], 'purple', linewidth=2)
            ax2.set_xlabel('迭代'); ax2.set_ylabel('γ')
            ax2.set_title('动态LCB γ')
            ax2.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(self.run_dir, 'convergence_plot.png'),
                        dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"⚠️ 绘图失败: {e}")

    def _save_final_results(self, total_time, opt_time):
        try:
            results = {
                'best_parameters': {n: self.best_x[i] for i, n in enumerate(self.param_names)},
                'best_FOM': self.best_y,
                'total_iterations': len(self.iteration_data),
                'total_time_seconds': total_time,
                'optimization_time_seconds': opt_time,
                'run_id': self.run_id,
                'random_seed': self.random_seed,
                'meta_random_state': self.meta_random_state,
                'param_names': self.param_names,
                'bounds': self.bounds,
                'completion_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'generation_best_foms': self.generation_best_foms,
                'first_below_threshold': self.first_below_threshold,
                'first_below_085': self.first_below_085,
                'meta_learning_files': self.meta_learning_files,
                'meta_learning_effectiveness': self.meta_learning_effectiveness,
                'knowledge_transfer': 'nv4_to_nv5_with_y5_expansion',
                'acquisition_function': 'LCB',
                'gamma_initial': self.initial_gamma,
                'gamma_final': self.final_gamma
            }
            with open(os.path.join(self.run_dir, 'final_results.pkl'), 'wb') as f:
                pickle.dump(results, f)
            pd.DataFrame(self.iteration_data).to_csv(
                os.path.join(self.run_dir, 'iteration_data.csv'), index=False)
            with open(os.path.join(self.run_dir, 'summary.txt'), 'w') as f:
                f.write(f"元学习Nv=5优化摘要 (运行{self.run_id})\n" + "=" * 70 + "\n")
                f.write(f"随机种子: {self.random_seed}\n")
                f.write(f"元学习先验种子: {self.meta_random_state}\n")
                f.write(f"参数: {self.param_names}\n")
                f.write(f"元学习文件: {[os.path.basename(x) for x in self.meta_learning_files]}\n")
                f.write(f"LCB: γ从{self.initial_gamma}衰减到{self.final_gamma}\n")
                f.write(f"最佳FOM: {self.best_y:.6f}\n")
                f.write(f"首次<-0.8: {self.first_below_threshold}\n")
                f.write(f"首次<-0.85: {self.first_below_085}\n")
                f.write(f"仿真预算: {self.n_init}+{self.n_iter}={self.n_init+self.n_iter}\n")
                f.write(f"总耗时: {total_time/60:.1f}分钟\n")
            print(f"📄 结果已保存: {self.run_dir}")
        except Exception as e:
            print(f"⚠️ 保存失败: {e}")

    def _save_experience_knowledge(self):
        try:
            kb = {
                'optimal_points': [self.best_x],
                'all_evaluations': list(zip(self.X_history, self.y_history)),
                'param_names': self.param_names,
                'run_id': self.run_id,
                'random_seed': self.random_seed,
                'best_FOM': self.best_y,
                'bounds': self.bounds,
                'created_time': datetime.now(),
                'generation_best_foms': self.generation_best_foms,
                'first_below_threshold': self.first_below_threshold,
                'first_below_085': self.first_below_085,
                'source_knowledge': 'nv4_adapted_to_nv5',
                'acquisition_function': 'LCB',
                'gamma_initial': self.initial_gamma,
                'gamma_final': self.final_gamma
            }
            fp = os.path.join(self.run_dir, 'experience_knowledge.pkl')
            with open(fp, 'wb') as f:
                pickle.dump(kb, f)
            print(f"💾 经验知识已保存: {fp}")
            return fp
        except Exception as e:
            print(f"⚠️ 保存知识失败: {e}")
            return None


def run_three_meta_learning_optimizations(lsf_file_path, meta_learning_files,
                                          n_runs=3, meta_random_state=42):
    print("🚀 元学习Nv=5优化 - 3次独立运行（固定种子）")
    print(f"  配置: 8初始点 + 64BO = 72次/运行")
    print(f"  随机种子: run_id*1000 (1000/2000/3000)")
    print(f"  元学习先验种子: {meta_random_state}")

    bounds_dict = {
        'X2': [0.0, 0.3e-6], 'X_yu': [0.0, 0.6e-6],
        'Y1': [0.65e-6, 1.05e-6], 'Y2': [1.2e-6, 1.8e-6],
        'Y3': [1.2e-6, 1.8e-6], 'Y4': [1.2e-6, 1.8e-6],
        'Y5': [1.2e-6, 1.8e-6],
    }
    bounds = np.array([bounds_dict[n] for n in bounds_dict])

    all_results = []
    for run_id in range(1, n_runs + 1):
        seed = run_id * 1000
        np.random.seed(seed)
        print(f"\n{'='*80}\n🔄 运行 {run_id}/{n_runs} (seed={seed})\n{'='*80}")
        try:
            session = lumapi.FDTD()
            session.load(lsf_file_path)
            opt = AdvancedMetaLearningNV5FromNV4Optimizer(
                session, bounds, meta_learning_files,
                run_id=run_id, random_seed=seed,
                meta_random_state=meta_random_state)
            results = opt.optimize()
            all_results.append(results)
            session.close()
            print(f"✅ 运行{run_id}完成! FOM={results['best_fom']:.6f}")
        except Exception as e:
            print(f"❌ 运行{run_id}失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    if all_results:
        _statistical_analysis(all_results)
    return all_results


def _statistical_analysis(all_results):
    stats_dir = "./advanced_meta_learning_nv5_from_nv4_runs/three_runs_stat"
    os.makedirs(stats_dir, exist_ok=True)
    foms = [r['best_fom'] for r in all_results]
    b08 = [r['first_below_threshold'] for r in all_results if r['first_below_threshold'] is not None]
    b085 = [r['first_below_085'] for r in all_results if r['first_below_085'] is not None]

    print(f"\n{'='*80}\n📊 元学习Nv=5 - 3次运行统计\n{'='*80}")
    print(f"  最终FOM均值: {np.mean(foms):.6f}")
    print(f"  最终FOM标准差: {np.std(foms):.6f}")
    print(f"  范围: [{np.min(foms):.6f}, {np.max(foms):.6f}]")
    if b08:
        print(f"  首次<-0.8均值: {np.mean(b08):.1f}")
    if b085:
        print(f"  首次<-0.85均值: {np.mean(b085):.1f}")
    for r in all_results:
        print(f"  Run {r['run_id']} (seed={r['random_seed']}): "
              f"FOM={r['best_fom']:.6f}, 首次<-0.8={r['first_below_threshold']}")

    max_it = max(len(r['generation_best_foms']) for r in all_results)
    gen_data = []
    for i in range(max_it):
        vals = [r['generation_best_foms'][i] for r in all_results
                if i < len(r['generation_best_foms'])]
        gen_data.append(vals)
    means = [np.mean(v) if v else np.nan for v in gen_data]
    stds = [np.std(v) if len(v) > 1 else 0 for v in gen_data]

    plt.figure(figsize=(12, 8))
    colors = ['red', 'blue', 'green']
    labels = [f"运行{r['run_id']}" for r in all_results]
    for i, r in enumerate(all_results):
        if i < len(colors):
            its = list(range(1, len(r['generation_best_foms']) + 1))
            plt.plot(its, r['generation_best_foms'], color=colors[i],
                     alpha=0.7, linewidth=1.5, label=labels[i])
    valid = [i for i, m in enumerate(means) if not np.isnan(m)]
    if valid:
        vm = np.array([means[i] for i in valid])
        vs = np.array([stds[i] for i in valid])
        vi = [i + 1 for i in valid]
        plt.plot(vi, vm, 'black', linewidth=3, label='均值', marker='o', markersize=4)
        plt.fill_between(vi, vm - vs, vm + vs, alpha=0.2, color='gray', label='±1std')
    plt.axhline(y=-0.8, color='orange', linestyle='--', linewidth=2)
    plt.axhline(y=-0.85, color='purple', linestyle='--', linewidth=2)
    plt.xlabel('迭代'); plt.ylabel('最佳FOM')
    plt.title('元学习Nv=5 - 3次运行收敛曲线 (固定种子)')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(stats_dir, 'meta_learning_3runs.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(labels, foms, color='skyblue', edgecolor='black')
    plt.axhline(np.mean(foms), color='red', linestyle='--',
                label=f'均值 {np.mean(foms):.6f}')
    plt.ylabel('最佳FOM'); plt.title('元学习Nv=5 - 3次运行最佳FOM')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(stats_dir, 'meta_learning_3runs_bar.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 统计图已保存: {stats_dir}")


if __name__ == "__main__":
    lsf_file_path = r"path/to/MOC_gaojie N23.fsp"
    meta_learning_files = [
       r"path/to/Nv4_experience_knowledge.pkl"
    ]
    try:
        results = run_three_meta_learning_optimizations(
            lsf_file_path, meta_learning_files, n_runs=3, meta_random_state=42)
        print("\n🎉 元学习Nv=5 - 3次运行完成!")
    except Exception as e:
        print(f"❌ 主程序失败: {e}")
        import traceback
        traceback.print_exc()