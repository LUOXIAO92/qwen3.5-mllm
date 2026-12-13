"""五维正交组合（语言 × 科目 × 子科目 × 题型 × 难度）STEM 元指令生成器与 CPU 过滤（任务 #82）。

设计要点（参考 pipeline/replay/meta_prompts.py 的键值对写法，避免多语种词尾变格错误）：
- 18 种目标语言：zh, en, ja, ko, de, fr, ru, pt, es, it, id, ms, th, vi, fil, ar, tr, fa；
- 12 个一级学科 × 每学科 20 个定理/机制级细分考点 = 240 个子科目；
- 7 种题型（含第 7 种无复杂公式口述原理辨析题，专供多语言 TTS 合成语音提问）；
- 3 个难度档次（中学进阶、大学本科基础、高年级综合）；
- 总正交组合数：18 × 240 × 7 × 3 = 90,720（>= 85,000）。

元指令仅用于让原始 Qwen3.5-2B（enable_thinking = False）生成题目本身，不进入最终保存的训练上下文。
"""

from __future__ import annotations

import random
import re
import unicodedata

from pipeline.opd.selfplay import TARGET_LANGS_18

LANGS = TARGET_LANGS_18

DIFFICULTIES = ("high_school_adv", "undergrad_core", "advanced_synthesis")

QUESTION_TYPES = (
    "quantitative",
    "proof_counterexample",
    "limit_sensitivity",
    "debug_fix",
    "experiment_modeling",
    "mcq_distractors",
    "oral_conceptual",
)

# 12 个一级学科，每学科 20 个具体定理/机制级考点（共 240 个），每项为 (编号, 中文名, 国际通用英文名)
SUBJECT_CATALOG = {
    "mathematics": {
        "zh": "数学",
        "en": "Mathematics",
        "topics": (
            ("math_euler_lagrange", "欧拉-拉格朗日变分方程", "Euler-Lagrange variational equation"),
            ("math_stokes_theorem", "广义斯托克斯定理与微分形式", "Generalized Stokes theorem and differential forms"),
            ("math_spectral_decomp", "实对称与厄米矩阵谱分解", "Spectral decomposition of symmetric and Hermitian matrices"),
            ("math_svd_lowrank", "奇异值分解与 Eckart-Young 最佳低秩逼近", "Singular value decomposition and Eckart-Young best low-rank approximation"),
            ("math_cauchy_residue", "柯西留数定理与围道积分", "Cauchy residue theorem and contour integration"),
            ("math_fourier_plancherel", "傅里叶变换卷积与 Plancherel 等距定理", "Fourier convolution and Plancherel theorem"),
            ("math_picard_lindelof", "常微分方程 Picard-Lindelof 存在唯一性", "Picard-Lindelof existence and uniqueness for ODEs"),
            ("math_sturm_liouville", "Sturm-Liouville 本征值问题与正交完备性", "Sturm-Liouville eigenvalue problem and orthogonality"),
            ("math_banach_contraction", "Banach 压缩映射不动点定理", "Banach contraction mapping fixed-point theorem"),
            ("math_lagrange_kkt", "KKT 条件与凸优化对偶间隙", "KKT conditions and convex optimization duality gap"),
            ("math_implicit_function", "隐函数定理与雅可比矩阵非奇异性", "Implicit function theorem and non-singular Jacobian"),
            ("math_galois_solvability", "多项式方程根式可解性与伽罗瓦群", "Solvability by radicals and Galois group"),
            ("math_sylow_theorems", "有限群 Sylow 定理与正规子群判定", "Sylow theorems and normal subgroup criterion"),
            ("math_chinese_remainder", "中国剩余定理与模算术环同构", "Chinese remainder theorem and ring isomorphism"),
            ("math_riemann_zeta", "黎曼级数条件收敛与重排定理", "Riemann series conditional convergence and rearrangement"),
            ("math_arzela_ascoli", "Arzela-Ascoli 紧致性与等度连续性", "Arzela-Ascoli compactness and equicontinuity"),
            ("math_greens_function", "边值问题格林函数构造方法", "Green's function construction for boundary value problems"),
            ("math_bezier_curvature", "平面参数曲线曲率与渐屈线", "Plane parametric curve curvature and evolute"),
            ("math_jensen_inequality", "凸函数 Jensen 不等式与算术几何均值推广", "Jensen inequality for convex functions"),
            ("math_qr_givens", "QR 分解与 Householder 反射数值稳定性", "QR factorization and numerical stability of Householder reflections"),
        ),
    },
    "physics": {
        "zh": "物理",
        "en": "Physics",
        "topics": (
            ("phys_noether_symmetry", "诺特定理与连续对称性守恒量", "Noether theorem and conserved currents from continuous symmetry"),
            ("phys_hamilton_jacobi", "哈密顿正则方程与泊松括号", "Hamilton canonical equations and Poisson brackets"),
            ("phys_maxwell_poynting", "麦克斯韦方程组与坡印廷能流定理", "Maxwell equations and Poynting energy flux theorem"),
            ("phys_fresnel_brewster", "菲涅耳反射折射公式与布儒斯特角", "Fresnel reflection equations and Brewster angle"),
            ("phys_faraday_eddy", "法拉第电磁感应与磁通量边界条件", "Faraday induction law and magnetic flux boundary conditions"),
            ("phys_schrodinger_tunneling", "一维方势垒量子隧穿与透射系数", "1D rectangular barrier quantum tunneling transmission"),
            ("phys_harmonic_ladder", "量子谐振子升降算符与零点能", "Quantum harmonic oscillator ladder operators and zero-point energy"),
            ("phys_pauli_fermi", "费米-狄拉克分布与简并电子气费米能", "Fermi-Dirac distribution and degenerate electron Fermi energy"),
            ("phys_boltzmann_equip", "麦克斯韦-玻尔兹曼分布与能量均分定理", "Maxwell-Boltzmann distribution and equipartition theorem"),
            ("phys_lorentz_boost", "狭义相对论洛伦兹变换与四维动量不变量", "Lorentz transformation and four-momentum invariant"),
            ("phys_doppler_relativistic", "相对论多普勒频移与横向效应", "Relativistic Doppler shift and transverse effect"),
            ("phys_bragg_diffraction", "布拉格衍射条件与倒易点阵", "Bragg diffraction condition and reciprocal lattice"),
            ("phys_fabry_perot", "法布里-珀罗干涉仪精细度与自由光谱程", "Fabry-Perot interferometer finesse and free spectral range"),
            ("phys_zeeman_splitting", "反常塞曼效应与朗德 g 因子", "Anomalous Zeeman splitting and Lande g-factor"),
            ("phys_planck_blackbody", "普朗克黑体辐射定律与维恩位移", "Planck blackbody radiation law and Wien displacement"),
            ("phys_angular_clebsch", "角动量耦合与 Clebsch-Gordan 选择定则", "Angular momentum coupling and Clebsch-Gordan selection rules"),
            ("phys_gyroscopic_precession", "刚体定点进动与欧拉动力学方程", "Rigid body gyroscopic precession and Euler equations"),
            ("phys_casimir_screening", "德拜屏蔽长度与等离子体振荡频率", "Debye screening length and plasma oscillation frequency"),
            ("phys_compton_scattering", "康普顿散射波长偏移与电子反冲", "Compton scattering wavelength shift and electron recoil"),
            ("phys_hall_quantization", "霍尔效应载流子浓度与迁移率测定", "Hall effect carrier density and mobility measurement"),
        ),
    },
    "chemistry": {
        "zh": "化学",
        "en": "Chemistry",
        "topics": (
            ("chem_nernst_electro", "能斯特方程与原电池非标准电动势", "Nernst equation and non-standard electrochemical cell potential"),
            ("chem_henderson_buffer", "Henderson-Hasselbalch 缓冲容量与滴定突跃", "Henderson-Hasselbalch buffer capacity and titration equivalence"),
            ("chem_arrhenius_eyring", "阿伦尼乌斯活化能与 Eyring 过渡态理论", "Arrhenius activation energy and Eyring transition state theory"),
            ("chem_langmuir_adsorption", "朗缪尔单分子层吸附等温线与解离吸附", "Langmuir monolayer adsorption isotherm and dissociative binding"),
            ("chem_michaelis_menten", "米氏酶动力学与竞争性抑制 Lineweaver-Burk 关系", "Michaelis-Menten kinetics and competitive inhibition"),
            ("chem_woodward_hoffmann", "前线轨道对称性与 Woodward-Hoffmann 电环化选择性", "Frontier orbital symmetry and Woodward-Hoffmann electrocyclization"),
            ("chem_crystal_field", "八面体与四面体配合物晶体场分裂能及高低自旋", "Crystal field splitting energy and high/low spin complexes"),
            ("chem_born_haber", "玻恩-哈伯热化学循环与离子晶体晶格能", "Born-Haber thermochemical cycle and ionic lattice energy"),
            ("chem_clausius_clapeyron", "克拉佩龙-克劳修斯方程与相图三相点", "Clausius-Clapeyron equation and phase diagram triple point"),
            ("chem_raoult_azeotrope", "拉乌尔定律正负偏差与共沸精馏极限", "Raoult law deviations and azeotropic distillation limits"),
            ("chem_sn1_sn2_stereochem", "SN1 与 SN2 亲核取代立体化学与溶剂效应", "SN1 vs SN2 nucleophilic substitution stereochemistry and solvent effects"),
            ("chem_aldol_enolate", "动力学与热力学烯醇负离子控制下的羟醛缩合", "Kinetic vs thermodynamic enolate control in aldol condensation"),
            ("chem_molecular_orbital", "同核与异核双原子分子轨道能级及键级反常", "Homonuclear and heteronuclear diatomic MO bond order"),
            ("chem_ksp_common_ion", "难溶电解质溶度积与同离子效应配位溶解", "Solubility product equilibrium with common-ion and complexation"),
            ("chem_vsepr_hybrid", "超价分子三中心四电子键与立体构型", "Hypervalent three-center four-electron bonding and geometry"),
            ("chem_steady_state_mech", "复杂链式反应稳态近似与速率控制步骤", "Steady-state approximation in multi-step reaction mechanisms"),
            ("chem_beer_lambert", "朗伯-比尔定律偏差与双组分分光光度定量", "Beer-Lambert law deviations and two-component spectrophotometry"),
            ("chem_nmr_splitting", "核磁共振化学位移与 Karplus 二面角偶合常数", "NMR chemical shift and Karplus dihedral coupling constant"),
            ("chem_electrolysis_faraday", "法拉第电解定律与极化超电势能耗", "Faraday electrolysis laws and overpotential energy loss"),
            ("chem_colligative_vant", "依数性凝固点降低与范特霍夫电离因子", "Freezing point depression and van 't Hoff dissociation factor"),
        ),
    },
    "biology_physiology": {
        "zh": "生物与生理",
        "en": "Biology and Physiology",
        "topics": (
            ("bio_hodgkin_huxley", "动作电位钠钾离子通道门控与 Hodgkin-Huxley 机制", "Action potential Na/K channel gating and Hodgkin-Huxley model"),
            ("bio_goldman_ghk", "静息膜电位与 Goldman-Hodgkin-Katz 方程", "Resting membrane potential and Goldman-Hodgkin-Katz equation"),
            ("bio_bohr_hemoglobin", "血红蛋白协同结合与波尔效应氧解离曲线", "Hemoglobin cooperative oxygen binding and Bohr shift"),
            ("bio_hardy_weinberg", "哈迪-温伯格平衡偏离与杂合子优势选择", "Hardy-Weinberg equilibrium deviation and heterozygote advantage"),
            ("bio_chemiosmotic_atp", "线粒体化学渗透假说与质子动力势 ATP 合酶", "Chemiosmotic proton motive force and ATP synthase"),
            ("bio_c3_c4_cam", "C3、C4 与 CAM 光合碳同化途径与光呼吸抑制", "C3, C4, and CAM carbon fixation and photorespiration"),
            ("bio_lac_operon", "大肠杆菌乳糖操纵子正负双重调控机制", "Lac operon dual positive and negative transcriptional regulation"),
            ("bio_crispr_pam", "CRISPR-Cas9 PAM 序列识别与双链断裂修复途径", "CRISPR-Cas9 PAM recognition and DSB repair pathways"),
            ("bio_frank_starling", "心脏 Frank-Starling 机制与压力-容积环", "Cardiac Frank-Starling mechanism and pressure-volume loop"),
            ("bio_nephron_counter", "肾单位髓袢逆流倍增与尿液浓缩渗透梯度", "Nephron loop of Henle countercurrent multiplication"),
            ("bio_lotka_volterra", "捕食者-猎物 Lotka-Volterra 相平面稳定性", "Lotka-Volterra predator-prey phase plane stability"),
            ("bio_synaptic_quantal", "神经肌肉接头乙酰胆碱量子释放与重度去极化阻滞", "Synaptic quantal neurotransmitter release and endplate potential"),
            ("bio_dna_lagging", "DNA 半不连续复制与冈崎片段引物替换", "Semidiscontinuous DNA replication and Okazaki fragment maturation"),
            ("bio_mhc_presentation", "MHC I 类与 II 类抗原呈递通路及 T 细胞激活", "MHC class I vs II antigen presentation and T-cell activation"),
            ("bio_pcr_efficiency", "实时定量 PCR 扩增效率与 ΔΔCt 相对定量", "qPCR amplification efficiency and delta-delta Ct quantification"),
            ("bio_starling_capillary", "毛细血管 Starling 滤过力平衡与组织水肿机制", "Capillary Starling fluid exchange forces and edema"),
            ("bio_allosteric_mwc", "变构酶 Monod-Wyman-Changeux 齐变模型", "Monod-Wyman-Changeux concerted model of allosteric enzymes"),
            ("bio_genetic_linkage", "三点测交基因连锁图距与并发系数", "Three-point testcross genetic linkage mapping and interference"),
            ("bio_alveolar_gas", "肺泡气体方程与通气/血流比值失调低氧血症", "Alveolar gas equation and V/Q mismatch hypoxemia"),
            ("bio_apoptosis_caspase", "内源性与外源性细胞凋亡 Caspase 级联通路", "Intrinsic and extrinsic apoptosis caspase cascades"),
        ),
    },
    "computer_science": {
        "zh": "计算机",
        "en": "Computer Science",
        "topics": (
            ("cs_dijkstra_negative", "Dijkstra 最短路贪心不变量与负权边失效", "Dijkstra shortest path invariant and failure on negative edges"),
            ("cs_union_find_ackermann", "并查集按秩合并与路径压缩摊还复杂度", "Disjoint-set union by rank and path compression amortized bound"),
            ("cs_kmp_prefix", "KMP 字符串匹配前缀函数与自动机状态转移", "KMP prefix function failure table and linear matching"),
            ("cs_fft_ntt_poly", "快速傅里叶与数论变换多项式乘法位逆序", "FFT and NTT polynomial multiplication and bit-reversal"),
            ("cs_maxflow_mincut", "Ford-Fulkerson 增广路与最大流最小割定理", "Max-flow min-cut theorem and Dinic level graph"),
            ("cs_dp_bitmask_tsp", "状态压缩动态规划与子集枚举优化", "Bitmask dynamic programming and subset convolution"),
            ("cs_bplus_tree_split", "B+ 树页分裂并发锁耦合与范围查询 I/O", "B+ tree node split, latch crabbing, and range scan I/O"),
            ("cs_mvcc_snapshot", "数据库多版本并发控制快照隔离与写偏斜异常", "MVCC snapshot isolation and write skew anomaly"),
            ("cs_raft_safety", "Raft 共识日志匹配属性与领导者完备性", "Raft log matching property and leader completeness"),
            ("cs_cache_mesi", "CPU 多核 MESI 缓存一致性协议与伪共享", "Multicore MESI cache coherence protocol and false sharing"),
            ("cs_virtual_tlb", "多级页表地址翻译与 TLB 击穿开销", "Multi-level page table translation and TLB shootdown cost"),
            ("cs_branch_predictor", "分支预测流水线冲刷惩罚与无分支条件传送", "Branch misprediction pipeline flush and branchless CMOV"),
            ("cs_lockfree_aba", "无锁 CAS 栈 ABA 问题与纪元内存回收", "Lock-free CAS ABA problem and epoch-based reclamation"),
            ("cs_tcp_congestion", "TCP CUBIC/AIMD 拥塞窗口与带宽时延积", "TCP AIMD congestion window and bandwidth-delay product"),
            ("cs_bloom_filter", "布隆过滤器最优哈希函数数与假阳性上界", "Bloom filter optimal hash count and false-positive bound"),
            ("cs_lsm_compaction", "LSM-Tree 写放大、读放大与层级压缩权衡", "LSM-tree write vs read amplification in leveled compaction"),
            ("cs_tarjan_scc", "Tarjan 有向图强连通分量与割点低链值", "Tarjan strongly connected components and articulation low-link"),
            ("cs_ssa_dominance", "编译器静态单赋值形式支配边界与 phi 节点", "Compiler SSA dominance frontier and phi-node placement"),
            ("cs_gc_tri_color", "三色标记垃圾回收写屏障与浮动垃圾", "Tri-color mark-sweep GC write barriers and floating garbage"),
            ("cs_rope_attention_kv", "Transformer 自注意力 KV 缓存显存带宽与分块计算", "Transformer attention KV-cache memory bandwidth and tiling"),
        ),
    },
    "ee_signal_control": {
        "zh": "电子电气与信号控制",
        "en": "Electrical Engineering, Signal Processing, and Control",
        "topics": (
            ("ee_nyquist_aliasing", "奈奎斯特采样定理与带通采样频谱混叠", "Nyquist sampling theorem and bandpass aliasing"),
            ("ee_z_transform_roc", "Z 变换收敛域与因果稳定极点分布", "Z-transform region of convergence and causal stability"),
            ("ee_fir_linear_phase", "线性相位 FIR 滤波器对称条件与零点约束", "Linear-phase FIR filter symmetry and zero locations"),
            ("ee_bode_phase_margin", "伯德图相位裕度、增益裕度与二阶系统超调", "Bode phase/gain margin and second-order step overshoot"),
            ("ee_nyquist_criterion", "奈奎斯特稳定判据与右半平面开环极点包围", "Nyquist stability criterion and RHP pole encirclements"),
            ("ee_kalman_riccati", "离散卡尔曼滤波预测-更新步与 Riccati 收敛", "Discrete Kalman filter predict-update and Riccati convergence"),
            ("ee_lqr_controllability", "线性系统能控性能观性与 LQR 状态反馈", "Linear system controllability, observability, and LQR"),
            ("ee_smith_chart_match", "传输线四分之一波长阻抗变换与史密斯圆图匹配", "Quarter-wave transmission line transformer and impedance matching"),
            ("ee_buck_ccm_dcm", "降压 Buck 变换器连续与断续导通模式伏秒平衡", "Buck converter CCM vs DCM volt-second balance"),
            ("ee_opamp_gbw", "运算放大器增益带宽积与压摆率失真限制", "Op-amp gain-bandwidth product and slew-rate distortion"),
            ("ee_mosfet_miller", "共源放大器米勒效应与主极点频率补偿", "Common-source MOSFET Miller effect and dominant-pole compensation"),
            ("ee_pll_phase_noise", "锁相环二阶环路滤波器阻尼比与相位噪声传递", "Phase-locked loop damping and phase noise transfer"),
            ("ee_shannon_awgn", "香农 AWGN 信道容量与功率-带宽极限权衡", "Shannon AWGN channel capacity and power-bandwidth limit"),
            ("ee_ofdm_cyclic_prefix", "OFDM 循环前缀抗多径符号间干扰长度下界", "OFDM cyclic prefix length against multipath ISI"),
            ("ee_viterbi_trellis", "卷积码网格图维特比最大似然序列译码", "Viterbi maximum-likelihood trellis decoding for convolutional codes"),
            ("ee_fft_leakage_window", "有限长 DFT 频谱泄漏、栅栏效应与窗函数主瓣宽", "DFT spectral leakage, scalloping loss, and window sidelobes"),
            ("ee_adc_enob_quant", "ADC 量化噪声信噪比与过采样有效位数提升", "ADC quantization SNR and oversampling ENOB gain"),
            ("ee_three_phase_park", "三相交流系统 Park/Clarke dq 坐标变换解耦", "Three-phase Clarke and Park dq reference frame decoupling"),
            ("ee_pid_windup", "PID 控制积分饱和与前馈抗饱和补偿", "PID integral windup and anti-windup back-calculation"),
            ("ee_waveguide_cutoff", "矩形波导 TE10 主模截止频率与群相速度乘积", "Rectangular waveguide TE10 cutoff frequency and group-phase velocity"),
        ),
    },
    "earth_astronomy": {
        "zh": "地球与天文",
        "en": "Earth and Planetary Astronomy",
        "topics": (
            ("astro_kepler_visviva", "活力公式与椭圆轨道霍曼转移 Δv 计算", "Vis-viva equation and Hohmann orbital transfer delta-v"),
            ("astro_roche_limit", "刚体与流体潮汐洛希极限推导", "Rigid and fluid tidal Roche limit"),
            ("astro_jeans_instability", "分子云金斯质量与引力坍缩判据", "Jeans mass and gravitational collapse instability"),
            ("astro_eddington_lum", "爱丁顿光度极限与辐射压平衡", "Eddington luminosity limit and radiation pressure balance"),
            ("astro_transit_depth", "系外行星凌星光变深度与视向速度质量下限", "Exoplanet transit depth and radial velocity minimum mass"),
            ("astro_hubble_friedmann", "弗里德曼方程与平直宇宙临界密度演化", "Friedmann equation and critical density cosmological evolution"),
            ("astro_stellar_hr_virial", "恒星流体静力学平衡与维里定理负热容", "Stellar hydrostatic equilibrium and virial negative heat capacity"),
            ("astro_snell_seismic", "地震波 Snell 射线参数与莫霍面首波折射", "Seismic Snell ray parameter and head-wave refraction"),
            ("astro_coriolis_geostrophic", "科里奥利力地转风平衡与罗斯贝数判据", "Coriolis geostrophic balance and Rossby number"),
            ("astro_ekman_spiral", "海洋埃克曼螺线与沿岸上升流净输运", "Oceanic Ekman spiral and net Ekman transport"),
            ("astro_radiative_greenhouse", "单层/双层灰体大气辐射平衡与温室增温", "Grey-atmosphere radiative equilibrium greenhouse model"),
            ("astro_clausius_moist", "湿绝热递减率与抬升凝结高度饱和水汽压", "Moist adiabatic lapse rate and lifting condensation level"),
            ("astro_isostasy_airy", "岩石圈 Airy 地壳均衡与布格重力异常", "Airy crustal isostasy and Bouguer gravity anomaly"),
            ("astro_radiocarbon_isochron", "Rb-Sr 等时线定年与初始同位素比值消除", "Rubidium-strontium isochron dating without initial daughter assumption"),
            ("astro_synodic_retrograde", "行星会合周期与外行星逆行张角条件", "Planetary synodic period and apparent retrograde motion"),
            ("astro_lagrange_l1_l2", "限制性三体问题共线拉格朗日点 L1/L2 近似位置", "Restricted three-body collinear Lagrange points L1 and L2"),
            ("astro_darcy_groundwater", "饱和多孔介质达西定律与承压含水层降落漏斗", "Darcy groundwater flow law and confined aquifer drawdown"),
            ("astro_milankovitch_insol", "米兰科维奇轨道偏心率、斜率与岁差日照调控", "Milankovitch orbital eccentricity, obliquity, and precession forcing"),
            ("astro_synchrotron_cooling", "天体物理相对论电子同步辐射冷却时标", "Astrophysical synchrotron cooling timescale"),
            ("astro_shallow_tsunami", "浅水重力波色散关系与海啸近岸浅化波高增长", "Shallow-water wave speed and tsunami shoaling amplitude"),
        ),
    },
    "engineering_mechanics": {
        "zh": "工程力学",
        "en": "Engineering Mechanics",
        "topics": (
            ("mech_euler_bernoulli", "欧拉-伯努利梁挠曲线微分方程与奇异函数", "Euler-Bernoulli beam deflection equation and boundary conditions"),
            ("mech_castigliano_energy", "卡氏第二定理求解超静定桁架与曲梁位移", "Castigliano second theorem for statically indeterminate structures"),
            ("mech_mohr_circle_3d", "二维与三维应力莫尔圆、主应力及最大剪应力", "Mohr circle, principal stresses, and maximum shear stress"),
            ("mech_euler_buckling", "细长压杆欧拉屈曲临界载荷与有效长度系数", "Euler column buckling critical load and end-condition factor"),
            ("mech_saint_venant_torsion", "圆轴与薄壁闭口截面扭转剪流布雷特公式", "Torsion of circular shafts and Bredt thin-walled closed tubes"),
            ("mech_shear_center", "非对称开口薄壁截面弯曲剪流与剪心位置", "Shear flow and shear center in open thin-walled cross-sections"),
            ("mech_lagrange_damped", "多自由度有阻尼强迫振动模态正交解耦", "Multi-DOF damped forced vibration modal decoupling"),
            ("mech_resonance_transmissibility", "隔振系统传递率曲线与共振相位滞后跃迁", "Vibration isolation transmissibility and resonance phase shift"),
            ("mech_rayleigh_ritz", "瑞利-里兹能量法估算连续体基频上界", "Rayleigh-Ritz energy method for fundamental frequency bound"),
            ("mech_coriolis_rotating_frame", "非惯性旋转坐标系牵连加速度与科氏力分量", "Rotating frame transport theorem and Coriolis acceleration"),
            ("mech_impact_restitution", "偏心刚体碰撞恢复系数与撞击中心瞬心", "Eccentric rigid-body impact coefficient of restitution"),
            ("mech_lame_thick_cylinder", "厚壁圆筒拉梅公式周向拉应力与自增强效应", "Lame thick-walled cylinder hoop stress under internal pressure"),
            ("mech_timoshenko_shear", "Timoshenko 短粗梁剪切变形修正与剪切锁定", "Timoshenko beam shear deformation correction"),
            ("mech_virtual_work_arch", "虚功原理与三铰拱水平推力影响线", "Principle of virtual work and three-hinged arch thrust"),
            ("mech_beltrami_mises_tresca", "Tresca 与 von Mises 屈服准则安全系数对比", "Tresca vs von Mises yield criteria comparison"),
            ("mech_fatigue_goodman", "变幅交变载荷 Goodman 平均应力修正与 Miner 累积损伤", "Modified Goodman fatigue diagram and Palmgren-Miner rule"),
            ("mech_hertz_contact", "赫兹弹性接触半径与次表面最大剪应力深度", "Hertzian elastic contact radius and subsurface shear maximum"),
            ("mech_coulomb_wedge", "库仑摩擦斜楔自锁条件与反行程效率", "Coulomb friction wedge self-locking condition"),
            ("mech_wave_bar_longitudinal", "一维弹性杆纵波波速与自由端/固定端反射相移", "1D elastic bar longitudinal wave reflection at boundaries"),
            ("mech_planestrain_compat", "平面应变圣维南应变协调方程与艾里应力函数", "Plane-strain compatibility and Airy stress function"),
        ),
    },
    "probability_econometrics": {
        "zh": "概率统计与计量",
        "en": "Probability, Statistics, and Econometrics",
        "topics": (
            ("prob_bayes_conjugate", "贝叶斯共轭先验更新与后验预测分布", "Bayesian conjugate prior updating and posterior predictive distribution"),
            ("prob_cramer_rao", "费希尔信息量与 Cramer-Rao 无偏估计方差下界", "Fisher information and Cramer-Rao lower bound"),
            ("prob_neyman_pearson", "Neyman-Pearson 最强检验似然比与功效函数", "Neyman-Pearson lemma and uniformly most powerful test"),
            ("prob_clt_berry_esseen", "中心极限定理与大数定律依概率/几乎必然收敛差异", "Central limit theorem vs weak and strong laws of large numbers"),
            ("prob_markov_stationary", "离散马尔可夫链不可约非周期平稳分布与细致平衡", "Discrete Markov chain ergodicity, stationary distribution, and detailed balance"),
            ("prob_poisson_thinning", "泊松过程分裂、叠加与到达间隔无记忆性", "Poisson process thinning, superposition, and memoryless interarrival"),
            ("prob_ito_lemma", "伊藤引理与几何布朗运动对数正态解", "Ito lemma and geometric Brownian motion closed-form solution"),
            ("prob_martingale_stopping", "鞅可选停时定理与有界赌博破产概率", "Optional stopping theorem and gambler's ruin martingale"),
            ("prob_ols_gauss_markov", "高斯-马尔可夫定理与异方差稳健标准误", "Gauss-Markov BLUE theorem and heteroskedasticity-robust SE"),
            ("prob_omitted_variable_iv", "遗漏变量偏误方向与两阶段最小二乘弱工具变量偏误", "Omitted variable bias and 2SLS weak instrument bias"),
            ("prob_did_parallel", "双重差分平行趋势假设与交错处理偏误", "Difference-in-differences parallel trends assumption"),
            ("prob_ridge_lasso_var", "岭回归与 Lasso 偏差-方差权衡及共线性收缩", "Ridge vs Lasso bias-variance tradeoff under collinearity"),
            ("prob_kalman_ar1_unitroot", "AR(1) 平稳性特征根条件与单位根伪回归陷阱", "AR(1) stationarity roots and spurious unit-root regression"),
            ("prob_em_jensen_elbo", "EM 算法变分下界单调上升证明与隐变量混合高斯", "EM algorithm ELBO monotonicity for Gaussian mixtures"),
            ("prob_simpson_collider", "辛普森悖论、混杂偏误与对撞节点后门准则", "Simpson paradox, confounding, and collider bias in causal DAGs"),
            ("prob_kaplan_meier_cox", "右删失生存分析 Kaplan-Meier 估计与 Cox 比例风险", "Right-censored Kaplan-Meier estimator and Cox proportional hazards"),
            ("prob_importance_sampling", "重要性采样权重方差爆炸与有效样本量 ESS", "Importance sampling weight degeneracy and effective sample size"),
            ("prob_multiple_fdr", "多重假设检验 Bonferroni FWER 与 Benjamini-Hochberg FDR", "Bonferroni FWER vs Benjamini-Hochberg FDR control"),
            ("prob_copula_tail_dep", "高斯 Copula 与 t-Copula 尾部相关性失效机制", "Gaussian vs Student-t copula tail dependence"),
            ("prob_bootstrap_failure", "非参数自助法极值统计量失效与稳健置信区间", "Nonparametric bootstrap consistency and failure at extrema"),
        ),
    },
    "formal_logic_discrete": {
        "zh": "形式逻辑与离散",
        "en": "Formal Logic and Discrete Mathematics",
        "topics": (
            ("logic_goedel_incompleteness", "哥德尔第一不完备定理对角线引理与可判定性边界", "Godel first incompleteness diagonal lemma and decidability boundary"),
            ("logic_compactness_fol", "一阶逻辑紧致性定理与非标准算术模型存在性", "First-order logic compactness theorem and non-standard models"),
            ("logic_resolution_cnf", "命题与一阶归结反演完备性与合一算法", "Propositional and first-order resolution refutation with unification"),
            ("logic_curry_howard", "Curry-Howard 同构下直觉主义逻辑排中律缺失", "Curry-Howard correspondence and constructive type inhabitation"),
            ("logic_halting_rice", "图灵机停机问题归约与莱斯语义不可判定定理", "Halting problem many-one reduction and Rice theorem"),
            ("logic_cook_levin_sat", "Cook-Levin 定理、3-SAT 归约与 P vs NP 分层", "Cook-Levin theorem and polynomial-time 3-SAT reductions"),
            ("logic_pumping_myhill", "正则语言泵引理反例构造与 Myhill-Nerode 最小自动机", "Regular language pumping lemma and Myhill-Nerode equivalence"),
            ("logic_cfg_ambiguous", "上下文无关文法固有二义性与 CYK 矩阵解析", "Context-free grammar inherent ambiguity and CYK parsing"),
            ("logic_ramsey_pigeonhole", "拉姆齐数下界概率方法与抽屉原理扩展", "Ramsey numbers probabilistic lower bound"),
            ("logic_hall_marriage", "二分图霍尔婚配定理与 Konig 最小点覆盖", "Hall marriage theorem and Konig minimum vertex cover"),
            ("logic_planar_kuratowski", "平面图欧拉公式 V-E+F=2 与 K5/K3,3 非平面性证明", "Planar graph Euler formula and non-planarity of K5 and K3,3"),
            ("logic_chromatic_brooks", "图着色色多项式与 Brooks 最大度上界定理", "Chromatic polynomial and Brooks coloring theorem"),
            ("logic_catalan_generating", "卡特兰数生成函数推导与括号匹配树双射", "Catalan numbers via generating functions and Dyck path bijection"),
            ("logic_burnside_polya", "Burnside 引理与 Polya 计数在对称染色中的应用", "Burnside lemma and Polya enumeration for symmetry counting"),
            ("logic_inclusion_derange", "容斥原理错排数与欧拉 φ 函数推导", "Inclusion-exclusion principle for derangements and totient function"),
            ("logic_sat_cdcl_2sat", "2-SAT 蕴含图强连通线性求解与 3-SAT 相变", "2-SAT implication graph linear algorithm vs 3-SAT hardness"),
            ("logic_poset_dilworth", "偏序集 Dilworth 最少链覆盖与最长反链对偶", "Dilworth theorem on poset chain decomposition and antichains"),
            ("logic_modal_kripke", "Kripke 语义框架公理 T/4/5 与模态逻辑可及关系", "Modal logic Kripke semantics and frame conditions T, 4, 5"),
            ("logic_hoare_loop_inv", "Hoare 逻辑循环不变式与最弱前置条件验证", "Hoare logic loop invariants and weakest preconditions"),
            ("logic_error_hamming_singleton", "线性纠错码汉明界与 Singleton 界最大距离可分码", "Hamming sphere-packing bound and Singleton MDS bound"),
        ),
    },
    "materials_structures": {
        "zh": "材料与结构",
        "en": "Materials Science and Structural Engineering",
        "topics": (
            ("mat_hall_petch", "多晶体晶界强化 Hall-Petch 关系与反 Hall-Petch 软化", "Hall-Petch grain-boundary strengthening and inverse softening"),
            ("mat_griffith_fracture", "Griffith 脆性断裂能释放率与应力强度因子 K_IC", "Griffith fracture energy release rate and critical K_IC"),
            ("mat_dislocation_glide", "刃型与螺型位错伯氏矢量、派尔斯力及交滑移", "Edge and screw dislocation Burgers vector and cross-slip"),
            ("mat_fick_kirkendall", "菲克第二扩散误差函数解与柯肯达尔空位漂移", "Fick second law diffusion profile and Kirkendall effect"),
            ("mat_eutectic_lever", "二元共晶相图杠杆定律与先共晶显微组织", "Binary eutectic phase diagram lever rule and microstructure"),
            ("mat_ttt_martensite", "钢的 TTT 等温转变曲线与马氏体无扩散切变", "Steel TTT diagram and diffusionless martensitic transformation"),
            ("mat_orowan_precipitate", "析出相共格切过与奥罗万位错绕过临界半径", "Precipitation hardening particle shearing vs Orowan looping"),
            ("mat_viscoelastic_maxwell", "黏弹性 Maxwell 与 Kelvin-Voigt 模型蠕变及应力松弛", "Maxwell and Kelvin-Voigt viscoelastic creep and relaxation"),
            ("mat_paris_fatigue_crack", "Paris 疲劳裂纹扩展速率积分与剩余寿命估算", "Paris fatigue crack growth law integration"),
            ("mat_composite_halpin", "单向纤维复合材料混合律纵向与横向刚度悬殊", "Composite rule of mixtures longitudinal vs transverse modulus"),
            ("mat_bandgap_pn_fermi", "半导体 PN 结内建电势、耗尽层宽度与温度漂移", "Semiconductor p-n junction built-in potential and depletion width"),
            ("mat_piezo_ferroelectric", "压电材料本构耦合矩阵与铁电电滞回线居里温度", "Piezoelectric constitutive coupling and ferroelectric Curie point"),
            ("mat_coble_nabarro_creep", "高温稳态蠕变 Nabarro-Herring 与 Coble 扩散机制", "High-temperature Nabarro-Herring vs Coble diffusional creep"),
            ("mat_weibull_brittle", "陶瓷脆性强度 Weibull 模量与尺寸效应", "Weibull statistical fracture strength and volume scaling"),
            ("mat_corrosion_galvanic", "金属电偶腐蚀阳极极化与钝化膜破坏机制", "Galvanic corrosion polarization and passivity breakdown"),
            ("mat_polymer_flory_tg", "高分子玻璃化转变自由体积理论与交联弹性模量", "Polymer glass transition free-volume model and rubber elasticity"),
            ("mat_xrd_scherrer", "X 射线衍射峰宽化 Scherrer 晶粒尺寸与微观应变分离", "XRD Scherrer crystallite size and Williamson-Hall strain"),
            ("mat_shape_memory_aust", "形状记忆合金热弹性马氏体超弹性应力平台", "Shape-memory alloy superelastic stress-induced martensite"),
            ("mat_sintering_ostwald", "粉末烧结颈长大曲率驱动力与奥斯特瓦尔德熟化", "Sintering neck curvature driving force and Ostwald ripening"),
            ("mat_photonic_bragg_band", "一维光子晶体周期介电堆栈光子带隙条件", "1D photonic crystal Bragg stopband condition"),
        ),
    },
    "thermo_fluids_energy": {
        "zh": "热流与能源",
        "en": "Thermodynamics, Fluid Mechanics, and Energy Systems",
        "topics": (
            ("thermo_carnot_rankine", "朗肯蒸汽循环再热与回热热效率提升极限", "Rankine cycle reheat and regeneration efficiency"),
            ("thermo_brayton_intercool", "布雷顿燃气轮机最优压比与回热中冷效应", "Brayton cycle optimal pressure ratio and regeneration"),
            ("thermo_exergy_gouy", "不可逆过程熵产与 Gouy-Stodola 有效能损失", "Entropy generation and Gouy-Stodola exergy destruction"),
            ("thermo_navier_couette", "不可压缩粘性流体 Couette-Poiseuille 精确速度剖面", "Incompressible viscous Couette-Poiseuille exact profile"),
            ("thermo_bernoulli_headloss", "管流达西-魏斯巴赫沿程阻力与 Moody 图雷诺数分区", "Darcy-Weisbach pipe friction factor and Moody regimes"),
            ("thermo_blasius_boundary", "平板层流 Blasius 边界层厚度与壁面剪应力标度", "Laminar Blasius boundary layer thickness and skin friction"),
            ("thermo_normal_shock", "超声速正激波 Rankine-Hugoniot 关系与总压损失", "Normal shock Rankine-Hugoniot jumps and stagnation pressure loss"),
            ("thermo_isentropic_nozzle", "缩放拉瓦尔喷管壅塞质量流量与背压激波位置", "Converging-diverging Laval nozzle choked flow and shock location"),
            ("thermo_nusselt_dittus", "管内强迫对流换热努塞尔数与 Prandtl 数影响", "Internal forced convection Nusselt number correlation"),
            ("thermo_biot_lumped", "瞬态导热毕渥数判据与集总参数冷却时间常数", "Transient conduction Biot number and lumped capacitance"),
            ("thermo_heat_exchanger_ntu", "逆流与顺流换热器 LMTD 及 ε-NTU 效能极限", "Counterflow vs parallel-flow heat exchanger LMTD and NTU"),
            ("thermo_radiation_viewfactor", "灰体封闭腔角系数互易性与辐射热阻网络", "Thermal radiation view-factor reciprocity and enclosure network"),
            ("thermo_boiling_chf", "池沸腾 Nukiyama 曲线临界热流密度与膜态沸腾失稳", "Pool boiling Nukiyama curve and critical heat flux"),
            ("thermo_betz_wind_limit", "风力机致动盘动量理论贝茨 59.3% 功率系数上限", "Wind turbine actuator-disk Betz efficiency limit"),
            ("thermo_pv_shockley_queisser", "单结太阳能电池带隙 Shockley-Queisser 效率极限", "Single-junction photovoltaic Shockley-Queisser limit"),
            ("thermo_fuel_cell_overpot", "质子交换膜燃料电池活化、欧姆与浓差极化损失", "PEM fuel cell activation, ohmic, and concentration overpotentials"),
            ("thermo_cavitation_npsh", "离心泵汽蚀余量 NPSH 与叶轮局部低压汽化", "Centrifugal pump NPSH cavitation threshold"),
            ("thermo_joule_thomson", "实际气体节流焦耳-汤姆逊系数与转化曲线制冷", "Joule-Thomson inversion curve for real-gas throttling"),
            ("thermo_reynolds_transport", "雷诺输运定理控制体动量守恒射流冲击推力", "Reynolds transport theorem control-volume jet force"),
            ("thermo_battery_thermal_run", "锂离子电池生热速率与热失控 Semenov 临界判据", "Lithium-ion battery thermal runaway Semenov criticality"),
        ),
    },
}

DIFFICULTY_LABELS = {
    "zh": {"high_school_adv": "中学进阶", "undergrad_core": "大学本科基础", "advanced_synthesis": "高年级综合"},
    "en": {"high_school_adv": "advanced high school", "undergrad_core": "core undergraduate", "advanced_synthesis": "senior / graduate synthesis"},
    "ja": {"high_school_adv": "高校発展", "undergrad_core": "大学学部基礎", "advanced_synthesis": "高学年総合"},
    "ko": {"high_school_adv": "고등학교 심화", "undergrad_core": "학부 기초", "advanced_synthesis": "고학년 종합"},
    "de": {"high_school_adv": "Oberstufe vertieft", "undergrad_core": "Bachelor-Grundlagen", "advanced_synthesis": "höheres Fachsemester"},
    "fr": {"high_school_adv": "lycée avancé", "undergrad_core": "licence fondamentale", "advanced_synthesis": "synthèse avancée"},
    "ru": {"high_school_adv": "профильная школа", "undergrad_core": "базовый бакалавриат", "advanced_synthesis": "старшие курсы"},
    "pt": {"high_school_adv": "ensino médio avançado", "undergrad_core": "graduação básica", "advanced_synthesis": "síntese avançada"},
    "es": {"high_school_adv": "bachillerato avanzado", "undergrad_core": "grado básico", "advanced_synthesis": "síntesis avanzada"},
    "it": {"high_school_adv": "scuola superiore avanzata", "undergrad_core": "triennale di base", "advanced_synthesis": "sintesi avanzata"},
    "id": {"high_school_adv": "SMA tingkat lanjut", "undergrad_core": "sarjana dasar", "advanced_synthesis": "sintesis tingkat akhir"},
    "ms": {"high_school_adv": "sekolah menengah lanjutan", "undergrad_core": "asas prasiswazah", "advanced_synthesis": "sintesis lanjutan"},
    "th": {"high_school_adv": "มัธยมปลายขั้นสูง", "undergrad_core": "ปริญญาตรีพื้นฐาน", "advanced_synthesis": "สังเคราะห์ขั้นสูง"},
    "vi": {"high_school_adv": "trung học nâng cao", "undergrad_core": "đại học cơ sở", "advanced_synthesis": "tổng hợp nâng cao"},
    "fil": {"high_school_adv": "mataas na paaralan (abanse)", "undergrad_core": "batayang kolehiyo", "advanced_synthesis": "abanseng sintesis"},
    "ar": {"high_school_adv": "ثانوي متقدم", "undergrad_core": "جامعي أساسي", "advanced_synthesis": "تركيبي متقدم"},
    "tr": {"high_school_adv": "ileri lise", "undergrad_core": "temel lisans", "advanced_synthesis": "ileri sentez"},
    "fa": {"high_school_adv": "دبیرستان پیشرفته", "undergrad_core": "کارشناسی پایه", "advanced_synthesis": "ترکیبی پیشرفته"},
}

SUBJECT_LABELS = {
    "zh": {key: val["zh"] for key, val in SUBJECT_CATALOG.items()},
    "en": {key: val["en"] for key, val in SUBJECT_CATALOG.items()},
    "ja": {
        "mathematics": "数学", "physics": "物理学", "chemistry": "化学", "biology_physiology": "生物学・生理学",
        "computer_science": "計算機科学", "ee_signal_control": "電気電子・信号制御", "earth_astronomy": "地球惑星・天文学",
        "engineering_mechanics": "工学力学", "probability_econometrics": "確率統計・計量",
        "formal_logic_discrete": "形式論理学・離散数学", "materials_structures": "材料・構造工学", "thermo_fluids_energy": "熱流体・エネルギー",
    },
    "ko": {
        "mathematics": "수학", "physics": "물리학", "chemistry": "화학", "biology_physiology": "생물학·생리학",
        "computer_science": "컴퓨터공학", "ee_signal_control": "전자전기·신호제어", "earth_astronomy": "지구과학·천문학",
        "engineering_mechanics": "공학역학", "probability_econometrics": "확률통계·계량",
        "formal_logic_discrete": "형식논리·이산수학", "materials_structures": "재료·구조공학", "thermo_fluids_energy": "열유체·에너지",
    },
    "de": {
        "mathematics": "Mathematik", "physics": "Physik", "chemistry": "Chemie", "biology_physiology": "Biologie und Physiologie",
        "computer_science": "Informatik", "ee_signal_control": "Elektrotechnik, Signalverarbeitung und Regelung", "earth_astronomy": "Geowissenschaften und Astronomie",
        "engineering_mechanics": "Technische Mechanik", "probability_econometrics": "Wahrscheinlichkeit, Statistik und Ökonometrie",
        "formal_logic_discrete": "Formale Logik und Diskrete Mathematik", "materials_structures": "Werkstoffwissenschaft und Strukturmechanik", "thermo_fluids_energy": "Thermodynamik, Strömungsmechanik und Energie",
    },
    "fr": {
        "mathematics": "Mathématiques", "physics": "Physique", "chemistry": "Chimie", "biology_physiology": "Biologie et physiologie",
        "computer_science": "Informatique", "ee_signal_control": "Génie électrique, signal et automatique", "earth_astronomy": "Sciences de la Terre et astronomie",
        "engineering_mechanics": "Mécanique de l'ingénieur", "probability_econometrics": "Probabilités, statistique et économétrie",
        "formal_logic_discrete": "Logique formelle et mathématiques discrètes", "materials_structures": "Matériaux et structures", "thermo_fluids_energy": "Thermodynamique, fluides et énergie",
    },
    "ru": {
        "mathematics": "Математика", "physics": "Физика", "chemistry": "Химия", "biology_physiology": "Биология и физиология",
        "computer_science": "Информатика", "ee_signal_control": "Электротехника, сигналы и управление", "earth_astronomy": "Науки о Земле и астрономия",
        "engineering_mechanics": "Инженерная механика", "probability_econometrics": "Вероятность, статистика и эконометрика",
        "formal_logic_discrete": "Формальная логика и дискретная математика", "materials_structures": "Материаловедение и конструкции", "thermo_fluids_energy": "Термодинамика, гидродинамика и энергетика",
    },
    "pt": {
        "mathematics": "Matemática", "physics": "Física", "chemistry": "Química", "biology_physiology": "Biologia e Fisiologia",
        "computer_science": "Ciência da Computação", "ee_signal_control": "Engenharia Elétrica, Sinais e Controle", "earth_astronomy": "Ciências da Terra e Astronomia",
        "engineering_mechanics": "Mecânica Aplicada", "probability_econometrics": "Probabilidade, Estatística e Econometria",
        "formal_logic_discrete": "Lógica Formal e Matemática Discreta", "materials_structures": "Materiais e Estruturas", "thermo_fluids_energy": "Termodinâmica, Fluidos e Energia",
    },
    "es": {
        "mathematics": "Matemáticas", "physics": "Física", "chemistry": "Química", "biology_physiology": "Biología y Fisiología",
        "computer_science": "Ciencias de la Computación", "ee_signal_control": "Ingeniería Eléctrica, Señales y Control", "earth_astronomy": "Ciencias de la Tierra y Astronomía",
        "engineering_mechanics": "Mecánica de Ingeniería", "probability_econometrics": "Probabilidad, Estadística y Econometría",
        "formal_logic_discrete": "Lógica Formal y Matemática Discreta", "materials_structures": "Materiales y Estructuras", "thermo_fluids_energy": "Termodinámica, Fluidos y Energía",
    },
    "it": {
        "mathematics": "Matematica", "physics": "Fisica", "chemistry": "Chimica", "biology_physiology": "Biologia e Fisiologia",
        "computer_science": "Informatica", "ee_signal_control": "Ingegneria Elettrica, Segnali e Controllo", "earth_astronomy": "Scienze della Terra e Astronomia",
        "engineering_mechanics": "Meccanica Applicata", "probability_econometrics": "Probabilità, Statistica ed Econometria",
        "formal_logic_discrete": "Logica Formale e Matematica Discreta", "materials_structures": "Materiali e Strutture", "thermo_fluids_energy": "Termodinamica, Fluidi ed Energia",
    },
    "id": {
        "mathematics": "Matematika", "physics": "Fisika", "chemistry": "Kimia", "biology_physiology": "Biologi dan Fisiologi",
        "computer_science": "Ilmu Komputer", "ee_signal_control": "Teknik Elektro, Sinyal, dan Kendali", "earth_astronomy": "Ilmu Kebumian dan Astronomi",
        "engineering_mechanics": "Mekanika Teknik", "probability_econometrics": "Probabilitas, Statistika, dan Ekonometrika",
        "formal_logic_discrete": "Logika Formal dan Matematika Diskrit", "materials_structures": "Ilmu Material dan Struktur", "thermo_fluids_energy": "Termodinamika, Fluida, dan Energi",
    },
    "ms": {
        "mathematics": "Matematik", "physics": "Fizik", "chemistry": "Kimia", "biology_physiology": "Biologi dan Fisiologi",
        "computer_science": "Sains Komputer", "ee_signal_control": "Kejuruteraan Elektrik, Isyarat dan Kawalan", "earth_astronomy": "Sains Bumi dan Astronomi",
        "engineering_mechanics": "Mekanik Kejuruteraan", "probability_econometrics": "Kebarangkalian, Statistik dan Ekonometrik",
        "formal_logic_discrete": "Logik Formal dan Matematik Diskret", "materials_structures": "Sains Bahan dan Struktur", "thermo_fluids_energy": "Termodinamik, Bendalir dan Tenaga",
    },
    "th": {
        "mathematics": "คณิตศาสตร์", "physics": "ฟิสิกส์", "chemistry": "เคมี", "biology_physiology": "ชีววิทยาและสรีรวิทยา",
        "computer_science": "วิทยาการคอมพิวเตอร์", "ee_signal_control": "วิศวกรรมไฟฟ้า สัญญาณ และการควบคุม", "earth_astronomy": "วิทยาศาสตร์โลกและดาราศาสตร์",
        "engineering_mechanics": "กลศาสตร์วิศวกรรม", "probability_econometrics": "ความน่าจะเป็น สถิติ และเศรษฐมิติ",
        "formal_logic_discrete": "ตรรกศาสตร์เชิงรูปนัยและคณิตศาสตร์ไม่ต่อเนื่อง", "materials_structures": "วัสดุศาสตร์และโครงสร้าง", "thermo_fluids_energy": "อุณหพลศาสตร์ ของไหล และพลังงาน",
    },
    "vi": {
        "mathematics": "Toán học", "physics": "Vật lý", "chemistry": "Hóa học", "biology_physiology": "Sinh học và Sinh lý học",
        "computer_science": "Khoa học Máy tính", "ee_signal_control": "Kỹ thuật Điện, Tín hiệu và Điều khiển", "earth_astronomy": "Khoa học Trái đất và Thiên văn học",
        "engineering_mechanics": "Cơ học Kỹ thuật", "probability_econometrics": "Xác suất, Thống kê và Kinh tế lượng",
        "formal_logic_discrete": "Logic Hình thức và Toán Rời rạc", "materials_structures": "Vật liệu và Kết cấu", "thermo_fluids_energy": "Nhiệt động lực học, Chất lưu và Năng lượng",
    },
    "fil": {
        "mathematics": "Matematika", "physics": "Pisika", "chemistry": "Kimika", "biology_physiology": "Biyolohiya at Pisyolohiya",
        "computer_science": "Agham Pampagkuwenta", "ee_signal_control": "Inhinyeriyang Elektriko, Signal at Kontrol", "earth_astronomy": "Agham Pandaigdig at Astronomiya",
        "engineering_mechanics": "Mekanikang Pang-inhinyeriya", "probability_econometrics": "Probabilidad, Estadistika at Ekonometrika",
        "formal_logic_discrete": "Pormal na Lohika at Diskretong Matematika", "materials_structures": "Materyales at Estruktura", "thermo_fluids_energy": "Termodinamika, Pluwido at Enerhiya",
    },
    "ar": {
        "mathematics": "الرياضيات", "physics": "الفيزياء", "chemistry": "الكيمياء", "biology_physiology": "الأحياء وعلم وظائف الأعضاء",
        "computer_science": "علوم الحاسوب", "ee_signal_control": "الهندسة الكهربائية والإشارات والتحكم", "earth_astronomy": "علوم الأرض والفلك",
        "engineering_mechanics": "الميكانيكا الهندسية", "probability_econometrics": "الاحتمالات والإحصاء والاقتصاد القياسي",
        "formal_logic_discrete": "المنطق الصوري والرياضيات المتقطعة", "materials_structures": "علوم المواد والمنشآت", "thermo_fluids_energy": "الديناميكا الحرارية والموائع والطاقة",
    },
    "tr": {
        "mathematics": "Matematik", "physics": "Fizik", "chemistry": "Kimya", "biology_physiology": "Biyoloji ve Fizyoloji",
        "computer_science": "Bilgisayar Bilimleri", "ee_signal_control": "Elektrik-Elektronik, Sinyal ve Kontrol", "earth_astronomy": "Yer Bilimleri ve Astronomi",
        "engineering_mechanics": "Mühendislik Mekaniği", "probability_econometrics": "Olasılık, İstatistik ve Ekonometri",
        "formal_logic_discrete": "Biçimsel Mantık ve Ayrık Matematik", "materials_structures": "Malzeme Bilimi ve Yapı", "thermo_fluids_energy": "Termodinamik, Akışkanlar ve Enerji",
    },
    "fa": {
        "mathematics": "ریاضیات", "physics": "فیزیک", "chemistry": "شیمی", "biology_physiology": "زیست‌شناسی و فیزیولوژی",
        "computer_science": "علوم رایانه", "ee_signal_control": "مهندسی برق، سیگنال و کنترل", "earth_astronomy": "علوم زمین و نجوم",
        "engineering_mechanics": "مکانیک مهندسی", "probability_econometrics": "احتمال، آمار و اقتصادسنجی",
        "formal_logic_discrete": "منطق صوری و ریاضیات گسسته", "materials_structures": "مواد و سازه‌ها", "thermo_fluids_energy": "ترمودینامیک، سیالات و انرژی",
    },
}

# 每种语言：键值对标签、7 种题型说明与只输出题干的结尾要求
META_TEMPLATES = {
    "zh": {
        "headers": ("学科：{subject}", "考点：{topic}", "题型：{qtype}", "难度：{level}"),
        "types": {
            "quantitative": "定量求解题：请写出一条需要明确数值计算与方程求解的题目，给出自洽而非平凡的初始条件、常数取值与完整边界条件，不要只出纯概念套话。",
            "proof_counterexample": "推导或反例题：请写出一条要求严格逐步推导某一命题，或给出特定条件下反例构造的题目，写清全部假设前提。",
            "limit_sensitivity": "极限与敏感度分析题：请写出一条考查当某关键参数趋近极端值或发生微小扰动时，系统行为如何定性或定量变化的题目。",
            "debug_fix": "纠错改错题：请先给出一段包含 1–2 处隐蔽物理、数学或代码逻辑漏洞的推导过程或短函数，然后要求指出错误并给出修正。",
            "experiment_modeling": "实验或工程建模题：请构造一个具体的实验室测量或实际工程场景，要求建立数学模型、推导关键量并分析主要误差或约束。",
            "mcq_distractors": "四选一单选题：请写出一条题干完整且严谨的题目，并附带 A、B、C、D 四个选项，其中错误选项必须对应常见概念误区或典型计算错漏。",
            "oral_conceptual": "口头提问原理辨析题：请写出一条适合口语直接朗读发问的简明概念辨析题（一到三句话，不用复杂 LaTeX 公式、下标链或代码片段），考查核心因果机制。",
        },
        "suffix": "请用中文写出题目本身。只输出题目（若是单选题则含 A–D 选项），绝对不要输出答案、提示或解析，也不要加“题目：”等前缀或代码块包装。",
    },
    "en": {
        "headers": ("Subject: {subject}", "Topic: {topic}", "Type: {qtype}", "Level: {level}"),
        "types": {
            "quantitative": "Quantitative problem: write one self-contained calculation problem with realistic non-trivial numerical parameters, units, and complete boundary conditions.",
            "proof_counterexample": "Proof or counterexample: write one problem asking to derive a result rigorously or construct a concrete counterexample when an assumption is dropped.",
            "limit_sensitivity": "Limit and sensitivity analysis: write one problem examining how the system behaves qualitatively and quantitatively as a key parameter approaches an extreme limit or is perturbed.",
            "debug_fix": "Bug-finding and repair: present a short derivation or code snippet containing 1–2 subtle mathematical, physical, or logical flaws, and ask the solver to identify and fix them.",
            "experiment_modeling": "Experimental or engineering modeling: describe a concrete measurement setup or engineering scenario and ask the solver to formulate the governing model and analyze dominant errors or constraints.",
            "mcq_distractors": "Four-option multiple choice: write one rigorous question followed by options A, B, C, and D, where the distractors reflect plausible misconceptions or classic calculation slips.",
            "oral_conceptual": "Spoken conceptual question: write one clear 1–3 sentence conceptual question suitable for reading aloud via speech synthesis (no raw LaTeX equations, code blocks, or nested symbols), probing core physical or logical mechanisms.",
        },
        "suffix": "Write the problem in English. Output only the problem itself (plus options A–D for multiple choice). Do NOT include any solution, answer, hint, title prefix such as 'Question:', or markdown code fence.",
    },
    "ja": {
        "headers": ("科目：{subject}", "論点：{topic}", "形式：{qtype}", "難易度：{level}"),
        "types": {
            "quantitative": "定量計算問題：非自明で整合的な数値パラメータと単位、完全な境界条件を備えた計算問題を1問作成してください。",
            "proof_counterexample": "証明・反例問題：厳密な導出、または仮定を外したときの具体的な反例構成を求める問題を1問作成してください。",
            "limit_sensitivity": "極限・感度分析問題：主要パラメータが極限に近づくとき、または微小変化したときの系の振る舞いを問う問題を1問作成してください。",
            "debug_fix": "誤り指摘・修正問題：1〜2箇所の巧妙な論理・数式・コードの誤りを含む短い導出やコードを示し、誤りの特定と修正を求める問題を作成してください。",
            "experiment_modeling": "実験・工学モデリング問題：具体的な測定系や工学場面を設定し、支配方程式の定式化と主要誤差や制約の分析を求める問題を作成してください。",
            "mcq_distractors": "4択単一選択問題：厳密な問題文と、典型的な誤概念や計算ミスを反映した選択肢 A・B・C・D を作成してください。",
            "oral_conceptual": "口頭質問向け概念弁別問題：音声合成でそのまま読み上げられる1〜3文の平易な問題を作成してください（複雑なLaTeX数式やコード片は使わない）。",
        },
        "suffix": "問題文は日本語で書いてください。問題本体（4択の場合は選択肢A〜Dを含む）のみを出力し、解答・解説・ヒント・「問題：」などの前置きやコードブロックを絶対に含めないでください。",
    },
    "ko": {
        "headers": ("과목: {subject}", "주제: {topic}", "유형: {qtype}", "난이도: {level}"),
        "types": {
            "quantitative": "정량 계산 문제: 서로 모순되지 않는 현실적인 수치, 단위, 완전한 경계 조건을 갖춘 계산 문제를 한 문제 작성하세요.",
            "proof_counterexample": "증명 또는 반례 문제: 엄밀한 유도 과정이나 특정 가정을 제거했을 때의 구체적인 반례 구성을 요구하는 문제를 작성하세요.",
            "limit_sensitivity": "극한 및 민감도 분석 문제: 핵심 매개변수가 극한으로 가거나 미세하게 변할 때 시스템 거동이 어떻게 달라지는지 묻는 문제를 작성하세요.",
            "debug_fix": "오류 찾기 및 수정 문제: 미묘한 수학·물리·코드 논리 오류가 1~2개 포함된 짧은 유도나 코드를 제시하고 오류를 찾아 고치도록 요구하세요.",
            "experiment_modeling": "실험 및 공학 모델링 문제: 구체적인 실험 측정이나 공학 상황을 제시하고 지배 모델 수립 및 오차·제약 분석을 요구하세요.",
            "mcq_distractors": "4지선다 객관식 문제: 엄밀한 문제와 함께 흔한 오개념이나 계산 실수를 반영한 보기 A, B, C, D를 작성하세요.",
            "oral_conceptual": "구두 질문용 개념 판별 문제: 음성 합성에 바로 쓸 수 있도록 1~3문장의 자연스러운 말투로 핵심 원리를 묻는 문제를 작성하세요(복잡한 LaTeX 수식이나 코드 제외).",
        },
        "suffix": "문제는 한국어로 작성하세요. 문제 본문(객관식은 보기 A~D 포함)만 출력하고 정답, 풀이, 힌트, '문제:' 같은 접두사나 코드 블록을 절대 넣지 마세요.",
    },
    "de": {
        "headers": ("Fach: {subject}", "Thema: {topic}", "Typ: {qtype}", "Niveau: {level}"),
        "types": {
            "quantitative": "Quantitative Rechenaufgabe: Formuliere eine konsistente Aufgabe mit nicht-trivialen Zahlenwerten, Einheiten und vollständigen Randbedingungen.",
            "proof_counterexample": "Beweis oder Gegenbeispiel: Formuliere eine Aufgabe zur strengen Herleitung oder zur Konstruktion eines konkreten Gegenbeispiels.",
            "limit_sensitivity": "Grenzfall- und Sensitivitätsanalyse: Formuliere eine Aufgabe dazu, wie sich das System bei Extremwerten oder kleinen Störungen eines Parameters verhält.",
            "debug_fix": "Fehlersuche und Korrektur: Gib eine kurze Herleitung oder einen Codeausschnitt mit 1–2 subtilen Fehlern vor und verlange deren Aufdeckung und Korrektur.",
            "experiment_modeling": "Experimentelle oder technische Modellierung: Beschreibe einen konkreten Messaufbau oder ein Ingenieurproblem und verlange Modellbildung samt Fehleranalyse.",
            "mcq_distractors": "Vierfach-Auswahlaufgabe: Schreibe eine präzise Frage mit den Optionen A, B, C und D, deren Distraktoren typischen Denkfehlern entsprechen.",
            "oral_conceptual": "Mündliche Verständnisfrage: Schreibe eine gut vorlesbare Konzeptfrage in 1–3 Sätzen ohne komplexe LaTeX-Formeln oder Codeblöcke.",
        },
        "suffix": "Schreibe die Aufgabe auf Deutsch. Gib nur den Aufgabentext (bei Multiple Choice mit A–D) aus, ohne Lösung, Antwort, Hinweis, Titelzusatz oder Codeblock-Rahmen.",
    },
    "fr": {
        "headers": ("Matière : {subject}", "Sujet : {topic}", "Type : {qtype}", "Niveau : {level}"),
        "types": {
            "quantitative": "Problème quantitatif : rédige un énoncé autonome avec des valeurs numériques réalistes, leurs unités et des conditions aux limites complètes.",
            "proof_counterexample": "Démonstration ou contre-exemple : rédige un problème demandant une dérivation rigoureuse ou la construction d'un contre-exemple précis.",
            "limit_sensitivity": "Analyse de limite et de sensibilité : rédige un problème étudiant le comportement du système lorsqu'un paramètre clé tend vers un régime extrême ou varie légèrement.",
            "debug_fix": "Détection et correction d'erreur : présente une courte dérivation ou un extrait de code contenant 1 à 2 erreurs subtiles et demande de les identifier et de les corriger.",
            "experiment_modeling": "Modélisation expérimentale ou technique : décris un dispositif de mesure ou un cas d'ingénierie et demande d'établir le modèle et d'analyser les erreurs dominantes.",
            "mcq_distractors": "Question à quatre choix : rédige une question rigoureuse suivie des options A, B, C et D, avec des distracteurs issus d'erreurs classiques.",
            "oral_conceptual": "Question conceptuelle orale : rédige une question claire en 1 à 3 phrases adaptée à la lecture à voix haute, sans formules LaTeX complexes ni blocs de code.",
        },
        "suffix": "Rédige l'énoncé en français. Affiche uniquement l'énoncé (avec les choix A–D pour un QCM), sans réponse, sans correction, sans préfixe comme « Question : » ni bloc de code.",
    },
    "ru": {
        "headers": ("Предмет: {subject}", "Тема: {topic}", "Тип: {qtype}", "Уровень: {level}"),
        "types": {
            "quantitative": "Количественная задача: составь связную расчётную задачу с нетривиальными числовыми данными, единицами измерения и полными граничными условиями.",
            "proof_counterexample": "Доказательство или контрпример: составь задачу на строгий вывод утверждения или построение конкретного контрпримера при снятии допущения.",
            "limit_sensitivity": "Предельный анализ и чувствительность: составь задачу о том, как качественно и количественно меняется поведение системы при предельном значении или малом возмущении параметра.",
            "debug_fix": "Поиск и исправление ошибки: приведи короткий вывод или фрагмент кода с 1–2 скрытыми ошибками и попроси найти их и исправить.",
            "experiment_modeling": "Экспериментальное или инженерное моделирование: опиши конкретную измерительную установку или инженерную ситуацию и попроси построить модель и оценить погрешности.",
            "mcq_distractors": "Тест с четырьмя вариантами: напиши строгий вопрос и варианты A, B, C, D, где неверные варианты отражают типичные ошибки.",
            "oral_conceptual": "Устный концептуальный вопрос: напиши понятный вопрос из 1–3 предложений для озвучивания синтезом речи без сложных формул LaTeX и фрагментов кода.",
        },
        "suffix": "Напиши задачу на русском языке. Выведи только условие задачи (и варианты A–D для теста), без решения, ответа, подсказок, заголовка вроде «Задача:» и без обёртки в блок кода.",
    },
    "pt": {
        "headers": ("Disciplina: {subject}", "Tópico: {topic}", "Tipo: {qtype}", "Nível: {level}"),
        "types": {
            "quantitative": "Problema quantitativo: escreva uma questão de cálculo consistente com parâmetros numéricos realistas, unidades e condições de contorno completas.",
            "proof_counterexample": "Demonstração ou contraexemplo: escreva uma questão pedindo uma dedução rigorosa ou a construção de um contraexemplo concreto.",
            "limit_sensitivity": "Análise de limite e sensibilidade: escreva uma questão avaliando como o sistema se comporta quando um parâmetro-chave tende a um extremo ou sofre perturbação.",
            "debug_fix": "Detecção e correção de erro: apresente uma dedução curta ou trecho de código com 1–2 falhas sutis e peça para identificá-las e corrigi-las.",
            "experiment_modeling": "Modelagem experimental ou de engenharia: descreva uma montagem experimental ou cenário de engenharia e peça a formulação do modelo e análise de erros.",
            "mcq_distractors": "Múltipla escolha com quatro opções: escreva uma pergunta rigorosa com alternativas A, B, C e D cujos distratores reflitam erros comuns.",
            "oral_conceptual": "Questão conceitual oral: escreva uma pergunta clara de 1–3 frases adequada para leitura em voz alta via TTS, sem fórmulas LaTeX complexas nem blocos de código.",
        },
        "suffix": "Escreva o enunciado em português. Exiba apenas a pergunta (e opções A–D se aplicável), sem resposta, solução, dica, prefixo como 'Questão:' ou bloco de código.",
    },
    "es": {
        "headers": ("Asignatura: {subject}", "Tema: {topic}", "Tipo: {qtype}", "Nivel: {level}"),
        "types": {
            "quantitative": "Problema cuantitativo: redacta un problema de cálculo autónomo con valores numéricos realistas, unidades y condiciones de contorno completas.",
            "proof_counterexample": "Demostración o contraejemplo: redacta un problema que pida una derivación rigurosa o la construcción de un contraejemplo concreto.",
            "limit_sensitivity": "Análisis de límites y sensibilidad: redacta un problema que analice cómo cambia el sistema cuando un parámetro clave tiende a un límite extremo o se perturba.",
            "debug_fix": "Búsqueda y corrección de errores: presenta una breve derivación o fragmento de código con 1–2 fallos sutiles y pide identificarlos y corregirlos.",
            "experiment_modeling": "Modelado experimental o de ingeniería: describe un montaje de medición o caso de ingeniería y pide plantear el modelo y analizar sus errores o restricciones.",
            "mcq_distractors": "Opción múltiple de cuatro respuestas: escribe una pregunta rigurosa con opciones A, B, C y D cuyos distractores representen errores típicos.",
            "oral_conceptual": "Pregunta conceptual oral: escribe una pregunta clara de 1–3 oraciones apta para lectura en voz alta sin fórmulas LaTeX complejas ni bloques de código.",
        },
        "suffix": "Escribe el problema en español. Devuelve solo el enunciado (y las opciones A–D en selección múltiple), sin respuesta, explicación, prefijos como «Pregunta:» ni bloques de código.",
    },
    "it": {
        "headers": ("Materia: {subject}", "Argomento: {topic}", "Tipo: {qtype}", "Livello: {level}"),
        "types": {
            "quantitative": "Problema quantitativo: scrivi un problema di calcolo coerente con valori numerici realistici, unità di misura e condizioni al contorno complete.",
            "proof_counterexample": "Dimostrazione o controesempio: scrivi un quesito che richieda una derivazione rigorosa o la costruzione di un controesempio specifico.",
            "limit_sensitivity": "Analisi di limite e sensibilità: scrivi un problema su come varia il comportamento del sistema al tendere di un parametro a un limite estremo o sotto piccole perturbazioni.",
            "debug_fix": "Individuazione e correzione di errori: mostra una breve derivazione o codice con 1–2 errori sottili e chiedi di trovarli e correggerli.",
            "experiment_modeling": "Modellazione sperimentale o ingegneristica: descrivi un apparato di misura o un caso tecnico e chiedi di formulare il modello e analizzarne gli errori.",
            "mcq_distractors": "Scelta multipla a quattro opzioni: scrivi una domanda rigorosa con opzioni A, B, C e D i cui distrattori riflettano errori tipici.",
            "oral_conceptual": "Domanda concettuale orale: scrivi una domanda chiara di 1–3 frasi adatta alla sintesi vocale, senza formule LaTeX complesse né frammenti di codice.",
        },
        "suffix": "Scrivi il quesito in italiano. Restituisci solo il testo della domanda (con opzioni A–D se a scelta multipla), senza soluzione, risposta, prefissi come 'Domanda:' o blocchi di codice.",
    },
    "id": {
        "headers": ("Mata kuliah: {subject}", "Topik: {topic}", "Tipe: {qtype}", "Tingkat: {level}"),
        "types": {
            "quantitative": "Soal kuantitatif: buat satu soal hitungan lengkap dengan parameter numerik realistis, satuan jelas, dan syarat batas yang utuh.",
            "proof_counterexample": "Pembuktian atau contoh penyangkal: buat satu soal yang meminta penurunan matematis ketat atau konstruksi contoh penyangkal spesifik.",
            "limit_sensitivity": "Analisis limit dan sensitivitas: buat satu soal tentang bagaimana sistem berubah secara kualitatif maupun kuantitatif saat parameter kunci mendekati batas ekstrem.",
            "debug_fix": "Temukan dan perbaiki kesalahan: tampilkan penurunan singkat atau potongan kode dengan 1–2 kekeliruan halus, lalu minta untuk menemukan dan memperbaikinya.",
            "experiment_modeling": "Pemodelan eksperimen atau rekayasa: rancang skenario pengukuran atau teknik nyata dan minta perumusan model serta analisis galat utamanya.",
            "mcq_distractors": "Pilihan ganda empat opsi: tulis satu pertanyaan ketat beserta opsi A, B, C, dan D dengan pengecoh dari miskonsepsi umum.",
            "oral_conceptual": "Pertanyaan konseptual lisan: tulis satu pertanyaan jelas 1–3 kalimat yang cocok dibacakan langsung lewat suara tanpa rumus LaTeX rumit atau cuplikan kode.",
        },
        "suffix": "Tulis soal dalam bahasa Indonesia. Keluarkan hanya soalnya saja (beserta opsi A–D untuk pilihan ganda), tanpa jawaban, pembahasan, awalan seperti 'Soal:', atau blok kode.",
    },
    "ms": {
        "headers": ("Subjek: {subject}", "Topik: {topic}", "Jenis: {qtype}", "Tahap: {level}"),
        "types": {
            "quantitative": "Soalan kuantitatif: tulis satu soalan pengiraan lengkap dengan nilai berangka realistik, unit, dan syarat sempadan penuh.",
            "proof_counterexample": "Pembuktian atau contoh penyangkal: tulis satu soalan yang meminta terbitan rapi atau pembinaan contoh penyangkal yang konkrit.",
            "limit_sensitivity": "Analisis had dan kepekaan: tulis satu soalan mengenai perubahan kelakuan sistem apabila parameter utama menghampiri nilai ekstrem atau berubah sedikit.",
            "debug_fix": "Cari dan betulkan ralat: kemukakan terbitan ringkas atau kod dengan 1–2 kesilapan halus dan minta mengenal pasti serta membetulkannya.",
            "experiment_modeling": "Pemodelan eksperimen atau kejuruteraan: huraikan susunan pengukuran atau kes kejuruteraan dan minta pembinaan model serta analisis ralat utama.",
            "mcq_distractors": "Aneka pilihan empat jawapan: tulis satu soalan teliti dengan pilihan A, B, C, dan D yang pengacauannya mencerminkan kesilapan lazim.",
            "oral_conceptual": "Soalan konsep lisan: tulis satu soalan ringkas 1–3 ayat yang sesuai dibaca secara lisan tanpa formula LaTeX rumit atau kod.",
        },
        "suffix": "Tulis soalan dalam bahasa Melayu. Paparkan soalan sahaja (termasuk pilihan A–D jika berkaitan), tanpa jawapan, huraian, awalan seperti 'Soalan:' atau blok kod.",
    },
    "th": {
        "headers": ("สาขา: {subject}", "หัวข้อ: {topic}", "ประเภท: {qtype}", "ระดับ: {level}"),
        "types": {
            "quantitative": "โจทย์คำนวณเชิงปริมาณ: เขียนโจทย์ที่ต้องคำนวณชัดเจน พร้อมค่าตัวเลข หน่วย และเงื่อนไขขอบเขตที่สมบูรณ์และสอดคล้องกัน",
            "proof_counterexample": "โจทย์พิสูจน์หรือหาตัวอย่างค้าน: เขียนโจทย์ที่ให้พิสูจน์อย่างเป็นระบบ หรือสร้างตัวอย่างค้านเมื่อตัดข้อสมมติบางข้อออก",
            "limit_sensitivity": "โจทย์วิเคราะห์ลิมิตและความไว: เขียนโจทย์ที่วิเคราะห์การเปลี่ยนแปลงของระบบเมื่อตัวแปรหลักเข้าใกล้ค่าสุดขีดหรือเปลี่ยนแปลงเล็กน้อย",
            "debug_fix": "โจทย์หาจุดผิดและแก้ไข: แสดงขั้นตอนการคำนวณหรือโค้ดสั้นๆ ที่มีจุดผิดพลาดแฝงอยู่ 1–2 จุด แล้วให้ระบุและแก้ไขให้ถูกต้อง",
            "experiment_modeling": "โจทย์จำลองการทดลองหรือวิศวกรรม: กำหนดสถานการณ์วัดผลหรือระบบวิศวกรรม แล้วให้สร้างแบบจำลองและวิเคราะห์ความคลาดเคลื่อนหลัก",
            "mcq_distractors": "โจทย์ปรนัย 4 ตัวเลือก: เขียนคำถามที่รัดกุมพร้อมตัวเลือก A, B, C, D โดยตัวเลือกหลอกต้องสะท้อนความเข้าใจผิดที่พบบ่อย",
            "oral_conceptual": "โจทย์ถามตอบเชิงแนวคิดสำหรับอ่านออกเสียง: เขียนคำถามสั้น 1–3 ประโยคที่เหมาะสำหรับอ่านออกเสียงโดยตรง ไม่มีสมการ LaTeX ซับซ้อนหรือโค้ด",
        },
        "suffix": "เขียนโจทย์เป็นภาษาไทย แสดงเฉพาะตัวโจทย์ (รวมตัวเลือก A–D หากเป็นปรนัย) ห้ามใส่คำตอบ เฉลย คำใบ้ คำนำหน้าอย่าง 'โจทย์:' หรือกรอบโค้ดเด็ดขาด",
    },
    "vi": {
        "headers": ("Môn học: {subject}", "Chủ đề: {topic}", "Dạng bài: {qtype}", "Mức độ: {level}"),
        "types": {
            "quantitative": "Bài toán định lượng: viết một bài tính toán chặt chẽ với tham số thực tế, đơn vị đầy đủ và điều kiện biên nhất quán.",
            "proof_counterexample": "Chứng minh hoặc phản ví dụ: viết một bài yêu cầu chứng minh chặt chẽ hoặc dựng một phản ví dụ cụ thể khi bỏ bớt giả thiết.",
            "limit_sensitivity": "Phân tích giới hạn và độ nhạy: viết một bài khảo sát hệ thay đổi ra sao khi một tham số then chốt tiến tới cực hạn hoặc biến thiên nhỏ.",
            "debug_fix": "Tìm và sửa lỗi: đưa ra một đoạn biến đổi ngắn hoặc đoạn mã chứa 1–2 lỗi tinh vi và yêu cầu chỉ ra rồi sửa lại cho đúng.",
            "experiment_modeling": "Mô hình hóa thực nghiệm hoặc kỹ thuật: mô tả một phép đo thực tế hoặc bài toán kỹ thuật và yêu cầu lập mô hình cùng phân tích sai số chính.",
            "mcq_distractors": "Trắc nghiệm bốn lựa chọn: viết một câu hỏi chặt chẽ kèm các phương án A, B, C, D với phương án nhiễu phản ánh nhầm lẫn điển hình.",
            "oral_conceptual": "Câu hỏi khái niệm đọc thành tiếng: viết một câu hỏi ngắn 1–3 câu tự nhiên để tổng hợp giọng nói đọc trực tiếp, không dùng công thức LaTeX phức tạp hay đoạn mã.",
        },
        "suffix": "Viết đề bài bằng tiếng Việt. Chỉ xuất nội dung câu hỏi (kèm A–D nếu là trắc nghiệm), tuyệt đối không kèm đáp án, lời giải, tiền tố như 'Câu hỏi:' hay khối mã.",
    },
    "fil": {
        "headers": ("Asignatura: {subject}", "Paksa: {topic}", "Uri: {qtype}", "Antas: {level}"),
        "types": {
            "quantitative": "Suliraning kwantitatibo: sumulat ng isang kumpletong problemang pangkompyutasyon na may makatotohanang numero, yunit, at kumpletong hangganang kondisyon.",
            "proof_counterexample": "Patunay o kontrang-halimbawa: sumulat ng tanong na humihingi ng mahigpit na pagpapatunay o pagbuo ng tiyak na kontrang-halimbawa.",
            "limit_sensitivity": "Pagsusuri ng hangganan at pagkasensitibo: sumulat ng tanong kung paano nagbabago ang sistema kapag ang isang susing parametro ay lumalapit sa sukdulan.",
            "debug_fix": "Paghanap at pagtama ng mali: magpakita ng maikling solusyon o code na may 1–2 tagong kamalian at ipahanap at ipatama ang mga ito.",
            "experiment_modeling": "Pagmomodelo ng eksperimento o inhinyeriya: maglarawan ng aktuwal na sukat o sitwasyong pang-inhinyeriya at ipabuo ang modelo kasama ang pagsusuri ng error.",
            "mcq_distractors": "Apat na pagpipilian: sumulat ng maayos na tanong na may mga opsyon A, B, C, at D na kumakatawan sa karaniwang pagkakamali.",
            "oral_conceptual": "Pasalitang tanong pangkonsepto: sumulat ng malinaw na tanong sa 1–3 pangungusap na akmang basahin nang malakas nang walang komplikadong pormulang LaTeX o code.",
        },
        "suffix": "Isulat ang tanong sa Filipino. Ang mismong tanong lang ang ilabas (kasama ang A–D kung may pagpipilian), nang walang sagot, paliwanag, o panimulang 'Tanong:'.",
    },
    "ar": {
        "headers": ("المادة: {subject}", "الموضوع: {topic}", "النوع: {qtype}", "المستوى: {level}"),
        "types": {
            "quantitative": "مسألة كمية: اكتب مسألة حسابية متكاملة تتضمن قيماً عددية متسقة ووحدات وشروطاً حدية واضحة.",
            "proof_counterexample": "إثبات أو مثال مضاد: اكتب مسألة تطلب اشتقاقاً رياضياً دقيقاً أو بناء مثال مضاد محدد عند إسقاط أحد الفروض.",
            "limit_sensitivity": "تحليل الحدود والحساسية: اكتب مسألة تبحث كيف يتغير سلوك النظام نوعياً وكمياً عندما يقترب عامل رئيسي من قيمة حدية أو يتغير قليلاً.",
            "debug_fix": "اكتشاف الأخطاء وتصحيحها: قدّم اشتقاقاً قصيراً أو مقطعاً برمجياً يحتوي على خطأ أو خطأين خفيين واطلب تحديدهما وتصحيحهما.",
            "experiment_modeling": "نمذجة تجريبية أو هندسية: صف إعداداً قياسياً أو حالة هندسية واقعية واطلب صياغة النموذج الحاكم وتحليل مصادر الخطأ الرئيسية.",
            "mcq_distractors": "اختيار من متعدد بأربعة خيارات: اكتب سؤالاً دقيقاً مع الخيارات A و B و C و D بحيث تعكس الخيارات المضللة أخطاءً شائعة.",
            "oral_conceptual": "سؤال مفاهيمي شفهي: اكتب سؤالاً واضحاً من 1 إلى 3 جمل يصلح للقراءة الصوتية المباشرة دون معادلات LaTeX معقدة أو مقاطع برمجية.",
        },
        "suffix": "اكتب السؤال باللغة العربية. أخرج نص السؤال فقط (مع الخيارات A–D للاختيار من متعدد)، ولا تكتب الإجابة أو الشرح أو بادئة مثل «السؤال:» أو إطار كود.",
    },
    "tr": {
        "headers": ("Ders: {subject}", "Konu: {topic}", "Tür: {qtype}", "Düzey: {level}"),
        "types": {
            "quantitative": "Nicel hesaplama sorusu: Gerçekçi sayısal değerler, birimler ve eksiksiz sınır koşulları içeren tutarlı bir problem yaz.",
            "proof_counterexample": "İspat veya karşı örnek: Sıkı bir türetme ya da bir varsayım kaldırıldığında somut bir karşı örnek kurmayı isteyen bir soru yaz.",
            "limit_sensitivity": "Sınır ve duyarlılık analizi: Temel bir parametre uç değere yaklaşırken veya küçük bir sapma gösterdiğinde sistemin nasıl değiştiğini inceleyen bir soru yaz.",
            "debug_fix": "Hata bulma ve düzeltme: 1–2 ince mantık, matematik veya kod hatası içeren kısa bir türetme ya da kod parçası ver ve hataların bulunup düzeltilmesini iste.",
            "experiment_modeling": "Deneysel veya mühendislik modellemesi: Somut bir ölçüm düzeneği veya mühendislik senaryosu kurup model oluşturmayı ve başlıca hata kaynaklarını analiz etmeyi iste.",
            "mcq_distractors": "Dört seçenekli çoktan seçmeli: Çeldiricileri yaygın kavram yanılgılarına dayanan A, B, C, D seçenekli titiz bir soru yaz.",
            "oral_conceptual": "Sözlü kavramsal soru: Ses sentezine uygun, karmaşık LaTeX formülü veya kod içermeyen, 1–3 cümlelik net bir kavramsal soru yaz.",
        },
        "suffix": "Soruyu Türkçe yaz. Yalnızca sorunun kendisini (çoktan seçmeli ise A–D seçenekleriyle) ver; çözüm, cevap, ipucu, 'Soru:' ön eki veya kod bloğu ekleme.",
    },
    "fa": {
        "headers": ("درس: {subject}", "موضوع: {topic}", "نوع: {qtype}", "سطح: {level}"),
        "types": {
            "quantitative": "مسئله کمی: یک مسئله محاسباتی منسجم با مقادیر عددی واقعی، یکاها و شرایط مرزی کامل بنویس.",
            "proof_counterexample": "اثبات یا مثال نقض: یک مسئله بنویس که استنتاج دقیق یا ساخت مثال نقض مشخصی را هنگام حذف یک فرض بخواهد.",
            "limit_sensitivity": "تحلیل حد و حساسیت: یک مسئله درباره نحوه تغییر رفتار سامانه هنگام میل کردن یک پارامتر کلیدی به حد نهایی یا تغییر جزئی بنویس.",
            "debug_fix": "خطایابی و اصلاح: یک استنتاج کوتاه یا قطعه کد دارای ۱ تا ۲ خطای ظریف ارائه بده و خواستار یافتن و اصلاح آن‌ها شو.",
            "experiment_modeling": "مدل‌سازی آزمایشگاهی یا مهندسی: یک چیدمان اندازه‌گیری یا سناریوی مهندسی واقعی را شرح بده و تدوین مدل و تحلیل خطاهای اصلی را بخواه.",
            "mcq_distractors": "چندگزینه‌ای چهارگزینه‌ای: یک پرسش دقیق همراه با گزینه‌های A، B، C و D بنویس که گزینه‌های انحرافی آن برگرفته از خطاهای رایج باشند.",
            "oral_conceptual": "پرسش مفهومی گفتاری: یک پرسش روشن در ۱ تا ۳ جمله مناسب خوانش صوتی مستقیم و بدون فرمول‌های پیچیده LaTeX یا کد بنویس.",
        },
        "suffix": "پرسش را به فارسی بنویس. فقط متن پرسش (و در صورت چهارگزینه‌ای بودن گزینه‌های A–D) را خروجی بده و هیچ پاسخ، توضیح، پیشوند «سؤال:» یا بلوک کد اضافه نکن.",
    },
}

QUESTION_LABELS = (
    "question:", "question：", "problem:", "problem：", "题目:", "题目：", "问题:", "问题：",
    "題目:", "題目：", "問題:", "問題：", "問:", "問：", "問題文:", "문제:", "문제 :",
    "aufgabe:", "frage:", "énoncé :", "question :", "задача:", "вопрос:", "questão:",
    "pergunta:", "enunciado:", "pregunta:", "domanda:", "quesito:", "soal:", "pertanyaan:",
    "soalan:", "คำถาม:", "โจทย์:", "câu hỏi:", "đề bài:", "tanong:", "السؤال:",
    "المسألة:", "soru:", "سؤال:", "پرسش:",
)

ANSWER_LEAK_PATTERNS = (
    re.compile(pattern = r"(?:^|\n)\s*(?:\*\*|#+\s*)?(?:answer|solution|explanation|hint|key|rationale)\s*[:：]", flags = re.IGNORECASE),
    re.compile(pattern = r"(?:^|\n)\s*(?:\*\*|#+\s*)?(?:参考答案|标准答案|答案|解析|解答|解题思路|提示)\s*[:：]"),
    re.compile(pattern = r"(?:^|\n)\s*(?:解答|解説|答え|정답|해설|lösung|antwort|réponse|solution|ответ|решение|resposta|solução|respuesta|solución|risposta|soluzione|jawaban|pembahasan|jawapan|คำตอบ|เฉลย|đáp án|lời giải|sagot|الإجابة|الحل|cevap|çözüm|پاسخ|راه‌حل)\s*[:：]", flags = re.IGNORECASE),
)

ORAL_FORMULA_PATTERNS = (
    re.compile(pattern = r"\$\$|\\\[|\\begin\{|\\frac\{|\\sum_|\\int_|```"),
)


def all_topics() -> list[dict]:
    """展开全部 12 个学科共 240 个子科目清单。"""
    rows = []
    for subject, info in SUBJECT_CATALOG.items():
        for topic_id, zh_name, en_name in info["topics"]:
            rows.append({
                "subject": subject,
                "topic_id": topic_id,
                "topic_zh": zh_name,
                "topic_en": en_name,
            })
    return rows


def total_combinations() -> int:
    """计算五维正交组合总数。"""
    return len(LANGS) * len(all_topics()) * len(QUESTION_TYPES) * len(DIFFICULTIES)


def render_stem_meta(
    lang: str,
    subject: str,
    topic_id: str,
    question_type: str,
    difficulty: str,
) -> str:
    """按五维组合构造一条防词尾变格错误的 STEM 元指令文本。"""
    if lang not in LANGS:
        raise ValueError(f"不支持的语言：{lang}")
    if subject not in SUBJECT_CATALOG:
        raise ValueError(f"未知学科：{subject}")
    if question_type not in QUESTION_TYPES:
        raise ValueError(f"未知题型：{question_type}")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"未知难度：{difficulty}")
    topic_map = {tid: (zh, en) for tid, zh, en in SUBJECT_CATALOG[subject]["topics"]}
    if topic_id not in topic_map:
        raise ValueError(f"学科 {subject} 下不存在考点 {topic_id}")
    topic_zh, topic_en = topic_map[topic_id]
    topic_label = topic_zh if lang == "zh" else topic_en
    tmpl = META_TEMPLATES[lang]
    subject_label = SUBJECT_LABELS[lang][subject]
    level_label = DIFFICULTY_LABELS[lang][difficulty]
    header_lines = [
        line.format(
            subject = subject_label,
            topic = topic_label,
            qtype = question_type,
            level = level_label,
        )
        for line in tmpl["headers"]
    ]
    return "\n".join(header_lines + [tmpl["types"][question_type], tmpl["suffix"]])


def sample_stem_specs(
    count: int,
    seed: int = 1234,
    langs: tuple = LANGS,
    question_types: tuple = QUESTION_TYPES,
    difficulties: tuple = DIFFICULTIES,
) -> list[dict]:
    """按语言、学科、题型与难度做分层均衡抽取（保证任意前缀各维均匀分布）。"""
    rng = random.Random(x = seed)
    topics = all_topics()
    by_subject = {}
    for row in topics:
        by_subject.setdefault(row["subject"], []).append(row)
    subjects = sorted(by_subject.keys())
    for s in subjects:
        rng.shuffle(by_subject[s])

    lang_cycle = list(langs)
    type_cycle = list(question_types)
    diff_cycle = list(difficulties)
    rng.shuffle(lang_cycle)
    rng.shuffle(type_cycle)
    rng.shuffle(diff_cycle)

    specs = []
    seen_keys = set()
    cursor = {s: 0 for s in subjects}
    for index in range(count):
        lang = lang_cycle[index % len(lang_cycle)]
        if index > 0 and index % len(lang_cycle) == 0:
            rng.shuffle(lang_cycle)
        subject = subjects[(index + (index // len(subjects))) % len(subjects)]
        qtype = type_cycle[(index * 5 + index // len(type_cycle)) % len(type_cycle)]
        difficulty = diff_cycle[(index * 2 + index // len(diff_cycle)) % len(diff_cycle)]
        topic_list = by_subject[subject]
        topic = topic_list[cursor[subject] % len(topic_list)]
        cursor[subject] += 1
        key = (lang, topic["topic_id"], qtype, difficulty)
        while key in seen_keys:
            topic = rng.choice(seq = topic_list)
            qtype = rng.choice(seq = question_types)
            difficulty = rng.choice(seq = difficulties)
            key = (lang, topic["topic_id"], qtype, difficulty)
        seen_keys.add(key)
        meta_prompt = render_stem_meta(
            lang = lang,
            subject = subject,
            topic_id = topic["topic_id"],
            question_type = qtype,
            difficulty = difficulty,
        )
        specs.append({
            "lang": lang,
            "subject": subject,
            "topic_id": topic["topic_id"],
            "topic_zh": topic["topic_zh"],
            "topic_en": topic["topic_en"],
            "question_type": qtype,
            "difficulty": difficulty,
            "meta_prompt": meta_prompt,
        })
    return specs


def normalize_text(text: str) -> str:
    """NFKC 规范化、小写化并折叠空白。"""
    normed = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(pattern = r"\s+", repl = " ", string = normed).strip()


def char_shingles(text: str, n: int = 5) -> set[str]:
    """提取规范化文本的字符 n-gram 集合。"""
    normed = normalize_text(text = text)
    if not normed:
        return set()
    if len(normed) <= n:
        return {normed}
    return {normed[i : i + n] for i in range(len(normed) - n + 1)}


def char_ngram_jaccard(text_a: str, text_b: str, n: int = 5) -> float:
    """计算两段文本在字符 n-gram 上的 Jaccard 相似度。"""
    grams_a = char_shingles(text = text_a, n = n)
    grams_b = char_shingles(text = text_b, n = n)
    if not grams_a or not grams_b:
        return 0.0
    union = grams_a | grams_b
    return len(grams_a & grams_b) / len(union)


def _letter_weight(text: str) -> int:
    """CJK/假名按 3 计权，其余字母按 1 计权，避免碎片通过长度检查。"""
    total = 0
    for char in text:
        if not char.isalpha():
            continue
        code = ord(char)
        cjk = (
            0x3040 <= code <= 0x30FF
            or 0x3400 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x2FFFF
        )
        total += 3 if cjk else 1
    return total


def question_problem(text: str, question_type: str | None = None, min_weighted_letters: int = 24) -> str | None:
    """检查生成的题目是否存在结构或格式问题；通过时返回 None。"""
    stripped = (text or "").strip()
    if not stripped:
        return "empty_question"
    if "<think>" in stripped or "</think>" in stripped:
        return "think_tag"
    if "<|im_start|>" in stripped or "<|im_end|>" in stripped or "<|endoftext|>" in stripped:
        return "special_token"
    if stripped.startswith("```"):
        return "code_fence"
    first_line = normalize_text(text = stripped.split("\n", 1)[0]).replace("\u0307", "")
    if any(first_line.startswith(label) for label in QUESTION_LABELS):
        return "meta_label"
    if len(stripped) < 12 or _letter_weight(text = stripped) < min_weighted_letters:
        return "too_short"
    for pattern in ANSWER_LEAK_PATTERNS:
        if pattern.search(string = stripped) is not None:
            return "leaked_answer"
    if question_type == "oral_conceptual":
        for pattern in ORAL_FORMULA_PATTERNS:
            if pattern.search(string = stripped) is not None:
                return "oral_complex_formula"
    return None


def filter_questions(rows: list[dict], jaccard_threshold: float = 0.7, ngram_n: int = 5) -> dict:
    """对同批生成题目执行单条规则过滤及同子科目字符 5-gram Jaccard 去重。"""
    kept = []
    rejected = []
    seen_by_topic: dict[str, list[str]] = {}
    for row in rows:
        text = str(row.get("question") or "")
        qtype = row.get("question_type")
        reason = question_problem(text = text, question_type = qtype)
        if reason is not None:
            rejected.append({**row, "reject_reason": reason})
            continue
        topic_key = str(row.get("topic_id") or row.get("pool") or "default")
        prev_texts = seen_by_topic.get(topic_key, [])
        dup = False
        for prev in prev_texts:
            if char_ngram_jaccard(text_a = text, text_b = prev, n = ngram_n) > jaccard_threshold:
                dup = True
                break
        if dup:
            rejected.append({**row, "reject_reason": "near_duplicate_5gram"})
            continue
        seen_by_topic.setdefault(topic_key, []).append(text)
        kept.append(row)
    return {"kept": kept, "rejected": rejected}
