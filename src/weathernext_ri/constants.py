"""地球物理常数与热带气旋快速增强（RI）标准参数定义。"""

# 地球平均半径 (m)
EARTH_RADIUS_M: float = 6_371_000.0

# 地球自转角速度 (rad s^-1)
EARTH_OMEGA: float = 7.292115e-5

# 重力加速度标准值 (m s^-2)
GRAVITY_MS2: float = 9.80665

# 节与米每秒换算系数 (1 kt = 0.514444 m/s)
KT_TO_MS: float = 0.514444

# 业务常用快速增强阈值：24 小时最大持续风速增加 >= 30 kt (约 15.43 m/s)
RI_DVMAX_24H_KT: float = 30.0
RI_DVMAX_24H_MS: float = RI_DVMAX_24H_KT * KT_TO_MS

# 大型海上风电机组典型切出风速阈值 (m/s，轮毂高度约 100 m)
TURBINE_CUTOUT_WIND_MS: float = 25.0
