"""在这里填写路径，然后运行 train.py；训练完成后运行 test.py。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ===== 开始训练前，只需把这两行改成你的实际训练集目录 =====
# 相对路径以项目根目录为准，也可使用绝对路径。
TRAIN_VIS_DIR = "datasets/MSRS/train/vi"
TRAIN_IR_DIR = "datasets/MSRS/train/ir"

# ===== 训练完成后，填写测试集目录，再运行 test.py =====
TEST_VIS_DIR = "datasets/MSRS/test/vi"
TEST_IR_DIR = "datasets/MSRS/test/ir"
TEST_CHECKPOINT = ""  # 留空时读取 RUN_DIR / final_model.pth
TEST_OUTPUT_DIR = ROOT / 'OUTPUT' / 'MSRS'
TEST_CACHE_DIR = ""  # 留空：测试时自动在线估深；也可填已有测试深度缓存目录
SAVE_DIAGNOSTICS = True  # 测试输出两路教师深度、两路任务预测、对照图及数值 npz

# ===== 默认自动生成训练深度缓存，然后开始融合训练 =====
# 已有缓存也可改为完整路径，例如：
# TRAIN_CACHE_DIR = ROOT / 'CACHE' / 'other_training_set'
# 文件身份、教师权重和预处理参数一致时会直接复用。
TRAIN_CACHE_DIR = ROOT / 'CACHE' / 'train_dav2'
RUN_DIR = ROOT / 'CHECKPOINT' / 'dual_stream_coupled_fusion_depth'
AUTO_PREPARE_DEPTH = True
DEPTH_WEIGHTS = ROOT / 'weights' / 'depth_anything_v2_vits.pth'
DEPTH_ENCODER = 'vits'
DEPTH_INPUT_SIZE = 518
DEVICE = 'auto'  # 有可用 CUDA 时使用 GPU，否则使用 CPU；也可指定 'cuda:0'
CPU_THREADS = 4
NUM_WORKERS = 0
RESUME = ""  # 断点恢复时填 RUN_DIR 下的 latest_model.pth 的完整路径
SAVE_EVERY = 10  # 每隔多少轮另存 epoch_XXXX.pth；0 表示不保存周期快照

# ===== 训练参数，可按显存调整 BATCH_SIZE =====
MODEL_DEFAULTS = dict(dim=64, num_blocks=[4, 4], heads=[8, 8], refine_blocks=2,
                      branch_dim=32, window=5, sigma_space=2.0,
                      sigma_appearance=0.2, tau_depth=0.1, mode='dual',
                      coupling_blocks=2, attention_grid=8, coupling_mode='bidirectional',
                      cross_modal_mode='geometry', cross_window=8)
DEPTH_LOSS_WEIGHT = 0.5  # 深度任务伪监督权重；不训练 DA-V2
DEPTH_GRAD_WEIGHT = 0.5  # 深度任务内部的多距离梯度项权重
PSEUDO_SUPERVISION = 'relation_interval'  # 可选 own_l1：各路精确回归自身教师，用于消融
DEPTH_RANK_WEIGHT = 1.0
DEPTH_INTERVAL_WEIGHT = 0.1  # 各路自身教师 ± 容差的弱约束；没有共同均值目标
ORDER_EPSILON = 0.03  # 教师相对深度差的无偏好带，不是质量阈值
ORDER_MARGIN = 0.02  # 排序损失间隔，不是门控/使用率下限
ANCHOR_TOLERANCE = 0.03
GRADIENT_POLICY = 'fusion_priority'  # 可选 joint，用于消融
MAX_AUX_GRAD_RATIO = 0.5  # 共享参数上辅助梯度范数上限，不限制私有深度参数
SEED = 42
CROP_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 120
LR = 1e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0


def resolve_path(value):
    """相对路径以本文件所在目录为准，与启动终端的位置无关。"""
    if value is None or str(value).strip() == '':
        return None
    from pathlib import PureWindowsPath
    import os
    if os.name != 'nt' and PureWindowsPath(str(value)).drive:
        raise ValueError(f'Windows path on Linux: {value}. Provide a local path or a project-relative path such as datasets/MSRS/train/vi')
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path
