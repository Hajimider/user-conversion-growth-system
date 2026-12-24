#!/usr/bin/env bash
# =============================================================================
# run_batch_pipeline.sh
# 用户转化预测与智能运营决策系统 - Linux 定时批处理跑批脚本
#
# 功能：
#   1. 前置检查：配置文件、run.py 入口、Python 环境、原始 Parquet 输入数据
#   2. 执行跑批：调用 python run.py --config ... [--sample-modulus ...]
#   3. 产物校验：检查 reports/latest/ 关键 JSON / Parquet / 模型文件存在且非空
#   4. 日志归档：按 UTC 时间戳写入 logs/batch/pipeline_YYYYMMDD_HHMMSS.log
#   5. 安全演练：--dry-run 模式仅做环境与契约校验，不触发重型训练任务
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH="${PROJECT_ROOT}/config.yaml"
SAMPLE_MODULUS=""
DRY_RUN=0
LOG_DIR="${PROJECT_ROOT}/logs/batch"
PYTHON_BIN=""

usage() {
    cat <<'EOF'
用法: bash scripts/run_batch_pipeline.sh [选项]

选项:
  --config <path>          指定配置文件路径（默认: config.yaml）
  --sample-modulus <int>   覆盖 config.yaml 中的抽样模数（透传给 run.py）
  --log-dir <dir>          指定日志归档目录（默认: logs/batch）
  --python <bin>           指定 Python 解释器（默认自动探测 python3/python）
  --dry-run                安全校验模式：仅校验配置、输入与待执行命令，不运行模型训练
  -h, --help               显示帮助信息
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            [[ $# -ge 2 ]] || { echo "[ERROR] --config 缺少参数值" >&2; exit 2; }
            CONFIG_PATH="$2"
            shift 2
            ;;
        --sample-modulus)
            [[ $# -ge 2 ]] || { echo "[ERROR] --sample-modulus 缺少参数值" >&2; exit 2; }
            SAMPLE_MODULUS="$2"
            shift 2
            ;;
        --log-dir)
            [[ $# -ge 2 ]] || { echo "[ERROR] --log-dir 缺少参数值" >&2; exit 2; }
            LOG_DIR="$2"
            shift 2
            ;;
        --python)
            [[ $# -ge 2 ]] || { echo "[ERROR] --python 缺少参数值" >&2; exit 2; }
            PYTHON_BIN="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] 未知参数: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# 解析相对路径（兼容从任意工作目录调用）
if [[ "${CONFIG_PATH}" != /* ]]; then
    CONFIG_PATH="${PROJECT_ROOT}/${CONFIG_PATH}"
fi
if [[ "${LOG_DIR}" != /* ]]; then
    LOG_DIR="${PROJECT_ROOT}/${LOG_DIR}"
fi

# 自动选择 Python 解释器
if [[ -z "${PYTHON_BIN}" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    elif command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    else
        echo "[ERROR] 未找到可用的 python3/python 解释器" >&2
        exit 127
    fi
fi

mkdir -p "${LOG_DIR}"
RUN_STAMP="$(date -u +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/pipeline_${RUN_STAMP}.log"

log() {
    local level="$1"
    shift
    local msg
    msg="$(date -u +'%Y-%m-%dT%H:%M:%SZ') [${level}] $*"
    printf '%s\n' "${msg}" | tee -a "${LOG_FILE}"
}

on_error() {
    local exit_code=$?
    local line_no=$1
    log "ERROR" "批处理失败（line=${line_no}, exit_code=${exit_code}），详见日志：${LOG_FILE}"
    exit "${exit_code}"
}
trap 'on_error ${LINENO}' ERR

log "INFO" "启动批处理任务 | project_root=${PROJECT_ROOT} | dry_run=${DRY_RUN}"
log "INFO" "日志文件：${LOG_FILE}"

# 1. 前置检查：入口脚本与配置文件
if [[ ! -f "${PROJECT_ROOT}/run.py" ]]; then
    log "ERROR" "缺少主入口脚本：${PROJECT_ROOT}/run.py"
    exit 1
fi
if [[ ! -f "${CONFIG_PATH}" ]]; then
    log "ERROR" "配置文件不存在：${CONFIG_PATH}"
    exit 1
fi
if [[ -n "${SAMPLE_MODULUS}" ]] && ! [[ "${SAMPLE_MODULUS}" =~ ^[1-9][0-9]*$ ]]; then
    log "ERROR" "--sample-modulus 必须为正整数，当前值：${SAMPLE_MODULUS}"
    exit 2
fi

# 2. 前置检查：原始 RecSys 2025 输入数据（对齐 src/data/pipeline.py:RECSYS_EVENT_FILES）
DATA_DIR="${PROJECT_ROOT}/data/raw/recsys_2025"
REQUIRED_INPUTS=(
    "${DATA_DIR}/product_properties.parquet"
    "${DATA_DIR}/input/product_buy.parquet"
    "${DATA_DIR}/input/add_to_cart.parquet"
    "${DATA_DIR}/input/remove_from_cart.parquet"
    "${DATA_DIR}/input/page_visit.parquet"
    "${DATA_DIR}/input/search_query.parquet"
)
missing_inputs=0
for req_file in "${REQUIRED_INPUTS[@]}"; do
    if [[ ! -s "${req_file}" ]]; then
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            log "WARN" "[DRY-RUN] 缺失或空输入文件：${req_file}"
        else
            log "ERROR" "缺失或空输入文件：${req_file}"
        fi
        missing_inputs=$((missing_inputs + 1))
    fi
done

if [[ "${missing_inputs}" -gt 0 && "${DRY_RUN}" -eq 0 ]]; then
    log "ERROR" "共缺少 ${missing_inputs} 份原始输入文件，终止跑批"
    exit 1
fi

# 3. 组装 run.py 执行命令（仅使用 run.py 真实支持的 CLI 参数）
CMD=("${PYTHON_BIN}" "${PROJECT_ROOT}/run.py" "--config" "${CONFIG_PATH}")
if [[ -n "${SAMPLE_MODULUS}" ]]; then
    CMD+=("--sample-modulus" "${SAMPLE_MODULUS}")
fi

# 4. 关键输出产物清单（对齐 src/growth.py 与 src/models/train.py）
REPORT_DIR="${PROJECT_ROOT}/reports/latest"
EXPECTED_OUTPUTS=(
    "${REPORT_DIR}/data_quality.json"
    "${REPORT_DIR}/ab_test_plan.json"
    "${REPORT_DIR}/behavior_summary.json"
    "${REPORT_DIR}/sql_analysis.json"
    "${REPORT_DIR}/cart_association.json"
    "${REPORT_DIR}/growth_metrics.json"
    "${REPORT_DIR}/events.parquet"
    "${REPORT_DIR}/snapshots.parquet"
    "${REPORT_DIR}/customers.parquet"
    "${REPORT_DIR}/retention.parquet"
    "${REPORT_DIR}/behavior_trend.parquet"
    "${REPORT_DIR}/behavior_paths.parquet"
    "${REPORT_DIR}/models/metrics.json"
    "${REPORT_DIR}/models/selected_model.txt"
    "${REPORT_DIR}/models/logistic.joblib"
    "${REPORT_DIR}/models/tree.joblib"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "INFO" "[DRY-RUN] 拟执行命令：${CMD[*]}"
    existing_outputs=0
    for out_file in "${EXPECTED_OUTPUTS[@]}"; do
        if [[ -s "${out_file}" ]]; then
            existing_outputs=$((existing_outputs + 1))
        fi
    done
    log "INFO" "[DRY-RUN] 当前已存在且非空的关键产物：${existing_outputs}/${#EXPECTED_OUTPUTS[@]}"
    log "INFO" "[DRY-RUN] 校验完成，未触发实际训练或写入 reports/latest/"
    exit 0
fi

# 5. 执行主流程（切换至项目根目录，确保相对路径 reports/latest 一致）
log "INFO" "开始执行：${CMD[*]}"
(
    cd "${PROJECT_ROOT}"
    "${CMD[@]}"
) 2>&1 | tee -a "${LOG_FILE}"

# 6. 后置产物完整性校验
missing_outputs=0
for out_file in "${EXPECTED_OUTPUTS[@]}"; do
    if [[ ! -s "${out_file}" ]]; then
        log "ERROR" "关键输出缺失或为空：${out_file}"
        missing_outputs=$((missing_outputs + 1))
    fi
done

if [[ "${missing_outputs}" -gt 0 ]]; then
    log "ERROR" "产物完整性校验失败：${missing_outputs}/${#EXPECTED_OUTPUTS[@]} 个文件缺失或为空"
    exit 1
fi

log "INFO" "批处理与产物校验全部通过（${#EXPECTED_OUTPUTS[@]}/${#EXPECTED_OUTPUTS[@]} 文件完整）"
