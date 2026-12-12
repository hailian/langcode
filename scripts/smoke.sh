#!/usr/bin/env bash
# langcode 离线端到端冒烟：不依赖 API key，用 MockModel 走完整链路。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export langcode_MOCK=1
SMOKE_DIR="$(mktemp -d)"
trap 'rm -rf "$SMOKE_DIR"' EXIT
cd "$SMOKE_DIR"

fail() { echo "✗ $1"; exit 1; }
pass() { echo "✓ $1"; }

# 定位可执行入口：优先项目 .venv；CI 等装进系统解释器的环境回退 PATH
if [ -x "$ROOT/.venv/bin/langcode" ]; then
  LZ="$ROOT/.venv/bin/langcode"
else
  LZ="$(command -v langcode || true)"
  [ -n "$LZ" ] || fail "未找到 langcode（无 .venv 且 PATH 中无命令）"
fi

# 1. 版本与帮助
"$LZ" --version | grep -q langcode || fail "version"
pass "langcode --version"

# 2. 无交互单轮（mock 模型接通 agent loop）
OUT="$("$LZ" -p "冒烟测试" 2>&1)" || fail "-p 模式退出码非零"
echo "$OUT" | grep -q "assistant" || fail "-p 模式无输出: $OUT"
pass "langcode -p（agent loop + 流式渲染）"

# 3. 会话持久化与列表
"$LZ" -p "记录一条" >/dev/null 2>&1 || fail "会话写入"
OUT="$("$LZ" sessions)" || fail "sessions 子命令"
echo "$OUT" | grep -qE "^[0-9a-f]{8}" || fail "sessions 无记录: $OUT"
pass "langcode sessions（会话元数据落库）"

# 4. workflow 子命令：错误路径（未知名称给出可用列表）
OUT="$("$LZ" workflow ghost 2>&1)" && fail "未知 workflow 应报错"
echo "$OUT" | grep -q "未找到 workflow" || fail "workflow 错误提示: $OUT"
pass "langcode workflow 错误路径"

# 5. workflow 端到端（示例工作流 + agent/command 步骤 + 报告落盘）
# command 步骤与交互式 bash 一样过权限闸门：headless 下需 yolo 或 allow 规则放行
mkdir -p .langcode/workflows
cat > .langcode/workflows/smoke.yaml <<'YAML'
name: smoke
steps:
  - id: probe
    type: agent
    agent: explore
    prompt: "探测环境"
  - id: save
    type: command
    command: "echo step-done > marker.txt"
output_file: report.md
YAML
langcode_PERMISSION_MODE=yolo "$LZ" workflow smoke >/dev/null 2>&1 || fail "workflow smoke 执行"
[ -f marker.txt ] || fail "command 步骤未执行"
[ -f report.md ] || fail "output_file 未落盘"
pass "langcode workflow smoke（agent + command + 落盘，yolo 放行 command）"

# 5b. 权限闸门：默认 build 模式下 command 步骤被拒绝（不再绕过权限系统）
rm -f marker.txt
"$LZ" workflow smoke >/dev/null 2>&1
[ ! -f marker.txt ] || fail "build 模式下 command 步骤不应执行"
pass "workflow command 步骤默认 build 模式被权限闸门拦截"

# 6. 配置错误路径
mkdir -p bad/.langcode && echo '{"permission": {"mode": "sudo"}}' > bad/.langcode/config.json
BAD_OUT="$(cd bad && "$LZ" -p x 2>&1)" || true
echo "$BAD_OUT" | grep -q "配置校验失败" || fail "非法配置报错"
pass "非法配置报错带上下文"

echo
echo "全部冒烟通过 ✓"
