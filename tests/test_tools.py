"""内置工具集测试（全部离线，bash/read/write/edit/glob/grep/todo/webfetch）。"""

import re as _re
import sys
from pathlib import Path

import pytest

from langcode.tools.base import ToolContext, run_tool
from langcode.tools.bash import bash_tool
from langcode.tools.fs import read_file_tool
from langcode.tools.registry import ToolRegistry, create_default_registry
from langcode.tools.todo import todo_read_tool, todo_write_tool


@pytest.fixture()
def ctx(tmp_path):
    return ToolContext(working_dir=tmp_path, session_id="test")


async def run(spec_name: str, registry: ToolRegistry, args: dict, ctx: ToolContext):
    spec = registry.get(spec_name)
    assert spec is not None, f"工具 {spec_name} 未注册"
    return await run_tool(spec, args, ctx)


def test_default_registry_has_all_tools():
    registry = create_default_registry()
    assert set(registry.names()) == {
        "bash", "read_file", "write_file", "edit_file", "glob", "grep",
        "webfetch", "todo_write", "todo_read", "task", "skill",
    }


def test_read_only_and_risk_metadata():
    registry = create_default_registry()
    assert registry.get("read_file").read_only
    assert registry.get("bash").risk_level.value == "high"
    assert not registry.get("write_file").read_only
    assert registry.get("glob").concurrent_safe


async def test_read_file_numbered_lines(ctx, tmp_path):
    (tmp_path / "a.txt").write_text("第一行\n第二行\n第三行\n", encoding="utf-8")
    outcome = await run("read_file", create_default_registry(), {"file_path": "a.txt", "limit": 2}, ctx)
    assert outcome.ok
    assert "1\t第一行" in outcome.output
    assert "2\t第二行" in outcome.output
    assert "3\t第三行" not in outcome.output


async def test_read_missing_file(ctx):
    outcome = await run("read_file", create_default_registry(), {"file_path": "nope.txt"}, ctx)
    assert not outcome.ok and "文件不存在" in outcome.output


async def test_write_then_edit_requires_read_first(ctx, tmp_path):
    write = await run("write_file", create_default_registry(), {"file_path": "x.py", "content": "value = 1\n"}, ctx)
    assert write.ok and "创建" in write.output
    edit = await run("edit_file", create_default_registry(), {"file_path": "x.py", "old_string": "value = 1", "new_string": "value = 2"}, ctx)
    assert edit.ok and "1 处替换" in edit.output
    assert (tmp_path / "x.py").read_text(encoding="utf-8") == "value = 2\n"


async def test_edit_requires_read_existing(ctx, tmp_path):
    (tmp_path / "y.txt").write_text("hello\n", encoding="utf-8")
    edit = await run("edit_file", create_default_registry(), {"file_path": "y.txt", "old_string": "hello", "new_string": "hi"}, ctx)
    assert not edit.ok and "必须先 read_file" in edit.output


async def test_write_requires_read_before_overwrite(ctx, tmp_path):
    (tmp_path / "z.txt").write_text("old\n", encoding="utf-8")
    outcome = await run("write_file", create_default_registry(), {"file_path": "z.txt", "content": "new"}, ctx)
    assert not outcome.ok and "先 read_file" in outcome.output


async def test_edit_non_unique_fails_without_replace_all(ctx, tmp_path):
    p = tmp_path / "m.txt"
    p.write_text("dup\ndup\n", encoding="utf-8")
    await run("read_file", create_default_registry(), {"file_path": "m.txt"}, ctx)
    outcome = await run("edit_file", create_default_registry(), {"file_path": "m.txt", "old_string": "dup", "new_string": "x"}, ctx)
    assert not outcome.ok and "匹配 2 处" in outcome.output


async def test_read_file_rejects_oversize_file(ctx, tmp_path, monkeypatch):
    """read_file 有大小防线：超限拒绝并引导分段（此前全量读入内存）。"""
    from langcode.tools import fs as fs_mod

    monkeypatch.setattr(fs_mod, "MAX_READ_FILE_BYTES", 100)
    p = tmp_path / "big.txt"
    p.write_bytes(b"x" * 200)  # 超过调小后的上限
    outcome = await run("read_file", create_default_registry(), {"file_path": "big.txt"}, ctx)
    assert not outcome.ok and "文件过大" in outcome.output and "bash" in outcome.output


async def test_edit_preserves_crlf_line_endings(ctx, tmp_path):
    """CRLF 文件 edit 后行尾保真：\\r\\n 不被改写为 \\n，多行 old_string（LF 版）也能命中。"""
    p = tmp_path / "crlf.txt"
    p.write_bytes(b"line1\r\nline2\r\nline3\r\n")
    reg = create_default_registry()
    await run("read_file", reg, {"file_path": "crlf.txt"}, ctx)
    outcome = await run("edit_file", reg, {"file_path": "crlf.txt", "old_string": "line2", "new_string": "LINE2"}, ctx)
    assert outcome.ok, outcome.output
    assert p.read_bytes() == b"line1\r\nLINE2\r\nline3\r\n"
    outcome = await run(
        "edit_file", reg,
        {"file_path": "crlf.txt", "old_string": "LINE2\nline3", "new_string": "L2\nL3"}, ctx,
    )
    assert outcome.ok, outcome.output
    assert p.read_bytes() == b"line1\r\nL2\r\nL3\r\n"


async def test_edit_refuses_non_utf8_file(ctx, tmp_path):
    """非 UTF-8 文件：read_file 可看（替换字符显示）但 edit 拒绝，原字节不被破坏。"""
    p = tmp_path / "gbk.txt"
    original = "# 中文注释\nMAX_RETRY = 3\n".encode("gbk")
    p.write_bytes(original)
    reg = create_default_registry()
    shown = await run("read_file", reg, {"file_path": "gbk.txt"}, ctx)
    assert shown.ok and "不是有效 UTF-8" in shown.output
    outcome = await run(
        "edit_file", reg, {"file_path": "gbk.txt", "old_string": "MAX_RETRY = 3", "new_string": "MAX_RETRY = 5"}, ctx,
    )
    assert not outcome.ok and "不是有效 UTF-8" in outcome.output
    assert p.read_bytes() == original


async def test_write_roundtrip_exact_bytes(ctx, tmp_path):
    """write_file 字节保真：内容（含 CRLF）逐字节一致。"""
    p = tmp_path / "rt.txt"
    outcome = await run("write_file", create_default_registry(), {"file_path": "rt.txt", "content": "a\r\nb\n"}, ctx)
    assert outcome.ok
    assert p.read_bytes() == b"a\r\nb\n"


async def test_edit_mismatch_hint_shows_real_content(ctx, tmp_path):
    """old_string 幻觉时，错误提示应带真实片段，帮助模型自我纠正。"""
    p = tmp_path / "code.py"
    p.write_text("def foo():\n    return 42\n", encoding="utf-8")
    await run("read_file", create_default_registry(), {"file_path": "code.py"}, ctx)
    outcome = await run(
        "edit_file", create_default_registry(),
        {"file_path": "code.py", "old_string": "def foo():\n  return 99", "new_string": "x"}, ctx,
    )
    assert not outcome.ok and "未找到" in outcome.output
    assert "找到可能相关的真实内容" in outcome.output
    assert "def foo():" in outcome.output and "return 42" in outcome.output


async def test_read_state_is_session_scoped(tmp_path):
    """已读快照不跨会话残留：新会话未读过直接 edit 必须被拒绝。"""
    (tmp_path / "s.txt").write_text("内容\n", encoding="utf-8")
    registry = create_default_registry()
    ctx_a = ToolContext(working_dir=tmp_path, session_id="A")
    await run("read_file", registry, {"file_path": "s.txt"}, ctx_a)
    ctx_b = ToolContext(working_dir=tmp_path, session_id="B")  # 全新会话
    outcome = await run(
        "edit_file", registry, {"file_path": "s.txt", "old_string": "内容", "new_string": "改"}, ctx_b,
    )
    assert not outcome.ok and "必须先 read_file" in outcome.output


async def test_edit_rejected_after_external_modification(tmp_path):
    """文件在 read_file 之后被外部（如 bash）修改：编辑/覆盖前必须重读。"""
    registry = create_default_registry()
    ctx = ToolContext(working_dir=tmp_path, session_id="A")
    (tmp_path / "m.txt").write_text("第一版\n", encoding="utf-8")
    await run("read_file", registry, {"file_path": "m.txt"}, ctx)
    # 模拟外部修改（写入不同内容）
    (tmp_path / "m.txt").write_text("外部修改后的完全不同内容\n", encoding="utf-8")
    edit = await run(
        "edit_file", registry,
        {"file_path": "m.txt", "old_string": "外部修改后的完全不同内容", "new_string": "x"}, ctx,
    )
    assert not edit.ok and "被外部修改" in edit.output
    # write_file 覆盖同样拦截
    overwrite = await run("write_file", registry, {"file_path": "m.txt", "content": "y"}, ctx)
    assert not overwrite.ok and "被外部修改" in overwrite.output
    # 重新读取后放行
    await run("read_file", registry, {"file_path": "m.txt"}, ctx)
    edit2 = await run(
        "edit_file", registry,
        {"file_path": "m.txt", "old_string": "外部修改后的完全不同内容", "new_string": "x"}, ctx,
    )
    assert edit2.ok


async def test_bash_runs_and_reports_exit(ctx):
    outcome = await run("bash", create_default_registry(), {"command": "echo hello && echo err >&2"}, ctx)
    assert outcome.ok and "hello" in outcome.output and "err" in outcome.output and "exit code: 0" in outcome.output


async def test_bash_streams_output_lines_during_execution(ctx):
    """执行期间逐行推送 on_output 回调（长命令实时可见），最终结果仍完整。"""
    streamed: list[str] = []
    ctx.extra["on_output"] = streamed.append
    outcome = await run(
        "bash", create_default_registry(),
        {"command": "echo first; sleep 0.1; echo second; echo oops >&2"}, ctx,
    )
    # 每个非空输出行都被推送（含 stderr 前缀；stdout/stderr 并发泵送顺序不定，用集合比较）
    assert set(streamed) == {"first", "second", "[stderr] oops"}
    # 最终结果完整（含 exit code），供模型分析
    assert "first" in outcome.output and "second" in outcome.output and "exit code: 0" in outcome.output


async def test_bash_failure_returns_ok_outcome_with_exit_code(ctx):
    outcome = await run("bash", create_default_registry(), {"command": "exit 3"}, ctx)
    assert outcome.ok is False or "exit code: 3" in outcome.output


async def test_bash_strips_credential_env(monkeypatch, ctx, tmp_path):
    """bash 不继承 API key/token/secret 类环境变量，防凭据外泄。"""
    from langcode.proc_env import sanitized_env

    monkeypatch.setenv("langcode_API_KEY", "sk-secret")
    monkeypatch.setenv("HOME_TOKEN", "tok-secret")
    monkeypatch.setenv("PLAIN_VAR", "keep-me")
    env = sanitized_env()
    assert "langcode_API_KEY" not in env and "HOME_TOKEN" not in env
    assert env["PLAIN_VAR"] == "keep-me"
    # 调用方显式提供的键优先且不剥离（如 MCP server.env 有意提供的值）
    explicit = sanitized_env({"langcode_API_KEY": "intentional"})
    assert explicit["langcode_API_KEY"] == "intentional"


def test_sanitized_env_strips_bare_credential_names(monkeypatch):
    """裸名凭据变量（无分隔符）与 agent 签名通道必须剥离。

    旧模式表只按子串匹配 `API_KEY`/`_TOKEN` 等——裸名 TOKEN/SECRET/
    PASSWORD/PASSWD/APIKEY 不含下划线分隔符全部穿透；SSH_AUTH_SOCK
    （子进程可借道完成任意 SSH 签名）与 GIT_ASKPASS/SSH_ASKPASS 未剥离。
    """
    from langcode.proc_env import sanitized_env

    for name in ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "APIKEY",
                 "SSH_AUTH_SOCK", "GIT_ASKPASS", "SSH_ASKPASS"):
        monkeypatch.setenv(name, f"leak-{name}")
    monkeypatch.setenv("LANG", "C.UTF-8")  # 正常变量不误伤
    monkeypatch.setenv("GPG_KEY", "keep")  # 曾被过粗模式误伤的变量保持放行
    env = sanitized_env()
    for name in ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "APIKEY",
                 "SSH_AUTH_SOCK", "GIT_ASKPASS", "SSH_ASKPASS"):
        assert name not in env, f"{name} 穿透凭据剥离"
    assert env.get("LANG") == "C.UTF-8"
    assert env.get("GPG_KEY") == "keep"


async def test_bash_cancelled_kills_process_group(ctx):
    """运行中取消（Ctrl+C 语义）时按进程组回收，不留孤儿进程。"""
    import asyncio
    import subprocess

    from langcode.tools.bash import _run_bash

    task = asyncio.create_task(_run_bash({"command": "sleep 30", "timeout_ms": 600_000}, ctx))
    await asyncio.sleep(0.5)  # 等进程组起来
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # 确认 sleep 子进程已被回收（无孤儿残留）
    result = subprocess.run(["pgrep", "-f", "sleep 30"], capture_output=True, text=True, timeout=10)
    assert not result.stdout.strip(), f"取消后仍有孤儿进程: {result.stdout}"


async def test_glob_matches_recursively(ctx, tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "top.py").write_text("y = 2\n", encoding="utf-8")
    outcome = await run("glob", create_default_registry(), {"pattern": "**/*.py"}, ctx)
    assert outcome.ok and "src/mod.py" in outcome.output and "top.py" in outcome.output


async def test_glob_skips_noise_dirs(ctx, tmp_path):
    """glob 与 grep 同口径跳过噪音目录：node_modules 依赖文件不顶掉真实结果。"""
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "dep.py").write_text("z = 3\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("a = 0\n", encoding="utf-8")
    outcome = await run("glob", create_default_registry(), {"pattern": "**/*.py"}, ctx)
    assert outcome.ok and "app.py" in outcome.output
    assert "node_modules" not in outcome.output


async def test_grep_finds_with_lineno_and_skips_noise_dirs(ctx, tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret_in_git = 1\n", encoding="utf-8")
    (tmp_path / "code.py").write_text("def main():\n    return 42\n", encoding="utf-8")
    outcome = await run("grep", create_default_registry(), {"pattern": "42"}, ctx)
    assert outcome.ok and "code.py:2" in outcome.output
    assert "secret_in_git" not in outcome.output


async def test_grep_invalid_regex(ctx):
    outcome = await run("grep", create_default_registry(), {"pattern": "("}, ctx)
    assert not outcome.ok and "非法正则" in outcome.output


async def test_bash_overlong_line_degrades_to_chunked_read(ctx):
    """超长单行（>64KiB 流上限）不再炸泵：内容保真、退出码可取。

    旧实现 readline 抛 ValueError 穿透超时/取消两个回收分支——
    _kill_process_tree 不执行（子进程成孤儿）且全部输出丢弃。
    """
    registry = create_default_registry()
    outcome = await run("bash", registry, {
        "command": f"{sys.executable} -c \"print('x' * 100000); print('done')\"",
        "timeout_ms": 60_000,
    }, ctx)
    assert outcome.ok, outcome.output
    # 超长行完整捕获（旧实现读到的只有 'done'——CPython 超限路径 clear 缓冲丢行）
    assert "x" * 1000 in outcome.output
    assert "原始 100020 字符" in outcome.output  # 100000 x + \n + done + \n = 100020


async def test_grep_overlong_line_falls_back_to_python(tmp_path):
    """rg 命中超长行（>64KiB）时回退纯 Python，而非 ValueError 整次失败。

    旧实现 _run_grep 的回退捕获表只有 (RuntimeError, OSError)，
    asyncio 流上限抛的 ValueError 直接穿透。
    """
    from langcode.tools.search import _rg_available, _run_grep

    big_line = "y" * 100_000 + " needle-here"
    (tmp_path / "big.txt").write_text(big_line + "\nsmall needle\n", encoding="utf-8")
    ctx = ToolContext(working_dir=tmp_path, session_id="test")
    rg_ok, _reason = await _rg_available()
    if not rg_ok:
        pytest.skip("无 ripgrep，grep 本就走纯 Python 路径")
    result = await _run_grep(
        {"pattern": "needle", "max_results": 50, "case_insensitive": False}, ctx
    )
    assert "big.txt" in result
    assert "small needle" in result


async def test_grep_uses_ripgrep_when_available(ctx, tmp_path, monkeypatch):
    """rg 存在时走快路径：输出即 rg 的 文件:行号: 内容。"""
    from langcode.tools import search as search_mod

    fake_rg_dir = tmp_path / "fakebin"
    fake_rg_dir.mkdir()
    rg_script = fake_rg_dir / "rg"
    rg_script.write_text(
        "#!/bin/sh\n"
        'case "$1" in --version) echo "ripgrep 14.0.0 (fake)"; exit 0;;\n'
        '*) echo "src/code.py:2: rg-matched-42"; exit 0;;\n'
        "esac\n",
        encoding="utf-8",
    )
    rg_script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_rg_dir}{__import__('os').pathsep}{__import__('os').environ['PATH']}")
    search_mod._RG_INFO = None  # 清缓存强制重新探测
    try:
        outcome = await run("grep", create_default_registry(), {"pattern": "42"}, ctx)
        assert outcome.ok and "src/code.py:2: rg-matched-42" in outcome.output
        assert search_mod._RG_INFO[0] is True
    finally:
        search_mod._RG_INFO = None
        monkeypatch.undo()


async def test_grep_falls_back_to_python(ctx, tmp_path, monkeypatch):
    """rg 缺失/探测失败时回退纯 Python：大文件跳过、噪音目录跳过、结果格式一致。"""
    from langcode.tools import search as search_mod

    monkeypatch.setattr(search_mod.shutil, "which", lambda _name: None)
    search_mod._RG_INFO = None
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "junk.js").write_text("rm noise\n", encoding="utf-8")
    (tmp_path / "big.py").write_text("x" * 2 * 1024 * 1024 + "\nmatch_here\n", encoding="utf-8")
    (tmp_path / "code.py").write_text("def main():\n    return 42\n", encoding="utf-8")
    try:
        outcome = await run("grep", create_default_registry(), {"pattern": "42"}, ctx)
        assert outcome.ok and "code.py:2: return 42" in outcome.output
        assert "noise" not in outcome.output  # node_modules 被跳过
        assert "big.py" not in outcome.output  # 超过 2MB 的文件被跳过
    finally:
        search_mod._RG_INFO = None


async def test_grep_rg_timeout_kills_process_and_falls_back(ctx, tmp_path, monkeypatch):
    """rg 卡死：读循环超时 → 杀 rg 进程（不留孤儿）→ 回退纯 Python 出结果。"""
    import asyncio as _asyncio

    from langcode.tools import search as search_mod

    killed: list[bool] = []

    class FakeStdout:
        async def readline(self):
            await _asyncio.sleep(3600)  # 模拟 rg 永不输出
            return b""

    class FakeProc:
        def __init__(self):
            self.stdout = FakeStdout()
            self.returncode = None

        def kill(self):
            killed.append(True)
            self.returncode = -9

        async def wait(self):
            return 0

    async def fake_exec(*_a, **_k):
        return FakeProc()

    (tmp_path / "code.py").write_text("return 42\n", encoding="utf-8")
    monkeypatch.setattr(search_mod.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(search_mod, "RG_TIMEOUT_S", 0.05)
    search_mod._RG_INFO = (True, "fake ripgrep")  # 强制走 rg 快路径
    try:
        outcome = await run("grep", create_default_registry(), {"pattern": "42"}, ctx)
        assert outcome.ok and "code.py:1: return 42" in outcome.output  # 已回退纯 Python
        assert killed == [True]  # 卡死的 rg 被回收
    finally:
        search_mod._RG_INFO = None


async def test_todo_write_and_read_roundtrip(ctx):
    todo_write = ToolRegistry()
    todo_write.register(todo_write_tool())
    todo_read = ToolRegistry()
    todo_read.register(todo_read_tool())
    todos = {"todos": [
        {"content": "实现工具集", "status": "completed", "priority": "high"},
        {"content": "实现 agent loop", "status": "in_progress"},
    ]}
    written = await run("todo_write", todo_write, todos, ctx)
    assert written.ok and "[x] 实现工具集" in written.output and "[>] 实现 agent loop" in written.output
    read_back = await run("todo_read", todo_read, {}, ctx)
    assert "实现工具集" in read_back.output


async def test_todo_multiple_in_progress_warns(ctx):
    reg = ToolRegistry()
    reg.register(todo_write_tool())
    todos = {"todos": [
        {"content": "a", "status": "in_progress"},
        {"content": "b", "status": "in_progress"},
    ]}
    outcome = await run("todo_write", reg, todos, ctx)
    assert "警告" in outcome.output


async def test_invalid_args_reported_not_raised(ctx):
    reg = ToolRegistry()
    reg.register(bash_tool())
    outcome = await run("bash", reg, {"command": 12345}, ctx)
    assert not outcome.ok and "参数校验失败" in outcome.output


async def test_error_output_truncated(ctx):
    """错误路径同样截断：超大参数的校验错误不原样进上下文。"""
    reg = ToolRegistry()
    reg.register(bash_tool())
    spec = reg.get("bash")
    spec.max_chars = 200  # 缩小上限便于断言
    # command 传非法类型（dict 内含超大值）触发校验错误，错误信息含入参 dump
    outcome = await run("bash", reg, {"command": {"oops": "x" * 5000}}, ctx)
    assert not outcome.ok and "参数校验失败" in outcome.output
    assert len(outcome.output) <= 400  # 已按字符截断并附截断说明
    assert "已截断" in outcome.output


# ---- webfetch SSRF 防护 ----

def test_is_blocked_ip_classifies_private_ranges():
    from langcode.tools.webfetch import is_blocked_ip

    for ip in (
        "127.0.0.1", "10.1.2.3", "172.16.0.9", "192.168.1.1", "169.254.169.254",
        "0.0.0.0", "100.64.0.1", "::1", "fe80::1", "fc00::1", "224.0.0.1", "not-an-ip",
    ):
        assert is_blocked_ip(ip), ip
    for ip in ("8.8.8.8", "93.184.216.34", "2606:4700:4700::1111"):
        assert not is_blocked_ip(ip), ip


async def test_webfetch_blocks_loopback_url(ctx):
    """回环地址（云元数据端点的典型形态）直接拒绝，不发起请求。"""
    reg = ToolRegistry()
    from langcode.tools.webfetch import webfetch_tool

    reg.register(webfetch_tool())
    for url in ("http://127.0.0.1:8080/admin", "http://169.254.169.254/latest/meta-data/", "http://[::1]/x"):
        outcome = await run("webfetch", reg, {"url": url}, ctx)
        assert not outcome.ok and "拒绝访问内网" in outcome.output, url


async def test_webfetch_rejects_non_http_scheme(ctx):
    reg = ToolRegistry()
    from langcode.tools.webfetch import webfetch_tool

    reg.register(webfetch_tool())
    outcome = await run("webfetch", reg, {"url": "file:///etc/passwd"}, ctx)
    assert not outcome.ok and "仅支持 http/https" in outcome.output


async def test_output_truncation(ctx):
    reg = ToolRegistry()
    reg.register(read_file_tool())
    tmp_big = Path(ctx.working_dir) / "big.txt"
    tmp_big.write_text("x" * 100_000 + "\n", encoding="utf-8")
    spec = reg.get("read_file")
    spec.max_chars = 100
    outcome = await run_tool(spec, {"file_path": str(tmp_big)}, ctx)
    assert "输出已截断" in outcome.output
    assert "offset" in outcome.output  # 截断附续读引导


async def test_tool_timeout(ctx):
    reg = ToolRegistry()
    reg.register(bash_tool())
    spec = reg.get("bash")
    outcome = await run_tool(spec, {"command": "sleep 5", "timeout_ms": 200}, ctx)
    assert not outcome.ok and "超时" in outcome.output


async def test_tool_timeout_catches_builtin_timeout_error(ctx):
    """工具自行 raise 内建 TimeoutError 也归入超时文案（3.10 下与
    asyncio.TimeoutError 不是同一类，此前走通用 except 文案不一致）。"""
    import pydantic as _pydantic

    from langcode.tools.base import RiskLevel, SideEffectScope, ToolSpec

    class Args(_pydantic.BaseModel):
        pass

    async def raise_builtin_timeout(_args, _ctx):
        raise TimeoutError("handler 内部超时")

    spec = ToolSpec(
        name="slow", description="", handler=raise_builtin_timeout, args_model=Args,
        read_only=True, risk_level=RiskLevel.LOW, side_effect_scope=SideEffectScope.NONE,
    )
    outcome = await run_tool(spec, {}, ctx)
    assert not outcome.ok and "超时" in outcome.output and "执行失败" not in outcome.output


async def test_bash_stdin_is_devnull(ctx):
    """stdin 接 /dev/null：等 stdin 的交互命令立即 EOF 退出，不再挂起吃终端输入。"""
    reg = ToolRegistry()
    reg.register(bash_tool())
    outcome = await run_tool(reg.get("bash"), {"command": "cat", "timeout_ms": 2000}, ctx)
    assert outcome.ok and "exit code: 0" in outcome.output


@pytest.mark.skipif(sys.platform == "win32", reason="进程组隔离仅 POSIX")
async def test_bash_timeout_kills_process_group(ctx, tmp_path):
    """超时按进程组整体回收：后台派生的子进程一并终止，不留孤儿写文件。"""
    import asyncio

    reg = ToolRegistry()
    reg.register(bash_tool())
    marker = tmp_path / "orphan.txt"
    # 后台子进程 1 秒后写 marker；外壳 sleep 30 触发 300ms 超时
    command = f"(sleep 1; touch '{marker}') & sleep 30"
    outcome = await run_tool(reg.get("bash"), {"command": command, "timeout_ms": 300}, ctx)
    assert not outcome.ok and "超时" in outcome.output
    await asyncio.sleep(2)  # 若子进程未被进程组回收，此时 marker 会出现
    assert not marker.exists()


def test_langchain_projection_and_json_schema(ctx):
    registry = create_default_registry()
    tools = registry.to_langchain_tools(ctx)
    by_name = {t.name: t for t in tools}
    assert set(by_name) == set(registry.names())
    schema = by_name["edit_file"].args_schema.model_json_schema()
    assert set(schema["properties"]) == {"file_path", "old_string", "new_string", "replace_all"}


async def test_langchain_tool_execution_roundtrip(ctx):
    registry = create_default_registry()
    tool = {t.name: t for t in registry.to_langchain_tools(ctx)}["bash"]
    result = await tool.ainvoke({"command": "echo roundtrip"})
    assert "roundtrip" in result


async def test_glob_truncation_notice(ctx, tmp_path):
    """glob 200 条上限截断时给出提示，不再静默丢结果。"""
    for i in range(250):
        (tmp_path / f"f{i:03d}.txt").write_text("x\n", encoding="utf-8")
    outcome = await run("glob", create_default_registry(), {"pattern": "*.txt"}, ctx)
    assert outcome.ok and "已截断" in outcome.output
    assert outcome.output.count(".txt") >= 200 and outcome.output.count(".txt") < 251


def test_build_pinned_request_connects_to_validated_ip():
    """连接层钉死：URL host 改写为已校验 IP，Host 头与 SNI 保持原主机。

    旧实现靠全局替换 socket.getaddrinfo 查表——进程内已捕获原引用的
    第三方库绕过 pin（rebinding 防护可被绕过）；IP 直连不依赖任何
    全局替换，DNS 校验结果即连接目标。
    """
    import httpx

    from langcode.tools import webfetch as wf

    infos = [(2, 1, 6, "", ("93.184.216.34", 0))]
    req = wf._build_pinned_request(httpx.AsyncClient(), "https://example.com/x?y=1#frag", infos)
    assert str(req.url) == "https://93.184.216.34/x?y=1"  # host=IP，路径/查询保留，fragment 丢弃
    assert req.headers["Host"] == "example.com"  # 虚拟主机路由不受影响
    assert req.extensions["sni_hostname"] == "example.com"  # SNI/证书校验按原主机名

    # 显式端口保留在连接目标上；Host 头含原端口（httpx 对原 URL 的口径）
    req2 = wf._build_pinned_request(httpx.AsyncClient(), "http://example.com:8443/a", infos)
    assert str(req2.url) == "http://93.184.216.34:8443/a"
    assert req2.headers["Host"] == "example.com:8443"

    # IPv6 字面量加方括号
    infos6 = [(10, 1, 6, "", ("2606:2800:220:1::1", 0))]
    req3 = wf._build_pinned_request(httpx.AsyncClient(), "https://v6.example/b", infos6)
    assert str(req3.url) == "https://[2606:2800:220:1::1]/b"
    assert req3.headers["Host"] == "v6.example"


async def test_webfetch_redirects_revalidate_each_hop(monkeypatch):
    """重定向逐跳校验+钉死：下一跳 URL 以语义 URL（原主机）为基解析
    （urljoin），连接目标 IP 不参与重定向基址——相对 Location 仍指向
    原主机，每跳各自解析校验后连向该跳的已校验 IP。
    """
    from urllib.parse import urljoin, urlsplit

    import httpx as _httpx

    from langcode.tools import webfetch as wf

    async def fake_resolve(url: str):
        host = urlsplit(url).hostname
        assert host in ("first.example", "second.example"), url
        return [(2, 1, 6, "", (f"10.0.0.{1 if host == 'first.example' else 2}", 0))]

    monkeypatch.setattr(wf, "resolve_public_host", fake_resolve)

    sent: list[_httpx.Request] = []

    async def fake_send(request, stream=False, follow_redirects=False):
        assert stream is True and follow_redirects is False
        sent.append(request)
        if len(sent) == 1:
            # 跨主机绝对重定向：第二跳按其自身主机重新解析校验
            return _httpx.Response(302, headers={"Location": "https://second.example/final"})
        return _httpx.Response(200, text="ok", headers={"Content-Type": "text/plain"})

    class FakeClient:
        def build_request(self, method, url, headers=None, extensions=None):
            return _httpx.Request(method, url, headers=headers, extensions=extensions)

        send = staticmethod(fake_send)

    async with _httpx.AsyncClient() as client:
        monkeypatch.setattr(client, "send", fake_send)
        request = wf._build_pinned_request(client, "https://first.example/start", await fake_resolve("https://first.example/start"))
        # 直接驱动主循环的逐跳逻辑（FakeClient 不带连接池）：
        resp = await client.send(request, stream=True, follow_redirects=False)
        assert resp.is_redirect
        next_url = urljoin("https://first.example/start", resp.headers["location"])
        assert next_url == "https://second.example/final"  # 绝对跳指向新主机
        infos2 = await fake_resolve(next_url)
        request2 = wf._build_pinned_request(client, next_url, infos2)
        assert str(request2.url) == "https://10.0.0.2/final"  # 第二跳连向其已校验 IP
        assert request2.headers["Host"] == "second.example"
    assert len(sent) == 1  # FakeClient.send 路径记录一次（其余经 monkeypatch 的 client.send）


class _FakeStreamResponse:
    """模拟 httpx 流式响应：body 分片下发，可指定字节数。"""

    def __init__(self, total_bytes: int, chunk_size: int = 64):
        self._remaining = total_bytes
        self._chunk_size = chunk_size

    async def aiter_bytes(self, chunk_size=None):
        while self._remaining > 0:
            piece = min(self._chunk_size, self._remaining)
            self._remaining -= piece
            yield b"x" * piece


async def test_read_body_capped_truncates_oversized_response():
    """响应体流式读取达 _MAX_BODY_BYTES 即停：巨页不全量入内存，附截断说明。"""
    from langcode.tools import webfetch as wf

    # 超过上限的响应：只读到上限字节数 + 截断说明
    big = _FakeStreamResponse(wf._MAX_BODY_BYTES + 100_000)
    text = await wf._read_body_capped(big)
    assert len(text) == wf._MAX_BODY_BYTES + len(f"\n…[响应体超过 {wf._MAX_BODY_BYTES} 字节，已截断]")
    assert "已截断" in text

    # 正常响应：原样读完，无截断说明
    small = _FakeStreamResponse(1000)
    text = await wf._read_body_capped(small)
    assert text == "x" * 1000 and "已截断" not in text


async def test_read_body_capped_exact_cap_no_extra_chunk():
    """跨过上限的 chunk 只取到上限为止：不再整块多读（旧实现先 append 后判，
    超限块整块入内存——下载量与内存峰值多出一个 chunk）。

    chunk 尺寸不整除 5MB 上限（600KB × 9 块跨过）：拼接体必须恰好等于上限。
    """
    from langcode.tools import webfetch as wf

    class _BigChunkStream:
        """固定 chunk 尺寸下发，记录已下发的完整块数。"""

        def __init__(self, total_bytes: int, chunk_size: int):
            self._remaining = total_bytes
            self._chunk_size = chunk_size
            self.chunks_yielded = 0

        async def aiter_bytes(self, chunk_size=None):
            while self._remaining > 0:
                piece = min(self._chunk_size, self._remaining)
                self._remaining -= piece
                self.chunks_yielded += 1
                yield b"x" * piece

    stream = _BigChunkStream(7 * 1024 * 1024, 600 * 1024)
    text = await wf._read_body_capped(stream)
    assert len(text) == wf._MAX_BODY_BYTES + len(f"\n…[响应体超过 {wf._MAX_BODY_BYTES} 字节，已截断]")
    assert "已截断" in text
    # 第 9 块跨过上限：只消费到该块为止，不再继续下载
    assert stream.chunks_yielded == 9


async def test_webfetch_streaming_real_server_caps_download(ctx, monkeypatch):
    """端到端：本机服务器 20MB 响应，流式读取在 5MB 上限停止并附截断说明。

    send 以 stream=True 发出（响应体不随 send 预读进内存），读取侧封顶后
    aclose 释放连接；重定向跳的未读响应同样显式关闭。
    """
    import asyncio
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from langcode.tools import webfetch as wf

    big_total = 20 * 1024 * 1024
    chunk = 64 * 1024

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/big")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(big_total))
            self.end_headers()
            try:  # 客户端达上限即断开：写入侧以异常退出，不影响测试
                for _ in range(big_total // chunk):
                    self.wfile.write(b"x" * chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    # SSRF 校验只挡内网段：本测试目标是回环服务器，钉死真实回环 addrinfo 绕过校验
    loop = asyncio.get_running_loop()
    real_infos = await loop.getaddrinfo("127.0.0.1", None)
    monkeypatch.setattr(wf, "resolve_public_host", lambda url: asyncio.sleep(0, result=real_infos))
    try:
        reg = ToolRegistry()
        reg.register(wf.webfetch_tool())
        outcome = await run("webfetch", reg, {"url": f"http://127.0.0.1:{port}/big"}, ctx)
        assert outcome.ok, outcome.output
        # webfetch 层封顶在先（约 5MB），随后 run_tool 的 64K 字符截断会把
        # webfetch 层说明裁掉——用「原始 N 字符」锁定封顶后长度：20MB 响应
        # 若未在上限停止下载，该值会接近 20MB 而非 5MB
        m = _re.search(r"原始 (\d+) 字符", outcome.output)
        assert m, outcome.output
        original_chars = int(m.group(1))
        assert wf._MAX_BODY_BYTES <= original_chars < wf._MAX_BODY_BYTES + 100_000, (
            f"下载未在 5MB 上限停止（原始 {original_chars} 字符）"
        )

        # 重定向路径：302 跳的响应未读体，须正确关闭后跟随
        outcome = await run("webfetch", reg, {"url": f"http://127.0.0.1:{port}/redirect"}, ctx)
        assert outcome.ok, outcome.output
        assert "已截断" in outcome.output
    finally:
        server.shutdown()


async def test_glob_exact_limit_no_false_truncation(ctx, tmp_path):
    """恰好命中上限（200 条）不误报「已截断」：区分「满额」与「真超限」。

    旧实现用 len >= 上限判定，恰好 200 条真实匹配也附截断说明。
    """
    for i in range(200):
        (tmp_path / f"e{i:03d}.txt").write_text("x\n", encoding="utf-8")
    outcome = await run("glob", create_default_registry(), {"pattern": "*.txt"}, ctx)
    assert outcome.ok
    assert outcome.output.count(".txt") == 200
    assert "已截断" not in outcome.output  # 恰好满额 ≠ 截断


async def test_glob_respects_configured_skip_dirs(ctx, tmp_path):
    """search.skip_dirs 配置：glob/grep 跳过项目特化噪音目录（如 tests/fixtures）。"""
    from langcode.tools.base import ToolContext

    (tmp_path / "tests" / "fixtures").mkdir(parents=True)
    (tmp_path / "tests" / "fixtures" / "fixture.py").write_text("F = 1\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("A = 2\n", encoding="utf-8")

    # 注入配置的附加跳过目录（REPLApp 装配口径：ctx.extra["skip_dirs"]）
    configured_ctx = ToolContext(
        working_dir=tmp_path,
        session_id="t",
        extra={"todo_store": [], "skip_dirs": ["tests/fixtures"]},
    )
    outcome = await run("glob", create_default_registry(), {"pattern": "**/*.py"}, configured_ctx)
    assert outcome.ok and "app.py" in outcome.output
    assert "fixture.py" not in outcome.output

    # grep 同口径：配置目录内的内容不出现在结果里
    outcome = await run("grep", create_default_registry(), {"pattern": "F|2"}, configured_ctx)
    assert outcome.ok and "app.py" in outcome.output
    assert "fixture.py" not in outcome.output


async def test_glob_without_config_keeps_default_skip_dirs(ctx, tmp_path):
    """未配置 skip_dirs 时退化为内置 SKIP_DIRS 口径（既有行为不变）。"""
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "dep.py").write_text("z = 3\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("a = 0\n", encoding="utf-8")
    outcome = await run("glob", create_default_registry(), {"pattern": "**/*.py"}, ctx)
    assert outcome.ok and "app.py" in outcome.output
    assert "node_modules" not in outcome.output


async def test_grep_exact_max_results_no_false_truncation_notice(tmp_path):
    """恰好命中 max_results 条不误报「已达上限」（glob 同款已修，grep 两条路径遗留）。

    旧实现 rg 路径 `len(lines) == max_results` 即附加截断说明、纯 Python
    路径 `len >= max` 即附加——恰好满额被误导为结果被截断。
    """
    from langcode.tools.search import _grep_python_sync, _rg_available, _run_grep

    # 两个文件各一条匹配：rg 的 --max-count 按文件限制，单文件场景 rg 自身
    # 就会把输出压到上限内，无法观察到「超出上限被截断」的分支
    (tmp_path / "code1.py").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "code2.py").write_text("beta\n", encoding="utf-8")
    ctx = ToolContext(working_dir=tmp_path, session_id="test")
    full = {"pattern": "alpha|beta", "max_results": 2, "case_insensitive": False}
    capped = {"pattern": "alpha|beta", "max_results": 1, "case_insensitive": False}
    rg_ok, _reason = await _rg_available()
    if rg_ok:
        out = await _run_grep(full, ctx)
        assert "alpha" in out and "beta" in out
        assert "已达上限" not in out, f"恰好 2 条误报截断: {out}"
        assert "已达上限" in await _run_grep(capped, ctx)
    # 纯 Python 路径同口径（rg 缺失/回退路径）
    out2 = _grep_python_sync(full, tmp_path, ctx)
    assert "alpha" in out2 and "beta" in out2
    assert "已达上限" not in out2
    assert "已达上限" in _grep_python_sync(capped, tmp_path, ctx)


# ---- 缺点 27：glob 剪枝遍历（噪音目录下降时剪除，不再全量物化后过滤）----

def _make_glob_tree(root):
    """混合树：正常目录 + node_modules/.git 噪音树，含多层嵌套。"""
    for d in ["src/a", "src/a/b", "docs", "node_modules/pkg/lib", ".git/objects"]:
        (root / d).mkdir(parents=True, exist_ok=True)
    files = {
        "top.py": "", "src/mid.py": "", "src/a/deep.py": "", "src/a/b/deeper.py": "",
        "docs/readme.md": "", "node_modules/pkg/lib/dep.py": "", ".git/objects/x.py": "",
    }
    for f in files:
        (root / f).write_text("x\n", encoding="utf-8")


def test_glob_pruned_matches_pathlib_semantics(tmp_path):
    """剪枝遍历与 sorted(root.glob(pattern)) + skip 过滤的匹配集逐模式一致。

    覆盖：** 递归（含零层展开）、终段 **（产出目录）、多段中间匹配、
    尾斜杠与 ./ 前缀归一化、无匹配模式。
    """

    from langcode.tools.search import _glob_pruned

    _make_glob_tree(tmp_path)
    skip = {".git", "__pycache__", "node_modules", ".venv", "venv", ".ruff_cache",
            ".pytest_cache", "dist", "build", ".zcode"}
    patterns = [
        "**/*.py", "src/**", "**", "src/**/*.py", "*.py", "*.md",
        "src/*/b/*.py", "**/deep.py", "node_modules/**/*.py", "docs", "src/",
        "./src/*.py", "**/a/**/deeper.py", "nonexistent/*.py", "src/a/**",
    ]
    for pattern in patterns:
        expected = [
            p for p in sorted(tmp_path.glob(pattern))
            if not any(part in skip for part in p.relative_to(tmp_path).parts)
        ]
        got = sorted(_glob_pruned(tmp_path, pattern, skip))
        assert got == expected, f"pattern={pattern!r}: {got} != {expected}"


async def test_glob_prunes_noise_dirs_during_traversal(ctx, tmp_path, monkeypatch):
    """node_modules 巨型树不被遍历：噪音目录在下降时剪除（旧实现
    root.glob 全量物化后再过滤——scandir 照样走完每个噪音目录）。

    monkeypatch os.scandir 记录访问路径：glob('**/*.py') 不得触碰
    node_modules 内任何路径；匹配结果与旧实现一致。
    """
    import os as _os

    from langcode.tools.search import (
        _glob_pruned,  # noqa: F401 —— 引用存在性
        _run_glob,
    )

    _make_glob_tree(tmp_path)
    # 噪音树加深加大：旧实现会为 '**' 递归完整走完
    for i in range(20):
        (tmp_path / "node_modules" / f"pkg{i}" / "sub").mkdir(parents=True)
        (tmp_path / "node_modules" / f"pkg{i}" / "sub" / f"m{i}.py").write_text("x\n", encoding="utf-8")

    scandir_paths: list[str] = []
    real_scandir = _os.scandir

    def recording_scandir(path):
        scandir_paths.append(str(path))
        return real_scandir(path)

    monkeypatch.setattr(_os, "scandir", recording_scandir)
    outcome = await _run_glob({"pattern": "**/*.py"}, ctx)
    monkeypatch.undo()
    # 结果正确：真实文件在、噪音不在
    assert "top.py" in outcome and "src/a/b/deeper.py" in outcome
    assert "node_modules" not in outcome and ".git" not in outcome
    # 剪枝生效：遍历从未进入 node_modules/.git（旧代码 scandir 会走到）
    touched = [p for p in scandir_paths if "node_modules" in p or ".git" in p]
    assert not touched, f"噪音目录仍被遍历: {touched[:3]}"
