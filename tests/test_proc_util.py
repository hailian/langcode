

# ---- 缺点 32：Windows 进程树回收 ----

def test_kill_process_tree_windows_uses_taskkill_tree(monkeypatch):
    """Windows 无进程组/killpg：taskkill /T /F 按进程树整体回收。

    旧实现退化为 proc.kill() 只杀直子进程——bash/hook 派生的后台孙进程
    残留成孤儿（POSIX 侧 0.2.0 已按进程组修复，Windows 同口径补齐）。
    """
    import subprocess as _subprocess

    from langcode import proc_util

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return _subprocess.CompletedProcess(cmd, 0)

    class FakeProc:
        pid = 4242

        def __init__(self):
            self.killed = False

        def kill(self):
            self.killed = True

    monkeypatch.setattr(proc_util.sys, "platform", "win32")
    monkeypatch.setattr(proc_util.subprocess, "run", fake_run)
    proc = FakeProc()
    proc_util.kill_process_tree(proc)
    assert calls == [["taskkill", "/PID", "4242", "/T", "/F"]]
    assert not proc.killed  # 树杀路径不退化为直杀


def test_kill_process_tree_posix_killpg_unchanged(monkeypatch):
    """POSIX 路径不变：killpg 按进程组回收，pgid 失败退化为直杀。"""

    from langcode import proc_util

    killed = []

    class FakeProc:
        pid = 777

        def kill(self):
            killed.append("kill")

    monkeypatch.setattr(proc_util.os, "killpg", lambda pgid, sig: killed.append(("killpg", pgid, sig)))
    monkeypatch.setattr(proc_util.sys, "platform", "linux")
    proc = FakeProc()
    proc_util.kill_process_tree(proc)
    assert killed == [("killpg", 777, proc_util.signal.SIGKILL)]
