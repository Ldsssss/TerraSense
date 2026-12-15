"""Operating-system services shared by the workbench and the recorder."""
from contextlib import contextmanager
from functools import lru_cache
import errno
import os
from pathlib import Path
import sys
import time


def configure_rendering():
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")


@lru_cache(maxsize=1)
def _load_session_opengl():
    """Keep the private Mesa loader alive in headless Windows sessions."""
    import ctypes
    from ctypes import wintypes

    session = wintypes.DWORD()
    if not ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session)):
        raise ctypes.WinError()
    remote = os.getenv("SSH_CONNECTION") or os.getenv("SSH_CLIENT")
    if session.value and not remote and os.getenv("GALLIUM_DRIVER") != "llvmpipe":
        return None
    folder = Path(sys.prefix) / "mesa"
    if not (folder / "opengl32.dll").is_file():
        raise RuntimeError("Windows 软件渲染需要项目私有 Mesa 驱动，请先运行 install.ps1。")
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    directory = os.add_dll_directory(str(folder))
    return directory, ctypes.WinDLL(str(folder / "opengl32.dll"))


def create_renderer(model, **dimensions):
    import mujoco
    if os.name == "nt":
        _load_session_opengl()
    return mujoco.Renderer(model, **dimensions)


def relative_reference(path, start=None):
    """Store a portable relative path, or an absolute path across Windows volumes."""
    try:
        return Path(os.path.relpath(path, start)).as_posix()
    except ValueError:
        if os.name != "nt":
            raise
        return Path(path).resolve().as_posix()


@contextmanager
def lock_file(path):
    with Path(path).open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno != errno.EACCES:
                        raise
                    time.sleep(0.05)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield
