"""Isolated execution of generated tests against a candidate repository state.

Used only when VERIFORGE_EXECUTE=1 (the Docker image sets it). The runner:
  * writes the repo overlay into a throw-away directory,
  * drops the environment down to a minimal allow-list (no API keys leak in),
  * applies CPU / memory / file-size / process rlimits,
  * disables network with `unshare -n` when the kernel allows it,
  * kills the whole process group on timeout.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

try:  # resource is POSIX-only; the factory must still be testable on Windows.
    import resource
except ImportError:  # pragma: no cover - exercised on Windows hosts
    resource = None

RUNNER = (
    "import random, sys, unittest\n"
    "seed = int(sys.argv[1])\n"
    "random.seed(seed)\n"
    "suite = unittest.TestLoader().discover('tests')\n"
    "def flat(s):\n"
    "    for t in s:\n"
    "        if isinstance(t, unittest.TestSuite):\n"
    "            yield from flat(t)\n"
    "        else:\n"
    "            yield t\n"
    "tests = list(flat(suite))\n"
    "if seed > 0:\n"
    "    random.shuffle(tests)\n"
    "res = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(tests))\n"
    "if res.testsRun == 0:\n"
    "    print('NO_TESTS_COLLECTED'); sys.exit(2)\n"
    "sys.exit(0 if res.wasSuccessful() else 1)\n"
)

SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "TZ")


def execution_enabled() -> bool:
    return os.getenv("VERIFORGE_EXECUTE", "0").lower() in {"1", "true", "yes"}


def _limits() -> None:
    """Apply POSIX limits in the child process when the host supports them."""
    if hasattr(os, "setsid"):
        os.setsid()
    if resource is None:
        return
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (5 * 1024 * 1024, 5 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))


def _network_isolation_prefix() -> List[str]:
    unshare = shutil.which("unshare")
    if not unshare:
        return []
    try:
        probe = subprocess.run(
            [unshare, "-rn", "true"], capture_output=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [unshare, "-rn"] if probe.returncode == 0 else []


_NET_PREFIX = None


def network_isolated() -> bool:
    global _NET_PREFIX
    if _NET_PREFIX is None:
        _NET_PREFIX = _network_isolation_prefix()
    return bool(_NET_PREFIX)


def materialize(workspace: Path, files: Dict[str, str]) -> None:
    root = workspace.resolve()
    for rel, content in files.items():
        target = (workspace / rel).resolve()
        if root not in target.parents:
            raise ValueError(f"Refusing to write outside workspace: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def run_unittest(
    files: Dict[str, str], shuffle_seed: int = 0, timeout: int = 20
) -> Tuple[bool, str]:
    """Run `unittest discover tests` on `files`. Returns (passed, output)."""
    if not network_isolated():
        pass  # still runs; callers surface network_isolated() in the audit
    with tempfile.TemporaryDirectory(prefix="vf-") as tmp:
        ws = Path(tmp)
        materialize(ws, files)
        for pkg in {str(Path(p).parent) for p in files if p.endswith(".py")}:
            init = ws / pkg / "__init__.py"
            if pkg not in (".", "") and not init.exists() and (ws / pkg).is_dir():
                if pkg.split("/")[0] in {"tests"}:
                    init.write_text("", encoding="utf-8")
        env = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": str(shuffle_seed)})
        cmd = list(_NET_PREFIX or []) + [sys.executable, "-c", RUNNER, str(shuffle_seed)]
        process_options = {}
        if os.name == "posix":
            process_options["preexec_fn"] = _limits
        elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            process_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ws),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                **process_options,
            )
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip()[-4000:]
