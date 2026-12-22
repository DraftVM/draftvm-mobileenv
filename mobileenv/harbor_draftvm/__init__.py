"""harbor_draftvm: DraftVM's environment for Harbor, for mobile coding tasks graded on a Mac or Linux host you own
(README.md). `harbor run -e harbor_draftvm:DraftVMEnvironment` loads it; Harbor itself needs no change.
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# Known limit: the names (commands, reports, workspace) are ahead of any other
# package's in Harbor's process, fine until a plugin beside this one has one too; upgrade: the grader a package.
sys.path.insert(0, str(_HERE / "_rl" if (_HERE / "_rl").is_dir() else _HERE.parent))


def __getattr__(name: str) -> object:  # read when asked for: a grade's own process imports the package without Harbor
    if name == "DraftVMEnvironment":
        from .environment import DraftVMEnvironment

        return DraftVMEnvironment
    raise AttributeError(name)
