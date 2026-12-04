from dataclasses import dataclass
import subprocess
import sys


@dataclass
class Backend:
    def environment(self):
        return None

    def command(self, arguments):
        return [sys.executable, '-m', 'ptq_interlayer.engine', *arguments]

    def validate(self, require_gptaq=False):
        completed = subprocess.run(
            self.command(['--help']),
            text=True,
            capture_output=True,
            check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                'Unable to start the internal PTQ backend. Reinstall this project.\n'
                + completed.stderr)
