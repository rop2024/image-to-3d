import subprocess

from config import COLMAP_PATH


def run_colmap(command: str, args: list[str]) -> str:
    command_line = subprocess.list2cmdline([command, *args])
    process = subprocess.run(
        f'cmd /c call "{COLMAP_PATH}" {command_line}',
        capture_output=True,
        text=True,
    )
    if process.returncode != 0:
        raise RuntimeError(process.stderr)
    return process.stdout


def check_colmap() -> None:
    output = run_colmap("help", [])
    print("COLMAP integration successful!")
    print(output[:500])


if __name__ == "__main__":
    check_colmap()
