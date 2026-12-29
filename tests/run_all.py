"""一次跑完算法验收：python -m tests.run_all"""
import subprocess
import sys

MODULES = ("test_examples", "test_restoration", "test_pattern", "test_speed", "test_manual_grid", "test_lowres",
           "test_grid", "test_cells", "test_palette", "test_end_to_end", "test_chart", "test_pitch")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    failed = []
    for name in MODULES:
        print(f"\n===== {name} =====", flush=True)
        if subprocess.run([sys.executable, "-m", f"tests.{name}"]).returncode:
            failed.append(name)
    print("\n未达标：" + "、".join(failed) if failed else "\n全部达标")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
