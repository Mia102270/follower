#!/usr/bin/env python3
"""
使用 pogema 生成与官方风格一致的网格地图示意图（仅地图，无 agent），
浅蓝灰障碍、圆角、细网格线，输出 SVG（可转为 PDF）。
从 env/newmap.yaml、env/kiva.yaml、env/test-maps.yaml 读取三张地图。
"""
import argparse
import sys
from pathlib import Path

# 确保能导入项目下的 pogema_source
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "pogema_source") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "pogema_source"))

DEFAULT_ENV_DIR = PROJECT_ROOT / "env"

# (yaml 文件名, 地图 key, 空地字符, 输出 SVG 名, 输出 PDF 名, 标题)
# pogema 地图串仅支持 . = 空地, # = 障碍；此处 free_chars 表示“空地”，其余转为 #
PAPER_MAP_CONFIGS = [
    ("test-maps.yaml", "wfi_warehouse", ".", "Map_A.svg", "Map_A.pdf", "Map A"),
    ("newmap.yaml", "newmap", ".", "Map_B.svg", "Map_B.pdf", "Map B"),
    ("kiva.yaml", "kiva", ".", "Map_C.svg", "Map_C.pdf", "Map C"),
]


def load_map_from_yaml(yaml_path: Path, key: str) -> list:
    """从 YAML 中读取 key 对应的多行地图，返回行列表。"""
    text = yaml_path.read_text(encoding="utf-8", errors="ignore")
    marker = key + ":"
    if marker not in text:
        raise ValueError(f"未找到键 '{key}' in {yaml_path}")
    start = text.find(marker)
    start = text.find("\n", start) + 1
    collected = []
    for line in text[start:].splitlines():
        if line.strip() and ":" in line and not line.startswith((" ", "\t")):
            break
        if line.strip():
            collected.append(line.strip())
    return collected


def layout_to_pogema_map(layout: list, free_chars: str) -> str:
    """
    将布局转为 pogema 可用的地图字符串：仅包含 '.'（空地）与 '#'（障碍）。
    free_chars 中的字符视为空地，其余视为障碍。
    """
    lines = []
    for row in layout:
        line = "".join("." if c in free_chars else "#" for c in row)
        lines.append(line)
    return "\n".join(lines)


def first_free_cell(pogema_map_str: str):
    """返回第一个空地格子的 (row, col)，用于 pogema 的 agents_xy/targets_xy。"""
    for i, line in enumerate(pogema_map_str.strip().splitlines()):
        for j, c in enumerate(line):
            if c == ".":
                return (i, j)
    return (0, 0)


def render_map_with_pogema(pogema_map_str: str, out_svg: Path, out_pdf: Path = None):
    """
    用 pogema 的 SVG 动画渲染仅地图（无 agent）：浅蓝灰障碍、圆角、网格线。
    输出 SVG；若提供 out_pdf 且可用的库支持，则同时导出 PDF。
    """
    from pogema import GridConfig, pogema_v0
    from pogema.svg_animation.animation_wrapper import AnimationMonitor
    from pogema.svg_animation.animation_drawer import AnimationConfig

    r, c = first_free_cell(pogema_map_str)
    grid_config = GridConfig(
        map=pogema_map_str,
        num_agents=1,
        agents_xy=[[r, c]],
        targets_xy=[[r, c]],
        obs_radius=2,
        max_episode_steps=1,
    )
    env = pogema_v0(grid_config=grid_config)
    env = AnimationMonitor(env, AnimationConfig(show_agents=False, static=True))
    env.reset()
    env.save_animation(str(out_svg), AnimationConfig(show_agents=False, static=True))

    if out_pdf:
        try:
            import cairosvg  # type: ignore
            cairosvg.svg2pdf(url=str(out_svg), write_to=str(out_pdf))
        except Exception:
            try:
                import subprocess
                subprocess.run(
                    ["inkscape", str(out_svg), "--export-type=pdf", f"--export-filename={out_pdf}"],
                    check=False,
                    capture_output=True,
                )
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(
        description="用 pogema 生成三张仅地图的示意图（SVG/PDF），风格与官方一致"
    )
    parser.add_argument(
        "--out-dir",
        default=r"C:\Users\Asus\Desktop",
        help="输出目录（默认：C:\\Users\\Asus\\Desktop）",
    )
    parser.add_argument("--env-dir", default=None, help="env 目录（默认：项目下 env）")
    parser.add_argument(
        "--format",
        choices=["svg", "pdf", "both"],
        default="pdf",
        help="输出格式（默认：pdf）",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_dir = Path(args.env_dir) if args.env_dir else DEFAULT_ENV_DIR
    if not env_dir.exists():
        print(f"env 目录不存在: {env_dir}")
        return

    for yaml_name, key, free_chars, svg_name, pdf_name, title in PAPER_MAP_CONFIGS:
        yaml_path = env_dir / yaml_name
        if not yaml_path.exists():
            print(f"跳过（文件不存在）: {yaml_path}")
            continue
        try:
            layout = load_map_from_yaml(yaml_path, key)
        except Exception as e:
            print(f"读取失败 {yaml_path} [{key}]: {e}")
            continue
        if not layout:
            print(f"空地图: {yaml_path} [{key}]")
            continue

        pogema_map = layout_to_pogema_map(layout, free_chars)
        out_svg = out_dir / svg_name
        out_pdf = out_dir / pdf_name

        try:
            if args.format == "pdf":
                render_map_with_pogema(pogema_map, out_svg, out_pdf=out_pdf)
                if out_pdf.exists():
                    print(f"已保存: {out_pdf}")
            elif args.format == "svg":
                render_map_with_pogema(pogema_map, out_svg, out_pdf=None)
                print(f"已保存: {out_svg}")
            else:
                render_map_with_pogema(pogema_map, out_svg, out_pdf=out_pdf)
                print(f"已保存: {out_svg}")
                if out_pdf.exists():
                    print(f"已保存: {out_pdf}")
        except Exception as e:
            print(f"pogema 渲染失败 [{title}]: {e}")
            import traceback
            traceback.print_exc()

    print("三张地图已生成完毕。")


if __name__ == "__main__":
    main()
