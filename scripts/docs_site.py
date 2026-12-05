"""Build or preview the bilingual documentation and release blog."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
CROSS_LANGUAGE_LINK = re.compile(
    r'(?:(?<=\]\()|(?<=\bsrc="))(?:\.\./)+(?P<root>docs(?:_zh)?)/(?P<target>[^\s)"]+)'
)
CODE_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\r\n]*)")


def _markdown_lines(source):
    """Yield each line with a flag indicating whether it is outside a code fence."""
    fence = None
    for line in source.splitlines(keepends=True):
        marker = CODE_FENCE.match(line)
        if marker:
            delimiter, suffix = marker.groups()
            if fence is None:
                fence = delimiter
            elif delimiter.startswith(fence) and not suffix.strip():
                fence = None
        yield line, marker is None and fence is None


def _rewrite_cross_language_links(source, site_link):
    """Keep literal paths inside fenced examples while relocating linked pages and media."""
    return "".join(
        CROSS_LANGUAGE_LINK.sub(site_link, line) if markup else line
        for line, markup in _markdown_lines(source)
    )


def stage_docs(destination: Path) -> None:
    # Stage both source trees before rewriting cross-language links or media paths.
    # 先复制中英文文档，再重写跨语言链接和共享媒体路径。
    staged = {"docs": destination, "docs_zh": destination / "zh-CN"}
    for name, directory in staged.items():
        shutil.copytree(ROOT / name, directory, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "blog", destination / "blog", ignore=shutil.ignore_patterns("README.md"))
    for page in destination.rglob("*.md"):
        source = page.read_text(encoding="utf-8")

        def site_link(match):
            target = staged[match["root"]] / match["target"]
            return os.path.relpath(target, page.parent).replace(os.sep, "/")

        updated = _rewrite_cross_language_links(source, site_link)
        if updated != source:
            page.write_text(updated, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Build the combined site with strict validation")
    preview = commands.add_parser("serve", help="Preview a fresh copy of both documentation trees")
    preview.add_argument("--dev-addr")
    preview.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)

    workspace = ROOT / "build"
    workspace.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="docs-", dir=workspace) as directory:
        stage = Path(directory) / "docs"
        stage_docs(stage)
        # Resolve package sources, theme templates and site/ relative to the repository root.
        # 临时配置放在仓库根目录，供构建器定位源码、主题模板和 site/。
        config = ROOT / f".zensical-{stage.parent.name}.toml"
        source = (ROOT / "zensical.toml").read_text(encoding="utf-8")
        source = source.replace("[project]\n", f'[project]\ndocs_dir = "{stage.relative_to(ROOT).as_posix()}"\n', 1)
        with config.open("x", encoding="utf-8") as stream:
            stream.write(source)
        command = [sys.executable, "-m", "zensical", args.command, "--config-file", str(config)]
        if args.command == "build":
            command.extend(["--strict", "--clean"])
        else:
            if args.dev_addr:
                command.extend(["--dev-addr", args.dev_addr])
            if args.open:
                command.append("--open")
        try:
            return subprocess.run(command, cwd=ROOT).returncode
        finally:
            config.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
