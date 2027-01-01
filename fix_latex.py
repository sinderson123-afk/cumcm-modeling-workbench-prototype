"""
fix_latex.py — 扫描并修复 Database/ 论文中未闭合的 $ 和 $$ 符号。

正确跟踪跨行公式状态机，区分：
  - 多行 inline $...$（合法，不报错）
  - 未闭合的 $$（文件末尾缺闭合，需修复）
  - 奇怪的单 $ 符号（疑似 OCR 噪点，可选删除）

使用方式:
  python fix_latex.py --scan           仅扫描报告
  python fix_latex.py --fix            扫描并自动修复
  python fix_latex.py --fix --dry-run  仅显示将要修复的内容
"""
import sys, re
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).parent
DB = BASE / "Database"

def scan_file(filepath: Path) -> tuple[list[dict], dict]:
    """
    扫描单个文件。状态机跨行追踪 $$ 和 $ 状态。
    返回: (issues, stats)
    """
    text = filepath.read_text("utf-8")
    issues = []
    stats = {"dollar_count": 0, "display_blocks": 0, "inline_spans": 0}

    in_display = False
    in_inline = False
    display_start = 0
    inline_start = 0
    pos = 0
    line_start = 0
    lineno = 1

    while pos < len(text):
        if text[pos] == '\n':
            lineno += 1
            line_start = pos + 1
            pos += 1
            continue

        if text[pos] == '\\':
            pos += 2 if pos + 1 < len(text) else 1
            continue

        if text[pos] == '$':
            if pos + 1 < len(text) and text[pos+1] == '$':
                # Double dollar: display math
                if not in_inline:
                    stats["dollar_count"] += 2
                    pos += 2
                    if not in_display:
                        if text[pos:pos+2].strip():
                            in_display = True
                            display_start = lineno
                            stats["display_blocks"] += 1
                        else:
                            # $$ on its own line → opening
                            in_display = True
                            display_start = lineno
                            stats["display_blocks"] += 1
                    else:
                        in_display = False
                        display_start = 0
                else:
                    # $$ inside inline math — likely incorrect but handle gracefully
                    issues.append({"line": lineno, "type": "mixed_block",
                                   "detail": f"$$ inside open inline $ (started L{inline_start})"})
                    pos += 2
                continue
            else:
                # Single dollar
                stats["dollar_count"] += 1
                pos += 1
                if not in_display:
                    if not in_inline:
                        in_inline = True
                        inline_start = lineno
                        stats["inline_spans"] += 1
                    else:
                        # Check if this closes a real inline formula
                        # (has math content between $ signs)
                        in_inline = False
                        inline_start = 0
                continue

        pos += 1

    # End of file checks
    if in_display:
        issues.append({"line": display_start, "type": "unclosed_display",
                       "detail": f"$$ opened at L{display_start}, never closed before EOF",
                       "start_line": display_start})
    if in_inline:
        issues.append({"line": inline_start, "type": "unclosed_inline",
                       "detail": f"$ opened at L{inline_start}, never closed before EOF",
                       "start_line": inline_start})

    return issues, stats


def repair_latex_string(text: str) -> str:
    """
    In-memory repair of unclosed $ and $$ delimiters in a Markdown string.
    Returns corrected string.
    """
    if not text or "$" not in text:
        return text

    in_display = False
    in_inline = False
    pos = 0

    while pos < len(text):
        if text[pos] == '\\':
            pos += 2 if pos + 1 < len(text) else 1
            continue

        if text[pos] == '$':
            if pos + 1 < len(text) and text[pos+1] == '$':
                if not in_inline:
                    pos += 2
                    in_display = not in_display
                else:
                    pos += 2
                continue
            else:
                pos += 1
                if not in_display:
                    in_inline = not in_inline
                continue
        pos += 1

    repaired = text
    if in_display:
        repaired = repaired.rstrip() + "\n$$\n"
    if in_inline:
        repaired = repaired.rstrip() + "$"

    return repaired



def fix_file(filepath: Path, issues: list[dict], dry_run: bool = False) -> int:
    """修复文件。handle unclosed_display by appending $$ at EOF."""
    if not issues:
        return 0

    fixes = 0
    has_display_fix = any(i["type"] == "unclosed_display" for i in issues)
    has_inline_fix = any(i["type"] == "unclosed_inline" for i in issues)

    if not has_display_fix and not has_inline_fix:
        # Only mixed_block issues — need manual review
        return 0

    lines = filepath.read_text("utf-8").split("\n")

    for issue in issues:
        t = issue["type"]
        if t == "unclosed_display":
            lines.append("$$")
            fixes += 1
            print(f"    L{issue['line']}: unclosed $$ → appended $$ at EOF")

        elif t == "unclosed_inline":
            # Append closing $ to the last line
            start = issue.get("start_line", issue["line"])
            # Try to close on the original line first
            ln = start - 1
            if 0 <= ln < len(lines):
                stripped = lines[ln].rstrip()
                if not stripped.endswith("$"):
                    lines[ln] = stripped + "$"
                    fixes += 1
                    print(f"    L{start}: unclosed inline $ → appended $ at start line")

    if fixes > 0 and not dry_run:
        filepath.write_text("\n".join(lines), "utf-8")

    return fixes


def scan_all() -> tuple[dict, dict, int]:
    """扫描所有论文。返回 (problems, stats, total_files)"""
    problems = {}
    all_stats = {}
    total_files = 0

    if not DB.exists():
        return problems, all_stats, total_files
    for year_dir in sorted(DB.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for md in year_dir.glob("*.md"):
            if "赛题" in md.name:
                continue
            total_files += 1
            issues, stats = scan_file(md)
            if issues:
                rel = str(md.relative_to(DB))
                problems[rel] = issues
                all_stats[rel] = stats

    return problems, all_stats, total_files


def main():
    action = "scan"
    dry_run = False
    verbose = False
    for a in sys.argv[1:]:
        if a == "--fix": action = "fix"
        elif a == "--dry-run": dry_run = True
        elif a == "--scan": action = "scan"
        elif a == "-v": verbose = True

    print(f"Scanning Database/ for unclosed $ and $$ (cross-line state machine)...\n")
    problems, stats, total = scan_all()

    if not problems:
        print(f"All {total} files OK — no unclosed formula delimiters found.")
        return

    # Categorize
    only_mixed = [r for r, i in problems.items() if all(x["type"] == "mixed_block" for x in i)]
    has_unclosed = {r: i for r, i in problems.items() if any(
        x["type"] in ("unclosed_display", "unclosed_inline") for x in i)}

    print(f"Scanned {total} files.")
    print(f"  Clean: {total - len(problems)}")
    print(f"  Mixed blocks only (manual review): {len(only_mixed)}")
    print(f"  Unclosed delimiters (auto-fixable): {len(has_unclosed)}\n")

    if verbose and only_mixed:
        print(f"Mixed block files ({len(only_mixed)}):")
        for r in only_mixed[:10]:
            print(f"  {r}")
        if len(only_mixed) > 10:
            print(f"  ... and {len(only_mixed) - 10} more")

    if has_unclosed:
        print(f"Unclosed delimiter files ({len(has_unclosed)}):")
        for rel, issues in sorted(has_unclosed.items()):
            n_display = sum(1 for x in issues if x["type"] == "unclosed_display")
            n_inline = sum(1 for x in issues if x["type"] == "unclosed_inline")
            print(f"  {rel}  (display={n_display}, inline={n_inline})")
            if verbose:
                for iss in issues[:3]:
                    print(f"    L{iss['line']}: [{iss['type']}] {iss['detail']}")

        if action == "fix":
            print(f"\n{'='*50}")
            print(f"Fixing {len(has_unclosed)} files {'(DRY RUN)' if dry_run else ''}...\n")
            total_fixes = 0
            for rel, issues in sorted(has_unclosed.items()):
                fp = DB / rel
                n = fix_file(fp, issues, dry_run=dry_run)
                total_fixes += n
            print(f"\nTotal fixes: {total_fixes}")

    if action == "scan":
        print("\nRun with --fix to auto-repair unclosed delimiters.")


if __name__ == "__main__":
    main()
