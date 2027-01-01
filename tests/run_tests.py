"""
核心函数回归测试。运行: py tests/run_tests.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from Grand_Unified_Pipeline import detect_file_type, extract_title, extract_abstract, strip_pledge

passed = 0
failed = 0

def test(name, func, input_args, expected):
    global passed, failed
    result = func(*input_args)
    if result == expected or expected in str(result):
        passed += 1
        print(f"  PASS: {name}")
    else:
        failed += 1
        print(f"  FAIL: {name}: got {result!r}, expected {expected!r}")


# ═══ detect_file_type ═══
test("CUMCM problem", detect_file_type,
     ("CUMCM2020 A 题 炉温曲线\n请先阅读全国大学生数学建模竞赛论文格式规范", "test.pdf"),
     ("problem_statement", "A"))

test("paper with abstract", detect_file_type,
     ("基于聚类的双目标优化定价模型\n摘要\n本文研究了拍照赚钱...", "paper.md"),
     ("paper", None))

test("lecture notes", detect_file_type,
     ("赛题讲评与经验交流会\n参赛和评阅情况\n清华大学 谢金星", "slides.md"),
     ("paper", None))

# ═══ extract_title ═══
test("H1 title", extract_title,
     ("# 基于聚类的双目标优化定价模型\n\n摘要\n...", "test.md"),
     "基于聚类的双目标优化定价模型")

test("no H1, text before abstract", extract_title,
     ("基于聚类的双目标优化定价模型\n\n摘要\n...", "test.md"),
     "基于聚类的双目标优化定价模型")

test("## section NOT title", extract_title,
     ("CT 系统参数标定及成像\n\n作者\n\n### 一、问题的提出\n...", "test.md"),
     "CT 系统参数标定及成像")

test("pledge→title (after strip)", extract_title,
     (strip_pledge("承 诺 书\n我们仔细阅读了竞赛规则...\n\n# 实际标题\n摘要..."), "test.md"),
     "实际标题")

# ═══ strip_pledge ═══
test("strip pledge", strip_pledge,
     ("承 诺 书\n我们仔细阅读了...\n# 标题\n摘要内容",),
     "\n# 标题\n摘要内容")

# ═══ extract_abstract ═══
test("extract abstract", extract_abstract,
     ("# 标题\n\n摘 要\n\n这是摘要内容。\n\n# 关键词",),
     "这是摘要内容。")

print(f"\n{'='*40}")
print(f"Passed: {passed} | Failed: {failed} | Total: {passed+failed}")
if failed > 0:
    sys.exit(1)
