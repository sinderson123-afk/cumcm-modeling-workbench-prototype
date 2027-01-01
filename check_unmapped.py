"""Unmapped 论文定期巡检。报告增量，提示人工 review。"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

GRAPH = Path(__file__).resolve().parent / 'Yearly_Mapped_Graph.json'

def check_unmapped():
    g = json.loads(GRAPH.read_text('utf-8'))
    total = 0
    unm = 0
    for y in sorted(g.keys()):
        for l, data in g[y].items():
            if not isinstance(data, dict): continue
            n = len(data.get('papers', []))
            total += n
            if 'Unmapped' in l or 'Recovered' in l:
                unm += n
                if n > 0:
                    print(f"  [{y}/{l}] {n} papers")
    print(f"\nTotal: {total} | Unmapped: {unm} ({unm*100//total if total else 0}%)")
    if unm > 0:
        print("\n⚡ 建议运行: py deep_fact_checker.py 进行深度归类")
    return unm

if __name__ == '__main__':
    check_unmapped()
