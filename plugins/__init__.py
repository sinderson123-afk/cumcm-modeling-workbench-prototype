"""插件化导入框架。新信源只需继承 BaseImporter 实现 parse() 即可。"""
import shutil
from pathlib import Path
from config import INBOX_DIR


class BaseImporter:
    """导入器基类。子类实现 parse() 返回 [(filename, content), ...]"""

    def parse(self, source) -> list:
        """解析信源，返回 [(文件名字符串, 文件内容), ...]"""
        raise NotImplementedError

    def ingest(self, source, target_dir=INBOX_DIR):
        """解析 → 写入 Inbox → 返回新文件路径列表"""
        results = self.parse(source)
        paths = []
        target = Path(target_dir)
        target.mkdir(exist_ok=True)
        for fname, content in results:
            dest = target / fname
            c = 1
            while dest.exists():
                stem = Path(fname).stem
                dest = target / f"{stem}_v{c}{Path(fname).suffix}"
                c += 1
            dest.write_text(content, encoding='utf-8')
            paths.append(dest)
        return paths


# ═══ 内置导入器示例 ═══

class FolderImporter(BaseImporter):
    """从文件夹导入所有支持的文件类型"""
    def parse(self, folder_path):
        results = []
        for f in Path(folder_path).rglob("*"):
            if f.is_file() and f.suffix.lower() in ('.md', '.pdf', '.doc', '.docx'):
                results.append((f.name, f.read_text(encoding='utf-8', errors='ignore')))
        return results
