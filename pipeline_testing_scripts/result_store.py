from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


class ResultStore:
    """统一结果保存：按脚本名/分类/运行时间戳分目录，文件名也带时间戳防覆盖。"""

    CATEGORIES = {
        "execution_logs": "执行日志",
        "algorithms": "算法",
        "pure_code": "纯代码",
        "solver_data": "代码求解结果数据",
        "prompt_interactions": "prompt交互",
        "evaluations": "评估记录",
        "plot_data": "绘图数据",
    }

    def __init__(self, script_name: str, base_dir: Path | None = None) -> None:
        now = datetime.now()
        self.run_timestamp = now.strftime("%Y%m%d_%H%M%S")
        self._file_ts_seq = 0
        root = (base_dir or Path(__file__).resolve().parent / "outputs").resolve()
        self.script_name = script_name
        self.run_root = root / script_name / self.run_timestamp
        self.run_root.mkdir(parents=True, exist_ok=True)
        for category in self.CATEGORIES:
            (self.run_root / category).mkdir(parents=True, exist_ok=True)

    def _next_file_stamp(self) -> str:
        self._file_ts_seq += 1
        base = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return f"{base}_{self._file_ts_seq:04d}"

    def category_dir(self, category: str) -> Path:
        if category not in self.CATEGORIES:
            raise ValueError(f"unknown category: {category}")
        return self.run_root / category

    def save_json(self, category: str, stem: str, payload: Dict[str, Any]) -> Path:
        path = self.category_dir(category) / f"{stem}_{self._next_file_stamp()}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_text(self, category: str, stem: str, text: str) -> Path:
        path = self.category_dir(category) / f"{stem}_{self._next_file_stamp()}.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def save_jsonl_line(self, category: str, stem: str, payload: Dict[str, Any]) -> Path:
        path = self.category_dir(category) / f"{stem}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return path

    def save_run_meta(self, extra: Dict[str, Any] | None = None) -> Path:
        payload: Dict[str, Any] = {
            "script": self.script_name,
            "run_timestamp": self.run_timestamp,
            "categories": self.CATEGORIES,
        }
        if extra:
            payload.update(extra)
        return self.save_json("execution_logs", "run_meta", payload)
