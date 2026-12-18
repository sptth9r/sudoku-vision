"""将 Markdown 报告草稿导入 BIThesis 模板。

可在任意目录执行 ``python import_report.py``。以 ``../../报告`` 下的
Markdown 文件为正文来源，将生成的章节写入 ``chapters/``。
已提供的图片复制到 ``images/``，缺失图片保留带边框的占位图。
"""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent.parent / "报告"
CHAPTERS = ROOT / "chapters"
IMAGES = ROOT / "images"

TABLE_CAPTIONS = {
    2: ["真实场景的技术难点与应对策略", "系统实现范围与任务边界"],
    3: ["核心功能模块职责与数据接口", "核心数据结构与配置契约", "运行产物清单"],
    4: ["预处理算子、参数与适用场景", "单元格四态判定条件", "图像清晰度分级与处理策略"],
    5: ["V3 与 V4 数字识别模型对比", "清晰度分级的融合权重", "逐格融合决策分支"],
    6: ["受限纠错配置与保守边界", "数独求解状态定义"],
    7: ["数独盘面视觉状态与渲染优先级"],
    8: ["实验环境与核心依赖", "多层次评测数据集", "浅蓝背景空白格修复效果",
        "CNN 模型演进消融结果", "不同清晰度下的逐格融合结果", "独立样本的全流程评测"],
}


def escape_caption(text):
    text = text.replace("`", "")
    for source, target in (("\\", r"\textbackslash{}"), ("&", r"\&"),
                           ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(source, target)
    return text


def figure_block(number, title):
    chapter = int(number.split("-")[0])
    asset = SOURCE / (number + ".jpeg")
    caption = escape_caption(title)
    if asset.exists():
        shutil.copy2(str(asset), str(IMAGES / asset.name))
        width = "0.74\\linewidth" if chapter == 6 else "\\linewidth"
        return ("\\begin{figure}[htbp]\n\\centering\n"
                "\\includegraphics[width=" + width + ",height=0.78\\textheight,keepaspectratio]"
                "{images/" + asset.name + "}\n"
                "\\refstepcounter{figure}\\label{fig:" + number + "}\n"
                "% 原图已包含编号与图注：" + caption + "\n"
                "\\end{figure}")
    return ("\\begin{figure}[htbp]\n\\centering\n"
            "\\fbox{\\parbox[c][3.5cm][c]{0.86\\linewidth}{\\centering 图片待补绘}}\n"
            "\\caption{" + caption + "}\\label{fig:" + number + "}\n"
            "\\end{figure}")


def normalize(text):
    # 草稿对 Markdown 标点进行了转义，并将 LaTeX 数学命令的反斜杠重复写入。
    text = text.replace("\\\\", "\\")
    for char in ("_", "*", "[", "]", "~", "-", "."):
        text = text.replace("\\" + char, char)
    return text


def convert_source(chapter, path):
    lines = normalize(path.read_text(encoding="utf-8")).splitlines()
    result = []
    i = 0
    table_index = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("*图 2-2 "):
            i += 1
            continue
        if line.strip() == "```mermaid":
            while i < len(lines) and lines[i].strip() != "```":
                i += 1
            i += 1
            if i < len(lines) and lines[i].startswith("*图 2-2 "):
                i += 1
            result.append(figure_block("2-2", "数独图像识别、约束纠错与求解的问题建模与闭环流程框图"))
            continue

        if line.startswith(">") and ("待插入图片：图" in line or "抽象图示描述：图" in line):
            match = re.search(r"图\s*(\d+-\d+)\s+(.+?)\]", line)
            if match:
                result.append(figure_block(match.group(1), match.group(2)))
                i += 1
                while i < len(lines) and lines[i].startswith(">"):
                    i += 1
                continue

        if line.startswith("|"):
            while i < len(lines) and lines[i].startswith("|"):
                row = lines[i]
                if re.fullmatch(r"\|[\s:|\-]+\|", row):
                    columns = row.count("|") - 1
                    widths = {
                        2: [25, 65], 3: [18, 30, 42],
                        4: [14, 23, 23, 30],
                        5: [12, 18, 18, 18, 24],
                        6: [10, 14, 14, 14, 14, 24],
                    }.get(columns, [max(8, 90 // columns)] * columns)
                    row = "|" + "|".join(":" + "-" * width for width in widths) + "|"
                result.append(row)
                i += 1
            captions = TABLE_CAPTIONS[chapter]
            if table_index >= len(captions):
                raise ValueError("Missing table caption for " + path.name)
            result.append(": " + captions[table_index])
            table_index += 1
            continue

        heading = re.match(r"^(#{2,4})\s+\d+(?:\.\d+)*\.?\s+(.+)$", line)
        if heading:
            result.append("#" * (len(heading.group(1)) - 1) + " " + heading.group(2))
        elif line.strip() != "---":
            result.append(line)
        i += 1

    if table_index != len(TABLE_CAPTIONS[chapter]):
        raise ValueError("Table count differs from caption list: " + path.name)

    with tempfile.TemporaryDirectory() as temp:
        md_path = Path(temp) / "chapter.md"
        md_path.write_text("\n".join(result) + "\n", encoding="utf-8")
        proc = subprocess.run([
            "pandoc", "--from=markdown+tex_math_dollars+pipe_tables+raw_tex",
            "--to=latex", "--top-level-division=section", "--wrap=none",
            str(md_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            encoding="utf-8", check=True)
    # 原始公式有时使用 \text{min_dim} 等标识符；
    # 在 \text 中，下划线仍属于需要转义的 TeX 特殊字符。
    latex = re.sub(
        r"\\text\{([^{}]*)\}",
        lambda match: "\\text{" + re.sub(r"(?<!\\)_", r"\\_", match.group(1)) + "}",
        proc.stdout,
    )
    # Pandoc 默认把紧凑的管道表格转换为不可自动换行的 l 列。
    # 为各列指定固定宽度，让较长的中文表头和标识符能够换行。
    def table_columns(match):
        count = len(match.group(1))
        width = {2: 0.40, 3: 0.26, 4: 0.20, 5: 0.16, 6: 0.13}.get(count, 0.80 / count)
        return "\\begin{longtable}[]{@{}" + ("p{{{:.3f}\\linewidth}}".format(width) * count) + "@{}}"

    latex = re.sub(r"\\begin\{longtable\}\[\]\{@\{\}([lcr]+)@\{\}\}", table_columns, latex)
    latex = re.sub(r"\\begin\{minipage\}\[[bt]\]\{[^}]+\}\\raggedright\\strut\s*", "", latex)
    latex = re.sub(r"\s*\\strut\s*\\end\{minipage\}", "", latex)
    # 第 5 章一处深层嵌套列表被 Pandoc 误判为代码块，
    # 在这里恢复陈列公式和后续文字。
    if chapter == 5:
        latex = re.sub(
            r"\\begin\{verbatim\}\s*\$\$\s*q_\{\\text\{raw\}\}\(k\).*?\\end\{verbatim\}",
            r"\\[q_{\\text{raw}}(k) = w_T \\cdot q_T(k) + w_C \\cdot q_C(k)\\]"
            "\n\n若两支的 Top-1 预测数字一致，则对该数字叠加"
            r"\\textbf{\\texttt{+0.08} 一致性奖励}，最后对候选得分重新归一化并输出 Top-3。",
            latex,
            flags=re.S,
        )
        latex = latex.replace("。 * \\textbf{逐格加权融合", "。\n\n\\noindent\\textbf{逐格加权融合")
        latex = latex.replace("Top-3 候选分布： 1. \\textbf{分支分布归一化}", "Top-3 候选分布：\n\n\\noindent 1. \\textbf{分支分布归一化}")
        latex = latex.replace("\\(q_C(k)\\)。 2. \\textbf{清晰度加权与一致性奖励}", "\\(q_C(k)\\)。\n\n\\noindent 2. \\textbf{清晰度加权与一致性奖励}")

    def break_code(match):
        code = match.group(1)
        code = code.replace("∈", r"\(\in\)")
        code = code.replace(r"\_", r"\_\allowbreak{}")
        code = code.replace("/", r"/\allowbreak{}")
        code = code.replace(".", r".\allowbreak{}")
        return r"\texttt{" + code + "}"

    latex = re.sub(r"\\texttt\{([^{}]*)\}", break_code, latex)
    latex = latex.replace("∈", r"\ensuremath{\in}")
    return latex


def main():
    CHAPTERS.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    for chapter in range(2, 9):
        matches = sorted(SOURCE.glob("{:02d}-*.md".format(chapter)))
        if len(matches) != 1:
            raise ValueError("Expected one Markdown file for chapter {}".format(chapter))
        output = CHAPTERS / ("{:02d}_".format(chapter) + matches[0].stem[3:] + ".tex")
        output.write_text(convert_source(chapter, matches[0]), encoding="utf-8")
        print(output.name)


if __name__ == "__main__":
    main()
