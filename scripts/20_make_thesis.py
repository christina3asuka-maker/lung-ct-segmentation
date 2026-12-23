#!/usr/bin/env python
"""20_make_thesis.py —— 生成《基于深度学习的肺部CT肺实质区域分割》论文（docx）。

读取 docs/thesis_content.md（含 @@FIG / @@TAB / @@EQ / @@CODE 指令），
按课程格式要求排版：黑体标题、宋体正文 22 磅行距、图题在图上方、表题在表上方、
五号宋体表格、OMML 公式、参考文献悬挂缩进、附录等。
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

# --------------------------------------------------------------------------- #
# 字体 / 样式
# --------------------------------------------------------------------------- #
def _set_run(run, size=12.0, east="宋体", ascii_f="Times New Roman", bold=False):
    run.font.name = ascii_f
    run.font.size = Pt(size)
    run.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), ascii_f)
    rFonts.set(qn("w:hAnsi"), ascii_f)
    rFonts.set(qn("w:eastAsia"), east)


def _style_font(style, size, east="宋体", ascii_f="Times New Roman", bold=False):
    style.font.name = ascii_f
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), ascii_f)
    rFonts.set(qn("w:hAnsi"), ascii_f)
    rFonts.set(qn("w:eastAsia"), east)


def _set_lines(pf, before_lines=None, after_lines=None):
    """用 w:beforeLines / w:afterLines 精确设置“段前/段后 N 行”。"""
    ppr = pf.element if hasattr(pf, "element") else pf._element
    spacing = ppr.find(qn("w:spacing"))
    if spacing is None:
        spacing = OxmlElement("w:spacing")
        ppr.append(spacing)
    if before_lines is not None:
        spacing.set(qn("w:beforeLines"), str(int(before_lines * 100)))
    if after_lines is not None:
        spacing.set(qn("w:afterLines"), str(int(after_lines * 100)))


def setup_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.5)
    sec.top_margin = sec.bottom_margin = Cm(2.54)

    st = doc.styles
    n = st["Normal"]
    _style_font(n, 12, "宋体")
    pf = n.paragraph_format
    pf.line_spacing = Pt(22)
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)

    # 一级标题：黑体小2，居中，段前1.5行 段后0.5行
    h1 = st["Heading 1"]
    _style_font(h1, 18, "黑体")
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.space_before = Pt(24)
    h1.paragraph_format.space_after = Pt(9)
    _set_lines(h1.paragraph_format, 1.5, 0.5)
    h1.paragraph_format.keep_with_next = True

    # 二级标题：4号黑体，顶格，段前5磅 段后2.5磅
    h2 = st["Heading 2"]
    _style_font(h2, 14, "黑体")
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.space_before = Pt(5)
    h2.paragraph_format.space_after = Pt(2.5)
    h2.paragraph_format.keep_with_next = True

    # 三级标题：小4号黑体，顶格，段前5磅 段后2.5磅
    h3 = st["Heading 3"]
    _style_font(h3, 12, "黑体")
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.space_before = Pt(5)
    h3.paragraph_format.space_after = Pt(2.5)
    h3.paragraph_format.keep_with_next = True

    return doc


def add_page_number_footer(doc: Document) -> None:
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    _set_run(run, 10.5)
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin); run._r.append(instr); run._r.append(fld_end)


# --------------------------------------------------------------------------- #
# 段落构造
# --------------------------------------------------------------------------- #
def add_body(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(24)   # 首行缩进 2 字符
    pf.line_spacing = Pt(22)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    _set_run(r, 12)
    return p


def add_h1(doc, text):
    # 新起一页 + 空一行
    bp = doc.add_paragraph()
    bp.add_run().add_break(WD_BREAK.PAGE)
    blank = doc.add_paragraph()
    blank.paragraph_format.line_spacing = Pt(22)
    r0 = blank.add_run("")
    _set_run(r0, 12)
    h = doc.add_paragraph(text, style="Heading 1")
    return h


def add_h2(doc, text):
    return doc.add_paragraph(text, style="Heading 2")


def add_h3(doc, text):
    return doc.add_paragraph(text, style="Heading 3")


def add_caption(doc, text, keep=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)

    pf.line_spacing = Pt(20)
    pf.space_before = Pt(6)
    pf.space_after = Pt(3)
    if keep:
        pf.keep_with_next = True
    r = p.add_run(text)
    _set_run(r, 10.5, "宋体", bold=True)
    return p


def add_figure(doc, rel_path, width_cm, caption):
    add_caption(doc, caption, keep=True)   # 图题在图的上部
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.0   # 图片段落不能用固定 22 磅行距，否则会被裁成一条
    run = p.add_run()
    run.add_picture(str(ROOT / rel_path), width=Cm(width_cm))
    return p


def add_table(doc, spec):
    add_caption(doc, spec["caption"], keep=True)
    header = spec["header"]
    rows = spec["rows"]
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, htxt in enumerate(header):
        cell = t.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = Pt(16)
        r = p.add_run(htxt)
        _set_run(r, 10.5, "宋体", bold=True)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 or len(header) < 4 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = Pt(16)
            r = p.add_run(str(val))
            _set_run(r, 10.5, "宋体")
    # 防止某一行被拆到两页
    for row in t.rows:
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
    # 表头行在跨页时重复
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    trPr.append(th)

    # 表后留一点空隙
    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(4)
    after.paragraph_format.line_spacing = Pt(8)
    return t


def add_code(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.6)
    pf.first_line_indent = Pt(0)
    pf.line_spacing = Pt(16)
    r = p.add_run(text)
    _set_run(r, 9.5, "Consolas", "Consolas")
    return p


# --------------------------------------------------------------------------- #
# OMML 数学公式
# --------------------------------------------------------------------------- #
def mr(t):
    return '<m:r><m:t xml:space="preserve">' + html.escape(t) + "</m:t></m:r>"


def msub(b, s):
    return f"<m:sSub><m:e>{b}</m:e><m:sub>{s}</m:sub></m:sSub>"


def msup(b, s):
    return f"<m:sSup><m:e>{b}</m:e><m:sup>{s}</m:sup></m:sSup>"


def mfrac(n, d):
    return f"<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>"


def msum(sub, sup, body):
    if sup == "":
        # 没有上界的求和（如 Σ_i）：必须显式隐藏 sup，否则 Word/LO 会显示占位符
        return ("<m:nary><m:naryPr><m:chr m:val=\"∑\"/><m:limLoc m:val=\"undOvr\"/>"
                "<m:supHide m:val=\"1\"/></m:naryPr>"
                f"<m:sub>{sub}</m:sub><m:sup/><m:e>{body}</m:e></m:nary>")
    return ("<m:nary><m:naryPr><m:chr m:val=\"∑\"/><m:limLoc m:val=\"undOvr\"/></m:naryPr>"
            f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{body}</m:e></m:nary>")


def mdel(inner, beg="(", end=")"):
    return (f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr>'
            f"<m:e>{inner}</m:e></m:d>")


def mrad(e):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{e}</m:e></m:rad>'


def macc(e, ch="\u0302"):
    return f'<m:acc><m:accPr><m:chr m:val="{ch}"/></m:accPr><m:e>{e}</m:e></m:acc>'


def build_equations():
    e = {}
    e["HU"] = ("2-1", mr("HU") + mr(" = ") + mr("p") + mr(" × ") + mr("s") + mr(" + ") + mr("b"))
    e["RESIZE"] = ("2-2",
        mr("N′ = round") + mdel(mfrac(msub(mr("N"), mr("0")) + mr(" · ") + msub(mr("s"), mr("0")), mr("s"))))
    e["NORM"] = ("2-3",
        msub(mr("I"), mr("norm")) + mr(" = ") +
        mfrac(mr("clip(") + msub(mr("I"), mr("HU")) + mr(", ") + msub(mr("H"), mr("min")) + mr(", ") +
              msub(mr("H"), mr("max")) + mr(") − ") + msub(mr("H"), mr("min")),
              msub(mr("H"), mr("max")) + mr(" − ") + msub(mr("H"), mr("min"))))
    e["CONV"] = ("3-1",
        msub(mr("y"), mr("i,j")) + mr(" = ") +
        msum(mr("m=0"), mr("k−1"), msum(mr("n=0"), mr("k−1"),
             msub(mr("w"), mr("m,n")) + msub(mr("x"), mr("i+m,j+n")))) + mr(" + b"))
    e["BN"] = ("3-2",
        macc(mr("x")) + mr(" = ") + mfrac(mr("x − μ"), mrad(msup(mr("σ"), mr("2")) + mr(" + ε"))) +
        mr(" ,    ") + mr("y = γ") + macc(mr("x")) + mr(" + β"))
    e["SKIP"] = ("3-3",
        msub(mr("F"), mr("l")) + mr(" = ") + msub(mr("D"), mr("l")) + mdel(
            mdel(mr("U(") + msub(mr("F"), mr("l+1")) + mr(")"), "[", "]") + mr(", ") + msub(mr("C"), mr("l"))))
    e["SOFTMAX"] = ("3-4",
        msub(mr("p"), mr("c")) + mr(" = ") +
        mfrac(mr("exp(") + msub(mr("z"), mr("c")) + mr(")"), msum(mr("k=1"), mr("C"), mr("exp(") + msub(mr("z"), mr("k")) + mr(")"))))
    e["BNDHEAD"] = ("3-5",
        msub(mr("z"), mr("b")) + mr(" = ") + msub(mr("f"), mr("bnd")) + mr("(F)"))
    e["BNDTARGET"] = ("3-6",
        mr("B = D(y) − E(y)"))
    e["ISC"] = ("3-7",
        msub(mr("L"), mr("ISC")) + mr(" = ") + mfrac(mr("1"), mr("V − 1")) +
        msum(mr("v=1"), mr("V−1"), mdel(mr("1 − ") + msub(mr("Dice"), mr("soft")) + mdel(msub(mr("p"), mr("v")) + mr(", ") + msub(mr("p"), mr("v+1"))))))
    e["CE"] = ("3-8",
        msub(mr("L"), mr("CE")) + mr(" = −") + mfrac(mr("1"), mr("N")) +
        msum(mr("i=1"), mr("N"), msum(mr("c=1"), mr("C"), msub(mr("y"), mr("i,c")) + mr(" log ") + msub(mr("p"), mr("i,c")))))
    e["DICE"] = ("3-9",
        msub(mr("L"), mr("Dice")) + mr(" = 1 − ") + mfrac(mr("1"), mr("C")) +
        msum(mr("c=1"), mr("C"), mfrac(mr("2|") + msub(mr("p"), mr("c")) + mr(" ∩ ") + msub(mr("y"), mr("c")) + mr("| + ε"),
                                                     mr("|") + msub(mr("p"), mr("c")) + mr("| + |") + msub(mr("y"), mr("c")) + mr("| + ε"))))
    e["TOTAL"] = ("3-10", mr("L = ") + msub(mr("L"), mr("CE")) + mr(" + ") + msub(mr("L"), mr("Dice")))
    e["DICE2"] = ("4-1",
        mr("Dice = ") + mfrac(mr("2|P ∩ G|"), mr("|P| + |G|")))
    e["IOU"] = ("4-2", mr("IoU = ") + mfrac(mr("|P ∩ G|"), mr("|P ∪ G|")))
    e["HD95"] = ("4-3",
        mr("HD95 = ") + msub(mr("P"), mr("95")) + mdel(
            msub(mr("D"), mr("P→G")) + mr(" ∪ ") + msub(mr("D"), mr("G→P")) + mr(",   ") +
            msub(mr("D"), mr("P→G")) + mr(" = { d(p, ∂G) | p ∈ ∂P }")))
    e["ASSD"] = ("4-4",
        mr("ASSD = ") + mfrac(mr("1"), mr("|∂P| + |∂G|")) +
        mdel(msum(mr("p∈∂P"), mr(" "), mr("d(p, ∂G)")) + mr(" + ") + msum(mr("g∈∂G"), mr(" "), mr("d(g, ∂P)"))))
    e["BF1"] = ("4-5",
        mr("F1 = ") + mfrac(mr("2PR"), mr("P + R")) + mr(",   P = ") +
        mfrac(mr("|{ p ∈ ∂P : d(p, ∂G) ≤ τ }|"), mr("|∂P|")))
    e["RVD"] = ("4-6", mr("RVD = ") + mfrac(msub(mr("V"), mr("P")) + mr(" − ") + msub(mr("V"), mr("G")), msub(mr("V"), mr("G"))) + mr(" × 100%"))
    e["ACC"] = ("4-7", mr("Acc = ") + mfrac(mr("1"), mr("N")) + msum(mr("i=1"), mr("N"), mr("1[ ") + msub(macc(mr("y")), mr("i")) + mr(" = ") + msub(mr("y"), mr("i")) + mr(" ]")))
    return e


def add_equation(doc, number, inner):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.line_spacing = 1.0   # 公式必须用单倍行距，固定 22 磅会裁掉较高的公式
    pf.space_before = Pt(3)
    pf.space_after = Pt(3)
    pf.tab_stops.add_tab_stop(Cm(7.8), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(15.8), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    xml = f'<m:oMath xmlns:m="{M_NS}" xmlns:w="{W_NS}">{inner}</m:oMath>'
    p._p.append(parse_xml(xml))
    r = p.add_run("\t（" + number + "）")
    _set_run(r, 12)
    return p


# --------------------------------------------------------------------------- #
# 表格数据
# --------------------------------------------------------------------------- #
TABLES = {
    "T1_1": {
        "caption": "表1-1 与上学期《机器学习课程设计》的对比",
        "header": ["维度", "机器学习课程设计（人脸表情识别）", "本设计（肺实质分割）"],
        "rows": [
            ["任务类型", "图像级分类：每张图一个表情类别（7 类）", "像素级分割：每个体素一个类别（背景/右肺/左肺）"],
            ["数据", "2D 人脸图像：FER2013 / CK+ / RAF-DB", "3D 胸部 CT：LIDC-IDRI 198 例，64,725 张 1 mm 切片"],
            ["标签", "公开数据集现成标签，质量较高", "lungmask 自动生成弱标签，需质控"],
            ["模型", "YOLOv8 人脸检测 + ResNet18 表情分类", "U-Net / 2.5D U-Net / 边界感知 BANet"],
            ["评价", "Accuracy、F1、混淆矩阵", "Dice、IoU、HD95、ASSD、边界 F1、RVD"],
            ["训练工程", "单卡小模型，输入 224/48", "512×512、AMP、6 GB 显存约束、逐病例采样"],
        ],
    },
    "T2_1": {
        "caption": "表2-1 198 例 LIDC-IDRI 数据的原始层厚分布",
        "header": ["原始层厚 / mm", "0.5", "1.0", "1.25", "1.5", "2.0", "2.5", "3.0", "合计"],
        "rows": [
            ["病例数", "2", "6", "58", "1", "6", "108", "17", "198"],
            ["占比 / %", "1.0", "3.0", "29.3", "0.5", "3.0", "54.5", "8.6", "100"],
        ],
    },
    "T2_2": {
        "caption": "表2-2 数据规模与划分",
        "header": ["项目", "结果"],
        "rows": [
            ["原始下载", "200 个 CT 序列，198 例患者，17.45 GB"],
            ["预处理后", "64,725 张 1 mm 切片（平均 327 张/例）"],
            ["质控剔除", "3 例层间距不均匀（LIDC-IDRI-0085、0123、0146）"],
            ["有效病例", "195 例"],
            ["数据划分", "训练 136 / 验证 29 / 测试 30（按病例，seed=42）"],
            ["双肺体积", "4634 ± 1261 mL（198 例）"],
            ["自动告警", "10 例（左右不对称度 > 0.25）"],
        ],
    },
    "T3_1": {
        "caption": "表3-1 网络与训练超参数设置",
        "header": ["项目", "设置"],
        "rows": [
            ["输入", "512×512×C，C=1（2D）或 3（2.5D）"],
            ["网络", "U-Net：base=32，depth=4，7.85 M 参数；BANet 仅增 9.3 K 参数"],
            ["优化器", "AdamW，lr=1e-3，weight decay=1e-4"],
            ["学习率调度", "2 epoch warmup + 余弦退火（eta_min=5e-5）"],
            ["batch / epoch", "batch 8（BANet+2.5D 为 6）；15 epoch；早停 patience=15"],
            ["损失函数", "二分类 Dice+BCE；三分类 CE+Soft Dice；BANet 加 λ=0.5 边界项"],
            ["数据增强", "水平翻转（3 类交换标签）、旋转 ±15°、缩放 0.9–1.1、平移 ±5%、Gamma、噪声、Cutout"],
            ["采样", "每例每 epoch 采样 8 张含前景切片"],
        ],
    },
    "T4_1": {
        "caption": "表4-1 二分类任务在 test（30 例）上的结果（无后处理）",
        "header": ["方法", "Dice", "IoU", "HD95/mm", "ASSD/mm", "边界 F1", "RVD/%"],
        "rows": [
            ["阈值法（E0）", "0.9647", "0.9319", "41.236", "7.163", "0.7560", "−0.005"],
            ["U-Net 2D（E1）", "0.9846", "0.9696", "1.262", "0.723", "0.9769", "−0.565"],
            ["U-Net 2.5D（E2）", "0.9852", "0.9709", "1.193", "0.702", "0.9806", "−0.368"],
            ["BANet 2D（E4）", "0.9856", "0.9717", "1.166", "0.632", "0.9828", "−0.143"],
            ["BANet+2.5D（E6）", "0.9854", "0.9712", "1.190", "0.686", "0.9825", "−0.081"],
        ],
    },
    "T4_2": {
        "caption": "表4-2 二分类模型加后处理以及 TTA 的结果（test，30 例）",
        "header": ["方法", "Dice", "IoU", "HD95/mm", "ASSD/mm", "边界 F1", "RVD/%"],
        "rows": [
            ["U-Net 2D + 后处理", "0.9848", "0.9700", "1.249", "0.631", "0.9796", "−0.584"],
            ["U-Net 2.5D + 后处理", "0.9855", "0.9714", "1.138", "0.562", "0.9846", "−0.411"],
            ["BANet 2D + 后处理", "0.9858", "0.9720", "1.138", "0.545", "0.9853", "−0.166"],
            ["BANet 2D + TTA(flip)", "0.9857", "0.9718", "1.180", "0.637", "0.9830", "−0.130"],
        ],
    },
    "T4_3": {
        "caption": "表4-3 配对 Wilcoxon 符号秩检验（n=30，Δ=后者−前者）",
        "header": ["对比", "ΔDice", "p", "ΔHD95/mm", "p", "ΔASSD/mm", "p"],
        "rows": [
            ["2D → 2.5D", "+0.0006", "<0.001", "−0.069", "0.025", "−0.021", "0.349"],
            ["2D → BANet", "+0.0010", "<0.001", "−0.097", "0.008", "−0.091", "<0.001"],
            ["2.5D → BANet", "+0.0004", "<0.001", "−0.028", "0.157", "−0.070", "<0.001"],
            ["BANet → BANet+2.5D", "−0.0002", "0.077", "+0.024", "0.180", "+0.054", "0.626"],
        ],
    },
    "T4_4": {
        "caption": "表4-4 三个随机种子的稳定性结果（test，30 例，mean±std）",
        "header": ["配置", "Dice", "HD95/mm", "ASSD/mm", "边界 F1"],
        "rows": [
            ["U-Net 2D", "0.9851±0.0005", "1.246±0.036", "0.784±0.053", "0.9780±0.0012"],
            ["U-Net 2.5D", "0.9852±0.0002", "1.209±0.017", "0.712±0.035", "0.9804±0.0008"],
            ["BANet 2D", "0.9855±0.0002", "1.200±0.038", "0.692±0.057", "0.9816±0.0016"],
        ],
    },
    "T4_5": {
        "caption": "表4-5 三分类（背景/右肺/左肺）U-Net 在 test 上的结果（30 例）",
        "header": ["类别", "Dice", "IoU", "HD95/mm", "ASSD/mm", "边界 F1", "RVD/%"],
        "rows": [
            ["右肺（类 1）", "0.9796", "0.9600", "1.565", "0.828", "0.9805", "+0.295"],
            ["左肺（类 2）", "0.9786", "0.9581", "1.524", "0.840", "0.9825", "+0.041"],
            ["前景平均", "0.9791", "—", "—", "—", "—", "—"],
        ],
    },
    "T4_6": {
        "caption": "表4-6 三分类模型加后处理前后的对比（test，30 例）",
        "header": ["指标", "无后处理", "＋后处理"],
        "rows": [
            ["前景平均 Dice", "0.9791", "0.9793"],
            ["右肺 / 左肺 Dice", "0.9796 / 0.9786", "0.9797 / 0.9789"],
            ["HD95 右 / 左 (mm)", "1.565 / 1.524", "1.533 / 1.515"],
            ["ASSD 右 / 左 (mm)", "0.828 / 0.840", "0.730 / 0.691"],
            ["边界 F1 右 / 左", "0.9805 / 0.9825", "0.9829 / 0.9862"],
        ],
    },
}


# --------------------------------------------------------------------------- #
# 文档骨架：封面、摘要、Abstract、目录
# --------------------------------------------------------------------------- #
def build_front_matter(doc):
    # ---------------- 封面 ----------------
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("西南科技大学  信息与控制工程学院"); _set_run(r, 18, "宋体"); r.bold = True
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("《人工智能专业综合设计》报告"); _set_run(r, 22, "宋体"); r.bold = True
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_lines(p.paragraph_format, None, 0.5)
    r = p.add_run("基于深度学习的肺部 CT\n肺实质区域分割"); _set_run(r, 24, "黑体")
    for _ in range(6):
        doc.add_paragraph()
    for label in ("专业班级", "学生姓名", "学生学号", "指导教师"):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"{label}：＿＿＿＿＿＿＿＿＿＿"); _set_run(r, 14, "宋体")
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("2026 年 12 月"); _set_run(r, 14, "宋体")

    # ---------------- 摘要 ----------------
    doc.add_page_break()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("摘　要"); _set_run(r, 18, "黑体"); _set_lines(p.paragraph_format, 0, 0.5)
    abstracts = [
        "肺实质区域的精确分割是肺部计算机辅助诊断、肺功能评估与放疗计划的前提。本文围绕“基于深度学习的肺部 CT 肺实质区域分割”课程设计任务，构建了一套从 CT 影像读取、预处理、深度学习分割、后处理优化到结果评估的完整系统。",
        "数据方面，使用公开的 LIDC-IDRI 数据集，从 NCI Imaging Data Commons 获取 198 例胸部 CT（17.45 GB），经 DICOM 解析、HU 换算、1 mm 各向同性重采样和肺窗归一化，并用 lungmask 自动生成三分类参考掩膜（背景/右肺/左肺），按病例划分为 136/29/30 例。模型方面，以 U-Net 为主干，比较了 2D、2.5D 输入以及边界感知双头网络 BANet，并在测试集上用 Dice、HD95、ASSD、边界 F1 等指标定量评估。",
        "三分类模型在 30 例测试集上取得前景平均 Dice 0.9791、像素准确率 0.9957，左右肺 Dice 分别为 0.9796 和 0.9786；二分类 BANet 配合三维后处理取得 Dice 0.9858、HD95 1.138 mm。此外，本文还实现了基于 Gradio 的可视化演示与单病例推理脚本，满足任务要求。",
    ]
    for t in abstracts:
        add_body(doc, t)
    p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Pt(24)
    r = p.add_run("关键词："); _set_run(r, 12, "黑体"); r.bold = True
    r = p.add_run("肺实质分割；CT；深度学习；U-Net；边界感知"); _set_run(r, 12, "宋体")

    # ---------------- Abstract ----------------
    doc.add_page_break()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Abstract"); _set_run(r, 18, "Times New Roman", "Times New Roman"); r.bold = True
    _set_lines(p.paragraph_format, 0, 0.5)
    en = [
        "Accurate segmentation of the lung parenchyma in chest CT is a prerequisite for computer-aided diagnosis, lung function assessment and radiotherapy planning. This project builds a complete lung parenchyma segmentation system, covering CT reading, preprocessing, deep-learning segmentation, post-processing and evaluation.",
        "We use 198 chest CT scans (17.45 GB) from the public LIDC-IDRI dataset via the NCI Imaging Data Commons. After DICOM parsing, HU conversion, 1 mm isotropic resampling and lung-window normalisation, three-class reference masks (background / right lung / left lung) were generated with lungmask. The patients were split into training, validation and test sets of 136 / 29 / 30 cases. A U-Net backbone was trained with 2D and 2.5D inputs, and a boundary-aware dual-head network (BANet) was proposed. Dice, HD95, ASSD and boundary F1 were used for quantitative evaluation.",
        "The three-class model achieves a mean foreground Dice of 0.9791 and a pixel accuracy of 0.9957 on 30 test cases, with right- and left-lung Dice of 0.9796 and 0.9786. The binary BANet with 3D post-processing achieves a Dice of 0.9858 and an HD95 of 1.138 mm. A Gradio demonstration and a single-case inference script were also implemented.",
    ]
    for t in en:
        p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Pt(24)
        p.paragraph_format.line_spacing = Pt(22)
        r = p.add_run(t); _set_run(r, 12, "Times New Roman", "Times New Roman")
    p = doc.add_paragraph()
    r = p.add_run("Keywords: "); _set_run(r, 12, "Times New Roman", "Times New Roman"); r.bold = True
    r = p.add_run("lung segmentation; CT; deep learning; U-Net; boundary awareness"); _set_run(r, 12, "Times New Roman", "Times New Roman")

    # ---------------- 目录（TOC 域） ----------------
    doc.add_page_break()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("目　录"); _set_run(r, 18, "黑体"); _set_lines(p.paragraph_format, 0, 0.5)
    p = doc.add_paragraph()
    r = p.add_run()
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin"); fld_begin.set(qn("w:dirty"), "true")
    r._r.append(fld_begin)
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = ' TOC \\o "1-3" \\h \\z \\u '
    r._r.append(it)
    sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
    r._r.append(sep)
    r2 = p.add_run("（请在 Word 中全选后按 F9，或右键“更新域”生成目录）")
    _set_run(r2, 10.5)
    r3 = p.add_run()
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    r3._r.append(end)

    # 设置打开时更新域
    settings = doc.settings.element
    uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true")
    settings.append(uf)


# --------------------------------------------------------------------------- #
def build_document():
    doc = setup_document()
    add_page_number_footer(doc)
    build_front_matter(doc)

    content = (ROOT / "docs" / "thesis_content.md").read_text(encoding="utf-8")
    eqs = build_equations()
    lines = content.splitlines()
    in_refs = False
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("### "):
            add_h3(doc, line[4:].strip())
        elif line.startswith("## "):
            add_h2(doc, line[3:].strip())
        elif line.startswith("# "):
            title = line[2:].strip()
            add_h1(doc, title)
            in_refs = (title == "参考文献")
        elif line.startswith("@@FIG "):
            body = line[6:].strip()
            path, width, caption = body.split("|", 2)
            add_figure(doc, path.strip(), float(width), caption.strip())
        elif line.startswith("@@TAB "):
            tid = line.split()[1].strip()
            add_table(doc, TABLES[tid])
        elif line.startswith("@@EQ "):
            key = line.split()[1].strip()
            num, inner = eqs[key]
            add_equation(doc, num, inner)
        elif line.startswith("@@CODE "):
            add_code(doc, line[7:].strip())
        else:
            if in_refs:
                p = doc.add_paragraph()
                pf = p.paragraph_format
                pf.left_indent = Cm(0.74)
                pf.first_line_indent = Cm(-0.74)
                pf.line_spacing = Pt(22)
                pf.space_after = Pt(0)
                r = p.add_run(line)
                _set_run(r, 10.5, "宋体")
            else:
                add_body(doc, line)

    out = ROOT / "docs" / "基于深度学习的肺部CT肺实质区域分割.docx"
    doc.save(str(out))
    print("saved", out)
    return out


if __name__ == "__main__":
    build_document()
