"""Generate the synthetic sample documents used in weeks 6-8.

Fictional company "示例科技" (Demo Tech). Everything is made up; no real company or personal data.
The set is deliberately messy: PDF headers/footers and a table, a scanned (image-only) PDF,
HTML page chrome, a Word table, an Excel sheet, and two policy conflicts between documents
(hotel allowance 500 vs 600; remote work 1 vs 2 days per week) for the week 8 failure analysis.

Run: python src/week06_chunking/data/build_sample_docs.py
"""

from pathlib import Path

import docx
import openpyxl
import pymupdf

OUT = Path(__file__).parent / "docs"
FONT = "china-s"  # built-in CJK font in PyMuPDF
CHARS_PER_LINE = 40
LINE_HEIGHT = 18

HANDBOOK_PAGES = [
    [
        ("h1", "第一章 考勤与工作时间"),
        (
            "p",
            "公司实行标准工时制, 工作时间为周一至周五 9:00 至 18:00, 中午 12:00 至 13:00 为午休时间。",
        ),
        (
            "p",
            "员工每日需要在 OA 系统中完成上下班打卡。迟到 30 分钟以内且每月不超过 3 次的, 不影响当月绩效; 超过 3 次的, 由部门负责人进行谈话提醒。",
        ),
        (
            "p",
            "因公外出无法打卡的, 应当在当天通过 OA 系统提交外出说明, 经直属上级审批后视为正常出勤。",
        ),
        ("h1", "第二章 假期"),
        (
            "p",
            "员工享有带薪年假。年假天数根据累计工作年限确定, 具体标准见下表。年假申请需要至少提前三个工作日在 OA 系统中提交, 由直属上级审批。",
        ),
    ],
    [
        (
            "table",
            [
                ["累计工作年限", "年假天数"],
                ["满 1 年不满 10 年", "5 天"],
                ["满 10 年不满 20 年", "10 天"],
                ["满 20 年及以上", "15 天"],
            ],
        ),
        (
            "p",
            "当年未休完的年假, 可以顺延至次年 3 月 31 日前使用, 逾期作废, 不折算为工资。",
        ),
        (
            "p",
            "病假需要提供二级及以上医院出具的病假证明。连续病假 3 天以内由直属上级审批, 超过 3 天需要人力资源部备案。",
        ),
        (
            "p",
            "员工依法登记结婚的, 享受婚假 3 天; 符合国家规定的, 另享受地方规定的延长婚假。婚假应在结婚登记之日起一年内休完。",
        ),
        ("h1", "第三章 远程办公"),
        (
            "p",
            "经直属上级批准, 员工每周可以远程办公 1 天。远程办公期间应保持即时通讯工具在线, 并按时参加线上会议。涉及客户现场或实验室设备的岗位不适用远程办公。",
        ),
    ],
    [
        ("h1", "第四章 费用审批"),
        (
            "p",
            "单笔报销金额在 5000 元以下的, 由部门经理审批; 5000 元及以上的, 需要部门总监审批; 50000 元及以上的, 还需要财务总监审批。",
        ),
        ("p", "各部门总监名单以 IT 支持知识库中的组织架构页面为准。"),
        ("h1", "第五章 离职"),
        (
            "p",
            "员工主动离职的, 试用期内应提前 3 天、转正后应提前 30 天以书面形式通知公司。离职前需要完成工作交接, 并归还电脑、门禁卡等公司资产。",
        ),
        ("p", "离职员工的最后一个月工资, 在完成全部交接手续后的下一个发薪日发放。"),
    ],
]

SCANNED_TEXT = [
    "示例科技 安全生产须知(扫描件)",
    "1. 实验室内禁止饮食, 进入前必须穿戴防静电服。",
    "2. 发现火情立即拨打园区安保电话 8899, 并按疏散指示撤离。",
    "3. 每季度第一个周五下午进行消防演练, 全体员工参加。",
]


def wrap(text: str, width: int = CHARS_PER_LINE) -> list[str]:
    return [text[i : i + width] for i in range(0, len(text), width)]


def draw_table(page: pymupdf.Page, rows: list[list[str]], top: float) -> float:
    left, col_w, row_h = 72, 220, 22
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(
                left + c * col_w,
                top + r * row_h,
                left + (c + 1) * col_w,
                top + (r + 1) * row_h,
            )
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text(
                (rect.x0 + 6, rect.y0 + 15), cell, fontname=FONT, fontsize=10
            )
    return top + len(rows) * row_h + 14


def build_handbook_pdf(path: Path) -> None:
    doc = pymupdf.open()
    total = len(HANDBOOK_PAGES)
    for number, blocks in enumerate(HANDBOOK_PAGES, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_text(
            (72, 40),
            "示例科技 员工手册 2024 版    内部资料 请勿外传",
            fontname=FONT,
            fontsize=8,
            color=(0.4, 0.4, 0.4),
        )
        page.insert_text(
            (260, 815),
            f"第 {number} 页 共 {total} 页",
            fontname=FONT,
            fontsize=8,
            color=(0.4, 0.4, 0.4),
        )
        y = 90
        for kind, content in blocks:
            if kind == "h1":
                page.insert_text((72, y), content, fontname=FONT, fontsize=14)
                y += LINE_HEIGHT + 10
            elif kind == "p":
                for line in wrap(content):
                    page.insert_text((72, y), line, fontname=FONT, fontsize=11)
                    y += LINE_HEIGHT
                y += 8
            elif kind == "table":
                y = draw_table(page, content, y)
    doc.set_metadata({"title": "示例科技员工手册 2024 版"})
    doc.save(path)


def build_scanned_pdf(path: Path) -> None:
    source = pymupdf.open()
    page = source.new_page(width=595, height=842)
    y = 100
    for line in SCANNED_TEXT:
        page.insert_text((72, y), line, fontname=FONT, fontsize=13)
        y += 30
    pixmap = page.get_pixmap(dpi=100, colorspace=pymupdf.csGRAY)
    scanned = pymupdf.open()
    target = scanned.new_page(width=595, height=842)
    target.insert_image(
        target.rect, stream=pixmap.tobytes(output="jpg", jpg_quality=60)
    )
    scanned.save(path, deflate=True)


def build_travel_docx(path: Path) -> None:
    d = docx.Document()
    d.add_heading("示例科技 差旅报销制度(2024 版)", level=1)
    d.add_heading("一、适用范围", level=2)
    d.add_paragraph(
        "本制度适用于公司全体正式员工因公出差产生的交通、住宿和餐饮费用。实习生出差参照本制度执行, 但需要额外由导师审批。"
    )
    d.add_heading("二、住宿标准", level=2)
    d.add_paragraph("员工出差住宿按目的地城市等级执行以下每晚限额, 超出部分由个人承担:")
    table = d.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = (
        "城市等级",
        "每晚住宿限额",
    )
    for tier, limit in [
        ("一线城市(北京、上海、广州、深圳)", "500 元"),
        ("二线城市", "350 元"),
        ("其他城市", "250 元"),
    ]:
        cells = table.add_row().cells
        cells[0].text, cells[1].text = tier, limit
    d.add_heading("三、发票与报销时限", level=2)
    d.add_paragraph(
        "所有报销必须提供合规的增值税发票, 电子发票需要上传 PDF 原件。出差结束后 30 天内提交报销申请, 逾期不予受理。"
    )
    d.add_paragraph(
        "报销通过青鸾报销系统提交, 审批流程按员工手册第四章的金额权限执行。"
    )
    d.add_heading("四、交通", level=2)
    d.add_paragraph(
        "出差优先乘坐高铁二等座; 单程超过 6 小时或有紧急任务的, 经部门经理批准可以乘坐飞机经济舱。市内交通凭票据实报销。"
    )
    d.save(path)


def build_allowance_xlsx(path: Path) -> None:
    wb = openpyxl.Workbook()
    sheet = wb.active
    sheet.title = "住宿标准"
    sheet.append(["城市等级", "每晚住宿限额(元)", "生效日期", "备注"])
    sheet.append(["一线城市", 600, "2025-01-01", "替代 2024 版差旅制度中的 500 元"])
    sheet.append(["二线城市", 400, "2025-01-01", "替代 2024 版差旅制度中的 350 元"])
    sheet.append(["其他城市", 250, "2025-01-01", "不变"])
    meals = wb.create_sheet("餐补")
    meals.append(["出差类型", "每日餐补(元)", "说明"])
    meals.append(["国内出差", 100, "按自然日计算, 无需发票"])
    meals.append(["国外出差", 300, "按自然日计算, 以人民币发放"])
    wb.save(path)


IT_FAQ_MD = """# IT 支持知识库

## VPN 连接失败

在家办公需要先连接公司 VPN。客户端提示"认证失败"时, 先确认密码没有过期; 提示"连接超时"时, 检查家庭网络能否访问外网, 再尝试切换到备用接入点 vpn2。

## 密码重置

公司账号密码每 90 天需要修改一次。忘记密码时, 访问自助服务门户, 用手机验证码重置; 连续输错 5 次账号会被锁定 30 分钟。

## 申请新电脑

员工电脑使用满 4 年可以申请更换。在 IT 服务台提交申请, 审批通过后一般 5 个工作日内领取。离职时电脑需要交还 IT 部门。

## 青鸾报销系统

青鸾是公司的报销系统, 2025 年起取代纸质报销单。登录后选择"新建报销", 拍照或上传电子发票, 系统会自动识别金额。提交后可以在"我的申请"里查看审批进度。

## 组织架构

研发部总监是周明, 市场部总监是林晓, 财务总监是陈静。各部门经理名单可以在 OA 系统的通讯录中查看。
"""

NOTICE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>关于调整远程办公政策的通知</title>
<script>window.analytics = {track: function(){}};</script>
<style>.ad{color:red}</style></head>
<body>
<nav class="top-nav"><a href="/">首页</a> | <a href="/news">新闻中心</a> | <a href="/hr">人力资源</a> | <a href="/login">登录</a></nav>
<aside class="ad">限时福利: 员工内购会本周五开启, 点击了解详情!</aside>
<main>
<article>
<h1>关于调整远程办公政策的通知</h1>
<p class="meta">发布部门: 人力资源部 发布日期: 2025-03-01</p>
<p>为提升员工工作灵活性, 经公司管理层讨论决定, 自 2025 年 4 月 1 日起调整远程办公政策如下:</p>
<h2>一、远程办公天数</h2>
<p>经直属上级批准, 员工每周最多可以远程办公 2 天。本通知发布后, 员工手册中关于远程办公天数的规定以本通知为准。</p>
<h2>二、申请方式</h2>
<p>远程办公需要提前一个工作日在 OA 系统中提交申请。连续远程办公超过 5 个工作日的, 需要部门总监审批。</p>
<h2>三、不适用范围</h2>
<p>试用期员工、涉及客户现场或实验室设备的岗位, 不适用远程办公。</p>
</article>
</main>
<footer>© 2025 示例科技 版权所有 | 联系我们 | 隐私政策 | 沪ICP备00000000号</footer>
</body>
</html>
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build_handbook_pdf(OUT / "employee_handbook_2024.pdf")
    build_scanned_pdf(OUT / "safety_notice_scanned.pdf")
    build_travel_docx(OUT / "travel_policy_2024.docx")
    build_allowance_xlsx(OUT / "allowance_2025.xlsx")
    (OUT / "it_support_faq.md").write_text(IT_FAQ_MD, encoding="utf-8")
    (OUT / "remote_work_notice_2025.html").write_text(NOTICE_HTML, encoding="utf-8")
    for path in sorted(OUT.iterdir()):
        print(f"{path.name:<32} {path.stat().st_size:>7} bytes")


if __name__ == "__main__":
    main()
