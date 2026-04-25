from pathlib import Path
import yaml
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

INPUT = Path("reports/discovered-paths.yaml")
OUT = Path("reports/explorer-results.xlsx")
OUT.parent.mkdir(parents=True, exist_ok=True)

with INPUT.open("r", encoding="utf-8") as f:
    results = yaml.safe_load(f) or []

wb = Workbook()
ws = wb.active
ws.title = "Explorer Results"

headers = [
    "Target ID",
    "Journey",
    "Category",
    "Target Label",
    "Status",
    "Reason",
    "Actions Taken",
    "Final Buttons",
    "Final Text",
]
ws.append(headers)

for item in results:
    target = item.get("target", {})
    actions = item.get("actions", [])

    action_text = " → ".join(
        [
            f"Click: {a.get('label')}" if a.get("action") == "click_quick_reply"
            else f"Send: {a.get('value')}" if a.get("action") == "send_text"
            else a.get("action", "")
            for a in actions
        ]
    )

    ws.append(
        [
            target.get("id", ""),
            target.get("journey", ""),
            target.get("category", ""),
            target.get("label", ""),
            item.get("status", ""),
            item.get("reason", ""),
            action_text,
            ", ".join(item.get("final_buttons", []) or []),
            (item.get("final_text", "") or "")[:3000],
        ]
    )

header_fill = PatternFill("solid", fgColor="1F4E78")
header_font = Font(color="FFFFFF", bold=True)
thin = Side(style="thin", color="D9E2F3")
border = Border(left=thin, right=thin, top=thin, bottom=thin)

for cell in ws[1]:
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(wrap_text=True, vertical="top")
    cell.border = border

for row in ws.iter_rows(min_row=2):
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.border = border

        if str(cell.value or "") == "reached":
            cell.fill = PatternFill("solid", fgColor="E2F0D9")
        elif str(cell.value or "") == "blocked":
            cell.fill = PatternFill("solid", fgColor="FFF2CC")
        elif str(cell.value or "") == "failed":
            cell.fill = PatternFill("solid", fgColor="FCE4D6")

widths = {
    "A": 40,
    "B": 28,
    "C": 18,
    "D": 70,
    "E": 16,
    "F": 45,
    "G": 90,
    "H": 80,
    "I": 120,
}
for col, width in widths.items():
    ws.column_dimensions[col].width = width

ws.freeze_panes = "A2"
ws.auto_filter.ref = ws.dimensions

wb.save(OUT)
print(f"Wrote {OUT}")
print(f"Rows: {len(results)}")
