"""Create data/company/employee-handbook.pdf, the synthetic document in PDF format.

Run it with: python scripts/make_handbook.py  (it needs the "dev" dependencies)
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "company" / "employee-handbook.pdf"

PAGES = [
    [
        (
            "Employee handbook",
            "Synthetic document. Caribe Home Services is a fictional company created for this project.",
        ),
        (
            "Working hours",
            "The working week has 44 hours, from Monday to Friday from 7:30 to 16:30 and on Saturday from 8:00 to 12:00. "
            "Technicians who work in the emergency rotation receive the next Monday morning free.",
        ),
        (
            "Vacation",
            "Employees have 14 working days of paid vacation after completing one year, and 18 working days after five years. "
            "Vacation is requested in the employee portal at least 30 days in advance. Up to five days that were not used "
            "can be moved to the first quarter of the next year.",
        ),
        (
            "Sick leave",
            "The employee informs the supervisor before the start of the shift and sends the medical certificate within "
            "48 hours. The first three days are paid in full by the company.",
        ),
        (
            "Remote work",
            "Customer service employees can work from home two days each week after finishing the trial period of three "
            "months. Technicians and warehouse employees do not have remote work.",
        ),
    ],
    [
        (
            "Expenses",
            "Fuel, tolls and parking of the company vehicles are paid with the fleet card. Other expenses need a receipt and "
            "are refunded on the 15th of the following month. Meals are paid up to RD$450 when the route goes to zone C.",
        ),
        (
            "Company vehicles",
            "Vehicles are only for work. They return to the parking lot before 19:00. The driver pays the traffic fines. "
            "The tires and the oil are checked every Friday.",
        ),
        (
            "Training",
            "New technicians complete 40 hours of training and go with a senior technician during their first 20 visits. "
            "The refrigerant handling course is renewed every two years.",
        ),
        (
            "Uniform and identification",
            "The uniform and the identification card are mandatory at the home of the customer. The company delivers four "
            "shirts and two pairs of boots each year. A lost card is reported the same day.",
        ),
        (
            "Gifts and tips",
            "Employees can accept tips of up to RD$500. They cannot accept other gifts, or private work from customers of "
            "the company.",
        ),
        (
            "Passwords and devices",
            "Passwords are never shared, and they are not sent in messages. A lost telephone is reported to the support team "
            "within one hour so that its access can be blocked.",
        ),
    ],
]


def build(output: Path = OUTPUT) -> Path:
    pdf = FPDF(format="Letter")
    pdf.set_title("Employee handbook (synthetic)")
    pdf.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))  # the file is the same in every run
    pdf.set_margins(22, 22)
    for page in PAGES:
        pdf.add_page()
        for title, text in page:
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(4)
    pdf.output(str(output))
    return output


if __name__ == "__main__":
    print(build())
