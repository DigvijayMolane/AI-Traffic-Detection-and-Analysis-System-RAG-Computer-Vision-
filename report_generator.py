from fpdf import FPDF
import datetime

class ReportGenerator:
    def generate_report(self, vehicle_count, ai_summary):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="Traffic Car Detection Report", ln=True, align='C')
        pdf.cell(200, 10, txt=f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        pdf.cell(200, 10, txt=f"Vehicle Count: {vehicle_count}", ln=True)
        pdf.multi_cell(0, 10, txt=f"AI Summary:\n{ai_summary}")
        pdf.output("data/outputs/traffic_report.pdf")
