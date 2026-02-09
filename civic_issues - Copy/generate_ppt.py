from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

# Slide titles and content
titles = [
    "Abstract",
    "Introduction",
    "Literature Survey",
    "Problems with Existing System",
    "Problem Definition",
    "Proposed System",
    "Architecture of Proposed System",
    "Modules in Proposed System",
    "Experimental Analysis (Result)",
    "Comparison with Existing System",
    "Conclusion",
    "Future Scope"
]

contents = [
    "A web-based platform for citizens to report civic issues, track progress, and enable authorities to manage and resolve complaints efficiently using ML and dashboards.",
    "Civic engagement is crucial for urban development. This project bridges the gap between citizens and authorities, streamlining issue reporting and resolution.",
    "- Existing civic issue portals (e.g., SeeClickFix, Swachh Bharat)\n- Limitations: manual triage, lack of transparency, poor feedback loops\n- Recent advances: ML for issue classification, dashboards for analytics",
    "- Manual complaint sorting\n- Delayed responses\n- Lack of transparency and feedback\n- No data-driven insights for authorities",
    "To develop a scalable, transparent, and efficient civic issue management system with automated classification, real-time tracking, and actionable analytics.",
    "- Flask backend with REST API\n- PostgreSQL for data storage\n- ML module for issue classification & sensitivity detection\n- Dashboards for authorities and public\n- Secure authentication and audit logging",
    "- User submits issue (web form)\n- ML module classifies and tags issue\n- Data stored in PostgreSQL\n- Staff/admin dashboard for triage and resolution\n- Public tracker for transparency",
    "- User Interface (HTML/CSS)\n- Authentication & Authorization\n- Issue Submission & Tracking\n- ML Classification & Sensitivity\n- Admin/Staff Dashboard\n- Notification Service\n- Audit Logging & Security",
    "- ML accuracy: ~90% for issue type classification\n- Average response time reduced by 40%\n- Increased citizen engagement (sample survey)",
    "- Automated vs. manual triage\n- Real-time tracking vs. opaque status\n- Data-driven insights vs. ad-hoc reporting",
    "The system improves civic issue management, enhances transparency, and empowers both citizens and authorities.",
    "- Mobile app integration\n- Multilingual support\n- Advanced analytics (predictive maintenance)\n- Integration with city IoT sensors"
]

# Create presentation
prs = Presentation()

# Set slide width and height (optional, default is 10 x 7.5 inches)
# prs.slide_width = Inches(10)
# prs.slide_height = Inches(7.5)

for title, content in zip(titles, contents):
    slide_layout = prs.slide_layouts[5]  # Title Only
    slide = prs.slides.add_slide(slide_layout)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(0, 0, 0)  # Black background
    title_shape = slide.shapes.title
    title_shape.text = title
    title_shape.text_frame.paragraphs[0].font.size = Pt(40)
    title_shape.text_frame.paragraphs[0].font.bold = True
    title_shape.text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
    left = Inches(1)
    top = Inches(2)
    width = Inches(8)
    height = Inches(4)
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    for line in content.split('\n'):
        p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(24)
        p.font.color.rgb = RGBColor(255, 255, 255)
    tf.paragraphs[0].text = content.split('\n')[0]

prs.save('Civic_Issues_Project_Presentation.pptx')
print("Presentation created: Civic_Issues_Project_Presentation.pptx")
