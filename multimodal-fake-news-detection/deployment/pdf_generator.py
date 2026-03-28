"""
PDF Report Generator for Analysis Results
Professional, dynamic PDF reports for text and image analysis
"""

from fpdf import FPDF
from datetime import datetime
import json

class AnalysisReport(FPDF):
    def __init__(self, analysis_type='text', analysis_data=None):
        super().__init__()
        self.analysis_type = analysis_type
        self.data = analysis_data or {}
        self.set_font('Arial', size=12)
        self.add_page()
    
    def header(self):
        self.set_font('Arial', 'B', 20)
        self.cell(0, 10, f'Multimodal Fake News Analysis Report', ln=1, align='C')
        self.set_font('Arial', '', 12)
        self.cell(0, 10, f'{self.analysis_type.upper()} Analysis - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', ln=1, align='C')
        self.ln(10)
    
    def generate_text_report(self):
        """Generate PDF for text analysis results"""
        # Input summary
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, '1. INPUT SUMMARY', ln=1)
        self.set_font('Arial', '', 11)
        preview = (self.data.get('input_text', '')[:200] + '...') if len(self.data.get('input_text', '')) > 200 else self.data.get('input_text', 'N/A')
        self.multi_cell(0, 6, preview)
        self.ln(5)
        
        # Statistics
        if 'statistics' in self.data:
            self.set_font('Arial', 'B', 14)
            self.cell(0, 10, '2. TEXT STATISTICS', ln=1)
            stats = self.data['statistics']
            col_width = 35
            self.set_font('Arial', '', 10)
            self.cell(col_width, 6, 'Word Count:', 0, 0)
            self.cell(50, 6, str(stats.get('word_count', 0)), 0, 1)
            self.cell(col_width, 6, 'Sentence Count:', 0, 0)
            self.cell(50, 6, str(stats.get('sentence_count', 0)), 0, 1)
            self.cell(col_width, 6, 'Avg Sentence Length:', 0, 0)
            self.cell(50, 6, f"{stats.get('avg_sentence_length', 0):.1f}", 0, 1)
            self.ln(5)
        
        # Sentiment
        if 'sentiment' in self.data:
            self.set_font('Arial', 'B', 14)
            self.cell(0, 10, '3. SENTIMENT ANALYSIS', ln=1)
            sentiment = self.data['sentiment']
            label = sentiment['label'].upper()
            self.set_font('Arial', 'B', 12)
            self.cell(0, 10, f'{label} ({sentiment["confidence"]*100:.1f}% confidence)', ln=1)
            self.set_font('Arial', '', 10)
            self.cell(40, 6, f'Positive: {sentiment["positive"]*100:.1f}%', 0, 0)
            self.cell(40, 6, f'Negative: {sentiment["negative"]*100:.1f}%', 0, 1)
            self.cell(40, 6, f'Neutral: {sentiment["neutral"]*100:.1f}%', ln=1)
            self.ln(5)
        
        # Keywords
        if 'keywords' in self.data and self.data['keywords']:
            self.set_font('Arial', 'B', 14)
            self.cell(0, 10, '4. TOP KEYWORDS', ln=1)
            self.set_font('Arial', '', 10)
            for kw in self.data['keywords'][:10]:
                self.cell(30, 6, kw['word'], 0, 0, 'B')
                self.cell(0, 6, f'({kw["score"]*100:.0f}%)', ln=1)
            self.ln(5)
        
        # Readability
        if 'readability' in self.data:
            self.set_font('Arial', 'B', 14)
            self.cell(0, 10, '5. READABILITY', ln=1)
            read = self.data['readability']
            self.set_font('Arial', '', 11)
            self.cell(0, 10, f'Flesch Score: {read["flesch_score"]:.1f} ({read["level"]})', ln=1)
            self.ln(5)
        
        # Prediction
        if 'prediction' in self.data:
            self.set_font('Arial', 'B', 14)
            self.cell(0, 10, '6. FAKE NEWS PREDICTION', ln=1)
            pred = self.data['prediction']
            self.set_font('Arial', 'B', 16)
            color = 'RED' if pred['prediction'] == 'Fake' else 'GREEN'
            self.cell(0, 12, f"{pred['prediction']} ({pred['confidence']*100:.1f}% confidence)", ln=1, align='C')
            self.ln(5)
    
    def generate_image_report(self):
        """Generate PDF for image analysis results"""
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, '1. IMAGE ANALYSIS SUMMARY', ln=1)
        self.set_font('Arial', '', 11)
        self.cell(0, 10, f'Objects Detected: {self.data.get("objectCount", 0)}', ln=1)
        self.cell(0, 10, f'Faces Detected: {self.data.get("faceCount", 0)}', ln=1)
        self.cell(0, 10, f'Manipulation Risk: {self.data.get("manipulationScore", "N/A")}', ln=1)
        self.ln(10)
        
        if 'objects' in self.data:
            self.set_font('Arial', 'B', 14)
            self.cell(0, 10, '2. DETECTED OBJECTS', ln=1)
            for obj in self.data.get('objects', [])[:10]:
                self.cell(30, 6, obj.get('label', 'Unknown'), 0, 0, 'B')
                self.cell(0, 6, f'({obj.get("confidence", 0)*100:.0f}%)', ln=1)
    
    def generate(self):
        """Main generation method"""
        self.alias_nb_pages()
        if self.analysis_type == 'text':
            self.generate_text_report()
        elif self.analysis_type == 'image':
            self.generate_image_report()
        else:
            self.cell(0, 10, 'Combined Multimodal Report', ln=1)
        return self.output(dest='S').encode('latin-1')


def create_report_pdf(analysis_type: str, analysis_data: dict) -> bytes:
    """Factory function to create PDF bytes"""
    report = AnalysisReport(analysis_type=analysis_type, analysis_data=analysis_data)
    return report.generate()


if __name__ == "__main__":
    # Test generation
    sample_data = {
        "input_text": "This is a sample news article for testing PDF generation.",
        "statistics": {"word_count": 8, "sentence_count": 1, "avg_sentence_length": 8.0},
        "sentiment": {"label": "neutral", "confidence": 0.5, "positive": 0.3, "negative": 0.2, "neutral": 0.5},
        "keywords": [{"word": "sample", "score": 1.0}, {"word": "testing", "score": 0.8}],
        "readability": {"flesch_score": 65.0, "level": "medium"},
        "prediction": {"prediction": "Real", "confidence": 0.85}
    }
    pdf_bytes = create_report_pdf("text", sample_data)
    with open("test_report.pdf", "wb") as f:
        f.write(pdf_bytes)
    print("Test PDF generated: test_report.pdf")

