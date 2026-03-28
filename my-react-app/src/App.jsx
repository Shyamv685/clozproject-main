import { useState } from 'react'
import { jsPDF } from 'jspdf'
import html2canvas from 'html2canvas'
import './App.css'

function App() {
  const [text, setText] = useState('')
  const [imagePath, setImagePath] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [isDownloading, setIsDownloading] = useState(false)
  const [error, setError] = useState('')
  const [metrics, setMetrics] = useState(null)
  const [metricsError, setMetricsError] = useState('')

  const handleSubmit = async (e) => {
    e.preventDefault()
    
    if (!text.trim()) {
      setError('Please enter some text to analyze')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      let data = null;
      const res1 = await fetch('/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          text: text,
          image_path: imagePath || null
        })
      }).catch(e => e);

      if (res1 && res1.ok) {
        data = await res1.json();
      } else {
        throw new Error("Cannot connect to the Flask backend");
      }

      let metricsUrl = '/performance_metrics';
      if (data && data.probabilities) {
        metricsUrl += `?real=${data.probabilities[0]}&fake=${data.probabilities[1]}`;
      }

      const res2 = await fetch(metricsUrl).catch(e => e);

      if (res2 && res2.ok) {
        const metricsData = await res2.json();
        if (metricsData.error) {
          setMetricsError(metricsData.error);
          setMetrics(null);
        } else {
          setMetrics(metricsData.graphs);
          setMetricsError('');
        }
      } else {
        setMetricsError("Training data not available for graph generation");
        setMetrics(null);
      }

      if (data.error) {
        setError(data.error)
      } else {
        setResult(data)
      }
    } catch {
      setError('Cannot connect to the Flask backend. Please start the Flask server first:\n\n1. Open a new terminal\n2. Navigate to: cd multimodal-fake-news-detection/deployment\n3. Run: python flask_app.py\n4. Then refresh this page')
    } finally {
      setLoading(false)
    }
  }

  const handleClear = () => {
    setText('')
    setImagePath('')
    setResult(null)
    setError('')
    setMetrics(null)
    setMetricsError('')
  }

  const handleDownloadReport = async () => {
    if (!result) return;
    
    try {
      setIsDownloading(true);
      const reportElement = document.getElementById('report-content');
      if (!reportElement) return;

      // Ensure html2canvas captures correctly with a slight delay if necessary
      await new Promise(resolve => setTimeout(resolve, 100));

      const canvas = await html2canvas(reportElement, {
        scale: 2, // higher resolution
        useCORS: true,
        backgroundColor: '#ffffff'
      });
      
      const imgData = canvas.toDataURL('image/png');
      
      const doc = new jsPDF('p', 'mm', 'a4');
      const pageWidth = doc.internal.pageSize.getWidth();
      const pageHeight = doc.internal.pageSize.getHeight();
      
      // Header
      doc.setFont("helvetica", "bold");
      doc.setFontSize(22);
      doc.setTextColor(41, 128, 185);
      doc.text("Multimodal Fake News Analysis Report", 14, 25);
      
      // Add a horizontal line
      doc.setDrawColor(200, 200, 200);
      doc.line(14, 30, pageWidth - 14, 30);
      
      // Report Info
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);
      doc.setTextColor(100, 100, 100);
      const dateStr = new Date().toLocaleString();
      doc.text(`Generated on: ${dateStr}`, 14, 38);
      
      // Analyzed Content Section
      doc.setFont("helvetica", "bold");
      doc.setFontSize(14);
      doc.setTextColor(0, 0, 0);
      doc.text("Analyzed Content", 14, 50);
      doc.line(14, 53, pageWidth - 14, 53);
      
      doc.setFont("helvetica", "normal");
      doc.setFontSize(11);
      doc.setTextColor(50, 50, 50);
      
      // text area with word wrap
      const splitText = doc.splitTextToSize(`Text: ${text}`, pageWidth - 28);
      const maxLines = 15;
      let textLines = splitText;
      if (textLines.length > maxLines) {
        textLines = textLines.slice(0, maxLines);
        textLines.push("... (Text Truncated)");
      }
      doc.text(textLines, 14, 63);
      
      const textHeight = textLines.length * 6;
      let currentY = 63 + textHeight + 10;
      
      if (imagePath) {
        doc.text(`Media Reference Path: ${imagePath}`, 14, currentY);
        currentY += 10;
      }
      
      // Graphical Result Section
      doc.setFont("helvetica", "bold");
      doc.setFontSize(14);
      doc.setTextColor(0, 0, 0);
      doc.text("Visual Analysis Results", 14, currentY + 5);
      doc.line(14, currentY + 8, pageWidth - 14, currentY + 8);
      currentY += 15;
      
      // Add the canvas image with multi-page slicing logic
      const imgWidth = pageWidth - 28;
      const imgHeight = (canvas.height * imgWidth) / canvas.width;
      const pageMargin = 20;
      
      let availableSpaceOnFirstPage = pageHeight - currentY - 10;
      
      doc.addImage(imgData, 'PNG', 14, currentY, imgWidth, imgHeight);
      
      let heightLeft = imgHeight - availableSpaceOnFirstPage;
      let offset = availableSpaceOnFirstPage;

      while (heightLeft > 0) {
        doc.addPage();
        
        // Move image UP by offset to show the next chunk, with a top margin
        let yPos = pageMargin - offset;
        
        doc.addImage(imgData, 'PNG', 14, yPos, imgWidth, imgHeight);
        
        heightLeft -= (pageHeight - pageMargin * 2);
        offset += (pageHeight - pageMargin * 2);
      }
      
      // Footer
      doc.setFontSize(9);
      doc.setTextColor(150, 150, 150);
      const totalPages = doc.internal.getNumberOfPages();
      for(let i = 1; i <= totalPages; i++) {
        doc.setPage(i);
        doc.text("Powered by Deep Learning / Multimodal Fake News Detection", 14, pageHeight - 10);
        doc.text(`Page ${i} of ${totalPages}`, pageWidth - 30, pageHeight - 10);
      }
      
      doc.save(`FakeNews_Graphics_Report_${Date.now()}.pdf`);
    } catch (error) {
      console.error("Error generating PDF", error);
      setError("Failed to generate PDF. Please try again.");
    } finally {
      setIsDownloading(false);
    }
  }

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>🔍 Multimodal Fake News Detector</h1>
        <p>Detect fake news by analyzing both text and images using deep learning</p>
      </header>

      <main className="app-main">
        <form onSubmit={handleSubmit} className="predict-form">
          <div className="form-group">
            <label htmlFor="newsText">News Article Text</label>
            <textarea
              id="newsText"
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Paste the news article or claim here..."
              rows="6"
              disabled={loading}
            />
          </div>

          <div className="form-group">
            <label htmlFor="imagePath">Image Path (Optional)</label>
            <input
              type="text"
              id="imagePath"
              value={imagePath}
              onChange={(e) => setImagePath(e.target.value)}
              placeholder="Enter the path to an image file (e.g., /path/to/image.jpg)"
              disabled={loading}
            />
          </div>

          <div className="form-buttons">
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? 'Analyzing...' : 'Analyze News'}
            </button>
            <button type="button" className="btn btn-secondary" onClick={handleClear} disabled={loading}>
              Clear
            </button>
          </div>
        </form>

        {error && (
          <div className="error-message">
            <p>{error}</p>
          </div>
        )}

        {loading && (
          <div className="loading">
            <div className="spinner"></div>
            <p>Analyzing the news content...</p>
          </div>
        )}

        {result && !loading && (
          <div className={`result-box ${result.prediction === 'Fake' ? 'result-fake' : 'result-real'}`}>
            <div id="report-content" style={{ padding: '20px', borderRadius: '8px', backgroundColor: 'var(--bg-card, white)', color: 'var(--text-color, black)' }}>
              <h2 style={{ textAlign: 'center', margin: '0 0 15px 0' }}>{result.prediction === 'Fake' ? '⚠️ FAKE' : '✅ REAL'}</h2>
              <p className="confidence" style={{ textAlign: 'center', fontSize: '1.2rem', marginBottom: '20px' }}>Confidence: {(result.confidence * 100).toFixed(2)}%</p>
              
              <div className="probabilities">
                <h4>Probability Distribution</h4>
                <div className="prob-item">
                  <span className="prob-label">Real</span>
                  <div className="progress-bar">
                    <div 
                      className="progress-fill real" 
                      style={{ width: `${result.probabilities[0] * 100}%` }}
                    ></div>
                  </div>
                  <span className="prob-value">{(result.probabilities[0] * 100).toFixed(2)}%</span>
                </div>
                <div className="prob-item">
                  <span className="prob-label">Fake</span>
                  <div className="progress-bar">
                    <div 
                      className="progress-fill fake" 
                      style={{ width: `${result.probabilities[1] * 100}%` }}
                    ></div>
                  </div>
                  <span className="prob-value">{(result.probabilities[1] * 100).toFixed(2)}%</span>
                </div>
              </div>
              
              <div style={{ marginTop: '40px', paddingTop: '20px', borderTop: '2px dashed #eaeaea' }}>
                <h3 style={{ textAlign: 'center', marginBottom: '20px' }}>📊 Model Performance Analytics</h3>
                
                {metricsError ? (
                  <div style={{ backgroundColor: '#fff3f3', padding: '15px', borderRadius: '8px', borderLeft: '4px solid #dc3545', textAlign: 'center' }}>
                    <p style={{ color: '#dc3545', margin: 0, fontWeight: 'bold' }}>⚠️ {metricsError}</p>
                  </div>
                ) : metrics ? (
                  <div style={{ display: 'flex', flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'center', gap: '20px' }}>
                    {Object.entries(metrics).map(([key, base64Url]) => (
                      <div key={key} style={{ flex: '1 1 300px', maxWidth: '400px', textAlign: 'center', padding: '10px', background: '#f8f9fa', borderRadius: '10px' }}>
                        <img src={base64Url} alt={key} style={{ width: '100%', height: 'auto', borderRadius: '6px', border: '1px solid #ddd' }} />
                        <div style={{ marginTop: '15px' }}>
                          <a href={base64Url} download={`${key}.png`} className="btn btn-outline-secondary" style={{ fontSize: '0.85rem', textDecoration: 'none' }}>
                            <i className="fas fa-download"></i> Export PNG Graph
                          </a>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : null}
              </div>
            </div>
            
            <button 
              className="btn btn-primary" 
              style={{marginTop: '20px', width: '100%', display: 'flex', justifyContent: 'center', alignItems: 'center', gap: '8px'}} 
              onClick={handleDownloadReport}
              disabled={isDownloading}
            >
              <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="7 10 12 15 17 10"></polyline>
                <line x1="12" y1="15" x2="12" y2="3"></line>
              </svg>
              {isDownloading ? 'Generating PDF...' : 'Download PDF Report'}
            </button>
          </div>
        )}


      </main>

      <footer className="app-footer">
        <p>Powered by Deep Learning • Multimodal Fake News Detection</p>
      </footer>
    </div>
  )
}

export default App
