"""
Flask API for Multimodal Fake News Detection
"""

from flask import Flask, request, jsonify, render_template, Response
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Any
import sys
import time
import json
import re
from collections import Counter
from textblob import TextBlob
from flask_socketio import SocketIO
from pdf_generator import create_report_pdf
from graph_generator import get_performance_graphs
from datetime import datetime
# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder='templates')
app.config['SECRET_KEY'] = 'multimodal_analysis_secret_key_2024'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# Global models
text_encoder = None
image_encoder = None
classifier = None
device = None
demo_mode = False
torch = None


def initialize_models(model_path: str = None):
    """Initialize all models
    
    Args:
        model_path: Path to trained model checkpoint
    """
    global text_encoder, image_encoder, classifier, device, demo_mode, torch
    
    # Try to import torch
    try:
        import torch as torch_module
        torch = torch_module
    except ImportError:
        logger.warning("PyTorch not installed. Running in demo mode.")
        demo_mode = True
        return
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    try:
        from text_features import get_text_encoder
        from visual_features import get_image_encoder
        from fusion import get_fusion_module
        
        # Initialize text encoder
        logger.info("Loading text encoder...")
        text_encoder = get_text_encoder(encoder_type='bert', device=str(device))
        
        # Initialize image encoder
        logger.info("Loading image encoder...")
        image_encoder = get_image_encoder(encoder_type='resnet50', device=str(device))
        
        # Initialize classifier
        logger.info("Loading classifier...")
        text_dim = text_encoder.embedding_dim  # 768 for BERT
        image_dim = image_encoder.embedding_dim  # 2048 for ResNet50
        
        classifier = get_fusion_module(
            fusion_type='concatenate',
            text_dim=text_dim,
            image_dim=image_dim,
            output_dim=256,
            dropout=0.3
        )
        
        # Add classification head
        classifier = torch.nn.Sequential(
            classifier,
            torch.nn.Linear(256, 2)
        )
        
        # Load trained weights if available
        if model_path and Path(model_path).exists():
            classifier.load_state_dict(torch.load(model_path, map_location=device))
            logger.info(f"Loaded model from {model_path}")
        
        classifier.to(device)
        classifier.eval()
        
        logger.info("All models initialized successfully!")
        demo_mode = False
        
    except Exception as e:
        logger.warning(f"Failed to initialize ML models: {e}")
        logger.warning("Running in demo mode with random predictions")
        demo_mode = True


def simple_predict(text: str) -> dict:
    """Simple prediction for demo mode
    
    Uses a simple heuristic based on text length and keywords
    """
    text_lower = text.lower()
    
    # Fake news indicators
    fake_keywords = ['shocking', 'break', 'exclusive', 'you won\'t believe', 
                     'must share', 'click here', '100% free', 'act now',
                     'miracle', 'unbelievable', 'secret revealed', 'urgent',
                     'wow', 'incredible', 'bombshell', 'leaked', 'scandal',
                     'government lies', 'media hides', 'truth exposed']
    
    # Real news indicators  
    real_keywords = ['according to', 'report says', 'study shows', 
                     'researchers', 'officials said', 'press release',
                     'announced', 'confirmed', 'investigation', 'court',
                     'meeting', 'policy', 'official statement', 'data shows']
    
    fake_score = sum(1 for kw in fake_keywords if kw in text_lower)
    real_score = sum(1 for kw in real_keywords if kw in text_lower)
    
    # Add some randomness based on text
    np.random.seed(hash(text) % 2**32)
    
    if fake_score > real_score:
        fake_prob = 0.6 + np.random.random() * 0.3
    elif real_score > fake_score:
        fake_prob = 0.2 + np.random.random() * 0.3
    else:
        fake_prob = 0.3 + np.random.random() * 0.4
    
    fake_prob = min(0.95, max(0.05, fake_prob))
    
    return {
        'prediction': 'Fake' if fake_prob > 0.5 else 'Real',
        'confidence': fake_prob if fake_prob > 0.5 else 1 - fake_prob,
        'probabilities': [1 - fake_prob, fake_prob]
    }


@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Predict fake news
    
    Request JSON:
    {
        "text": "news article text...",
        "image_path": "optional image path"
    }
    
    Response JSON:
    {
        "prediction": "Fake" or "Real",
        "confidence": 0.95,
        "probabilities": [0.05, 0.95]
    }
    """
    global demo_mode, torch
    
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Text is required'}), 400
        
        text = data['text']
        image_path = data.get('image_path', None)
        
        if demo_mode or torch is None:
            # Use simple prediction in demo mode
            logger.info("Using demo mode prediction")
            result = simple_predict(text)
            result['demo'] = True
            return jsonify(result)
        
        # Extract text features
        text_features = text_encoder.extract_single(text)
        text_tensor = torch.FloatTensor(text_features).unsqueeze(0).to(device)
        
        # Extract image features if available
        if image_path:
            image_features = image_encoder.extract_single(image_path)
        else:
            # Use zero features if no image
            image_features = np.zeros((1, image_encoder.embedding_dim))
            
        image_tensor = torch.FloatTensor(image_features).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = classifier(text_tensor, image_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
        
        # Prepare response
        labels = ['Real', 'Fake']
        prediction = labels[pred_class]
        confidence = probs[0][pred_class].item()
        
        return jsonify({
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': probs[0].cpu().numpy().tolist()
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        # Fallback to demo mode
        try:
            text = request.get_json().get('text', '')
            result = simple_predict(text)
            result['demo'] = True
            result['error_fallback'] = str(e)
            return jsonify(result)
        except:
            return jsonify({'error': str(e)}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch predict fake news
    
    Request JSON:
    {
        "samples": [
            {"text": "...", "image_path": "..."},
            ...
        ]
    }
    
    Response JSON:
    {
        "predictions": [
            {"prediction": "Fake", "confidence": 0.95},
            ...
        ]
    }
    """
    global demo_mode, torch
    
    try:
        data = request.get_json()
        
        if not data or 'samples' not in data:
            return jsonify({'error': 'Samples are required'}), 400
        
        samples = data['samples']
        results = []
        
        for sample in samples:
            text = sample.get('text', '')
            
            if demo_mode or torch is None:
                result = simple_predict(text)
                results.append({
                    'prediction': result['prediction'],
                    'confidence': result['confidence']
                })
                continue
            
            image_path = sample.get('image_path', None)
            
            # Extract features
            text_features = text_encoder.extract_single(text)
            text_tensor = torch.FloatTensor(text_features).unsqueeze(0).to(device)
            
            if image_path:
                image_features = image_encoder.extract_single(image_path)
            else:
                image_features = np.zeros((1, image_encoder.embedding_dim))
                
            image_tensor = torch.FloatTensor(image_features).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                outputs = classifier(text_tensor, image_tensor)
                probs = torch.softmax(outputs, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()
            
            labels = ['Real', 'Fake']
            results.append({
                'prediction': labels[pred_class],
                'confidence': probs[0][pred_class].item()
            })
        
        return jsonify({'predictions': results})
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/text')
def text_analysis():
    """Text analysis page"""
    return render_template('text_analysis.html')


@app.route('/text/analyze')
def text_analyze_sse():
    """SSE endpoint for real-time text analysis"""
    def generate():
        data = request.args.get('text', '')
        if not data:
            yield f"data: {json.dumps({'error': 'No text provided'})}\n\n"
            return
        
        # Simulate streaming steps
        steps = [
            {'step': 'Tokenizing text...', 'progress': 20},
            {'step': 'Sentiment analysis...', 'progress': 40},
            {'step': 'Extracting keywords...', 'progress': 60},
            {'step': 'Computing readability...', 'progress': 80},
            {'step': 'Named Entity Recognition...', 'progress': 100, 'complete': True}
        ]
        
        # Step 1-4: progress updates
        for step_data in steps[:-1]:
            yield f"data: {json.dumps(step_data)}\n\n"
            time.sleep(0.5)  # Simulate processing time
        
        # Final step: full analysis
        try:
            if text_encoder:
                full_analysis = text_encoder.analyze_text(data)
            else:
                full_analysis = _fallback_analyze_text(data)
            full_analysis.update(steps[-1])
            yield f"data: {json.dumps(full_analysis)}\n\n"
        except Exception as e:
            error_data = {'error': str(e), 'progress': 100}
            yield f"data: {json.dumps(error_data)}\n\n"
    
    return Response(generate(), mimetype='text/event-stream')


def _fallback_analyze_text(text: str) -> Dict[str, Any]:
    """Fallback analysis without ML models"""
    words = re.findall(r'\b\w+\b', text.lower())
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    
    statistics = {
        'word_count': len(words),
        'char_count': len(text),
        'sentence_count': max(1, len(sentences)),
        'avg_word_length': round(sum(len(w) for w in words) / max(1, len(words)), 2),
        'avg_sentence_length': round(len(words) / max(1, len(sentences)), 2)
    }
    
    # Simple sentiment
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    label = 'positive' if polarity > 0.1 else 'negative' if polarity < -0.1 else 'neutral'
    positive = max(0, polarity)
    negative = max(0, -polarity)
    neutral = 1 - positive - negative
    sentiment = {
        'label': label,
        'confidence': abs(polarity),
        'positive': round(positive, 3),
        'negative': round(negative, 3),
        'neutral': round(neutral, 3)
    }
    
    # Keywords
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
    word_freq = Counter(words)
    filtered = {w: f for w, f in word_freq.items() if w not in stop_words and len(w) > 2}
    max_freq = max(filtered.values()) if filtered else 1
    keywords = [{'word': w, 'score': round(f / max_freq, 3)} for w, f in sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:10]]
    
    # Simple readability
    flesch_score = 65.0  # Default medium
    readability = {'flesch_score': flesch_score, 'level': 'medium'}
    
    # Simple entities
    entities = []
    
    return {
        'statistics': statistics,
        'sentiment': sentiment,
        'keywords': keywords,
        'readability': readability,
        'entities': entities
    }


@app.route('/performance_metrics', methods=['GET'])
def performance_metrics():
    """Return performance metric graphs if training history is available"""
    base_dir = Path(__file__).parent.parent
    
    real_arg = request.args.get('real')
    fake_arg = request.args.get('fake')
    
    current_probs = None
    if real_arg and fake_arg:
        try:
            current_probs = [float(real_arg), float(fake_arg)]
        except:
            pass
            
    return jsonify(get_performance_graphs(base_dir, current_probs))

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if not demo_mode else 'demo_mode',
        'device': str(device) if device else 'cpu',
        'models_loaded': text_encoder is not None and image_encoder is not None,
        'demo_mode': demo_mode
    })


@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    """Analyze text content - returns statistics, sentiment, keywords, etc.
    
    Request JSON:
    {
        "text": "news article text..."
    }
    
    Response JSON:
    {
        "statistics": {
            "word_count": 150,
            "char_count": 850,
            "sentence_count": 8,
            "avg_word_length": 5.5,
            "avg_sentence_length": 18.75
        },
        "sentiment": {
            "label": "neutral",
            "positive": 0.3,
            "negative": 0.2,
            "neutral": 0.5
        },
        "keywords": [
            {"word": "election", "score": 0.85},
            {"word": "vote", "score": 0.72}
        ],
        "readability": {
            "flesch_score": 65.5,
            "level": "medium"
        },
        "entities": [
            {"text": "John Smith", "type": "PERSON"},
            {"text": "Washington", "type": "LOCATION"}
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Text is required'}), 400
        
        text = data['text']
        
        if not text or len(text.strip()) == 0:
            return jsonify({'error': 'Text cannot be empty'}), 400
        
        # Use BERT/RoBERTa semantic analysis
        if text_encoder:
            analysis = text_encoder.analyze_text(text)
            return jsonify(analysis)
        else:
            analysis = _fallback_analyze_text(text)
            return jsonify(analysis)
            
    except Exception as e:
        logger.error(f"Text analysis error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/generate_report', methods=['POST'])
def generate_report():
    """Generate PDF report download
    
    Request JSON:
    {
        "type": "text|image",
        "analysis_data": {...analysis results...},
        "input_text": "optional original text",
        "prediction": {...optional prediction...}
    }
    
    Returns: PDF file download
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        analysis_type = data.get('type', 'text')
        analysis_data = data.get('analysis_data', {})
        
        # Add input text if available
        if 'input_text' in data:
            analysis_data['input_text'] = data['input_text']
        
        # Add prediction if available
        if 'prediction' in data:
            analysis_data['prediction'] = data['prediction']
        
        pdf_bytes = create_report_pdf(analysis_type, analysis_data)
        
        filename = f"analysis_report_{analysis_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        return Response(
            pdf_bytes,
            mimetype='application/pdf',
            headers={
                'Content-Disposition': f'attachment; filename={filename}',
                'Content-Length': str(len(pdf_bytes))
            }
        )
    except Exception as e:
        logger.error(f"Report generation error: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Initialize models
    initialize_models()
    
    if demo_mode:
        print("=" * 50)
        print("WARNING: Running in DEMO MODE")
        print("ML models could not be loaded (PyTorch not installed).")
        print("Using simple heuristic-based predictions.")
        print("=" * 50)
    
    # Run app
    app.run(host='0.0.0.0', port=5000, debug=True)
