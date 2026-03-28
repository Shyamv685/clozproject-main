o
"""
Textual Feature Extraction Module
Uses BERT/RoBERTa for NLP embeddings to capture semantic information
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Union
from pathlib import Path
import logging
from transformers import (
    BertTokenizer, 
    BertModel, 
    RobertaTokenizer, 
    RobertaModel,
    AutoTokenizer,
    AutoModel
)
import numpy as np
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
from typing import Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NLPTextCleaner:
    """Handles text cleaning: lowercasing, stopword removal, lemmatization, and tokenization"""
    def __init__(self):
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            try:
                nltk.download('punkt_tab', quiet=True)
            except:
                pass
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def clean(self, text: str) -> str:
        """Clean and normalize text"""
        if not isinstance(text, str):
            text = str(text)
            
        # Lowercasing
        text = text.lower()
        
        # Sentence splitting and Word tokenization
        sentences = sent_tokenize(text)
        cleaned_sentences = []
        for sentence in sentences:
            words = word_tokenize(sentence)
            # Stopword removal and lemmatization (keeping letters only)
            cleaned_words = [
                self.lemmatizer.lemmatize(w) for w in words 
                if w.isalpha() and w not in self.stop_words
            ]
            if cleaned_words:
                cleaned_sentences.append(' '.join(cleaned_words))
                
        return ' '.join(cleaned_sentences)


class TextEncoder(nn.Module):
    """Base class for text encoders"""
    
    def __init__(self, model_name: str, device: str = 'cuda'):
        """Initialize the text encoder
        
        Args:
            model_name: Name of the pre-trained model
            device: Device to run the model on
        """
        super().__init__()
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        
    def load_pretrained(self):
        """Load pre-trained model and tokenizer"""
        raise NotImplementedError
        
    def encode(self, texts: List[str], max_length: int = 256) -> torch.Tensor:
        """Encode texts to embeddings
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            
        Returns:
            Tensor of text embeddings
        """
        raise NotImplementedError
        
    def forward(self, texts: List[str], max_length: int = 256) -> torch.Tensor:
        """Forward pass through the encoder"""
        return self.encode(texts, max_length)


class BertEncoder(TextEncoder):
    """BERT-based text encoder"""
    
    def __init__(self, model_name: str = 'bert-base-uncased', device: str = 'cuda'):
        super().__init__(model_name, device)
        self.load_pretrained()
        
    def load_pretrained(self):
        """Load BERT model and tokenizer"""
        logger.info(f"Loading BERT model: {self.model_name}")
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        self.model = BertModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("BERT model loaded successfully")
        
    def encode(self, texts: List[str], max_length: int = 256) -> torch.Tensor:
        """Encode texts using BERT
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            
        Returns:
            Tensor of shape (batch_size, embedding_dim)
        """
        # Tokenize texts
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        # Move to device
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]
            
        return embeddings


class RobertaEncoder(TextEncoder):
    """RoBERTa-based text encoder"""
    
    def __init__(self, model_name: str = 'roberta-base', device: str = 'cuda'):
        super().__init__(model_name, device)
        self.load_pretrained()
        
    def load_pretrained(self):
        """Load RoBERTa model and tokenizer"""
        logger.info(f"Loading RoBERTa model: {self.model_name}")
        self.tokenizer = RobertaTokenizer.from_pretrained(self.model_name)
        self.model = RobertaModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("RoBERTa model loaded successfully")
        
    def encode(self, texts: List[str], max_length: int = 256) -> torch.Tensor:
        """Encode texts using RoBERTa
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            
        Returns:
            Tensor of shape (batch_size, embedding_dim)
        """
        # Tokenize texts
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        # Move to device
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]
            
        return embeddings


class TextFeatureExtractor:
    """High-level interface for text feature extraction"""
    
    ENCODERS = {
        'bert': BertEncoder,
        'roberta': RobertaEncoder,
    }
    
    def __init__(self, 
                 encoder_type: str = 'bert',
                 model_name: Optional[str] = None,
                 device: str = 'cuda',
                 cache_dir: Optional[str] = None):
        """Initialize the text feature extractor
        
        Args:
            encoder_type: Type of encoder ('bert', 'roberta')
            model_name: Specific model name (overrides encoder_type)
            device: Device to run on
            cache_dir: Directory to cache models
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        if model_name:
            # Use custom model
            logger.info(f"Loading custom model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
            self.model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
            self.model.to(self.device)
            self.model.eval()
            self.embedding_dim = self.model.config.hidden_size
        else:
            # Use predefined encoder
            if encoder_type not in self.ENCODERS:
                raise ValueError(f"Unknown encoder type: {encoder_type}. "
                               f"Available: {list(self.ENCODERS.keys())}")
            
            encoder_class = self.ENCODERS[encoder_type]
            model = model_name or 'bert-base-uncased' if encoder_type == 'bert' else 'roberta-base'
            encoder = encoder_class(model, device=str(self.device))
            self.tokenizer = encoder.tokenizer
            self.model = encoder.model
        self.embedding_dim = self.model.config.hidden_size
            
        # Initialize text cleaner
        self.cleaner = NLPTextCleaner()
        
        # Initialize fake news classifier (lightweight TF-IDF + LR)
        self._fake_classifier = None
        self._fit_classifier()
        
        logger.info(f"Text Feature Extractor initialized. Embedding dim: {self.embedding_dim}")
        
    def extract_features(self, 
                         texts: List[str], 
                         max_length: int = 256,
                         batch_size: int = 32,
                         show_progress: bool = True,
                         clean_text: bool = True) -> np.ndarray:
        """Extract features from a list of texts
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            clean_text: Whether to apply NLP cleaning prior to encoding
            
        Returns:
            NumPy array of features
        """
        all_features = []
        
        # Process in batches
        num_batches = (len(texts) + batch_size - 1) // batch_size
        iterator = range(0, len(texts), batch_size)
        
        if show_progress:
            iterator = tqdm(iterator, total=num_batches, desc="Extracting text features")
            
        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            
            if clean_text:
                batch_texts = [self.cleaner.clean(t) for t in batch_texts]
            
            # Tokenize
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                # Use [CLS] token embedding
                features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
            all_features.append(features)
            
        return np.vstack(all_features)
    
    def extract_single(self, text: str, max_length: int = 256, clean_text: bool = True) -> np.ndarray:
        """Extract features from a single text
        
        Args:
            text: Text string
            max_length: Maximum sequence length
            clean_text: Whether to clean text before encoding
            
        Returns:
            NumPy array of features
        """
        features = self.extract_features([text], max_length, batch_size=1, show_progress=False, clean_text=clean_text)
        return features[0]
    
    def _fit_classifier(self):
        \"\"\"Fit lightweight TF-IDF + LogisticRegression classifier on synthetic fake/real data for demo.\"\"\"
        # Synthetic dataset for demo (clickbait vs neutral)
        fake_texts = [
            "BREAKING shocking news you won't believe!",
            "Click here for exclusive secret revealed!",
            "Miracle cure 100% free act now!",
            "Government lies exposed urgent must share!",
            "Bombshell scandal leaked incredible wow!",
            "You won\\'t believe this unbelievable story!"
        ]
        real_texts = [
            "Official report according to experts.",
            "Study shows data from researchers.",
            "Press release announced policy change.",
            "Court investigation confirms findings.",
            "Officials statement meeting results.",
            "Research published in scientific journal."
        ]
        
        X_train = fake_texts + real_texts
        y_train = [1] * len(fake_texts) + [0] * len(real_texts)  # 1=fake, 0=real
        
        self._fake_classifier = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000, stop_words='english')),
            ('clf', LogisticRegression(random_state=42, max_iter=200))
        ])
        self._fake_classifier.fit(X_train, y_train)
        logger.info("Fake news classifier fitted on synthetic demo data.")
    
    def predict_fake_news(self, text: str) -> Dict[str, Any]:
        \"\"\"Predict if text is fake news using TF-IDF + LR classifier.
        
        Args:
            text: Input text
            
        Returns:
            Dict with prediction, confidence, probabilities, indicators
        \"\"\"
        if self._fake_classifier is None:
            # Fallback heuristic
            text_lower = text.lower()
            fake_keywords = ['shocking', 'breaking', 'exclusive', 'won\\'t believe', 'must share', 'click', 'free', 'act now',
                            'miracle', 'unbelievable', 'secret', 'urgent', 'wow', 'incredible', 'bombshell']
            real_keywords = ['according to', 'report', 'study shows', 'researchers', 'officials', 'confirmed']
            
            fake_score = sum(1 for kw in fake_keywords if kw in text_lower)
            real_score = sum(1 for kw in real_keywords if kw in text_lower)
            
            fake_prob = 0.3 + (fake_score / max(1, fake_score + real_score)) * 0.6
            fake_prob = min(0.95, max(0.05, fake_prob))
        else:
            # Use ML classifier
            fake_prob = self._fake_classifier.predict_proba([self.cleaner.clean(text)])[0][1]
        
        prediction = 'Fake' if fake_prob > 0.5 else 'Real'
        confidence = max(fake_prob, 1 - fake_prob)
        
        indicators = []
        if fake_prob > 0.5:
            indicators = ['Clickbait language detected', 'Sensational keywords', 'Urgency markers']
        else:
            indicators = ['Neutral tone', 'Official sources mentioned', 'Factual language']
        
        return {
            'prediction': prediction,
            'confidence': round(float(confidence), 3),
            'fake_probability': round(float(fake_prob), 3),
            'probabilities': [round(float(1 - fake_prob), 3), round(float(fake_prob), 3)],  # [real, fake]
            'indicators': indicators
        }
    
    def analyze_text(self, text: str) -> Dict[str, Any]:
        \"\"\"Semantic text analysis using BERT/RoBERTa pipelines + fake news prediction
        
        Returns comprehensive analysis including:
        - Statistics
        - Sentiment (BERT pipeline)
        - Keywords (TF-IDF)
        - Readability (textstat)
        - NER (BERT pipeline)
        - Fake news prediction
        \"\"\"
        from transformers import pipeline
        import textstat
        from collections import Counter
        import re
        
        analysis = {}
        
        # 1. Text Statistics
        words = re.findall(r'\\b\\w+\\b', text.lower())
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        analysis['statistics'] = {
            'word_count': len(words),
            'char_count': len(text),
            'sentence_count': max(1, len(sentences)),
            'avg_word_length': round(sum(len(w) for w in words) / max(1, len(words)), 2),
            'avg_sentence_length': round(len(words) / max(1, len(sentences)), 2)
        }
        
        # 2. BERT Sentiment Analysis
        sentiment_pipeline = pipeline(
            'sentiment-analysis',
            model='cardiffnlp/twitter-roberta-base-sentiment-latest',
            device=0 if 'cuda' in str(self.device) else -1
        )
        sentiment_results = sentiment_pipeline(text[:512])  # Truncate for pipeline
        sent_label = sentiment_results[0]['label'].lower()
        sent_score = sentiment_results[0]['score']
        
        # Map RoBERTa labels to standard
        label_map = {'LABEL_0': 'negative', 'LABEL_1': 'neutral', 'LABEL_2': 'positive'}
        analysis['sentiment'] = {
            'label': label_map.get(sent_label, sent_label),
            'confidence': round(sent_score, 3),
            'raw': sentiment_results[0]
        }
        
        # 3. TF-IDF Keywords
        # Simple TF-IDF on single doc using word frequencies (for demo)
        word_freq = Counter(words)
        stop_words = self.cleaner.stop_words
        filtered_words = {w: f for w, f in word_freq.items() if w not in stop_words and len(w) > 3}
        total = sum(filtered_words.values())
        keywords = [{'word': w, 'tfidf_score': round(f / total, 3)} 
                   for w, f in sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)[:10]]
        analysis['keywords'] = keywords
        
        # 4. Readability Scores
        try:
            analysis['readability'] = {
                'flesch_reading_ease': round(textstat.flesch_reading_ease(text), 2),
                'flesch_kincaid_grade': round(textstat.flesch_kincaid_grade(text), 2),
                'smog_index': round(textstat.smog_index(text), 2),
                'automated_readability_index': round(textstat.automated_readability_index(text), 2)
            }
        except:
            analysis['readability'] = {'error': 'textstat not available'}
        
        # 5. Named Entity Recognition (BERT)
        ner_pipeline = pipeline('ner', 
                              model='dbmdz/bert-large-cased-finetuned-conll03-english',
                              device=0 if 'cuda' in str(self.device) else -1,
                              aggregation_strategy='simple')
        ner_results = ner_pipeline(text)
        entities = [{'text': e['word'], 'type': e['entity_group'], 'score': round(e['score'], 3)} 
                   for e in ner_results[:10]]
        analysis['entities'] = entities
        
        # Add fake news detection
        analysis['fake_detection'] = self.predict_fake_news(text)
        
        return analysis
    
    def save(self, path: Union[str, Path]):
        """Save the model weights
        
        Args:
            path: Path to save the model
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"Model saved to {path}")
        
    def load(self, path: Union[str, Path]):
        """Load model weights
        
        Args:
            path: Path to load the model from
        """
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        logger.info(f"Model loaded from {path}")


def get_text_encoder(encoder_type: str = 'bert', 
                     model_name: Optional[str] = None,
                     device: str = 'cuda') -> TextFeatureExtractor:
    """Factory function to get a text encoder
    
    Args:
        encoder_type: Type of encoder ('bert', 'roberta')
        model_name: Specific model name
        device: Device to run on
        
    Returns:
        TextFeatureExtractor instance
    """
    return TextFeatureExtractor(encoder_type=encoder_type, 
                                model_name=model_name, 
                                device=device)


if __name__ == "__main__":
    # Example usage
    import sys
    sys.path.append('..')
    from config import ModelConfig
    
    # Initialize encoder
    encoder = get_text_encoder(encoder_type='bert', device='cpu')
    
    # Test with sample texts
    sample_texts = [
        "This is a real news article about current events.",
        "BREAKING: Fake news story with misleading information!"
    ]
    
    features = encoder.extract_features(sample_texts, batch_size=2)
    print(f"Extracted features shape: {features.shape}")
    print(f"Sample feature vector (first text): {features[0][:10]}...")
