import sys
import json
from pathlib import Path

# Add local project path
sys.path.append(str(Path(__file__).parent))

try:
    from text_features.text_encoder import get_text_encoder
except Exception as e:
    print(\"Failed to import text_encoder:\", e)
    sys.exit(1)

def test_text_analysis():
    \"\"\"Test the new text analysis functionality\"\"\"
    print(\"=== Testing BERT/RoBERTa Text Analysis ===\")
    
    encoder = get_text_encoder(encoder_type='roberta', device='cpu')
    
    sample_texts = [
        \"President Biden announced new climate policies during his speech in Washington DC. The measures aim to reduce carbon emissions by 50% by 2030.\",
        \"BREAKING NEWS: Queen Elizabeth II spotted shopping at Walmart! Shocking photos prove she lives like common people!\"
    ]
    
    for i, text in enumerate(sample_texts, 1):
        print(f\"\\n--- Test {i} --- \")
        print(f\"Text preview: {text[:100]}...\")
        
        analysis = encoder.analyze_text(text)
        
        print(\"Statistics:\", json.dumps(analysis['statistics'], indent=2))
        print(\"Sentiment:\", json.dumps(analysis['sentiment'], indent=2))
        print(\"Top Keywords:\", json.dumps(analysis['keywords'][:5], indent=2))
        print(\"Readability:\", json.dumps(analysis['readability'], indent=2))
        print(\"Top Entities:\", json.dumps(analysis['entities'][:3], indent=2))
        print(\"-\"*50)

if __name__ == \"__main__\":
    test_text_analysis()
    print(\"\\n✅ Text analysis with BERT/RoBERTa completed successfully!\")

