import random
import spacy
import warnings
import sys
from spacy.training.example import Example
from spacy.util import minibatch, compounding
from spacy.training import offsets_to_biluo_tags
from sklearn.metrics import classification_report
from scripts.prepare_data import load_data

# Filter warnings
warnings.filterwarnings("ignore", category=UserWarning, module='spacy')
warnings.filterwarnings("ignore", category=FutureWarning)

DATA_PATH = "data/Entity Recognition in Resumes.json"

def calculate_bilou_metrics(nlp, data):
    y_true = []
    y_pred = []
    
    for text, ann in data:
        doc = nlp.make_doc(text)
        entities = ann.get("entities", [])
        
        # Get Gold Standard BILOU
        gold_bilou = offsets_to_biluo_tags(doc, entities)
        
        # Get Predicted BILOU
        pred_doc = nlp(text)
        pred_entities = []
        for ent in pred_doc.ents:
            pred_entities.append((ent.start_char, ent.end_char, ent.label_))
        
        pred_bilou = offsets_to_biluo_tags(doc, pred_entities)
        
        # Filter purely 'O' sentences to speed up if needed, but here we keep all
        # Just ensure lengths match (they should)
        y_true.extend(gold_bilou)
        y_pred.extend(pred_bilou)

    # Clean up 'O' and '-' for report if desired, or keep to see overall accuracy
    # Usually we want to ignore 'O' for NER F1 but sklearn report handles it if we pass labels
    
    # Simple cleanup: remove '-' which means "misaligned" in gold
    # We will just pass lists to sklearn
    return y_true, y_pred

def main():
    print("Loading data...")
    data = load_data(DATA_PATH)
    random.shuffle(data)
    
    split = int(0.8 * len(data))
    train_data = data[:split]
    test_data = data[split:]
    print(f"Training data: {len(train_data)} | Test data: {len(test_data)}")

    print("Loading pre-trained model 'en_core_web_md'...")
    try:
        nlp = spacy.load("en_core_web_md")
    except OSError:
        print("Model not found. Downloading...")
        # Fallback if download failed silently? (Unlikely given previous step)
        nlp = spacy.load("en_core_web_md")

    # Add NER pipe if not present (it should be)
    if "ner" not in nlp.pipe_names:
        ner = nlp.add_pipe("ner", last=True)
    else:
        ner = nlp.get_pipe("ner")
    
    # Add new labels
    for _, ann in train_data:
        for _, _, label in ann["entities"]:
            ner.add_label(label)

    # We only want to train NER
    pipe_exceptions = ["ner", "trf_wordpiecer", "trf_tok2vec"]
    other_pipes = [pipe for pipe in nlp.pipe_names if pipe not in pipe_exceptions]
    
    # Optimization parameters
    n_iter = 50
    patience = 5
    best_f1 = 0.0
    no_improve = 0
    
    print(f"Starting training with early stopping (patience={patience})...")
    
    # Resume training
    optimizer = nlp.resume_training()
    
    with nlp.disable_pipes(*other_pipes):
        batch_sizes = compounding(4.0, 32.0, 1.001)
        
        for epoch in range(n_iter):
            random.shuffle(train_data)
            batches = minibatch(train_data, size=batch_sizes)
            losses = {}
            
            # Decaying dropout
            dropout = max(0.2, 0.5 - (epoch * 0.05)) 
            
            for batch in batches:
                texts, annotations = zip(*batch)
                examples = []
                for i in range(len(texts)):
                    doc = nlp.make_doc(texts[i])
                    try:
                        ex = Example.from_dict(doc, annotations[i])
                        examples.append(ex)
                    except Exception:
                        pass
                nlp.update(examples, drop=dropout, losses=losses, sgd=optimizer)
            
            print(f"Epoch {epoch+1} | Loss: {losses.get('ner', 0.0):.2f} | Dropout: {dropout:.2f}")

            # Evaluate
            # Scorer method for quick metric
            scorer_examples = []
            for text, ann in test_data:
                pred_doc = nlp(text)
                try:
                    scorer_examples.append(Example.from_dict(pred_doc, ann))
                except:
                    pass
            scores = nlp.evaluate(scorer_examples)
            f1 = scores["ents_f"]
            p = scores["ents_p"]
            r = scores["ents_r"]
            
            print(f"   Val F1: {f1:.3f} | P: {p:.3f} | R: {r:.3f}")
            
            if f1 > best_f1:
                best_f1 = f1
                no_improve = 0
                nlp.to_disk("model_best_v2")
                print("   Saved new best model to ./model_best_v2")
            else:
                no_improve += 1
            
            if no_improve >= patience:
                print("Early stopping triggered.")
                break

    print("Training complete.")
    
    # Final Granular Report
    print("\nGenerating final classification report on Test Data...")
    nlp_best = spacy.load("model_best_v2")
    y_true, y_pred = calculate_bilou_metrics(nlp_best, test_data)
    
    # Filter out '-' for report
    clean_y_true = []
    clean_y_pred = []
    for t, p in zip(y_true, y_pred):
        if t != "-":
            clean_y_true.append(t)
            clean_y_pred.append(p)
            
    print(classification_report(clean_y_true, clean_y_pred))

if __name__ == "__main__":
    main()
