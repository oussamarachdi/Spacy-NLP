import spacy
import sys
import json
import re
from scripts.pdf_parser import extract_text_from_pdf

MODEL_PATH = "model_best_v2"

def extract_contact_info(text):
    data = {}
    # Email
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    emails = re.findall(email_pattern, text)
    if emails:
        data["Email"] = emails

    # Phone (Simple international regex)
    phone_pattern = r'\(?\+?\d{1,3}\)?[\s-]?\d{1,4}[\s-]?\d{1,4}[\s-]?\d{4}'
    phones = re.findall(phone_pattern, text)
    if phones:
        data["Phone"] = phones
        
    # Links
    links = re.findall(r'(?:https?://|www\.)\S+', text)
    if links:
        data["Links"] = links
        
    return data

def extract_name_heuristic(text, nlp_doc):
    # Setup: Trust NER first, then fallback to first line
    for ent in nlp_doc.ents:
        if ent.label_ == "PERSON":
            return ent.text
    
    # Fallback: First non-empty line that isn't a header
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if lines:
        # Heuristic: Name is usually the first line
        return lines[0]
    return None

def process_resume(pdf_path):
    # 1. Extract Text
    print(f"📄 Extracting text from: {pdf_path}")
    text = extract_text_from_pdf(pdf_path)
    
    if not text:
        print("❌ No text extracted from PDF.")
        return

    # 2. Load Model
    try:
        nlp = spacy.load(MODEL_PATH)
    except Exception as e:
        print(f"❌ Failed to load model '{MODEL_PATH}': {e}")
        return

    # 3. Predict (NER)
    print("🧠 Running NER model...")
    doc = nlp(text)
    
    # 4. Structure Data (Hybrid Approach)
    data = {
        "Name": None,
        "Email": [],
        "Phone": [],
        "Skills": [],
        "Experience": [],
        "Education": [],
        "Company": [],
        "Location": [],
        "Links": []
    }
    
    # A. Run Config/Regex Extraction
    contact_info = extract_contact_info(text)
    data.update(contact_info)
    
    # B. Run Heuristic for Name
    name = extract_name_heuristic(text, doc)
    if name:
        data["Name"] = name
        
    # C. Run NER for complex entities
    for ent in doc.ents:
        label = ent.label_
        value = ent.text.strip().replace("\n", " ")
        
        if label == "PERSON":
            # Prioritize NER detection over heuristic if available, as it's likely cleaner (e.g. just the name, not title)
            data["Name"] = value 
        elif label == "EMAIL":
            data["Email"].append(value)
        elif label == "PHONE":
            data["Phone"].append(value)
        elif label == "SKILL":
            data["Skills"].append(value)
        elif label == "EXPERIENCE":
            data["Experience"].append(value)
        elif label == "EDUCATION":
            data["Education"].append(value)
        elif label == "ORG":
            data["Company"].append(value)
        elif label == "GPE":
            data["Location"].append(value)
            
    # D. Section-Based Fallback for Skills
    if not data["Skills"]:
        # Simple parser: Look for "SKILLS" header and take following lines
        lines = text.split('\n')
        capture = False
        for line in lines:
            if "SKILLS" in line.upper():
                capture = True
                continue
            if capture:
                # Stop if we hit another header (CAPS usually)
                if line.isupper() and len(line) > 3:
                     capture = False
                else:
                     # Split by comma for skills
                     potential_skills = [s.strip() for s in line.split(',')]
                     result = [s for s in potential_skills if len(s) > 1 and len(s) < 20] # simple filter
                     data["Skills"].extend(result)

    # Clean duplicates
    for key in data:
        if isinstance(data[key], list):
            data[key] = list(set(data[key]))

    # 5. Output
    print("\n✅ Extraction Complete:")
    print(json.dumps(data, indent=4))
    return data

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_pipeline.py <path_to_resume.pdf>")
    else:
        process_resume(sys.argv[1])
